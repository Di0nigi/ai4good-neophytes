#!/usr/bin/env python3
'SegFormer CV5 comparison with 1024 px context and unchanged 512 px targets.'
from __future__ import annotations
from collections import Counter

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "simdinov2_seghead"))

from experiments.simdinov2_seghead.train_seghead_cv3 import (  # noqa: E402
    CLASS_NAMES, N_CLASSES, MEAN, STD, batch_confusion, metrics_from_confusion,
    read_rows,
)
from experiments.simdinov2_seghead.benchmark_seghead_grouped_cv5 import (  # noqa: E402
    DATA_ROOT, FOLDS, VAL_FOLD, TRAIN_METHOD, assert_split_integrity,
    class_pixel_weights, sha256, split_paths,
)
from experiments.segformer.benchmark_segformer_cv5 import (  # noqa: E402
    ENCODER_NAME, MODEL_NAME, make_model,
)

TARGET_SIZE = 512
CONTEXT_SIZE = 1024
STRATEGY = "ce_dice"
_BASE_DATALOADER = DataLoader

def experiment_dataloader(dataset, batch_size, shuffle=False, **kwargs):
    # Balance target crop labels only on the training loader. The validation/test
    # manifests and every scored pixel remain unchanged.
    if shuffle and STRATEGY in ("class_sampler", "combined"):
        labels = [int(row["target_id"]) for row in dataset.rows]
        counts = Counter(labels)
        sample_weights = [1.0 / counts[label] for label in labels]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        return _BASE_DATALOADER(dataset, batch_size=batch_size, sampler=sampler, **kwargs)
    return _BASE_DATALOADER(dataset, batch_size=batch_size, shuffle=shuffle, **kwargs)

DataLoader = experiment_dataloader


class ContextCropDataset(Dataset):
    """Load a larger RGB context while retaining the manifest's central mask."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        y0, x0, y1, x1 = (int(row[k]) for k in ("y0", "x0", "y1", "x1"))
        if (y1 - y0, x1 - x0) != (TARGET_SIZE, TARGET_SIZE):
            raise ValueError(f"Expected a {TARGET_SIZE}px scored crop, got {row}")
        cy, cx = y0 + TARGET_SIZE // 2, x0 + TARGET_SIZE // 2
        top, left = cy - CONTEXT_SIZE // 2, cx - CONTEXT_SIZE // 2

        with rasterio.open(row["image_path"]) as src:
            read_top, read_left = max(0, top), max(0, left)
            read_bottom = min(src.height, top + CONTEXT_SIZE)
            read_right = min(src.width, left + CONTEXT_SIZE)
            rgb = np.moveaxis(src.read(
                (1, 2, 3),
                window=((read_top, read_bottom), (read_left, read_right)),
            ), 0, -1)
        if rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB, got {rgb.dtype}: {row['image_path']}")

        pad_top, pad_left = read_top - top, read_left - left
        pad_bottom = CONTEXT_SIZE - pad_top - rgb.shape[0]
        pad_right = CONTEXT_SIZE - pad_left - rgb.shape[1]
        if min(pad_top, pad_left, pad_bottom, pad_right) < 0:
            raise ValueError("Context padding calculation produced a negative size")
        if any((pad_top, pad_left, pad_bottom, pad_right)):
            rgb = np.pad(rgb, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                         mode="reflect")

        with rasterio.open(row["mask_path"]) as src:
            mask = src.read(1, window=((y0, y1), (x0, x1)))
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255.)
        image = (image - MEAN) / STD
        target = torch.from_numpy(mask.astype(np.int64, copy=True))
        target[(target == 254) | (target == 255)] = 255
        return image, target


def check_gpu():
    used = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()[0].strip()
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if int(used) > 1024 or pids:
        raise SystemExit(f"GPU occupied ({used} MiB; PIDs {pids or 'none'}); refusing to start.")


def train_epoch(model, loader, optimizer, device, class_weights, accumulation_steps):
    model.train()
    losses = []
    total_batches = len(loader)
    optimizer.zero_grad(set_to_none=True)
    for step, (images, targets) in enumerate(loader):
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
        start = (step // accumulation_steps) * accumulation_steps
        group_size = min(accumulation_steps, total_batches - start)
        central = logits[:, :, 256:768, 256:768]
        loss = F.cross_entropy(central.float(), targets, weight=class_weights, ignore_index=255)
        if STRATEGY in ("ce_dice", "combined"):
            # Foreground Dice complements pixel CE for sparse plant regions.
            valid = targets.ne(255)
            safe_targets = targets.masked_fill(~valid, 0)
            one_hot = F.one_hot(safe_targets.long(), num_classes=central.shape[1]).permute(0, 3, 1, 2).float()
            valid_map = valid.unsqueeze(1)
            probabilities = central.float().softmax(dim=1) * valid_map
            one_hot = one_hot * valid_map
            reduce_dims = (0, 2, 3)
            dice = (2 * (probabilities * one_hot).sum(reduce_dims) + 1) / (probabilities.sum(reduce_dims) + one_hot.sum(reduce_dims) + 1)
            loss = loss + 0.5 * (1 - dice[1:].mean())
        (loss / group_size).backward()
        losses.append(float(loss.detach()))
        if (step + 1) % accumulation_steps == 0 or step + 1 == total_batches:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(model, loader, device, output_dir=None):
    model.eval()
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    losses, predictions = [], []
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
        central = logits[:, :, 256:768, 256:768]
        losses.append(float(F.cross_entropy(central.float(), targets, ignore_index=255)))
        confusion += batch_confusion(central, targets)
        if output_dir is not None:
            predictions.extend(central.argmax(1).cpu().numpy())
    metrics = metrics_from_confusion(confusion)
    metrics["pixel_cross_entropy"] = float(np.mean(losses))
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_dir / "test_predictions.npz", predictions=np.stack(predictions))
    return metrics


def mean_sd(values):
    return {"mean": float(np.mean(values)),
            "sd_sample": float(np.std(values, ddof=1)),
            "fold_values": [float(v) for v in values]}


def main():
    global STRATEGY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--strategy", choices=("ce_dice", "class_sampler", "combined"), required=True)
    args = parser.parse_args()
    STRATEGY = args.strategy
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; no training was started.")
    check_gpu()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    device = torch.device("cuda")
    fold_results = []

    for fold_index, fold in enumerate(FOLDS):
        fold_out = args.output / fold
        fold_out.mkdir()
        paths = split_paths(fold)
        train_rows, val_rows, test_rows = (read_rows(p) for p in paths)
        split_info = assert_split_integrity(fold, train_rows, val_rows, test_rows)
        for source, name in zip(paths, ("train_manifest.csv", "validation_manifest.csv", "test_manifest.csv")):
            (fold_out / name).write_bytes(source.read_bytes())
        fold_seed = args.seed + fold_index
        random.seed(fold_seed); np.random.seed(fold_seed); torch.manual_seed(fold_seed)
        torch.cuda.manual_seed_all(fold_seed)
        pixel_counts, weights = class_pixel_weights(train_rows)
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        protocol = {"improvement_strategy": STRATEGY,
            "model": MODEL_NAME, "encoder": ENCODER_NAME,
            "encoder_initialization": "ImageNet-pretrained",
            "training": "full fine-tuning of encoder and decoder",
            "input_context_pixels": CONTEXT_SIZE,
            "scored_target_pixels": TARGET_SIZE,
            "context_padding": "reflection at source-tile boundaries",
            "scored_region": "central 512x512 region only; same masks and pixels as the prior run",
            "fold": fold, "test_sites": list(FOLDS[fold]),
            "validation_fold": VAL_FOLD[fold], "validation_sites": list(FOLDS[VAL_FOLD[fold]]),
            "classes": {str(i): n for i, n in enumerate(CLASS_NAMES)},
            "ignored_mask_values": [254, 255],
            "loss": "square-root inverse pixel-frequency weighted cross-entropy; weights from train masks only",
            "optimizer": "AdamW", "learning_rate": args.lr, "weight_decay": args.weight_decay,
            "max_epochs": args.epochs, "early_stopping_patience": args.patience,
            "batch_size": args.batch_size, "gradient_accumulation": args.gradient_accumulation,
            "seed": fold_seed, "crop_counts": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
            "split_integrity": split_info,
            "source_manifests": {"train": str(paths[0]), "validation": str(paths[1]), "test": str(paths[2])},
            "source_manifest_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "code_sha256": code_hash,
            "comparison": "Only RGB context expands from 512 to 1024; test scoring pixels are unchanged.",
        }
        (fold_out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        print(f"{fold}: {len(train_rows)} train, {len(val_rows)} validation, {len(test_rows)} test; 1024 context.", flush=True)

        loaders = [DataLoader(ContextCropDataset(rows), batch_size=args.batch_size,
                              shuffle=(i == 0), num_workers=args.workers, pin_memory=True)
                   for i, rows in enumerate((train_rows, val_rows, test_rows))]
        train_loader, val_loader, test_loader = loaders
        model = make_model().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
        best_score, best_epoch, wait = -1., 0, 0
        history = []
        for epoch in range(1, args.epochs + 1):
            started = time.time()
            train_loss = train_epoch(model, train_loader, optimizer, device, class_weights,
                                     args.gradient_accumulation)
            val_metrics = evaluate(model, val_loader, device)
            scheduler.step()
            history.append({"epoch": epoch, "train_loss": train_loss, "validation": val_metrics,
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "seconds": time.time() - started})
            print(json.dumps({"fold": fold, "epoch": epoch, "train_loss": train_loss,
                              "val_species_macro_f1": val_metrics["macro_f1_species"]}), flush=True)
            if val_metrics["macro_f1_species"] > best_score:
                best_score, best_epoch, wait = val_metrics["macro_f1_species"], epoch, 0
                torch.save({"model_state_dict": model.state_dict(), "model": MODEL_NAME,
                            "encoder": ENCODER_NAME, "best_epoch": epoch, "seed": fold_seed,
                            "protocol": protocol}, fold_out / "best_model.pt")
            else:
                wait += 1
                if wait >= args.patience:
                    print(f"{fold}: early stop at epoch {epoch}.", flush=True)
                    break
        checkpoint = torch.load(fold_out / "best_model.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_metrics = evaluate(model, test_loader, device, fold_out / "test_outputs")
        result = {"fold": fold, "best_epoch": best_epoch, "best_validation_macro_f1_species": best_score,
                  "train_pixel_counts": pixel_counts.tolist(), "train_pixel_loss_weights": weights.tolist(),
                  "test_metrics": test_metrics}
        (fold_out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        (fold_out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        fold_results.append(result)
        print(json.dumps({"completed_fold": fold, "best_epoch": best_epoch,
                          "test_species_macro_f1": test_metrics["macro_f1_species"],
                          "test_species_macro_iou": test_metrics["macro_iou_species"]}, indent=2), flush=True)
        del model, optimizer, scheduler, train_loader, val_loader, test_loader
        torch.cuda.empty_cache()

    metric_keys = ("pixel_accuracy", "macro_f1_species", "macro_iou_species", "macro_f1_all", "macro_iou_all")
    aggregate = {"fold_count": len(fold_results),
                 "test_crop_count": sum(len(read_rows(args.output / r["fold"] / "test_manifest.csv")) for r in fold_results),
                 "fold_metrics": {k: mean_sd([r["test_metrics"][k] for r in fold_results]) for k in metric_keys},
                 "per_class": {}}
    for cid, name in enumerate(CLASS_NAMES):
        aggregate["per_class"][str(cid)] = {"name": name}
        for metric in ("f1", "iou", "precision", "recall"):
            vals = [r["test_metrics"]["per_class"][str(cid)][metric] or 0. for r in fold_results]
            aggregate["per_class"][str(cid)][metric] = mean_sd(vals)
    aggregate["protocol"] = {"model": MODEL_NAME, "context_px": CONTEXT_SIZE,
                             "score_px": TARGET_SIZE, "same_splits_and_scored_pixels_as_512_baseline": True,
                             "code_sha256": code_hash}
    (args.output / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    with (args.output / "fold_summary.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["fold", "test_crops", "best_epoch", "pixel_accuracy", "species_macro_f1", "species_macro_iou"])
        for r in fold_results:
            w.writerow([r["fold"], len(read_rows(args.output / r["fold"] / "test_manifest.csv")), r["best_epoch"],
                        r["test_metrics"]["pixel_accuracy"], r["test_metrics"]["macro_f1_species"],
                        r["test_metrics"]["macro_iou_species"]])
    print(json.dumps({"output": str(args.output), "aggregate": aggregate["fold_metrics"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
