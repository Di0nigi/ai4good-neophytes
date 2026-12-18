#!/usr/bin/env python3
'Full fine-tuning benchmark for SegFormer MiT-B2 on the Neophytes crop masks.'
from __future__ import annotations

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
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

# When launched as a file, Python initially adds only this script's directory.
# Add the repository root so we can reuse the existing, audited fold manifests
# and mask-loading/metric helpers.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "simdinov2_seghead"))

from experiments.simdinov2_seghead.train_seghead_cv3 import (
    ROOT, CLASS_NAMES, N_CLASSES, CropMaskDataset, read_rows,
    metrics_from_confusion, batch_confusion,
)
from experiments.simdinov2_seghead.benchmark_seghead_grouped_cv5 import (
    DATA_ROOT, FOLDS, VAL_FOLD, TRAIN_METHOD, split_paths,
    assert_split_integrity, class_pixel_weights, sha256,
)


MODEL_NAME = "SegFormer MiT-B2"
ENCODER_NAME = "mit_b2"
NUM_CLASSES = N_CLASSES


def check_gpu() -> int:
    """Fail safely if another user's job is already using the GPU."""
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
    return int(used)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_model() -> torch.nn.Module:
    """Load an ImageNet-pretrained MiT-B2 encoder and a seven-class decoder."""
    return smp.Segformer(
        encoder_name=ENCODER_NAME,
        encoder_weights="imagenet",
        in_channels=3,
        classes=NUM_CLASSES,
    )


def autocast_context(device: torch.device):
    # Ribeiro's L40S supports BF16. Keep the loss and metrics in float32.
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def train_one_epoch(model, loader, optimizer, device, class_weights):
    model.train()
    losses = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            logits = model(images)
        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(logits.float(), size=targets.shape[-2:],
                                    mode="bilinear", align_corners=False)
        loss = F.cross_entropy(logits.float(), targets, weight=class_weights,
                               ignore_index=255)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(model, loader, device, save_predictions: Path | None = None):
    model.eval()
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    losses = []
    all_predictions = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast_context(device):
            logits = model(images)
        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(logits.float(), size=targets.shape[-2:],
                                    mode="bilinear", align_corners=False)
        losses.append(float(F.cross_entropy(logits.float(), targets, ignore_index=255)))
        confusion += batch_confusion(logits, targets)
        if save_predictions is not None:
            all_predictions.extend(logits.argmax(1).cpu().numpy())
    metrics = metrics_from_confusion(confusion)
    metrics["pixel_cross_entropy"] = float(np.mean(losses))
    if save_predictions is not None:
        save_predictions.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_predictions / "test_predictions.npz",
                            predictions=np.stack(all_predictions))
    return metrics


def mean_sd(values):
    values = [float(v) for v in values]
    return {
        "mean": float(np.mean(values)),
        "sd_sample": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "fold_values": values,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; no training was started.")
    gpu_mem_before = check_gpu()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    code_hash = sha256(Path(__file__).resolve())
    device = torch.device("cuda")
    print(json.dumps({"output": str(args.output), "gpu_memory_before_start_mib": gpu_mem_before,
                      "model": MODEL_NAME, "encoder_pretrained": "ImageNet",
                      "training": "full fine-tuning of encoder and decoder",
                      "code_sha256": code_hash}, indent=2), flush=True)

    fold_results = []
    for fold_index, fold in enumerate(FOLDS):
        fold_out = args.output / fold
        fold_out.mkdir()
        train_path, val_path, test_path = split_paths(fold)
        for path in (train_path, val_path, test_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        train_rows, val_rows, test_rows = (read_rows(p) for p in (train_path, val_path, test_path))
        split_info = assert_split_integrity(fold, train_rows, val_rows, test_rows)
        if any(set(int(r["target_id"]) for r in rows) != set(range(N_CLASSES))
               for rows in (train_rows, val_rows, test_rows)):
            raise ValueError(f"{fold}: a saved split does not contain all seven crop labels")

        copied = ("train_manifest.csv", "validation_manifest.csv", "test_manifest.csv")
        for source, name in zip((train_path, val_path, test_path), copied):
            (fold_out / name).write_bytes(source.read_bytes())

        fold_seed = args.seed + fold_index
        seed_everything(fold_seed)
        protocol = {
            "fold": fold,
            "test_sites": list(FOLDS[fold]),
            "validation_fold": VAL_FOLD[fold],
            "validation_sites": list(FOLDS[VAL_FOLD[fold]]),
            "model": MODEL_NAME,
            "encoder": ENCODER_NAME,
            "encoder_initialization": "ImageNet-pretrained",
            "fine_tuning": "full encoder and segmentation decoder",
            "classes": {str(i): name for i, name in enumerate(CLASS_NAMES)},
            "input": "512x512 RGB crop, first three TIFF bands, ImageNet normalization, no resize",
            "ignored_mask_values": [254, 255],
            "loss": "pixel cross-entropy with square-root inverse-frequency class weights computed on training masks only",
            "optimizer": "AdamW",
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "max_epochs": args.epochs,
            "early_stopping_patience": args.patience,
            "selection": "best validation species macro-F1; test evaluated once afterward",
            "seed": fold_seed,
            "crop_counts": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
            "split_integrity": split_info,
            "source_manifests": {"train": str(train_path), "validation": str(val_path), "test": str(test_path)},
            "source_manifest_sha256": {p.name: sha256(p) for p in (train_path, val_path, test_path)},
            "saved_manifest_sha256": {name: sha256(fold_out / name) for name in copied},
            "code_sha256": code_hash,
            "comparison_anchor": "same saved 5-fold, 357-test-crop protocol as SimDINOv2 segmentation benchmark",
        }
        (fold_out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        print(f"{fold}: {len(train_rows)} train, {len(val_rows)} validation, "
              f"{len(test_rows)} held-out test crops; initializing SegFormer.", flush=True)

        train_loader = DataLoader(CropMaskDataset(train_rows), batch_size=args.batch_size,
                                  shuffle=True, num_workers=args.workers, pin_memory=True)
        val_loader = DataLoader(CropMaskDataset(val_rows), batch_size=args.batch_size,
                                shuffle=False, num_workers=args.workers, pin_memory=True)
        test_loader = DataLoader(CropMaskDataset(test_rows), batch_size=args.batch_size,
                                 shuffle=False, num_workers=args.workers, pin_memory=True)
        counts, weights = class_pixel_weights(train_rows)
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        model = make_model().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                               eta_min=args.lr * 0.01)

        best_score = -1.0
        best_epoch = 0
        wait = 0
        history = []
        started = time.time()
        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, device, class_weights)
            val_metrics = evaluate(model, val_loader, device)
            scheduler.step()
            record = {"epoch": epoch, "train_loss": train_loss,
                      "validation": val_metrics, "learning_rate": optimizer.param_groups[0]["lr"]}
            history.append(record)
            print(json.dumps({"fold": fold, "epoch": epoch, "train_loss": train_loss,
                              "val_species_macro_f1": val_metrics["macro_f1_species"],
                              "val_species_macro_iou": val_metrics["macro_iou_species"]}), flush=True)
            if val_metrics["macro_f1_species"] > best_score:
                best_score = val_metrics["macro_f1_species"]
                best_epoch = epoch
                wait = 0
                torch.save({"model_state_dict": model.state_dict(), "model": MODEL_NAME,
                            "encoder": ENCODER_NAME, "class_names": CLASS_NAMES,
                            "best_epoch": epoch, "seed": fold_seed, "protocol": protocol},
                           fold_out / "best_model.pt")
            else:
                wait += 1
                if wait >= args.patience:
                    print(f"{fold}: stopping after {epoch} epochs; validation did not improve.", flush=True)
                    break

        checkpoint = torch.load(fold_out / "best_model.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_metrics = evaluate(model, test_loader, device, fold_out / "test_outputs")
        result = {
            "fold": fold,
            "best_epoch": best_epoch,
            "best_validation_macro_f1_species": best_score,
            "train_pixel_counts": counts.tolist(),
            "train_pixel_loss_weights": weights.tolist(),
            "test_metrics": test_metrics,
            "elapsed_seconds": time.time() - started,
        }
        (fold_out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        (fold_out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        fold_results.append(result)
        print(json.dumps({"completed_fold": fold, "best_epoch": best_epoch,
                          "test_species_macro_f1": test_metrics["macro_f1_species"],
                          "test_species_macro_iou": test_metrics["macro_iou_species"]}, indent=2), flush=True)
        del model, optimizer, scheduler, train_loader, val_loader, test_loader
        torch.cuda.empty_cache()

    metrics_to_aggregate = ("pixel_accuracy", "macro_f1_species", "macro_iou_species",
                            "macro_f1_all", "macro_iou_all")
    aggregate = {
        "fold_count": len(fold_results),
        "test_crop_count": sum(len(read_rows(args.output / r["fold"] / "test_manifest.csv"))
                                for r in fold_results),
        "fold_metrics": {key: mean_sd([r["test_metrics"][key] for r in fold_results])
                         for key in metrics_to_aggregate},
        "per_class": {},
    }
    for class_id, name in enumerate(CLASS_NAMES):
        aggregate["per_class"][str(class_id)] = {"name": name}
        for metric in ("f1", "iou", "precision", "recall"):
            vals = [r["test_metrics"]["per_class"][str(class_id)][metric] for r in fold_results]
            vals = [0.0 if value is None else value for value in vals]
            aggregate["per_class"][str(class_id)][metric] = mean_sd(vals)
    aggregate["test_crop_counts_by_fold"] = {
        r["fold"]: len(read_rows(args.output / r["fold"] / "test_manifest.csv")) for r in fold_results
    }
    aggregate["protocol"] = {
        "model": MODEL_NAME,
        "training": "full fine-tuning from ImageNet-pretrained MiT-B2",
        "folds": "same five site-held-out crop manifests as the SimDINOv2 segmentation benchmark",
        "primary_summary": "unweighted mean and sample SD of fold-level species macro-F1 and species macro-IoU",
        "total_test_crops": aggregate["test_crop_count"],
        "code_sha256": code_hash,
    }
    (args.output / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    with (args.output / "fold_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "test_crops", "best_epoch", "pixel_accuracy", "species_macro_f1", "species_macro_iou"])
        for r in fold_results:
            writer.writerow([r["fold"], aggregate["test_crop_counts_by_fold"][r["fold"]],
                             r["best_epoch"], r["test_metrics"]["pixel_accuracy"],
                             r["test_metrics"]["macro_f1_species"], r["test_metrics"]["macro_iou_species"]])
    print(json.dumps({"output": str(args.output),
                      "aggregate": aggregate["fold_metrics"],
                      "per_class_f1": {v["name"]: v["f1"]["mean"] for v in aggregate["per_class"].values()},
                      "test_crops": aggregate["test_crop_counts_by_fold"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
