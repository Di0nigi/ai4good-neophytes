#!/usr/bin/env python3
'Train a crop-level multi-label head from the existing pixel masks.'
from __future__ import annotations
import argparse, csv, hashlib, json, random, sys, time
from pathlib import Path

import numpy as np
import rasterio
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from timm.data import create_transform, resolve_data_config

sys.path.insert(0, str(Path("/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment/experiments/simdinov2_seghead")))
import benchmark_seghead_grouped_cv5 as cv

ROOT = Path("/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment")
DATA_ROOT = ROOT / "results/plantnet_grouped_cv5_20261123"
SOURCE_METHOD = "finetune_weighted_sqrt_seed43_strictsplit"
MODEL_ID = "PlantNet/vit_base_patch14_reg4_dinov2_lvd142m.pc24_all"
SPECIES = [
    "B. davidii", "R. typhina", "R. japonica",
    "B. orientalis", "S. inaequidens", "A. altissima",
]
MASK_IDS = {str(i): name for i, name in enumerate(
    ["background", *SPECIES]
)}
IGNORE_IDS = {254, 255}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def split_paths(fold: str):
    base = DATA_ROOT / fold / SOURCE_METHOD
    return (base / "crop_manifest_train.csv", base / "crop_manifest_val.csv",
            DATA_ROOT / fold / "pretrained_eval" / "crop_manifest.csv")


def mask_presence(row: dict[str, str]):
    y0, x0, y1, x1 = (int(row[k]) for k in ("y0", "x0", "y1", "x1"))
    with rasterio.open(row["mask_path"]) as src:
        mask = src.read(1, window=((y0, y1), (x0, x1)))
    values = np.unique(mask)
    bad = [int(v) for v in values if int(v) not in range(7) and int(v) not in IGNORE_IDS]
    if bad:
        raise ValueError(f"Unexpected mask IDs {bad} in {row['mask_path']}")
    # User-requested rule: any annotated pixel of a species marks it present.
    counts = np.array([np.count_nonzero(mask == class_id) for class_id in range(1, 7)], dtype=np.int64)
    return counts, (counts > 0).astype(np.uint8)


def make_targets(rows, out_csv: Path):
    labels, counts_all = [], []
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) + [f"present_{i}" for i in range(1, 7)] + [f"pixels_{i}" for i in range(1, 7)]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            counts, presence = mask_presence(row)
            labels.append(presence)
            counts_all.append(counts)
            record = dict(row)
            record.update({f"present_{i+1}": int(presence[i]) for i in range(6)})
            record.update({f"pixels_{i+1}": int(counts[i]) for i in range(6)})
            writer.writerow(record)
    return np.stack(labels), np.stack(counts_all)


class CropImageDataset(Dataset):
    def __init__(self, rows, labels, transform):
        self.rows, self.labels, self.transform = rows, labels, transform
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        y0, x0, y1, x1 = (int(r[k]) for k in ("y0", "x0", "y1", "x1"))
        with rasterio.open(r["image_path"]) as src:
            rgb = np.moveaxis(src.read((1, 2, 3), window=((y0, y1), (x0, x1))), 0, -1)
        if rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB, got {rgb.dtype}: {r['image_path']}")
        image = self.transform(Image.fromarray(rgb))
        return image, torch.tensor(self.labels[i], dtype=torch.float32)


def extract_features(model, loader, device):
    feats, labs = [], []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens = model.forward_features(images)
                pooled = model.forward_head(tokens, pre_logits=True)
            feats.append(pooled.float().cpu())
            labs.append(labels.cpu())
    return torch.cat(feats), torch.cat(labs)


def probabilities(head, x):
    head.eval()
    with torch.inference_mode():
        return torch.sigmoid(head(x)).cpu().numpy()


def metric_bundle(y, probs, thresholds):
    pred = (probs >= np.asarray(thresholds)[None, :]).astype(np.uint8)
    per_class = {}
    aps = []
    for j, name in enumerate(SPECIES):
        positives = int(y[:, j].sum())
        ap = float(average_precision_score(y[:, j], probs[:, j])) if positives else None
        if ap is not None:
            aps.append(ap)
        per_class[name] = {
            "support_positive": positives,
            "average_precision": ap,
            "threshold": float(thresholds[j]),
            "f1": float(f1_score(y[:, j], pred[:, j], zero_division=0)),
            "precision": float(precision_score(y[:, j], pred[:, j], zero_division=0)),
            "recall": float(recall_score(y[:, j], pred[:, j], zero_division=0)),
            "predicted_positive": int(pred[:, j].sum()),
        }
    return {
        "macro_average_precision": float(np.mean(aps)) if aps else None,
        "macro_f1": float(np.mean([x["f1"] for x in per_class.values()])),
        "micro_f1": float(f1_score(y.reshape(-1), pred.reshape(-1), zero_division=0)),
        "exact_set_accuracy": float(np.mean(np.all(y == pred, axis=1))),
        "mean_true_species_per_crop": float(y.sum(axis=1).mean()),
        "mean_predicted_species_per_crop": float(pred.sum(axis=1).mean()),
        "per_species": per_class,
    }


def tune_thresholds(y, probs):
    candidates = np.arange(0.05, 0.951, 0.01)
    thresholds = []
    for j in range(y.shape[1]):
        scored = [(f1_score(y[:, j], probs[:, j] >= t, zero_division=0), -abs(t - 0.5), t)
                  for t in candidates]
        thresholds.append(float(max(scored)[2]))
    return thresholds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT / "results/plantnet_vitb_multilabel_head_cv5_20261208")
    ap.add_argument("--seed", type=int, default=61008)
    ap.add_argument("--feature-batch-size", type=int, default=8)
    ap.add_argument("--head-batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--max-pos-weight", type=float, default=10.0)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; refusing CPU fallback.")
    gpu_mem = cv.check_gpu()
    if args.output.exists():
        raise SystemExit(f"Output exists; refusing to overwrite: {args.output}")
    args.output.mkdir(parents=True)
    device = torch.device("cuda")
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    arch = timm.create_model("vit_base_patch14_reg4_dinov2", pretrained=False, num_classes=7)
    transform = create_transform(is_training=False, **resolve_data_config(arch.pretrained_cfg, model=arch))
    script_hash = sha256(Path(__file__).resolve())
    folds_result = []
    print(json.dumps({"output": str(args.output), "gpu_memory_before_start_mib": gpu_mem,
        "model_id": MODEL_ID, "checkpoint_source_method": SOURCE_METHOD,
        "encoder_frozen": True, "trainable_head": "new linear head with six sigmoid outputs",
        "labels": "mask-derived presence: any pixels of IDs 1..6; background excluded",
        "input_transform": str(transform), "script_sha256": script_hash}, indent=2), flush=True)

    for fold_index, fold in enumerate(cv.FOLDS):
        fold_seed = args.seed + fold_index
        torch.manual_seed(fold_seed); np.random.seed(fold_seed); random.seed(fold_seed)
        fold_out = args.output / fold
        fold_out.mkdir()
        paths = split_paths(fold)
        if not all(p.is_file() for p in paths):
            raise FileNotFoundError(f"Missing split manifest for {fold}: {paths}")
        train_rows, val_rows, test_rows = (cv.read_rows(p) for p in paths)
        split_info = cv.assert_split_integrity(fold, train_rows, val_rows, test_rows)
        for p, dest in zip(paths, ("train_manifest.csv", "validation_manifest.csv", "test_manifest.csv")):
            (fold_out / dest).write_bytes(p.read_bytes())
        ys = {}
        pixel_counts = {}
        for key, rows in (("train", train_rows), ("validation", val_rows), ("test", test_rows)):
            ys[key], pixel_counts[key] = make_targets(rows, fold_out / f"{key}_mask_presence.csv")
        if not ys["train"].sum(axis=0).all() or not ys["validation"].sum(axis=0).all() or not ys["test"].sum(axis=0).all():
            raise ValueError(f"A species has no positive crop in one split for {fold}; cannot fairly evaluate all labels.")
        src_ckpt = DATA_ROOT / fold / SOURCE_METHOD / "best_model.pt"
        if not src_ckpt.is_file():
            raise FileNotFoundError(src_ckpt)
        protocol = {
            "fold": fold, "model_id": MODEL_ID, "source_checkpoint": str(src_ckpt),
            "source_checkpoint_sha256": sha256(src_ckpt), "source_method": SOURCE_METHOD,
            "encoder_frozen": True, "trained_component": "new six-output linear multi-label head",
            "loss": "BCEWithLogitsLoss with positive weight neg/pos, clipped at configured maximum",
            "target_rule": "positive if any mask pixel ID 1..6 occurs; ignore 254/255; no background output",
            "threshold_rule": "validation-selected per-class F1 threshold, applied once to test; also report 0.5 threshold",
            "classes": {str(i+1): name for i, name in enumerate(SPECIES)},
            "source_manifests": {k: str(p) for k, p in zip(("train", "validation", "test"), paths)},
            "source_manifest_sha256": {p.name: sha256(p) for p in paths},
            "crop_counts": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
            "site_tile_integrity": split_info, "seed": fold_seed, "max_epochs": args.epochs,
            "patience": args.patience, "feature_batch_size": args.feature_batch_size,
            "head_batch_size": args.head_batch_size, "head_lr": args.head_lr,
            "max_pos_weight": args.max_pos_weight, "script_sha256": script_hash,
        }
        (fold_out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        print(f"{fold}: derive mask-presence labels; crops train/val/test = {len(train_rows)}/{len(val_rows)}/{len(test_rows)}", flush=True)

        model = timm.create_model("vit_base_patch14_reg4_dinov2", pretrained=False, num_classes=7)
        ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=False)
        if ckpt.get("model_id") != MODEL_ID:
            raise ValueError(f"Unexpected model ID in {src_ckpt}: {ckpt.get('model_id')}")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        for p in model.parameters(): p.requires_grad_(False)
        model.eval().to(device)
        datasets = {
            "train": CropImageDataset(train_rows, ys["train"], transform),
            "validation": CropImageDataset(val_rows, ys["validation"], transform),
            "test": CropImageDataset(test_rows, ys["test"], transform),
        }
        loaders = {k: DataLoader(v, batch_size=args.feature_batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
            for k, v in datasets.items()}
        start = time.time()
        features, labels = {}, {}
        for key in ("train", "validation", "test"):
            features[key], labels[key] = extract_features(model, loaders[key], device)
            torch.save({"features": features[key], "labels": labels[key]}, fold_out / f"{key}_features.pt")
            print(f"{fold}: cached {key} embeddings {tuple(features[key].shape)}", flush=True)
        del model, datasets, loaders
        torch.cuda.empty_cache()

        train_x, train_y = features["train"], labels["train"]
        val_x, val_y = features["validation"], labels["validation"]
        test_x, test_y = features["test"], labels["test"].numpy().astype(np.uint8)
        pos = train_y.sum(0); neg = len(train_y) - pos
        pos_weight = torch.clamp(neg / pos.clamp_min(1), max=args.max_pos_weight)
        pos_weight = (pos_weight / pos_weight.mean()).float()
        head = nn.Linear(train_x.shape[1], len(SPECIES))
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        best_ap, best_epoch, stale = -1.0, 0, 0
        history = []
        for epoch in range(1, args.epochs + 1):
            head.train(); order = torch.randperm(len(train_x)); train_losses=[]
            for ix in order.split(args.head_batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(head(train_x[ix]), train_y[ix])
                loss.backward(); optimizer.step(); train_losses.append(float(loss.detach()))
            val_probs = probabilities(head, val_x)
            vaps = [average_precision_score(val_y[:, j].numpy(), val_probs[:, j]) for j in range(len(SPECIES))]
            val_macro_ap = float(np.mean(vaps))
            record = {"epoch": epoch, "train_bce": float(np.mean(train_losses)),
                      "validation_macro_average_precision": val_macro_ap,
                      "validation_per_species_average_precision": dict(zip(SPECIES, map(float, vaps)))}
            history.append(record)
            print(json.dumps({"fold": fold, **record}), flush=True)
            if val_macro_ap > best_ap + 1e-6:
                best_ap, best_epoch, stale = val_macro_ap, epoch, 0
                torch.save({"state_dict": head.state_dict(), "species": SPECIES,
                    "best_epoch": best_epoch, "validation_macro_ap": best_ap,
                    "source_checkpoint": str(src_ckpt), "protocol": protocol}, fold_out / "multilabel_head.pt")
            else:
                stale += 1
                if stale >= args.patience: break
        head.load_state_dict(torch.load(fold_out / "multilabel_head.pt", map_location="cpu", weights_only=False)["state_dict"])
        val_probs = probabilities(head, val_x)
        thresholds = tune_thresholds(val_y.numpy().astype(np.uint8), val_probs)
        test_probs = probabilities(head, test_x)
        test_metrics_tuned = metric_bundle(test_y, test_probs, thresholds)
        test_metrics_05 = metric_bundle(test_y, test_probs, [0.5] * len(SPECIES))
        test_rows_path = fold_out / "test_predictions.csv"
        with test_rows_path.open("w", newline="", encoding="utf-8") as f:
            fields = ["image_path", "mask_path", "y0", "x0", "y1", "x1", "target_id"] + [f"prob_{i+1}" for i in range(6)] + [f"present_{i+1}" for i in range(6)]
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for row, prob, y in zip(test_rows, test_probs, test_y):
                rec = {k: row[k] for k in ("image_path", "mask_path", "y0", "x0", "y1", "x1", "target_id")}
                rec.update({f"prob_{i+1}": float(prob[i]) for i in range(6)})
                rec.update({f"present_{i+1}": int(y[i]) for i in range(6)})
                w.writerow(rec)
        result = {"fold": fold, "best_epoch": best_epoch, "best_validation_macro_ap": best_ap,
                  "validation_thresholds": dict(zip(SPECIES, thresholds)),
                  "test_metrics_validation_thresholds": test_metrics_tuned,
                  "test_metrics_threshold_0.5": test_metrics_05,
                  "class_prevalence": {split: dict(zip(SPECIES, map(int, arr.sum(axis=0)))) for split, arr in ys.items()},
                  "mask_pixel_counts": {split: dict(zip(SPECIES, map(int, arr.sum(axis=0)))) for split, arr in pixel_counts.items()},
                  "elapsed_seconds": time.time() - start}
        (fold_out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        (fold_out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        folds_result.append(result)
        print(json.dumps({"fold_complete": fold, "test_macro_ap": test_metrics_tuned["macro_average_precision"],
                          "test_macro_f1_tuned": test_metrics_tuned["macro_f1"],
                          "test_macro_f1_threshold_0.5": test_metrics_05["macro_f1"],
                          "elapsed_seconds": result["elapsed_seconds"]}, indent=2), flush=True)
        del features, labels, head
        torch.cuda.empty_cache()

    metric_keys = ("macro_average_precision", "macro_f1", "micro_f1", "exact_set_accuracy")
    summary = {"experiment": "PlantNet ViT-B frozen encoder + mask-derived multi-label head",
        "fold_count": len(folds_result), "test_crop_count": sum(len(cv.read_rows(split_paths(f)[2])) for f in cv.FOLDS),
        "test_metrics_validation_thresholds": {k: cv.mean_sd([x["test_metrics_validation_thresholds"][k] for x in folds_result]) for k in metric_keys},
        "test_metrics_threshold_0.5": {k: cv.mean_sd([x["test_metrics_threshold_0.5"][k] for x in folds_result]) for k in metric_keys},
        "per_species": {}, "folds": folds_result,
        "protocol": {"same_saved_CV5_manifests": True, "source_checkpoint_method": SOURCE_METHOD,
            "labels_from_masks_any_species_pixel": True, "background_is_not_a_label": True,
            "encoder_frozen": True, "test_thresholds_selected_using_validation_only": True}}
    for name in SPECIES:
        summary["per_species"][name] = {}
        for metric in ("average_precision", "f1", "precision", "recall"):
            summary["per_species"][name][metric] = cv.mean_sd([x["test_metrics_validation_thresholds"]["per_species"][name][metric] for x in folds_result])
    (args.output / "aggregate_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"aggregate_metrics": str(args.output / "aggregate_metrics.json"),
        "macro_average_precision": summary["test_metrics_validation_thresholds"]["macro_average_precision"],
        "macro_f1": summary["test_metrics_validation_thresholds"]["macro_f1"],
        "micro_f1": summary["test_metrics_validation_thresholds"]["micro_f1"]}, indent=2), flush=True)

if __name__ == "__main__": main()
