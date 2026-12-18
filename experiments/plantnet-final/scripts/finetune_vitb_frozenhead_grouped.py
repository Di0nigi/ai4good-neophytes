#!/usr/bin/env python3
'Train a fresh classifier head while keeping the PlantNet ViT-B encoder frozen.'

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from timm.data import create_transform, resolve_data_config
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path("/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment")
RESULTS = ROOT / "results/plantnet_grouped_cv5_20261123"
BASELINE = "finetune_weighted_sqrt_seed43_strictsplit"
FOLDS = ("cv1", "cv2", "cv3", "cv4", "cv5")
ENTITY, PROJECT = "juliand942-uzh", "PlantNet"

sys.path.insert(0, str(ROOT / "scripts"))
import finetune_vitb_weighted as ft  # noqa: E402


def read_manifest(path: Path) -> list[tuple]:
    """Read the fixed crop records in the same tuple format as the baseline."""
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                (
                    row["image_path"], row["mask_path"], int(row["y0"]),
                    int(row["x0"]), int(row["y1"]), int(row["x1"]),
                    int(row["target_id"]), row["site_split"],
                )
            )
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def installed_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=FOLDS, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--wandb", action="store_true", help="Log epoch and test metrics to the PlantNet W&B project.")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; no run was started.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    fold_root = RESULTS / args.fold
    baseline_dir = fold_root / BASELINE
    eval_manifest = fold_root / "pretrained_eval/crop_manifest.csv"
    train_manifest = baseline_dir / "crop_manifest_train.csv"
    val_manifest = baseline_dir / "crop_manifest_val.csv"
    for path in (train_manifest, val_manifest, eval_manifest):
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen baseline manifest is missing: {path}")

    output = fold_root / f"frozenhead_seed{args.seed}_strictsplit"
    output.mkdir(parents=True, exist_ok=False)
    train_rows = read_manifest(train_manifest)
    val_rows = read_manifest(val_manifest)
    test_rows = read_manifest(eval_manifest)

    # Preserve byte-identical manifests alongside this run for review and reuse.
    shutil.copy2(train_manifest, output / "crop_manifest_train.csv")
    shutil.copy2(val_manifest, output / "crop_manifest_val.csv")
    shutil.copy2(eval_manifest, output / "crop_manifest_test.csv")
    for metadata_name in ("fold_protocol.json", "split_audit.json"):
        metadata_path = baseline_dir / metadata_name
        if metadata_path.exists():
            shutil.copy2(metadata_path, output / metadata_name)

    train_counts = np.bincount([row[6] for row in train_rows], minlength=7)
    class_weights = np.power(np.maximum(train_counts, 1), -args.class_weight_power)
    class_weights = class_weights / class_weights.mean()

    model_id = ft.MODEL_ID
    model = timm.create_model(f"hf-hub:{model_id}", pretrained=True, num_classes=7)
    classifier = model.get_classifier()
    if not isinstance(classifier, nn.Module):
        raise TypeError(f"Expected a classifier module; got {type(classifier).__name__}")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in classifier.parameters():
        parameter.requires_grad_(True)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any(not (name.startswith("head.") or name.startswith("fc.")) for name in trainable):
        raise RuntimeError(f"Unexpected trainable parameters for frozen-head run: {trainable[:12]}")
    model.to(device)

    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    train_loader = DataLoader(
        ft.CropDataset(train_rows, transform, train=True), batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        ft.CropDataset(val_rows, transform), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        ft.CropDataset(test_rows, transform), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(
        classifier.parameters(), lr=args.learning_rate, weight_decay=0.05
    )
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    config = {
        "fold": args.fold,
        "model_id": model_id,
        "method": "frozen pretrained encoder; newly initialized 7-class head trained",
        "seed": args.seed,
        "epochs_max": args.epochs,
        "early_stopping_patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate_head": args.learning_rate,
        "optimizer": "AdamW",
        "class_weight_power": args.class_weight_power,
        "train_manifest_sha256": sha256(train_manifest),
        "validation_manifest_sha256": sha256(val_manifest),
        "test_manifest_sha256": sha256(eval_manifest),
        "run_script_sha256": sha256(Path(__file__).resolve()),
        "training_helper_sha256": sha256(ROOT / "scripts/finetune_vitb_weighted.py"),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "timm": timm.__version__,
            "numpy": np.__version__,
            "scikit_learn": installed_version("scikit-learn"),
            "pillow": installed_version("Pillow"),
        },
        "train_crops": len(train_rows),
        "validation_crops": len(val_rows),
        "test_crops": len(test_rows),
        "trainable_parameter_names": trainable,
        "comparison_baseline": BASELINE,
        "note": "Exact manifests reused; validation selects epoch; test evaluated once after selection.",
    }
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    best_f1, best_epoch, stale_epochs = -1.0, 0, 0
    history = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = correct = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            seen += len(labels)
            correct += int((logits.argmax(1) == labels).sum().item())

        val_y, val_pred = ft.evaluate(model, val_loader, device)
        val_f1 = f1_score(val_y, val_pred, average="macro", labels=list(range(7)), zero_division=0)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "val_accuracy": accuracy_score(val_y, val_pred),
            "val_macro_f1": val_f1,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if val_f1 > best_f1:
            best_f1, best_epoch, stale_epochs = val_f1, epoch, 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(), "model_id": model_id,
                    "class_names": ft.CLASS_NAMES, "epoch": epoch,
                    "val_macro_f1": val_f1, "seed": args.seed,
                    "trainable_parameter_names": trainable,
                },
                output / "best_model.pt",
            )
        else:
            stale_epochs += 1
        (output / "epoch_metrics.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if stale_epochs >= args.patience:
            print(f"Early stopping after {epoch} epochs; best epoch was {best_epoch}.", flush=True)
            break

    checkpoint = torch.load(output / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_y, test_pred = ft.evaluate(model, test_loader, device)
    metrics = {
        "fold": args.fold,
        "n_crops": len(test_y),
        "accuracy": accuracy_score(test_y, test_pred),
        "macro_f1": f1_score(test_y, test_pred, average="macro", labels=list(range(7)), zero_division=0),
        "class_names": ft.CLASS_NAMES,
        "classification_report": classification_report(
            test_y, test_pred, labels=list(range(7)), target_names=ft.CLASS_NAMES,
            zero_division=0, output_dict=True,
        ),
        "confusion_matrix": confusion_matrix(test_y, test_pred, labels=list(range(7))).tolist(),
        "validation_best_macro_f1": best_f1,
        "best_epoch": best_epoch,
        "elapsed_seconds": time.time() - started,
        "manifest_sha256": {
            "train": config["train_manifest_sha256"],
            "validation": config["validation_manifest_sha256"],
            "test": config["test_manifest_sha256"],
        },
        "note": "Crop-level classification diagnostic; not pixel segmentation.",
    }
    (output / "fold_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "target_id", "predicted_id", "correct"])
        writer.writerows((row[0], target, pred, target == pred) for row, target, pred in zip(test_rows, test_y, test_pred))

    if args.wandb:
        try:
            import wandb
            run = wandb.init(
                entity=ENTITY, project=PROJECT,
                name=f"groupedcv-vitb-frozenhead-{args.fold}-seed{args.seed}",
                group="plantnet-grouped-cv5-frozenhead",
                job_type="frozen-encoder-head-training",
                tags=["PlantNet", "ViT-B", "grouped-CV", "frozen-encoder", "head-only"],
                config=config,
            )
            for record in history:
                run.log({f"epoch/{key}": value for key, value in record.items()})
            payload = {
                "test/accuracy": metrics["accuracy"],
                "test/macro_f1": metrics["macro_f1"],
                "test/n_crops": metrics["n_crops"],
                "validation/best_macro_f1": best_f1,
                "best_epoch": best_epoch,
            }
            for name, values in metrics["classification_report"].items():
                if isinstance(values, dict):
                    slug = "_".join(name.lower().replace(".", "").split())
                    for key, suffix in (("precision", "precision"), ("recall", "recall"), ("f1-score", "f1")):
                        value = values.get(key)
                        if isinstance(value, (float, int)):
                            payload[f"test/class_{slug}_{suffix}"] = value
            run.log(payload)
            run.finish()
            print(f"W&B logged: {run.url}", flush=True)
        except Exception as exc:
            print(f"W&B logging failed; local results remain saved: {type(exc).__name__}: {exc}", flush=True)

    print(json.dumps({"saved_to": str(output), "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
