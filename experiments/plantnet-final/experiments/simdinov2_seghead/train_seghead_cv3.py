#!/usr/bin/env python3
'Pilot semantic segmentation using a frozen PlantNet SimDINOv2 encoder.'
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

ROOT = Path("/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment")
CV3 = ROOT / "results/plantnet_grouped_cv5_20261123/cv3"
BASELINE = CV3 / "finetune_weighted_sqrt_seed43_strictsplit"
SOURCE_TRAIN = BASELINE / "crop_manifest_train.csv"
SOURCE_VAL = BASELINE / "crop_manifest_val.csv"
SOURCE_TEST = CV3 / "pretrained_eval/crop_manifest.csv"
MODEL_ID = "PlantNet/simdinov2-vit-large-pn22m-in1k"
CLASS_NAMES = ["other/background", "B. davidii", "R. typhina", "R. japonica",
               "B. orientalis", "S. inaequidens", "A. altissima"]
N_CLASSES = len(CLASS_NAMES)
IGNORE_VALUES = (254, 255)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
PALETTE = [(0, 0, 0), (220, 225, 76), (183, 110, 68), (48, 93, 198),
           (226, 37, 106), (80, 227, 194), (221, 96, 246)]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def site_key(image_path: str) -> str:
    # Layout: .../<site_plot>/<partition>/images/<file>.tif
    return Path(image_path).parents[2].name


def select_unique_per_class(rows: list[dict[str, str]], limit: int, seed: int):
    """Seeded selection, preferring independent source tiles within each class."""
    rng = random.Random(seed)
    selected = []
    for class_id in range(N_CLASSES):
        candidates = [r for r in rows if int(r["target_id"]) == class_id]
        rng.shuffle(candidates)
        chosen, seen_tiles = [], set()
        for row in candidates:
            if row["image_path"] not in seen_tiles:
                chosen.append(row)
                seen_tiles.add(row["image_path"])
                if len(chosen) >= limit:
                    break
        selected.extend(chosen)
    return selected


def save_manifest(path: Path, rows):
    if not rows:
        raise ValueError(f"Cannot save empty manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class CropMaskDataset(Dataset):
    """Load aligned RGB and single-band integer class masks from TIFF windows."""
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        y0, x0, y1, x1 = (int(row[k]) for k in ("y0", "x0", "y1", "x1"))
        window = ((y0, y1), (x0, x1))
        with rasterio.open(row["image_path"]) as src:
            rgb = np.moveaxis(src.read((1, 2, 3), window=window), 0, -1)
        if rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB, got {rgb.dtype}: {row['image_path']}")
        with rasterio.open(row["mask_path"]) as src:
            mask = src.read(1, window=window)
        if rgb.shape[:2] != mask.shape:
            raise ValueError(f"RGB/mask shape mismatch: {rgb.shape} vs {mask.shape}")
        valid_values = np.isin(mask, [*range(N_CLASSES), *IGNORE_VALUES])
        if not valid_values.all():
            raise ValueError(f"Unexpected mask IDs {np.unique(mask[~valid_values]).tolist()}")
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255.)
        image = (image - MEAN) / STD
        target = torch.from_numpy(mask.astype(np.int64, copy=True))
        target[(target == 254) | (target == 255)] = 255
        return image, target


class SegmentationHead(nn.Module):
    """New dense decoder; its input is the encoder's ViT/16 patch feature map."""
    def __init__(self, in_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.GELU(),
            nn.Conv2d(256, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, N_CLASSES, 1),
        )

    def forward(self, features, output_size):
        logits = self.layers(features)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


def extract_patch_map(backbone, pixels, n_registers: int, patch_size: int):
    # SimDINOv2 has CLS + register tokens followed by row-major patch tokens.
    output = backbone(pixel_values=pixels, interpolate_pos_encoding=True)
    patch_tokens = output.last_hidden_state[:, 1 + n_registers:, :]
    h, w = pixels.shape[-2:]
    grid_h, grid_w = h // patch_size, w // patch_size
    if h % patch_size or w % patch_size or patch_tokens.shape[1] != grid_h * grid_w:
        raise ValueError("Input size and SimDINOv2 patch-token grid are inconsistent")
    return patch_tokens.reshape(pixels.shape[0], grid_h, grid_w, -1).permute(0, 3, 1, 2).contiguous()


def batch_confusion(logits, target):
    pred = logits.argmax(1)
    valid = target != 255
    values = target[valid] * N_CLASSES + pred[valid]
    return torch.bincount(values.reshape(-1), minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES).cpu().numpy()


def metrics_from_confusion(cm):
    tp = np.diag(cm).astype(np.float64)
    support, predicted = cm.sum(1), cm.sum(0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros_like(tp), where=(support + predicted) > 0)
    iou = np.divide(tp, support + predicted - tp, out=np.zeros_like(tp), where=(support + predicted - tp) > 0)
    return {
        "pixel_accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1_all": float(f1.mean()),
        "macro_f1_species": float(f1[1:].mean()),
        "macro_iou_all": float(iou.mean()),
        "macro_iou_species": float(iou[1:].mean()),
        "per_class": {
            str(i): {
                "name": CLASS_NAMES[i], "support_pixels": int(support[i]),
                "precision": float(tp[i] / predicted[i]) if predicted[i] else None,
                "recall": float(tp[i] / support[i]) if support[i] else None,
                "f1": float(f1[i]), "iou": float(iou[i]),
            } for i in range(N_CLASSES)
        },
        "confusion_matrix_true_rows_pred_columns": cm.astype(int).tolist(),
    }


def amp_context(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def train_epoch(backbone, head, loader, optimizer, device, weights, nreg, patch):
    head.train()
    losses = []
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad(), amp_context(device):
            features = extract_patch_map(backbone, images, nreg, patch)
        with amp_context(device):
            logits = head(features, targets.shape[-2:])
        loss = F.cross_entropy(logits.float(), targets, weight=weights, ignore_index=255)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def color_mask(mask):
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, color in enumerate(PALETTE):
        rgb[mask == class_id] = color
    return rgb


def save_panel(path: Path, rgb, truth, prediction):
    truth = truth.copy()
    truth[truth == 255] = 0

    def overlay(mask):
        colors = color_mask(mask)
        return (0.5 * rgb.astype(np.float32) + 0.5 * colors.astype(np.float32)).clip(0, 255).astype(np.uint8)

    images = [Image.fromarray(rgb), Image.fromarray(overlay(truth)), Image.fromarray(overlay(prediction))]
    width, height = images[0].size
    canvas = Image.new("RGB", (width * 3, height + 34), "white")
    draw = ImageDraw.Draw(canvas)
    labels = ["RGB input", "Reference mask overlay", "Predicted mask overlay"]
    for i, (image, label) in enumerate(zip(images, labels)):
        canvas.paste(image, (i * width, 32))
        draw.text((i * width + 8, 8), label, fill="black")
    canvas.save(path)


@torch.no_grad()
def evaluate(backbone, head, loader, device, nreg, patch, panel_dir=None):
    head.eval()
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    losses, saved = [], 0
    if panel_dir:
        panel_dir.mkdir(parents=True, exist_ok=True)
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with amp_context(device):
            features = extract_patch_map(backbone, images, nreg, patch)
            logits = head(features, targets.shape[-2:])
        losses.append(float(F.cross_entropy(logits.float(), targets, ignore_index=255)))
        confusion += batch_confusion(logits, targets)
        if panel_dir:
            preds = logits.argmax(1).cpu().numpy()
            ys, xs = targets.cpu().numpy(), images.cpu()
            for j in range(len(preds)):
                if saved >= 8:
                    break
                rgb = (xs[j] * STD + MEAN).clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
                save_panel(panel_dir / f"example_{saved + 1:02d}.png", rgb, ys[j], preds[j])
                saved += 1
    result = metrics_from_confusion(confusion)
    result["pixel_cross_entropy"] = float(np.mean(losses))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/simdinov2_seghead_cv3_pilot_seed31415_20261207")
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--train-per-class", type=int, default=30)
    parser.add_argument("--val-per-class", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; no training started.")
    device = torch.device(args.device)
    # Never silently overwrite a prior result.
    args.output.mkdir(parents=True, exist_ok=True)

    for manifest in (SOURCE_TRAIN, SOURCE_VAL, SOURCE_TEST):
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
    train_rows = select_unique_per_class(read_rows(SOURCE_TRAIN), args.train_per_class, args.seed)
    val_rows = select_unique_per_class(read_rows(SOURCE_VAL), args.val_per_class, args.seed + 1)
    test_rows = read_rows(SOURCE_TEST)  # Keep the original fixed test list intact.
    if not train_rows or not val_rows or not test_rows:
        raise ValueError("At least one split is empty")

    train_tiles = {r["image_path"] for r in train_rows}
    val_tiles = {r["image_path"] for r in val_rows}
    test_tiles = {r["image_path"] for r in test_rows}
    train_sites, val_sites, test_sites = ({site_key(p) for p in paths} for paths in (train_tiles, val_tiles, test_tiles))
    if train_tiles & val_tiles or train_tiles & test_tiles or val_tiles & test_tiles:
        raise ValueError("Source-tile leakage between train/validation/test")
    if train_sites & val_sites or train_sites & test_sites or val_sites & test_sites:
        raise ValueError(f"Site leakage: train={train_sites}, val={val_sites}, test={test_sites}")

    train_path, val_path, test_path = (args.output / name for name in
        ("train_manifest.csv", "val_manifest.csv", "test_manifest.csv"))
    for path, rows in ((train_path, train_rows), (val_path, val_rows), (test_path, test_rows)):
        save_manifest(path, rows)
    class_counts = {
        "train": dict(Counter(int(r["target_id"]) for r in train_rows)),
        "validation": dict(Counter(int(r["target_id"]) for r in val_rows)),
        "test": dict(Counter(int(r["target_id"]) for r in test_rows)),
    }
    if set(class_counts["test"]) != set(range(N_CLASSES)):
        raise ValueError("Fixed test manifest does not contain all seven classes")

    protocol = {
        "model_id": MODEL_ID,
        "task": "semantic pixel segmentation",
        "encoder_frozen": True,
        "head": "two 3x3 convolution blocks and a seven-class 1x1 output convolution",
        "input": "512x512 RGB windows, bands 1-3, no resize; ImageNet mean/std normalization",
        "mask_ids": {str(i): CLASS_NAMES[i] for i in range(N_CLASSES)},
        "ignored_mask_values": list(IGNORE_VALUES),
        "fold_protocol": "CV3 held-out test sites; CV4 validation sites; remaining folds training sites",
        "source_manifests": {
            "train": str(SOURCE_TRAIN), "validation": str(SOURCE_VAL), "test": str(SOURCE_TEST),
        },
        "source_manifest_sha256": {str(p): file_sha256(p) for p in (SOURCE_TRAIN, SOURCE_VAL, SOURCE_TEST)},
        "selected_manifest_sha256": {p.name: file_sha256(p) for p in (train_path, val_path, test_path)},
        "class_counts": class_counts,
        "distinct_tiles": {"train": len(train_tiles), "validation": len(val_tiles), "test": len(test_tiles)},
        "sites": {"train": sorted(train_sites), "validation": sorted(val_sites), "test": sorted(test_sites)},
        "pilot_examples_per_class": {"train": args.train_per_class, "validation": args.val_per_class},
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.lr, "device": str(device),
        "warning": "Exploratory pilot only: fixed CV3 test has 42 crops (six per class), not final benchmark evidence.",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "counts": class_counts,
        "distinct_tiles": protocol["distinct_tiles"], "sites": protocol["sites"],
        "warning": protocol["warning"]}, indent=2), flush=True)
    if args.prepare_only:
        return

    if (args.output / "best_model.pt").exists():
        raise SystemExit(f"Checkpoint already exists; choose a new --output to avoid overwriting: {args.output}")

    backbone = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    patch = int(backbone.config.patch_size)
    nreg = int(getattr(backbone.config, "num_register_tokens", 0))
    head = SegmentationHead(int(backbone.config.hidden_size)).to(device)

    # Mild square-root inverse pixel-frequency weights, estimated only on train masks.
    pixel_counts = np.zeros(N_CLASSES, dtype=np.int64)
    for row in train_rows:
        y0, x0, y1, x1 = (int(row[k]) for k in ("y0", "x0", "y1", "x1"))
        with rasterio.open(row["mask_path"]) as src:
            mask = src.read(1, window=((y0, y1), (x0, x1)))
        valid = mask < N_CLASSES
        pixel_counts += np.bincount(mask[valid].astype(np.int64), minlength=N_CLASSES)
    weights = np.zeros(N_CLASSES, dtype=np.float32)
    present = pixel_counts > 0
    weights[present] = np.sqrt(pixel_counts[present].sum() / pixel_counts[present])
    weights[present] /= weights[present].mean()
    weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    loader_kwargs = {"num_workers": args.workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(CropMaskDataset(train_rows), batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(CropMaskDataset(val_rows), batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(CropMaskDataset(test_rows), batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)

    history, best_score, best_epoch = [], -1.0, 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(backbone, head, train_loader, optimizer, device, weights_tensor, nreg, patch)
        val_metrics = evaluate(backbone, head, val_loader, device, nreg, patch)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation": val_metrics})
        print(json.dumps({"epoch": epoch, "train_loss": train_loss,
            "val_macro_f1_species": val_metrics["macro_f1_species"],
            "val_macro_iou_species": val_metrics["macro_iou_species"]}), flush=True)
        if val_metrics["macro_f1_species"] > best_score:
            best_score, best_epoch = val_metrics["macro_f1_species"], epoch
            torch.save({
                "backbone_id": MODEL_ID,
                "backbone_revision": getattr(backbone.config, "_commit_hash", None),
                "backbone_frozen": True, "head_state_dict": head.state_dict(),
                "class_names": CLASS_NAMES, "patch_size": patch,
                "num_register_tokens": nreg, "epoch": epoch, "seed": args.seed,
                "protocol": protocol,
            }, args.output / "best_model.pt")

    checkpoint = torch.load(args.output / "best_model.pt", map_location=device, weights_only=False)
    head.load_state_dict(checkpoint["head_state_dict"])
    test_metrics = evaluate(backbone, head, test_loader, device, nreg, patch, args.output / "test_examples")
    elapsed = time.time() - started
    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    result = {
        "best_epoch": best_epoch, "best_validation_macro_f1_species": best_score,
        "test_metrics": test_metrics, "elapsed_seconds": elapsed,
        "encoder_revision": getattr(backbone.config, "_commit_hash", None),
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_pixel_counts": pixel_counts.tolist(), "train_pixel_loss_weights": weights.tolist(),
        "interpretation": "Small frozen-encoder pilot on 42 fixed CV3 test crops; exploratory, not final performance.",
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    try:
        import wandb
        run = wandb.init(entity="juliand942-uzh", project="PlantNet",
            name="simdinov2-seghead-cv3-pilot-20261207", group="simdinov2-seghead",
            job_type="pixel-segmentation-pilot",
            config=protocol | {"encoder_revision": result["encoder_revision"],
                               "train_pixel_loss_weights": weights.tolist()},
            settings=wandb.Settings(init_timeout=30))
        payload = {
            "test/pixel_accuracy": test_metrics["pixel_accuracy"],
            "test/macro_f1_species": test_metrics["macro_f1_species"],
            "test/macro_iou_species": test_metrics["macro_iou_species"],
            "test/macro_f1_all": test_metrics["macro_f1_all"],
            "test/macro_iou_all": test_metrics["macro_iou_all"],
            "test/pixel_cross_entropy": test_metrics["pixel_cross_entropy"],
            "validation/best_macro_f1_species": best_score,
            "runtime/seconds": elapsed,
        }
        for values in test_metrics["per_class"].values():
            name = values["name"].replace(" ", "_").replace(".", "")
            payload[f"test/{name}/f1"] = values["f1"]
            payload[f"test/{name}/iou"] = values["iou"]
        run.log(payload)
        print(f"W&B logged: {run.url}", flush=True)
        run.finish()
    except Exception as exc:
        print(f"W&B unavailable; local results saved ({type(exc).__name__}: {exc})", flush=True)
    print(json.dumps({"output": str(args.output), "best_epoch": best_epoch,
        "test": {k: test_metrics[k] for k in ("pixel_accuracy", "macro_f1_species", "macro_iou_species")},
        "elapsed_seconds": elapsed}, indent=2), flush=True)


if __name__ == "__main__":
    main()

