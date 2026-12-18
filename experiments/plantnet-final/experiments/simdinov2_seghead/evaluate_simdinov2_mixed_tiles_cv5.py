#!/usr/bin/env python3
'Evaluate trained SimDINOv2 heads on full mixed-species held-out tiles.'
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "simdinov2_seghead"))

from experiments.simdinov2_seghead.train_seghead_cv3 import (  # noqa: E402
    CLASS_NAMES, N_CLASSES, SegmentationHead, batch_confusion, metrics_from_confusion,
)
from experiments.simdinov2_seghead.benchmark_simdinov2_context_cv5 import (  # noqa: E402
    CONTEXT_SIZE, MODEL_ID, MODEL_REVISION, TARGET_SIZE, ContextCropDataset,
    check_gpu, forward_center,
)

IMAGE_SIZE = 2048
FOLDS = ("cv1", "cv2", "cv3", "cv4", "cv5")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def make_window_rows(tile_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Expand each selected full tile into a non-overlapping 512 px grid."""
    windows = []
    for tile in tile_rows:
        for y0 in range(0, IMAGE_SIZE, TARGET_SIZE):
            for x0 in range(0, IMAGE_SIZE, TARGET_SIZE):
                row = dict(tile)
                row.update({"x0": str(x0), "y0": str(y0),
                            "x1": str(x0 + TARGET_SIZE), "y1": str(y0 + TARGET_SIZE)})
                windows.append(row)
    return windows


@torch.inference_mode()
def evaluate_tiles(encoder, head, rows, device, batch_size: int, workers: int):
    dataset = ContextCropDataset(rows)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=True)
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_center(encoder, head, images, device)
        confusion += batch_confusion(logits, targets)
    return confusion, metrics_from_confusion(confusion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile-manifest-dir", type=Path, required=True,
                        help="Directory containing cv1/.../mixed_tiles.csv from the builder")
    parser.add_argument("--checkpoint-dir", type=Path, required=True,
                        help="SimDINOv2 training output containing cv1/.../best_model.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; refusing to run this evaluation.")
    check_gpu()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    all_fold_confusions = []
    fold_results = []
    evaluated_folds = []

    for fold in FOLDS:
        tile_path = args.tile_manifest_dir / fold / "mixed_tiles.csv"
        checkpoint_path = args.checkpoint_dir / fold / "best_model.pt"
        if not tile_path.is_file():
            raise FileNotFoundError(tile_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        tiles = read_rows(tile_path)
        if not tiles:
            fold_dir = args.output / fold
            fold_dir.mkdir()
            fold_results.append({"fold": fold, "tile_count": 0,
                                 "status": "no eligible mixed-species tiles in the frozen manifest"})
            print(json.dumps({"fold": fold, "mixed_tiles": 0,
                              "status": "skipped: no eligible tiles"}), flush=True)
            continue
        windows = make_window_rows(tiles)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("model_id") != MODEL_ID or checkpoint.get("model_revision") != MODEL_REVISION:
            raise ValueError(f"Unexpected checkpoint model/revision for {fold}")
        encoder = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(device).eval()
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        head = SegmentationHead(int(encoder.config.hidden_size)).to(device).eval()
        head.load_state_dict(checkpoint["head_state_dict"])
        confusion, metrics = evaluate_tiles(encoder, head, windows, device,
                                            args.batch_size, args.workers)
        result = {
            "fold": fold,
            "tile_count": len(tiles),
            "window_count": len(windows),
            "heldout_sites": sorted({row["site"] for row in tiles}),
            "best_checkpoint_epoch": checkpoint["best_epoch"],
            "confusion_matrix_rows_true_columns_predicted": confusion.tolist(),
            "metrics": metrics,
        }
        fold_dir = args.output / fold
        fold_dir.mkdir()
        (fold_dir / "mixed_tile_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        all_fold_confusions.append(confusion)
        fold_results.append(result)
        evaluated_folds.append(result)
        print(json.dumps({"fold": fold, "mixed_tiles": len(tiles),
                          "species_macro_f1": metrics["macro_f1_species"],
                          "species_macro_iou": metrics["macro_iou_species"]}), flush=True)
        del encoder, head
        torch.cuda.empty_cache()

    names = ("macro_f1_species", "macro_iou_species", "pixel_accuracy")
    summary = {"fold_count": len(evaluated_folds), "fold_results": fold_results,
               "fold_mean_sd": {}}
    for key in names:
        values = [float(result["metrics"][key]) for result in evaluated_folds]
        summary["fold_mean_sd"][key] = {
            "mean": float(np.mean(values)),
            "sd_sample": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "fold_values": values,
        }
    if all_fold_confusions:
        pooled = np.sum(np.stack(all_fold_confusions), axis=0)
        summary["pooled_pixel_metrics"] = metrics_from_confusion(pooled)
    summary["protocol"] = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "input_context_px": CONTEXT_SIZE,
        "scored_region_px": TARGET_SIZE,
        "full_tile_size_px": IMAGE_SIZE,
        "windowing": "16 non-overlapping scored windows per tile; confusion counts are stitched over the full tile",
        "class_names": CLASS_NAMES,
        "checkpoint_selection": "best validation species macro-F1 from the corresponding fold training run",
    }
    (args.output / "aggregate_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
