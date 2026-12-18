#!/usr/bin/env python3
'Evaluate a strict single-label classifier gate for the SimDINOv2 segmenter.'
from __future__ import annotations
import argparse, csv, hashlib, json, shutil, sys, time
from pathlib import Path

import numpy as np
import rasterio
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from timm.data import create_transform, resolve_data_config
from transformers import AutoModel

ROOT = Path("/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment")
SEG_DIR = ROOT / "experiments/simdinov2_seghead"
sys.path.insert(0, str(SEG_DIR))
import train_seghead_cv3 as seg
import benchmark_seghead_grouped_cv5 as cv

DATA_ROOT = ROOT / "results/plantnet_grouped_cv5_20261123"
CLASSIFIER_METHOD = "finetune_weighted_sqrt_seed43_strictsplit"
SEGMENTER_ROOT = ROOT / "results/simdinov2_seghead_improvements_cv5_20261208/plantnetnorm_last4ft"
MULTILABEL_REFERENCE = ROOT / "results/simdinov2_multilabel_assisted_tuned_cv5_20261208/aggregate_metrics.json"
OUT_DEFAULT = ROOT / "results/simdinov2_singlelabel_assisted_cv5_20261208"
CLASSIFIER_ID = "PlantNet/vit_base_patch14_reg4_dinov2_lvd142m.pc24_all"
SEGMENTER_REVISION = "4b717825bfc1cfc56b0643500e8e960f6fdd8fb4"
CLASS_NAMES = ["other_background", "B. davidii", "R. typhina", "R. japonica",
               "B. orientalis", "S. inaequidens", "A. altissima"]
CLASSIFIER_CLASS_NAMES = ["other_background", "Buddleja davidii", "Rhus typhina",
                          "Reynoutria japonica", "Bunias orientalis",
                          "Senecio inaequidens", "Ailanthus altissima"]
SEGMENTER_MEAN = torch.tensor([0.442, 0.469, 0.326]).view(3, 1, 1)
SEGMENTER_STD = torch.tensor([0.235, 0.221, 0.232]).view(3, 1, 1)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows_match(a: dict, b: dict) -> bool:
    keys = ("image_path", "mask_path", "y0", "x0", "y1", "x1", "target_id")
    return all(str(a[k]) == str(b[k]) for k in keys)


class CropOnlyDataset(Dataset):
    """Read the RGB crop at the exact coordinates recorded in a fold manifest."""
    def __init__(self, rows, transform):
        self.rows, self.transform = rows, transform
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        y0, x0, y1, x1 = (int(row[k]) for k in ("y0", "x0", "y1", "x1"))
        with rasterio.open(row["image_path"]) as src:
            rgb = np.moveaxis(src.read((1, 2, 3), window=((y0, y1), (x0, x1))), 0, -1)
        if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Expected 512x512 uint8 RGB crop; got {rgb.shape}/{rgb.dtype}")
        return self.transform(Image.fromarray(rgb))


def predict_single_labels(fold: str, rows: list[dict], device, batch_size: int, workers: int):
    ckpt_path = DATA_ROOT / fold / CLASSIFIER_METHOD / "best_model.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("model_id") != CLASSIFIER_ID or ckpt.get("class_names") != CLASSIFIER_CLASS_NAMES:
        raise ValueError(f"{fold}: classifier model or class ordering differs from protocol")
    # This architecture and preprocessing match the original full-fine-tuning
    # classifier run that produced the selected fold checkpoint.
    model = timm.create_model("vit_base_patch14_reg4_dinov2", pretrained=False, num_classes=7)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    transform = create_transform(is_training=False, **resolve_data_config(model.pretrained_cfg, model=model))
    loader = DataLoader(CropOnlyDataset(rows, transform), batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True)
    model.to(device).eval()
    preds, probs = [], []
    with torch.inference_mode():
        for images in loader:
            logits = model(images.to(device, non_blocking=True))
            p = logits.softmax(1)
            preds.extend(logits.argmax(1).cpu().tolist())
            probs.extend(p.cpu().tolist())
    del model, loader
    torch.cuda.empty_cache()
    if len(preds) != len(rows):
        raise RuntimeError(f"{fold}: classifier evaluated {len(preds)} crops; expected {len(rows)}")
    return np.asarray(preds, dtype=np.int64), np.asarray(probs, dtype=np.float32), ckpt_path, transform


def confusion(logits, targets):
    pred = logits.argmax(1)
    valid = targets != 255
    values = targets[valid].long() * seg.N_CLASSES + pred[valid].long()
    return torch.bincount(values.reshape(-1), minlength=seg.N_CLASSES ** 2).reshape(seg.N_CLASSES, seg.N_CLASSES).cpu().numpy().astype(np.int64)


def gate_to_one_species(logits: torch.Tensor, single_label: torch.Tensor) -> torch.Tensor:
    """Allow background and at most the classifier's one predicted species."""
    out = logits.clone()
    for species_id in range(1, seg.N_CLASSES):
        reject = single_label != species_id
        out[reject, species_id] = -torch.inf
    return out


def load_segmenter(fold: str, device):
    ckpt_path = SEGMENTER_ROOT / fold / "best_model.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("model_id") != seg.MODEL_ID or ckpt.get("model_revision") != SEGMENTER_REVISION:
        raise ValueError(f"{fold}: unexpected SimDINOv2 model/revision")
    if ckpt.get("class_names") != seg.CLASS_NAMES:
        raise ValueError(f"{fold}: segmentation class IDs differ from mask IDs")
    backbone = AutoModel.from_pretrained(seg.MODEL_ID, revision=SEGMENTER_REVISION).to(device).eval()
    tuned = ckpt.get("encoder_trainable_state_dict", {})
    if not tuned or not set(tuned).issubset(set(backbone.state_dict())):
        raise ValueError(f"{fold}: missing/incompatible fine-tuned encoder parameters")
    backbone.load_state_dict(tuned, strict=False)
    head = seg.SegmentationHead(int(backbone.config.hidden_size)).to(device).eval()
    head.load_state_dict(ckpt["head_state_dict"], strict=True)
    return backbone, head, int(backbone.config.patch_size), int(getattr(backbone.config, "num_register_tokens", 0)), ckpt, ckpt_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--segmenter-batch-size", type=int, default=2)
    ap.add_argument("--classifier-batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; refusing CPU fallback.")
    gpu_mem = cv.check_gpu()
    if args.output.exists():
        raise SystemExit(f"Output exists; refusing to overwrite: {args.output}")
    if not MULTILABEL_REFERENCE.is_file():
        raise FileNotFoundError(MULTILABEL_REFERENCE)
    seg.MEAN, seg.STD = SEGMENTER_MEAN, SEGMENTER_STD
    args.output.mkdir(parents=True)
    script_path = Path(__file__).resolve()
    helper_path = SEG_DIR / "train_seghead_cv3.py"
    prev_multilabel = json.loads(MULTILABEL_REFERENCE.read_text())
    if prev_multilabel["test_crop_count"] != 357:
        raise ValueError("Multi-label reference does not use the expected fixed 357 test crops")
    protocol = {
        "goal": "Compare a strict single-label crop-classifier hard gate with the same SimDINOv2 segmenter alone and the previously tested multi-label gate.",
        "single_label_classifier": CLASSIFIER_ID,
        "classifier_checkpoint_method": CLASSIFIER_METHOD,
        "classifier_method": "full fine-tuning; seven-way weighted cross-entropy; argmax chooses one crop label",
        "single_label_gate": "If predicted class is background, allow background only. Otherwise allow background plus the one predicted species; suppress all other species logits.",
        "segmenter": seg.MODEL_ID, "segmenter_revision": SEGMENTER_REVISION,
        "segmenter_checkpoint_set": str(SEGMENTER_ROOT),
        "segmenter_variant": "plantnetnorm_last4ft; final four ViT blocks, final LayerNorm and pixel head fine-tuned",
        "test_crop_counts": {f: len(cv.read_rows(cv.split_paths(f)[2])) for f in cv.FOLDS},
        "same_fixed_grouped_cv5_manifests": True, "gpu_memory_before_start_mib": gpu_mem,
        "multilabel_reference": str(MULTILABEL_REFERENCE),
        "multilabel_reference_method": "validation_pixel_iou_hard from the matched prior run",
        "test_labels_used_for_filtering": False,
        "script_sha256": sha256(script_path), "segmentation_helper_sha256": sha256(helper_path),
        "multilabel_reference_sha256": sha256(MULTILABEL_REFERENCE),
    }
    (args.output / "run_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **protocol}, indent=2), flush=True)

    fold_results = []
    device = torch.device("cuda")
    for fold in cv.FOLDS:
        fold_started = time.time()
        train_path, val_path, test_path = cv.split_paths(fold)
        train_rows, val_rows, test_rows = (cv.read_rows(p) for p in (train_path, val_path, test_path))
        split_audit = cv.assert_split_integrity(fold, train_rows, val_rows, test_rows)
        single_preds, single_probs, classifier_ckpt_path, clf_transform = predict_single_labels(
            fold, test_rows, device, args.classifier_batch_size, args.workers)
        out_fold = args.output / fold
        out_fold.mkdir()
        for src, name in ((train_path, "train_manifest.csv"), (val_path, "validation_manifest.csv"),
                          (test_path, "test_manifest.csv")):
            shutil.copy2(src, out_fold / name)
        backbone, head, patch, nreg, seg_ckpt, seg_ckpt_path = load_segmenter(fold, device)
        test_loader = DataLoader(seg.CropMaskDataset(test_rows), batch_size=args.segmenter_batch_size,
            shuffle=False, num_workers=args.workers, pin_memory=True)
        cm_base = np.zeros((seg.N_CLASSES, seg.N_CLASSES), dtype=np.int64)
        cm_single = np.zeros_like(cm_base)
        cursor = 0
        with torch.inference_mode():
            for images, targets in test_loader:
                count = len(targets)
                images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                crop_class = torch.as_tensor(single_preds[cursor:cursor+count], dtype=torch.long, device=device)
                with seg.amp_context(device):
                    features = seg.extract_patch_map(backbone, images, nreg, patch)
                    logits = head(features, targets.shape[-2:]).float()
                cm_base += confusion(logits, targets)
                gated_logits = gate_to_one_species(logits, crop_class)
                cm_single += confusion(gated_logits, targets)
                cursor += count
        if cursor != len(test_rows):
            raise RuntimeError(f"{fold}: segmenter evaluated {cursor} crops; expected {len(test_rows)}")
        baseline_metrics = seg.metrics_from_confusion(cm_base)
        single_metrics = seg.metrics_from_confusion(cm_single)
        saved_metrics_path = SEGMENTER_ROOT / fold / "metrics.json"
        saved_metrics = json.loads(saved_metrics_path.read_text())["test_metrics"]
        baseline_match = np.array_equal(cm_base, np.asarray(saved_metrics["confusion_matrix_true_rows_pred_columns"]))
        # Bring the already-run matched multi-label hard-gate result into the
        # same per-fold comparison table; it used this same segmenter and crop list.
        old_fold = next(x for x in prev_multilabel["folds"] if x["fold"] == fold)
        multilabel_metrics = old_fold["test_metrics"]["validation_pixel_iou_hard"]
        per_crop = []
        for row, predicted, probability in zip(test_rows, single_preds, single_probs):
            per_crop.append({"image_path": row["image_path"], "target_id_for_evaluation_only": int(row["target_id"]),
                "classifier_predicted_id": int(predicted), "classifier_predicted_name": CLASSIFIER_CLASS_NAMES[int(predicted)],
                **{f"classifier_probability_{i}": float(probability[i]) for i in range(7)}})
        with (out_fold / "classifier_predictions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_crop[0])); writer.writeheader(); writer.writerows(per_crop)
        fold_result = {"fold": fold, "test_crops": len(test_rows),
            "single_label_prediction_counts": {CLASSIFIER_CLASS_NAMES[i]: int(np.count_nonzero(single_preds == i)) for i in range(7)},
            "segmenter_only": baseline_metrics,
            "single_label_hard_gate": single_metrics,
            "multi_label_validation_pixel_iou_hard_reference": multilabel_metrics,
            "baseline_reproduces_saved_confusion_matrix": bool(baseline_match),
            "split_integrity": split_audit,
            "source_hashes": {"classifier_checkpoint": sha256(classifier_ckpt_path),
                "segmenter_checkpoint": sha256(seg_ckpt_path), "train_manifest": sha256(train_path),
                "validation_manifest": sha256(val_path), "test_manifest": sha256(test_path)},
            "seconds": time.time() - fold_started}
        (out_fold / "metrics.json").write_text(json.dumps(fold_result, indent=2) + "\n")
        (out_fold / "protocol.json").write_text(json.dumps({"fold": fold, **protocol,
            "split_integrity": split_audit, "classifier_checkpoint_sha256": sha256(classifier_ckpt_path),
            "segmenter_checkpoint_sha256": sha256(seg_ckpt_path),
            "manifest_sha256": {p.name: sha256(p) for p in (train_path,val_path,test_path)}}, indent=2) + "\n")
        fold_results.append(fold_result)
        print(json.dumps({"completed_fold": fold,
            "single_class_counts": fold_result["single_label_prediction_counts"],
            "macro_f1": {"segmenter": baseline_metrics["macro_f1_species"],
                "single_label_gate": single_metrics["macro_f1_species"],
                "multi_label_gate": multilabel_metrics["macro_f1_species"]},
            "macro_iou": {"segmenter": baseline_metrics["macro_iou_species"],
                "single_label_gate": single_metrics["macro_iou_species"],
                "multi_label_gate": multilabel_metrics["macro_iou_species"]},
            "baseline_matches_saved": baseline_match}, indent=2), flush=True)
        del backbone, head, test_loader
        torch.cuda.empty_cache()

    methods = ["segmenter_only", "single_label_hard_gate", "multi_label_validation_pixel_iou_hard_reference"]
    summary = {}
    for method in methods:
        summary[method] = {"fold_metrics": {}, "per_class": {}}
        for metric in ("pixel_accuracy", "macro_f1_species", "macro_iou_species", "macro_f1_all", "macro_iou_all"):
            summary[method]["fold_metrics"][metric] = cv.mean_sd([r[method][metric] for r in fold_results])
        for cid, name in enumerate(seg.CLASS_NAMES):
            summary[method]["per_class"][str(cid)] = {"name": name}
            for metric in ("f1", "iou", "precision", "recall"):
                vals = [r[method]["per_class"][str(cid)][metric] for r in fold_results]
                summary[method]["per_class"][str(cid)][metric] = cv.mean_sd([0.0 if v is None else v for v in vals])
    deltas = {}
    for method in methods[1:]:
        deltas[method] = {
            "macro_f1_species_delta": cv.mean_sd([r[method]["macro_f1_species"]-r["segmenter_only"]["macro_f1_species"] for r in fold_results]),
            "macro_iou_species_delta": cv.mean_sd([r[method]["macro_iou_species"]-r["segmenter_only"]["macro_iou_species"] for r in fold_results]),
            "pixel_accuracy_delta": cv.mean_sd([r[method]["pixel_accuracy"]-r["segmenter_only"]["pixel_accuracy"] for r in fold_results]),
        }
    aggregate = {"experiment": "Single-label crop-classifier hard gate for SimDINOv2 segmentation",
        "test_crop_count": sum(r["test_crops"] for r in fold_results),
        "test_crops_by_fold": {r["fold"]: r["test_crops"] for r in fold_results},
        "summaries": summary, "paired_deltas_vs_segmenter_only": deltas, "folds": fold_results,
        "protocol": {"single_label_policy": "At most one predicted species remains allowed per crop, with background always allowed; predicted background suppresses every species.",
            "multi_label_comparator": "Previously evaluated multi-label hard filter selected by validation pixel macro-IoU; exact same fold test crops/segmenter.",
            "test_labels_used_for_gate": False,
            "interpretation_warning": "The strict single-label gate assumes one target species per crop. It may suppress valid pixels from any additional species present in a mixed crop."}}
    (args.output / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    with (args.output / "fold_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["fold","test_crops"] + [f"{m}_macroF1" for m in methods] + [f"{m}_macroIoU" for m in methods])
        for r in fold_results:
            writer.writerow([r["fold"],r["test_crops"]]+[r[m]["macro_f1_species"] for m in methods]+[r[m]["macro_iou_species"] for m in methods])
    print(json.dumps({"output":str(args.output),"test_crop_count":aggregate["test_crop_count"],
        "macro_f1_mean":{m:summary[m]["fold_metrics"]["macro_f1_species"]["mean"] for m in methods},
        "macro_iou_mean":{m:summary[m]["fold_metrics"]["macro_iou_species"]["mean"] for m in methods},
        "paired_deltas":deltas,"all_baselines_reproduced":all(r["baseline_reproduces_saved_confusion_matrix"] for r in fold_results)},indent=2),flush=True)


if __name__ == "__main__":
    main()
