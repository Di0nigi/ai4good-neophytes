#!/usr/bin/env python3
'Evaluate whether a fold-matched crop-level presence model improves segmentation.'
from __future__ import annotations
import argparse, csv, hashlib, json, shutil, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel

ROOT = Path("/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment")
SEG_DIR = ROOT / "experiments/simdinov2_seghead"
sys.path.insert(0, str(SEG_DIR))
import train_seghead_cv3 as seg
import benchmark_seghead_grouped_cv5 as cv

FOLD_MODELS = ROOT / "results/simdinov2_seghead_improvements_cv5_20261208/plantnetnorm_last4ft"
PRESENCE_ROOT = ROOT / "results/plantnet_vitb_multilabel_head_cv5_20261208"
OUT_DEFAULT = ROOT / "results/simdinov2_multilabel_assisted_cv5_20261208"
MODEL_REVISION = "4b717825bfc1cfc56b0643500e8e960f6fdd8fb4"
SPECIES = ["B. davidii", "R. typhina", "R. japonica", "B. orientalis", "S. inaequidens", "A. altissima"]
MEAN = torch.tensor([0.442, 0.469, 0.326]).view(3, 1, 1)
STD = torch.tensor([0.235, 0.221, 0.232]).view(3, 1, 1)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows_match(a: dict, b: dict) -> bool:
    keys = ("image_path", "mask_path", "y0", "x0", "y1", "x1", "target_id")
    return all(str(a[k]) == str(b[k]) for k in keys)


def read_presence(fold: str, test_rows: list[dict]):
    fold_dir = PRESENCE_ROOT / fold
    metrics_path = fold_dir / "metrics.json"
    predictions_path = fold_dir / "test_predictions.csv"
    head_path = fold_dir / "multilabel_head.pt"
    if not all(p.is_file() for p in (metrics_path, predictions_path, head_path)):
        raise FileNotFoundError(f"Missing multi-label classifier outputs for {fold}")
    metrics = json.loads(metrics_path.read_text())
    thresholds_by_species = metrics.get("validation_thresholds", {})
    if set(thresholds_by_species) != set(SPECIES):
        raise ValueError(f"{fold}: validation thresholds do not match the six species")
    thresholds = np.asarray([thresholds_by_species[n] for n in SPECIES], dtype=np.float32)
    with predictions_path.open(newline="", encoding="utf-8") as f:
        predictions = list(csv.DictReader(f))
    if len(predictions) != len(test_rows):
        raise ValueError(f"{fold}: classifier has {len(predictions)} test rows; expected {len(test_rows)}")
    probs = np.zeros((len(predictions), len(SPECIES)), dtype=np.float32)
    for i, (pr, mr) in enumerate(zip(predictions, test_rows)):
        if not rows_match(pr, mr):
            raise ValueError(f"{fold}: classifier/test manifest order or crop mismatch at row {i}")
        probs[i] = [float(pr[f"prob_{j+1}"]) for j in range(len(SPECIES))]
    return probs, thresholds, metrics_path, predictions_path, head_path


def confusion_from_logits(logits: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    pred = logits.argmax(1)
    valid = target != 255
    values = target[valid].long() * seg.N_CLASSES + pred[valid].long()
    return torch.bincount(values.reshape(-1), minlength=seg.N_CLASSES ** 2).reshape(
        seg.N_CLASSES, seg.N_CLASSES).cpu().numpy().astype(np.int64)


def summarize(cm: np.ndarray) -> dict:
    return seg.metrics_from_confusion(cm)


def aggregate(fold_results: list[dict], mode: str) -> dict:
    keys = ("pixel_accuracy", "macro_f1_species", "macro_iou_species", "macro_f1_all", "macro_iou_all")
    result = {"fold_metrics": {k: cv.mean_sd([r[mode][k] for r in fold_results]) for k in keys},
              "per_class": {}}
    for cid, name in enumerate(seg.CLASS_NAMES):
        result["per_class"][str(cid)] = {"name": name}
        for metric in ("f1", "iou", "precision", "recall"):
            result["per_class"][str(cid)][metric] = cv.mean_sd([
                0.0 if r[mode]["per_class"][str(cid)][metric] is None
                else r[mode]["per_class"][str(cid)][metric] for r in fold_results])
    pooled = np.sum([np.asarray(r[mode]["confusion_matrix_true_rows_pred_columns"], dtype=np.int64)
                     for r in fold_results], axis=0)
    result["pooled_pixels"] = seg.metrics_from_confusion(pooled)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; refusing CPU fallback for this evaluation.")
    gpu_mem = cv.check_gpu()
    if args.output.exists():
        raise SystemExit(f"Output already exists; refusing to overwrite: {args.output}")

    seg.MEAN, seg.STD = MEAN, STD
    script_path = Path(__file__).resolve()
    helper_path = SEG_DIR / "train_seghead_cv3.py"
    method_path = SEG_DIR / "benchmark_seghead_improvements_cv5.py"
    fold_results = []
    args.output.mkdir(parents=True)
    print(json.dumps({"output": str(args.output), "gpu_memory_before_start_mib": gpu_mem,
        "segmentation_model": seg.MODEL_ID, "segmentation_revision": MODEL_REVISION,
        "segmentation_checkpoint_set": str(FOLD_MODELS),
        "presence_model": "PlantNet ViT-B DINOv2 frozen encoder + mask-derived six-label head",
        "filter_rule": "mask a species logit channel when its crop-level presence probability is below its fold's validation-selected F1 threshold",
        "primary_filter": "validation-selected per-species thresholds",
        "sensitivity_filter": "fixed 0.5 threshold",
        "test_crop_counts": {f: len(cv.read_rows(cv.split_paths(f)[2])) for f in cv.FOLDS},
        "script_sha256": sha256(script_path), "segmentation_helper_sha256": sha256(helper_path),
        "segmentation_method_script_sha256": sha256(method_path)}, indent=2), flush=True)

    for fold in cv.FOLDS:
        train_path, val_path, test_path = cv.split_paths(fold)
        if not all(p.is_file() for p in (train_path, val_path, test_path)):
            raise FileNotFoundError(f"Missing fixed fold manifest for {fold}")
        train_rows, val_rows, test_rows = (cv.read_rows(p) for p in (train_path, val_path, test_path))
        split_audit = cv.assert_split_integrity(fold, train_rows, val_rows, test_rows)
        if any(set(int(r["target_id"]) for r in group) != set(range(seg.N_CLASSES))
               for group in (train_rows, val_rows, test_rows)):
            raise ValueError(f"{fold}: a saved split does not contain all seven crop labels")
        probabilities, thresholds, clf_metrics_path, clf_preds_path, clf_head_path = read_presence(fold, test_rows)

        seg_fold = FOLD_MODELS / fold
        ckpt_path = seg_fold / "best_model.pt"
        ref_metrics_path = seg_fold / "metrics.json"
        if not ckpt_path.is_file() or not ref_metrics_path.is_file():
            raise FileNotFoundError(f"Missing chosen segmentation checkpoint/results for {fold}")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if checkpoint.get("model_id") != seg.MODEL_ID or checkpoint.get("model_revision") != MODEL_REVISION:
            raise ValueError(f"{fold}: unexpected segmentation model/revision")
        if checkpoint.get("class_names") != seg.CLASS_NAMES:
            raise ValueError(f"{fold}: segmentation class order does not match classifier mask IDs")
        if not checkpoint.get("encoder_trainable_state_dict"):
            raise ValueError(f"{fold}: expected the validation-selected last-four-block encoder weights")

        out_fold = args.output / fold
        out_fold.mkdir()
        for source, name in ((train_path, "train_manifest.csv"), (val_path, "validation_manifest.csv"),
                             (test_path, "test_manifest.csv")):
            shutil.copy2(source, out_fold / name)
        protocol = {
            "fold": fold,
            "comparison": "same pixel segmenter alone vs. pixel segmenter with multi-label crop-presence filtering",
            "segmentation_method": "plantnetnorm_last4ft; selected by validation macro-F1 in each fold",
            "segmentation_model_id": seg.MODEL_ID, "segmentation_revision": MODEL_REVISION,
            "encoder_training": "last four transformer blocks and final LayerNorm were fine-tuned; convolutional seven-class pixel head trained",
            "presence_model": "fold-matched PlantNet ViT-B DINOv2 encoder from the crop classifier, frozen with a trained six-output mask-presence head",
            "presence_target": "species positive when any annotated species pixel is present in the crop",
            "filter_primary": "For each fold and species, use the presence threshold selected on that fold's validation set by multi-label F1. If below threshold, suppress that species' segmentation logits before pixel argmax.",
            "filter_sensitivity": "repeat with a fixed 0.5 probability threshold; no tuning on test",
            "test_usage": "test masks used only to compute final pixel metrics; never for threshold/model selection",
            "source_manifests": {"train": str(train_path), "validation": str(val_path), "test": str(test_path)},
            "manifest_sha256": {p.name: sha256(p) for p in (train_path, val_path, test_path)},
            "split_integrity": split_audit,
            "crop_counts": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
            "validation_presence_thresholds": dict(zip(SPECIES, map(float, thresholds))),
            "source_hashes": {"segmentation_checkpoint": sha256(ckpt_path),
                "segmentation_reference_metrics": sha256(ref_metrics_path),
                "presence_head": sha256(clf_head_path), "presence_validation_metrics": sha256(clf_metrics_path),
                "presence_test_probabilities": sha256(clf_preds_path)},
            "code_hashes": {"this_script": sha256(script_path), "segmentation_helper": sha256(helper_path),
                "segmentation_training_method": sha256(method_path)},
        }
        (out_fold / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        print(f"{fold}: test crops={len(test_rows)}, loading segmenter and applying validation-only presence thresholds", flush=True)

        device = torch.device("cuda")
        backbone = AutoModel.from_pretrained(seg.MODEL_ID, revision=MODEL_REVISION).to(device).eval()
        tuned_state = checkpoint["encoder_trainable_state_dict"]
        if not set(tuned_state).issubset(set(backbone.state_dict())):
            raise ValueError(f"{fold}: checkpoint has encoder parameter names not present in the selected model")
        backbone.load_state_dict(tuned_state, strict=False)
        head = seg.SegmentationHead(int(backbone.config.hidden_size)).to(device).eval()
        head.load_state_dict(checkpoint["head_state_dict"], strict=True)
        patch = int(backbone.config.patch_size)
        nreg = int(getattr(backbone.config, "num_register_tokens", 0))
        loader = DataLoader(seg.CropMaskDataset(test_rows), batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
        cms = {"segmenter_only": np.zeros((seg.N_CLASSES, seg.N_CLASSES), dtype=np.int64),
               "validation_threshold_filter": np.zeros((seg.N_CLASSES, seg.N_CLASSES), dtype=np.int64),
               "fixed_0_5_filter": np.zeros((seg.N_CLASSES, seg.N_CLASSES), dtype=np.int64)}
        cursor = 0
        gate_records = []
        started = time.time()
        with torch.inference_mode():
            for images, targets in loader:
                b = len(targets)
                images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                with seg.amp_context(device):
                    features = seg.extract_patch_map(backbone, images, nreg, patch)
                    logits = head(features, targets.shape[-2:]).float()
                cms["segmenter_only"] += confusion_from_logits(logits, targets)
                batch_probs = probabilities[cursor:cursor+b]
                val_keep = batch_probs >= thresholds[None, :]
                fixed_keep = batch_probs >= 0.5
                for tag, keep in (("validation_threshold_filter", val_keep), ("fixed_0_5_filter", fixed_keep)):
                    filtered = logits.clone()
                    for species_index in range(len(SPECIES)):
                        # Segmentation class 0 is background; species IDs are 1..6.
                        absent = torch.as_tensor(~keep[:, species_index], device=device)
                        filtered[absent, species_index + 1] = -torch.inf
                    cms[tag] += confusion_from_logits(filtered, targets)
                for j in range(b):
                    gate_records.append({"image_path": test_rows[cursor+j]["image_path"],
                        "target_id_for_evaluation_only": int(test_rows[cursor+j]["target_id"]),
                        **{f"prob_{i+1}": float(batch_probs[j, i]) for i in range(len(SPECIES))},
                        **{f"validation_keep_{i+1}": int(val_keep[j, i]) for i in range(len(SPECIES))},
                        **{f"fixed05_keep_{i+1}": int(fixed_keep[j, i]) for i in range(len(SPECIES))}})
                cursor += b
        if cursor != len(test_rows):
            raise RuntimeError(f"{fold}: evaluated {cursor} crops but manifest has {len(test_rows)}")
        fold_metrics = {name: summarize(cm) for name, cm in cms.items()}
        reference = json.loads(ref_metrics_path.read_text())["test_metrics"]
        cm_equal = np.array_equal(cms["segmenter_only"], np.asarray(reference["confusion_matrix_true_rows_pred_columns"]))
        fold_result = {"fold": fold, "test_crops": len(test_rows),
            "best_segmentation_epoch": int(checkpoint["best_epoch"]),
            "validation_presence_thresholds": dict(zip(SPECIES, map(float, thresholds))),
            **fold_metrics,
            "baseline_reproduces_saved_segmentation_confusion_matrix": bool(cm_equal),
            "baseline_macro_f1_difference_from_saved": float(fold_metrics["segmenter_only"]["macro_f1_species"] - reference["macro_f1_species"]),
            "seconds": time.time() - started}
        (out_fold / "metrics.json").write_text(json.dumps(fold_result, indent=2) + "\n")
        with (out_fold / "test_classifier_gates.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(gate_records[0]))
            writer.writeheader(); writer.writerows(gate_records)
        fold_results.append(fold_result)
        print(json.dumps({"completed_fold": fold, "segmenter_macro_f1": fold_metrics["segmenter_only"]["macro_f1_species"],
            "validation_filter_macro_f1": fold_metrics["validation_threshold_filter"]["macro_f1_species"],
            "fixed05_filter_macro_f1": fold_metrics["fixed_0_5_filter"]["macro_f1_species"],
            "segmenter_macro_iou": fold_metrics["segmenter_only"]["macro_iou_species"],
            "validation_filter_macro_iou": fold_metrics["validation_threshold_filter"]["macro_iou_species"],
            "baseline_matches_saved_confusion": cm_equal, "seconds": fold_result["seconds"]}, indent=2), flush=True)
        del backbone, head, loader
        torch.cuda.empty_cache()

    summaries = {mode: aggregate(fold_results, mode) for mode in
                 ("segmenter_only", "validation_threshold_filter", "fixed_0_5_filter")}
    comparisons = {}
    for mode in ("validation_threshold_filter", "fixed_0_5_filter"):
        comparisons[mode] = {
            "macro_f1_species_delta_mean_sd": cv.mean_sd([
                r[mode]["macro_f1_species"] - r["segmenter_only"]["macro_f1_species"] for r in fold_results]),
            "macro_iou_species_delta_mean_sd": cv.mean_sd([
                r[mode]["macro_iou_species"] - r["segmenter_only"]["macro_iou_species"] for r in fold_results]),
            "pixel_accuracy_delta_mean_sd": cv.mean_sd([
                r[mode]["pixel_accuracy"] - r["segmenter_only"]["pixel_accuracy"] for r in fold_results]),
            "per_class_f1_delta": {str(cid): cv.mean_sd([
                r[mode]["per_class"][str(cid)]["f1"] - r["segmenter_only"]["per_class"][str(cid)]["f1"]
                for r in fold_results]) for cid in range(1, seg.N_CLASSES)},
        }
    result = {"experiment": "SimDINOv2 segmentation with frozen ViT-B multi-label crop-presence filter",
        "fold_count": len(fold_results), "test_crop_count": sum(r["test_crops"] for r in fold_results),
        "test_crops_by_fold": {r["fold"]: r["test_crops"] for r in fold_results},
        "summaries": summaries, "paired_filter_deltas_vs_segmenter_only": comparisons,
        "folds": fold_results,
        "protocol": {"same_fixed_grouped_cv5_manifests": True,
            "segmentation_model_selection": "plantnetnorm_last4ft was selected because it had the highest validation species macro-F1 among saved SimDINOv2 variants in each of the five folds; no new test-based selection was performed",
            "primary_comparison": "validation-threshold presence filter versus identical segmenter alone",
            "thresholds_selected_without_test_labels": True,
            "note": "The fixed-0.5 filter is a predeclared threshold sensitivity check. The main result is validation-selected thresholds. Pixel metric changes reflect the trade-off between suppressing false-positive species and dropping real species when the crop classifier misses them."}}
    (args.output / "aggregate_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.output / "fold_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["fold", "test_crops", "segmenter_macro_f1", "validation_filter_macro_f1", "fixed05_filter_macro_f1", "segmenter_macro_iou", "validation_filter_macro_iou", "fixed05_filter_macro_iou", "baseline_reproduces_saved_confusion"])
        for r in fold_results:
            writer.writerow([r["fold"], r["test_crops"], r["segmenter_only"]["macro_f1_species"],
                r["validation_threshold_filter"]["macro_f1_species"], r["fixed_0_5_filter"]["macro_f1_species"],
                r["segmenter_only"]["macro_iou_species"], r["validation_threshold_filter"]["macro_iou_species"],
                r["fixed_0_5_filter"]["macro_iou_species"], r["baseline_reproduces_saved_segmentation_confusion_matrix"]])
    print(json.dumps({"output": str(args.output), "test_crops": result["test_crops_count"] if "test_crops_count" in result else result["test_crop_count"],
        "macro_f1_species_mean": {k: v["fold_metrics"]["macro_f1_species"]["mean"] for k,v in summaries.items()},
        "macro_iou_species_mean": {k: v["fold_metrics"]["macro_iou_species"]["mean"] for k,v in summaries.items()},
        "filter_deltas": {k: v["macro_f1_species_delta_mean_sd"] for k,v in comparisons.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
