#!/usr/bin/env python3
'Tune crop-presence filtering against validation pixel IoU, then test once.'
from __future__ import annotations
import argparse, csv, hashlib, json, shutil, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel

ROOT = Path("/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment")
SEG_DIR = ROOT / "experiments/simdinov2_seghead"
sys.path.insert(0, str(SEG_DIR))
import train_seghead_cv3 as seg
import benchmark_seghead_grouped_cv5 as cv

SEG_CKPT_ROOT = ROOT / "results/simdinov2_seghead_improvements_cv5_20261208/plantnetnorm_last4ft"
PRESENCE_ROOT = ROOT / "results/plantnet_vitb_multilabel_head_cv5_20261208"
PREVIOUS_FILTER = ROOT / "results/simdinov2_multilabel_assisted_cv5_20261208/aggregate_metrics.json"
OUT_DEFAULT = ROOT / "results/simdinov2_multilabel_assisted_tuned_cv5_20261208"
MODEL_REVISION = "4b717825bfc1cfc56b0643500e8e960f6fdd8fb4"
SPECIES = ["B. davidii", "R. typhina", "R. japonica", "B. orientalis", "S. inaequidens", "A. altissima"]
HARD_GRID = [round(float(x), 2) for x in np.arange(0.05, 0.951, 0.05)]
SOFT_GRID = [0.25, 0.5, 1.0, 2.0]
CONSERVATIVE_HARD_THRESHOLD = 0.05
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


def presence_probs(fold: str, split_name: str, manifest_rows: list[dict]):
    """Apply the saved multi-label head to its cached, manifest-ordered features."""
    fold_dir = PRESENCE_ROOT / fold
    feature_path = fold_dir / f"{split_name}_features.pt"
    head_path = fold_dir / "multilabel_head.pt"
    if not feature_path.is_file() or not head_path.is_file():
        raise FileNotFoundError(f"Missing frozen classifier features/head for {fold}/{split_name}")
    cached = torch.load(feature_path, map_location="cpu", weights_only=False)
    features = cached["features"].float()
    if len(features) != len(manifest_rows):
        raise ValueError(f"{fold}/{split_name}: feature count does not match saved manifest")
    state = torch.load(head_path, map_location="cpu", weights_only=False)["state_dict"]
    head = nn.Linear(state["weight"].shape[1], state["weight"].shape[0])
    head.load_state_dict(state, strict=True)
    head.eval()
    with torch.inference_mode():
        probs = torch.sigmoid(head(features)).numpy().astype(np.float32)
    if probs.shape != (len(manifest_rows), 6):
        raise ValueError(f"{fold}/{split_name}: unexpected multi-label output shape {probs.shape}")
    return probs, feature_path, head_path


def batch_cm_tensor(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = logits.argmax(1)
    valid = target != 255
    values = target[valid].long() * seg.N_CLASSES + pred[valid].long()
    return torch.bincount(values.reshape(-1), minlength=seg.N_CLASSES ** 2)


def gate_logits(logits: torch.Tensor, probs: torch.Tensor, kind: str, value: float) -> torch.Tensor:
    """Return per-pixel logits under a hard gate or soft presence prior."""
    out = logits.clone()
    if kind == "hard":
        absent = probs < value
        for species_index in range(6):
            out[absent[:, species_index], species_index + 1] = -torch.inf
    elif kind == "soft":
        # Add a weak log-presence prior to each species channel. Unlike a hard
        # gate, this can never make a species mathematically impossible.
        log_prior = probs.clamp(min=1e-6).log() * value
        out[:, 1:, :, :] += log_prior[:, :, None, None]
    elif kind != "none":
        raise ValueError(f"Unknown gate type: {kind}")
    return out


def accumulate(loader, presence: np.ndarray, device, backbone, head, nreg, patch,
               candidates: dict[str, tuple[str, float]]):
    cms = {name: torch.zeros(seg.N_CLASSES ** 2, dtype=torch.int64, device=device)
           for name in candidates}
    cursor = 0
    for images, targets in loader:
        count = len(targets)
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        batch_probs = torch.as_tensor(presence[cursor:cursor+count], dtype=torch.float32, device=device)
        with seg.amp_context(device):
            features = seg.extract_patch_map(backbone, images, nreg, patch)
            logits = head(features, targets.shape[-2:]).float()
        for name, (kind, value) in candidates.items():
            pred_logits = gate_logits(logits, batch_probs, kind, value)
            cms[name] += batch_cm_tensor(pred_logits, targets)
        cursor += count
    if cursor != len(presence):
        raise RuntimeError(f"Inference evaluated {cursor} crops, presence predictions contain {len(presence)}")
    return {name: seg.metrics_from_confusion(cm.cpu().numpy().reshape(seg.N_CLASSES, seg.N_CLASSES))
            for name, cm in cms.items()}


def load_model(fold: str, device):
    ckpt_path = SEG_CKPT_ROOT / fold / "best_model.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("model_id") != seg.MODEL_ID or ckpt.get("model_revision") != MODEL_REVISION:
        raise ValueError(f"{fold}: unexpected segmentation architecture/revision")
    if ckpt.get("class_names") != seg.CLASS_NAMES:
        raise ValueError(f"{fold}: segmentation class IDs differ from masks")
    backbone = AutoModel.from_pretrained(seg.MODEL_ID, revision=MODEL_REVISION).to(device).eval()
    tuned = ckpt.get("encoder_trainable_state_dict", {})
    if not tuned or not set(tuned).issubset(set(backbone.state_dict())):
        raise ValueError(f"{fold}: missing or incompatible final-block encoder weights")
    backbone.load_state_dict(tuned, strict=False)
    head = seg.SegmentationHead(int(backbone.config.hidden_size)).to(device).eval()
    head.load_state_dict(ckpt["head_state_dict"], strict=True)
    return backbone, head, int(backbone.config.patch_size), int(getattr(backbone.config, "num_register_tokens", 0)), ckpt, ckpt_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; refusing CPU fallback.")
    gpu_mem = cv.check_gpu()
    if args.output.exists():
        raise SystemExit(f"Output exists; refusing to overwrite: {args.output}")
    seg.MEAN, seg.STD = MEAN, STD
    script_path = Path(__file__).resolve()
    helper_path = SEG_DIR / "train_seghead_cv3.py"
    method_script = SEG_DIR / "benchmark_seghead_improvements_cv5.py"
    args.output.mkdir(parents=True)
    run_protocol = {
        "purpose": "Compare unfiltered segmentation, conservative hard gating, validation-selected segmentation-aware hard threshold, and validation-selected soft class prior.",
        "segmentation_model": seg.MODEL_ID, "segmentation_revision": MODEL_REVISION,
        "segmentation_checkpoint_set": str(SEG_CKPT_ROOT),
        "presence_model": "Fold-matched PlantNet ViT-B DINOv2 frozen encoder and six-output mask-presence linear head.",
        "presence_probabilities": "computed from cached validation/test features using the saved fold-specific head; test predictions are not used for selecting any setting",
        "hard_threshold_grid": HARD_GRID,
        "soft_prior_strength_grid": SOFT_GRID,
        "selection_metric": "validation pixel-level species macro-IoU; ties prefer less aggressive filtering (smaller threshold/strength)",
        "conservative_hard_threshold": CONSERVATIVE_HARD_THRESHOLD,
        "same_fixed_grouped_cv5_manifests": True,
        "gpu_memory_before_start_mib": gpu_mem,
        "script_sha256": sha256(script_path), "segmentation_helper_sha256": sha256(helper_path),
        "segmentation_method_script_sha256": sha256(method_script),
    }
    (args.output / "run_protocol.json").write_text(json.dumps(run_protocol, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **run_protocol,
        "test_crops_by_fold": {f: len(cv.read_rows(cv.split_paths(f)[2])) for f in cv.FOLDS}}, indent=2), flush=True)

    all_folds = []
    device = torch.device("cuda")
    for fold in cv.FOLDS:
        fold_started = time.time()
        train_path, val_path, test_path = cv.split_paths(fold)
        train_rows, val_rows, test_rows = (cv.read_rows(p) for p in (train_path, val_path, test_path))
        split_audit = cv.assert_split_integrity(fold, train_rows, val_rows, test_rows)
        val_probs, val_feature_path, presence_head_path = presence_probs(fold, "validation", val_rows)
        test_probs, test_feature_path, _ = presence_probs(fold, "test", test_rows)
        # Cross-check cached test probabilities against the already saved test
        # inference file, while deliberately ignoring its ground-truth columns.
        saved_test_csv = PRESENCE_ROOT / fold / "test_predictions.csv"
        with saved_test_csv.open(newline="", encoding="utf-8") as f:
            saved_pred_rows = list(csv.DictReader(f))
        if len(saved_pred_rows) != len(test_rows):
            raise ValueError(f"{fold}: saved classifier test rows do not align")
        for i, (saved, manifest_row) in enumerate(zip(saved_pred_rows, test_rows)):
            if not rows_match(saved, manifest_row):
                raise ValueError(f"{fold}: classifier/test crop mismatch at row {i}")
            csv_probs = np.asarray([float(saved[f"prob_{j+1}"]) for j in range(6)])
            if not np.allclose(csv_probs, test_probs[i], atol=2e-6, rtol=2e-5):
                raise ValueError(f"{fold}: cached and saved classifier probabilities disagree at row {i}")

        fold_out = args.output / fold
        fold_out.mkdir()
        for src, name in ((train_path, "train_manifest.csv"), (val_path, "validation_manifest.csv"),
                          (test_path, "test_manifest.csv")):
            shutil.copy2(src, fold_out / name)
        backbone, head, patch, nreg, seg_ckpt, seg_ckpt_path = load_model(fold, device)
        val_loader = DataLoader(seg.CropMaskDataset(val_rows), batch_size=args.batch_size,
            shuffle=False, num_workers=args.workers, pin_memory=True)
        test_loader = DataLoader(seg.CropMaskDataset(test_rows), batch_size=args.batch_size,
            shuffle=False, num_workers=args.workers, pin_memory=True)

        val_candidates = {"none": ("none", 0.0),
                          "hard_fixed_0.05": ("hard", CONSERVATIVE_HARD_THRESHOLD)}
        val_candidates.update({f"hard_t{t:.2f}": ("hard", t) for t in HARD_GRID})
        val_candidates.update({f"soft_a{a:.2f}": ("soft", a) for a in SOFT_GRID})
        print(f"{fold}: evaluating validation grid of {len(val_candidates)} options on {len(val_rows)} crops", flush=True)
        val_scores = accumulate(val_loader, val_probs, device, backbone, head, nreg, patch, val_candidates)
        # Grid is ascending, so max() keeps the least aggressive option on ties.
        hard_best_name = max((f"hard_t{t:.2f}" for t in HARD_GRID),
            key=lambda name: val_scores[name]["macro_iou_species"])
        soft_best_name = max((f"soft_a{a:.2f}" for a in SOFT_GRID),
            key=lambda name: val_scores[name]["macro_iou_species"])
        selected = {
            "segmenter_only": ("none", 0.0),
            "conservative_hard_t0.05": ("hard", CONSERVATIVE_HARD_THRESHOLD),
            "validation_pixel_iou_hard": val_candidates[hard_best_name],
            "validation_pixel_iou_soft": val_candidates[soft_best_name],
        }
        selected_values = {"validation_pixel_iou_hard": selected["validation_pixel_iou_hard"][1],
                           "validation_pixel_iou_soft": selected["validation_pixel_iou_soft"][1]}
        test_scores = accumulate(test_loader, test_probs, device, backbone, head, nreg, patch, selected)
        baseline_saved = json.loads((SEG_CKPT_ROOT / fold / "metrics.json").read_text())["test_metrics"]
        baseline_cm_matches = np.array_equal(np.asarray(test_scores["segmenter_only"]["confusion_matrix_true_rows_pred_columns"]),
            np.asarray(baseline_saved["confusion_matrix_true_rows_pred_columns"]))
        val_search = [{"candidate": name, "kind": val_candidates[name][0], "value": val_candidates[name][1],
                       "validation_species_macro_iou": val_scores[name]["macro_iou_species"],
                       "validation_species_macro_f1": val_scores[name]["macro_f1_species"],
                       "validation_pixel_accuracy": val_scores[name]["pixel_accuracy"]}
                      for name in val_candidates]
        (fold_out / "validation_filter_search.json").write_text(json.dumps({
            "selection_metric": "validation species macro-IoU",
            "tie_break": "ascending grid order; prefer smaller threshold/soft strength",
            "selected_hard_threshold": selected_values["validation_pixel_iou_hard"],
            "selected_soft_strength": selected_values["validation_pixel_iou_soft"],
            "search": val_search}, indent=2) + "\n")
        gate_rule = {
            "segmenter_only": "No crop classifier adjustment.",
            "conservative_hard_t0.05": "Suppress species logits only when the crop presence probability is below 0.05.",
            "validation_pixel_iou_hard": f"Suppress species logits below the single global threshold {selected_values['validation_pixel_iou_hard']:.2f}, selected by validation pixel macro-IoU.",
            "validation_pixel_iou_soft": f"Add alpha*log(presence) to each species pixel logit, alpha={selected_values['validation_pixel_iou_soft']:.2f}, selected by validation pixel macro-IoU.",
        }
        fold_metrics = {"fold": fold, "test_crops": len(test_rows),
            "best_segmentation_epoch": int(seg_ckpt["best_epoch"]),
            "selected_hard_threshold": selected_values["validation_pixel_iou_hard"],
            "selected_soft_strength": selected_values["validation_pixel_iou_soft"],
            "validation_selection_scores": {"hard": val_scores[hard_best_name]["macro_iou_species"],
                "soft": val_scores[soft_best_name]["macro_iou_species"],
                "hard_candidate": hard_best_name, "soft_candidate": soft_best_name},
            "test_metrics": test_scores, "baseline_reproduces_saved_confusion_matrix": bool(baseline_cm_matches),
            "gate_rules": gate_rule, "split_integrity": split_audit,
            "source_hashes": {"train_manifest": sha256(train_path), "validation_manifest": sha256(val_path),
                "test_manifest": sha256(test_path), "segmentation_checkpoint": sha256(seg_ckpt_path),
                "presence_head": sha256(presence_head_path), "validation_features": sha256(val_feature_path),
                "test_features": sha256(test_feature_path), "saved_test_probability_csv": sha256(saved_test_csv)},
            "seconds": time.time() - fold_started}
        (fold_out / "metrics.json").write_text(json.dumps(fold_metrics, indent=2) + "\n")
        # Crop-level model output and gate decisions; true labels are omitted here.
        with (fold_out / "test_gate_decisions.csv").open("w", newline="", encoding="utf-8") as f:
            fields = ["image_path", "y0", "x0", "y1", "x1"]
            fields += [f"presence_prob_{s.replace('. ', '_').replace(' ', '_')}" for s in SPECIES]
            fields += [f"hard_keep_{s.replace('. ', '_').replace(' ', '_')}" for s in SPECIES]
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            threshold = selected_values["validation_pixel_iou_hard"]
            for row, prob in zip(test_rows, test_probs):
                record = {k: row[k] for k in ("image_path", "y0", "x0", "y1", "x1")}
                for i, species in enumerate(SPECIES):
                    label = species.replace(". ", "_").replace(" ", "_")
                    record[f"presence_prob_{label}"] = float(prob[i])
                    record[f"hard_keep_{label}"] = int(prob[i] >= threshold)
                writer.writerow(record)
        # One compact fold protocol links the selected parameters to the exact inputs.
        protocol = {"fold": fold, "segmenter": seg.MODEL_ID, "segmenter_revision": MODEL_REVISION,
            "segmenter_variant": "plantnetnorm_last4ft; final four ViT blocks plus final LayerNorm were fine-tuned",
            "presence_classifier": "PlantNet ViT-B DINOv2 mask-presence head; frozen feature encoder",
            "selection": "single global threshold/strength chosen per fold by validation pixel-level species macro-IoU",
            "test": "fixed saved held-out fold crops; used only for final metrics",
            "selected_hard_threshold": selected_values["validation_pixel_iou_hard"],
            "selected_soft_strength": selected_values["validation_pixel_iou_soft"],
            "conservative_hard_threshold": CONSERVATIVE_HARD_THRESHOLD,
            "candidate_hard_thresholds": HARD_GRID, "candidate_soft_strengths": SOFT_GRID,
            "same_saved_manifests": True, "crop_counts": {"train":len(train_rows),"validation":len(val_rows),"test":len(test_rows)},
            "manifest_sha256": {p.name: sha256(p) for p in (train_path,val_path,test_path)},
            "validation_presence_features_sha256": sha256(val_feature_path),
            "presence_head_sha256": sha256(presence_head_path),
            "segmentation_checkpoint_sha256": sha256(seg_ckpt_path),
            "split_integrity": split_audit, "script_sha256": sha256(script_path)}
        (fold_out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        all_folds.append(fold_metrics)
        print(json.dumps({"fold": fold, "selected_hard_threshold": selected_values["validation_pixel_iou_hard"],
            "selected_soft_strength": selected_values["validation_pixel_iou_soft"],
            "validation_macro_iou_hard": val_scores[hard_best_name]["macro_iou_species"],
            "validation_macro_iou_soft": val_scores[soft_best_name]["macro_iou_species"],
            "test_macro_f1": {k:v["macro_f1_species"] for k,v in test_scores.items()},
            "test_macro_iou": {k:v["macro_iou_species"] for k,v in test_scores.items()},
            "baseline_matches_saved": baseline_cm_matches}, indent=2), flush=True)
        del backbone, head, val_loader, test_loader
        torch.cuda.empty_cache()

    method_names = list(all_folds[0]["test_metrics"])
    summary = {}
    for method in method_names:
        summary[method] = {"fold_metrics": {}, "per_class": {}}
        for metric in ("pixel_accuracy", "macro_f1_species", "macro_iou_species", "macro_f1_all", "macro_iou_all"):
            summary[method]["fold_metrics"][metric] = cv.mean_sd([r["test_metrics"][method][metric] for r in all_folds])
        for cid, name in enumerate(seg.CLASS_NAMES):
            summary[method]["per_class"][str(cid)] = {"name": name}
            for metric in ("f1", "iou", "precision", "recall"):
                vals = [r["test_metrics"][method]["per_class"][str(cid)][metric] for r in all_folds]
                summary[method]["per_class"][str(cid)][metric] = cv.mean_sd([0.0 if v is None else v for v in vals])
    deltas = {}
    base = "segmenter_only"
    for method in method_names:
        if method == base: continue
        deltas[method] = {
            "macro_f1_species_delta": cv.mean_sd([r["test_metrics"][method]["macro_f1_species"] - r["test_metrics"][base]["macro_f1_species"] for r in all_folds]),
            "macro_iou_species_delta": cv.mean_sd([r["test_metrics"][method]["macro_iou_species"] - r["test_metrics"][base]["macro_iou_species"] for r in all_folds]),
            "pixel_accuracy_delta": cv.mean_sd([r["test_metrics"][method]["pixel_accuracy"] - r["test_metrics"][base]["pixel_accuracy"] for r in all_folds]),
        }
    aggregate = {"experiment": "Validation-tuned classifier-assisted SimDINOv2 segmentation",
        "test_crop_count": sum(r["test_crops"] for r in all_folds),
        "test_crops_by_fold": {r["fold"]:r["test_crops"] for r in all_folds},
        "summaries": summary, "paired_test_deltas_vs_segmenter_only": deltas,
        "selected_parameters_by_fold": {r["fold"]:{"hard_threshold":r["selected_hard_threshold"],"soft_strength":r["selected_soft_strength"]} for r in all_folds},
        "folds": all_folds,
        "protocol": {"threshold_objective": "validation pixel species macro-IoU",
            "one_shared_threshold_per_fold": True, "one_shared_soft_strength_per_fold": True,
            "test_labels_used_for_tuning": False,
            "note": "Validation tuning can still overfit a finite validation set. The conservative fixed threshold is included as a low-complexity baseline; report fold variability, not only the mean."}}
    (args.output / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    with (args.output / "fold_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["fold", "n_test", "selected_hard_t", "selected_soft_alpha"] +
            [f"{m}_macroF1" for m in method_names] + [f"{m}_macroIoU" for m in method_names])
        for r in all_folds:
            writer.writerow([r["fold"],r["test_crops"],r["selected_hard_threshold"],r["selected_soft_strength"]] +
                [r["test_metrics"][m]["macro_f1_species"] for m in method_names] +
                [r["test_metrics"][m]["macro_iou_species"] for m in method_names])
    print(json.dumps({"output":str(args.output),"test_crop_count":aggregate["test_crop_count"],
        "macro_f1_mean":{m:summary[m]["fold_metrics"]["macro_f1_species"]["mean"] for m in method_names},
        "macro_iou_mean":{m:summary[m]["fold_metrics"]["macro_iou_species"]["mean"] for m in method_names},
        "paired_deltas":{m:d["macro_f1_species_delta"] for m,d in deltas.items()},
        "selected_parameters":aggregate["selected_parameters_by_fold"]},indent=2),flush=True)


if __name__ == "__main__":
    main()
