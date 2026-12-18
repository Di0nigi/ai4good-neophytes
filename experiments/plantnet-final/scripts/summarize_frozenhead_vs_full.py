#!/usr/bin/env python3
'Summarize frozen-head versus full fine-tuning on identical fold tests.'

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path("/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment")
RESULTS = ROOT / "results/plantnet_grouped_cv5_20261123"
FULL = "finetune_weighted_sqrt_seed43_strictsplit"
FROZEN = "frozenhead_seed43_strictsplit"
FOLDS = ("cv1", "cv2", "cv3", "cv4", "cv5")


def read(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> None:
    methods = {"full_finetune": FULL, "frozen_encoder_trained_head": FROZEN}
    data = {method: {} for method in methods}
    for fold in FOLDS:
        full = read(RESULTS / fold / FULL / "fold_metrics.json")
        frozen_path = RESULTS / fold / FROZEN / "fold_metrics.json"
        if not frozen_path.is_file():
            raise FileNotFoundError(f"Frozen-head fold has not finished: {frozen_path}")
        frozen = read(frozen_path)
        if full["n_crops"] != frozen["n_crops"]:
            raise RuntimeError(f"Test crop count differs in {fold}.")
        if full.get("eval_manifest_sha256") != frozen["manifest_sha256"]["test"]:
            raise RuntimeError(f"Test manifest hash differs in {fold}.")
        data["full_finetune"][fold] = full
        data["frozen_encoder_trained_head"][fold] = frozen

    out_dir = RESULTS / "frozenhead_comparison_20261207"
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_csv = out_dir / "fold_comparison.csv"
    with folds_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fold", "test_crops", "full_accuracy", "full_macro_f1", "frozen_accuracy", "frozen_macro_f1"])
        for fold in FOLDS:
            full = data["full_finetune"][fold]
            frozen = data["frozen_encoder_trained_head"][fold]
            writer.writerow([fold, full["n_crops"], full["accuracy"], full["macro_f1"], frozen["accuracy"], frozen["macro_f1"]])

    summary = {"folds": list(FOLDS), "total_test_crops": 0, "methods": {}}
    for method, fold_results in data.items():
        macro, macro_sd = mean_sd([fold_results[f]["macro_f1"] for f in FOLDS])
        accuracy, accuracy_sd = mean_sd([fold_results[f]["accuracy"] for f in FOLDS])
        class_rows = {}
        class_names = fold_results[FOLDS[0]]["class_names"]
        for class_name in class_names:
            f1_values = [fold_results[f]["classification_report"][class_name]["f1-score"] for f in FOLDS]
            class_rows[class_name] = {"fold_mean_f1": mean_sd(f1_values)[0], "fold_sd_f1": mean_sd(f1_values)[1]}
        summary["methods"][method] = {
            "mean_fold_macro_f1": macro,
            "sd_fold_macro_f1": macro_sd,
            "mean_fold_accuracy": accuracy,
            "sd_fold_accuracy": accuracy_sd,
            "per_class_fold_mean_f1": class_rows,
        }
    summary["total_test_crops"] = sum(data["full_finetune"][f]["n_crops"] for f in FOLDS)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved_to": str(out_dir), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
