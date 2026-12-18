import csv
import json
from pathlib import Path

import wandb
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/vitb_finetune_cv3_balanced42_seed43_lr1e5_cap400_20261119"
WEIGHTED = ROOT / "results/vitb_finetune_cv3_weighted_sqrt_seed43_20261119_v7"
CLASSES = ["Background", "B. davidii", "R. typhina", "R. japonica", "B. orientalis", "S. inaequidens", "A. altissima"]

def report(prediction_file):
    with prediction_file.open(newline="") as f:
        rows = list(csv.DictReader(f))
    y = [int(r["target_id"]) for r in rows]
    p = [int(r["predicted_id"]) for r in rows]
    return classification_report(y, p, labels=list(range(len(CLASSES))), target_names=CLASSES, output_dict=True, zero_division=0)

def history(path):
    obj = json.loads(path.read_text())
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        return obj.get("epochs", obj.get("history", []))
    return []

runs = [
    ("vitb_finetune_cv3_balanced42_seed43_lr1e5_cap400_20261119", BASE, False),
    ("vitb_finetune_cv3_weighted_sqrt_seed43_20261119_v7", WEIGHTED, True),
]
for run_name, folder, weighted in runs:
    metrics = json.loads((folder / "cv3_metrics.json").read_text())
    rep = report(folder / "cv3_predictions.csv")
    config = {
        "model": "PlantNet ViT-B",
        "seed": 43,
        "train_sites_exclude": "CV3",
        "validation_sites": "CV5",
        "heldout_test_sites": "CV3",
        "heldout_crops": len(list(csv.DictReader((folder / "cv3_predictions.csv").open()))),
        "class_balanced_train_cap_per_class": 400,
        "epochs": 8,
        "batch_size": 16,
        "learning_rate": 1e-5,
        "loss": "cross_entropy",
        "class_weighting": "inverse_sqrt_frequency" if weighted else "none",
        "class_weight_power": 0.5 if weighted else 0.0,
        "evaluation_type": "crop-level classification diagnostic; not pixel segmentation",
    }
    run = wandb.init(entity="juliand942-uzh", project="PlantNet", name=run_name, job_type="controlled-comparison", config=config)
    run.log({
        "cv3/accuracy": rep["accuracy"],
        "cv3/macro_f1": rep["macro avg"]["f1-score"],
        "cv3/weighted_f1": rep["weighted avg"]["f1-score"],
        "cv5/best_macro_f1": metrics.get("validation_best_macro_f1"),
        **{f"cv3/{name}/precision": rep[name]["precision"] for name in CLASSES},
        **{f"cv3/{name}/recall": rep[name]["recall"] for name in CLASSES},
        **{f"cv3/{name}/f1": rep[name]["f1-score"] for name in CLASSES},
    })
    for row in history(folder / "epoch_metrics.json"):
        if "epoch" in row:
            run.log({k: v for k, v in row.items() if k != "epoch"}, step=int(row["epoch"]))
    print(run.url)
    run.finish()
