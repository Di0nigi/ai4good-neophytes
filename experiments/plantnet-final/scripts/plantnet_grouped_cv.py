#!/usr/bin/env python3
'Run one frozen, site-grouped PlantNet ViT-B fold.'
import argparse, collections, csv, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDS = {
    "cv1": ("Arlesheim_1", "Dietikon_1", "Basel_3", "Aarau_1"),
    "cv2": ("Aarau_3", "Olten_1", "Aarau_2", "Ardon_3"),
    "cv3": ("Dornach_1", "Rivera_1", "Basel_2", "Waltenschwil_1"),
    "cv4": ("Sion_1", "Rivera_2", "Dornach_2", "Ardon_1"),
    "cv5": ("Chamoson_1", "Ardon_2", "Basel_4", "Rueti_1"),
}
VAL_FOLD = {"cv1": "cv2", "cv2": "cv3", "cv3": "cv4", "cv4": "cv5", "cv5": "cv1"}
ENTITY, PROJECT = "juliand942-uzh", "PlantNet"

def site_dirs(data_root, names):
    return tuple(p.relative_to(data_root).as_posix() for p in sorted(data_root.glob("*/*/train"))
                 if any(p.parent.name == s or p.parent.name.startswith(s + "_") for s in names))

def check_gpu():
    try:
        used = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).splitlines()[0])
        pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if used > 1024 or pids:
            raise SystemExit(f"GPU appears occupied ({used} MiB; compute PIDs: {pids or 'none'}). Stop before starting this fold.")
    except FileNotFoundError:
        raise SystemExit("nvidia-smi is unavailable; refusing to start a GPU run without checking availability.")

def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def bucket(image_path):
    block = Path(image_path).parts[-4]
    for name in sum((list(v) for v in FOLDS.values()), []):
        if block == name or block.startswith(name + "_"):
            return name
    return block

def log_wandb(name, group, job_type, config, metrics):
    try:
        import wandb
        run = wandb.init(entity=ENTITY, project=PROJECT, name=name, group=group, job_type=job_type,
                         tags=["PlantNet", "ViT-B", "grouped-CV"], config=config,
                         settings=wandb.Settings(init_timeout=30))
        payload = {f"test/{k}": v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        for cid, values in metrics.get("per_class", {}).items():
            if isinstance(values, dict):
                for metric in ("precision", "recall", "f1"):
                    value = values.get(metric)
                    if isinstance(value, (int, float)):
                        payload[f"test/class_{cid}_{metric}"] = value
        for label, values in metrics.get("classification_report", {}).items():
            if isinstance(values, dict):
                slug = "_".join(str(label).lower().replace(".", "").split())
                for source_key, suffix in (("precision", "precision"), ("recall", "recall"), ("f1-score", "f1"), ("support", "support")):
                    value = values.get(source_key)
                    if isinstance(value, (int, float)):
                        payload[f"test/class_{slug}_{suffix}"] = value
        if payload:
            run.log(payload)
        url = run.url
        run.finish()
        print(f"W&B logged: {url}", flush=True)
    except Exception as exc:
        print(f"W&B logging unavailable; local results are saved ({type(exc).__name__}: {exc})", flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("prepare", "train"), required=True)
    p.add_argument("--fold", choices=tuple(FOLDS), required=True)
    p.add_argument("--data-root", type=Path, default=Path("/zfs/ai4good/datasets/Neophytes"))
    p.add_argument("--run-root", type=Path, default=ROOT / "results/plantnet_grouped_cv5_20261123")
    p.add_argument("--crops-per-class", type=int, default=50)
    p.add_argument("--crop-seed", type=int, default=31415)
    p.add_argument("--train-seed", type=int, default=43)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--class-weight-power", type=float, default=0.5)
    p.add_argument("--rtyphina-weight-multiplier", type=float, default=1.0, help="Extra loss multiplier for class 2 (R. typhina); 1.0 keeps existing behavior")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args()
    if a.device == "cuda":
        check_gpu()
    sites = FOLDS[a.fold]
    test_dirs = site_dirs(a.data_root, sites)
    if not test_dirs:
        raise SystemExit(f"No data directories matched {a.fold}: {sites}")
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_pretrained_vitb as ev
    ev.CV3_HELD_OUT = test_dirs
    fold_dir = a.run_root / a.fold
    eval_dir = fold_dir / "pretrained_eval"
    weight_tag = "sqrt" if a.class_weight_power == 0.5 else "power" + str(a.class_weight_power).replace('.', 'p'); model_dir = fold_dir / f"finetune_weighted_{weight_tag}_seed{a.train_seed}_strictsplit"
    if a.rtyphina_weight_multiplier != 1.0:
        tag = a.rtyphina_weight_multiplier
        model_dir = model_dir.with_name(model_dir.name + f"_rtyphina{tag}x")
    if a.stage == "prepare":
        eval_dir.mkdir(parents=True, exist_ok=True)
        manifest = eval_dir / "crop_manifest.csv"
        if not manifest.exists() or not (eval_dir / "metrics.json").exists():
            sys.argv = ["evaluate_pretrained_vitb.py", "--data-root", str(a.data_root), "--output", str(eval_dir),
                        "--balanced-crops-per-class", str(a.crops_per_class), "--seed", str(a.crop_seed), "--device", a.device]
            ev.main()
        else:
            print(f"Reusing saved frozen manifest: {manifest}", flush=True)
        if not manifest.exists():
            raise SystemExit("Evaluation did not create crop_manifest.csv")
        rows = csv_rows(manifest)
        counts = collections.Counter(r["target_id"] for r in rows)
        tiles = {c: len({r["image_path"] for r in rows if r["target_id"] == c}) for c in counts}
        by_site = collections.Counter(r["site_split"] for r in rows)
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        meta = {"fold": a.fold, "test_sites": list(sites), "test_dirs": list(test_dirs),
                "requested_per_class": a.crops_per_class, "selected_per_class": dict(counts),
                "unique_source_images_per_class": tiles, "site_split_counts": dict(by_site),
                "manifest_sha256": digest, "crop_seed": a.crop_seed}
        (eval_dir / "frozen_manifest_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps(meta, indent=2), flush=True)
        metrics = json.loads((eval_dir / "metrics.json").read_text())
        log_wandb(f"groupedcv-vitb-pretrained-{a.fold}-seed{a.crop_seed}", "plantnet-grouped-cv5",
                  "pretrained-baseline", meta | {"model_id": ev.MODEL_ID}, metrics)
        return
    manifest = eval_dir / "crop_manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"Frozen manifest missing for {a.fold}: run --stage prepare first")
    import finetune_vitb_weighted as ft
    val_fold = VAL_FOLD[a.fold]
    ft.CV3 = set(sites)
    ft.VALID_SITES = set(FOLDS[val_fold])
    ft.ALL_SITE_GROUPS = {site for fold_sites in FOLDS.values() for site in fold_sites}
    sys.argv = ["finetune_vitb_weighted.py", "--data-root", str(a.data_root), "--output", str(model_dir),
                "--eval-manifest", str(manifest), "--device", a.device, "--epochs", str(a.epochs),
    "--seed", str(a.train_seed), "--class-weight-power", str(a.class_weight_power), "--rtyphina-weight-multiplier", str(a.rtyphina_weight_multiplier)]
    ft.main()
    metric_path = model_dir / "cv3_metrics.json"
    if not metric_path.exists():
        raise SystemExit(f"Fine-tuning did not create {metric_path}")
    metrics = json.loads(metric_path.read_text())
    train_path, val_path = model_dir / "crop_manifest_train.csv", model_dir / "crop_manifest_val.csv"
    train_rows, val_rows, test_rows = csv_rows(train_path), csv_rows(val_path), csv_rows(manifest)
    train_tiles = {r["image_path"] for r in train_rows}; val_tiles = {r["image_path"] for r in val_rows}; test_tiles = {r["image_path"] for r in test_rows}
    overlap = {"train_test_tiles": len(train_tiles & test_tiles), "validation_test_tiles": len(val_tiles & test_tiles),
               "train_test_sites": sorted({bucket(x) for x in train_tiles} & {bucket(x) for x in test_tiles}),
               "validation_test_sites": sorted({bucket(x) for x in val_tiles} & {bucket(x) for x in test_tiles})}
    protocol = {"fold": a.fold, "test_sites": list(sites), "validation_fold": val_fold,
                "validation_sites": list(FOLDS[val_fold]), "train_sites": [s for f, ss in FOLDS.items() if f not in (a.fold, val_fold) for s in ss],
                "eval_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), **overlap}
    (model_dir / "fold_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    (model_dir / "fold_metrics.json").write_text(json.dumps(metrics | protocol, indent=2) + "\n")
    print(json.dumps({"protocol": protocol, "metrics": {k: metrics.get(k) for k in ("accuracy", "macro_f1", "validation_best_macro_f1", "elapsed_seconds")}}, indent=2), flush=True)
    log_wandb(f"groupedcv-vitb-weighted-{weight_tag}-{a.fold}-seed{a.train_seed}-strictsplit-rtyphina{str(a.rtyphina_weight_multiplier).replace('.', 'p')}x", "plantnet-grouped-cv5",
              "finetuned-holdout", protocol | {"epochs": a.epochs, "class_weight_power": a.class_weight_power, "rtyphina_weight_multiplier": a.rtyphina_weight_multiplier,
              "crop_count": len(test_rows), "train_crop_count": len(train_rows), "val_crop_count": len(val_rows)}, metrics)

if __name__ == "__main__":
    main()
