#!/usr/bin/env python3
'Full fine-tuning of PlantNet DINOv3 ViT-B on the saved Neophytes CV5 crops.'
from __future__ import annotations
import argparse, csv, hashlib, json, random, shutil, sys, time
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from transformers import AutoModel
from huggingface_hub import hf_hub_download

ROOT = Path("/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment")
SIM_DIR = ROOT / "experiments/simdinov2_seghead"
sys.path.insert(0, str(SIM_DIR))
import benchmark_seghead_grouped_cv5 as cv

RUN_ROOT = ROOT / "results/plantnet_grouped_cv5_20261123"
SOURCE_METHOD = "finetune_weighted_sqrt_seed43_strictsplit"
MODEL_ID = "PlantNet/plantnet-300k-v2-vitb"
MODEL_REVISION = "7574b51b0ec5d4be0b75bde0a22f1dc34cac139c"
BACKBONE_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
CLASS_NAMES = ["other_background", "Buddleja davidii", "Rhus typhina",
               "Reynoutria japonica", "Bunias orientalis", "Senecio inaequidens",
               "Ailanthus altissima"]
N_CLASSES = len(CLASS_NAMES)
MEAN = (0.4425, 0.4695, 0.3266)
STD = (0.2353, 0.2219, 0.2325)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_paths(fold):
    base = RUN_ROOT / fold / SOURCE_METHOD
    return base / "crop_manifest_train.csv", base / "crop_manifest_val.csv", RUN_ROOT / fold / "pretrained_eval/crop_manifest.csv"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def create_model(checkpoint_path: Path, device):
    """Load the official DINOv3 backbone and PlantNet-fine-tuned encoder weights."""
    try:
        encoder = AutoModel.from_pretrained(BACKBONE_ID)
    except Exception as exc:
        message = str(exc)
        if "gated" in message.lower() or "401" in message or "access" in message.lower():
            raise RuntimeError(
                f"Cannot access gated DINOv3 backbone {BACKBONE_ID}. Accept its Hugging Face "
                "license and authenticate on Ribeiro with `hf auth login`, then rerun."
            ) from exc
        raise
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if payload.get("model_name") != "vitb" or int(payload.get("num_classes", -1)) != 1000:
        raise ValueError(f"Unexpected PlantNet ViT-B checkpoint structure at {checkpoint_path}")
    # The published PlantNet checkpoint wraps transformer block keys in "model."
    # (e.g. model.layer.0.*), while AutoModel expects layer.0.*. Strip that
    # wrapper prefix; the verified keys and tensor shapes match exactly.
    encoder_state = {
        (key[len("model."):] if key.startswith("model.") else key): value
        for key, value in payload["encoder"].items()
    }
    if len(encoder_state) != len(payload["encoder"]):
        raise ValueError("PlantNet encoder key-prefix conversion caused duplicate keys")
    encoder.load_state_dict(encoder_state, strict=True)
    model = PlantNetSevenClass(encoder, int(encoder.config.hidden_size)).to(device)
    return model


class PlantNetSevenClass(nn.Module):
    """DINOv3 ViT-B encoder with a fresh Neophytes seven-class linear head."""
    def __init__(self, encoder, embedding_dim):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(embedding_dim, N_CLASSES)
    def forward(self, pixel_values):
        # DINOv3's HF model supports larger inputs in multiples of patch size.
        output = self.encoder(pixel_values=pixel_values)
        return self.classifier(output.pooler_output)


class CropDataset(Dataset):
    def __init__(self, rows, transform, train=False):
        self.rows, self.transform, self.train = rows, transform, train
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]
        y0, x0, y1, x1 = (int(row[k]) for k in ("y0", "x0", "y1", "x1"))
        with rasterio.open(row["image_path"]) as src:
            rgb = np.moveaxis(src.read((1, 2, 3), window=((y0, y1), (x0, x1))), 0, -1)
        if rgb.dtype != np.uint8 or rgb.shape[:2] != (512, 512):
            raise ValueError(f"Expected a 512x512 uint8 RGB crop; got {rgb.shape}/{rgb.dtype}: {row['image_path']}")
        if self.train and random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
        if self.train and random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[::-1])
        return self.transform(Image.fromarray(rgb)), int(row["target_id"])


def make_transform():
    # Same crop coordinates and no random spatial crop. DINOv3's released
    # PlantNet classifier uses these normalization statistics. The 512 input
    # preserves crop detail while satisfying the 16-pixel patch grid.
    return T.Compose([T.ToTensor(), T.Normalize(mean=MEAN, std=STD)])


def evaluate(model, loader, device):
    model.eval(); ys=[]; preds=[]
    with torch.inference_mode():
        for x, y in loader:
            logits = model(x.to(device, non_blocking=True))
            preds.extend(logits.argmax(1).cpu().tolist())
            ys.extend(y.tolist())
    return ys, preds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results/plantnet_dinov3_vitb_grouped_cv5_20261208")
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--class-weight-power", type=float, default=0.5)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; refusing a CPU fallback.")
    gpu_mem = cv.check_gpu()
    if args.output.exists():
        raise SystemExit(f"Output exists; refusing to overwrite: {args.output}")

    # Resolve the published fine-tuned PlantNet DINOv3 checkpoint once.
    published_path = Path(hf_hub_download(MODEL_ID, "model.pth", revision=MODEL_REVISION))
    published_hash = sha256(published_path)
    transform = make_transform()
    script_hash = sha256(Path(__file__).resolve())

    # Check exact manifests and no site/tile overlap before creating outputs.
    split_records = {}
    for fold in cv.FOLDS:
        paths = source_paths(fold)
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError(f"Missing saved manifest(s) for {fold}: {paths}")
        train_rows, val_rows, test_rows = (cv.read_rows(path) for path in paths)
        integrity = cv.assert_split_integrity(fold, train_rows, val_rows, test_rows)
        if any(set(int(r["target_id"]) for r in rows) != set(range(N_CLASSES))
               for rows in (train_rows, val_rows, test_rows)):
            raise ValueError(f"{fold}: a manifest is missing one or more of the seven labels")
        split_records[fold] = {"paths": paths, "rows": (train_rows, val_rows, test_rows),
            "integrity": integrity, "hashes": {p.name: sha256(p) for p in paths}}

    args.output.mkdir(parents=True)
    (args.output / "run_protocol.json").write_text(json.dumps({
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "backbone_id": BACKBONE_ID,
        "published_classifier_checkpoint_sha256": published_hash,
        "initialization": "Published PlantNet DINOv3 ViT-B/16 encoder; discard its 1000-way head and initialize a new seven-class head",
        "full_finetuning": True, "input": "same fixed 512x512 crops; no spatial resize; DINOv3 patch size 16",
        "normalization_mean": MEAN, "normalization_std": STD,
        "train_augmentation": "same independent horizontal and vertical flips used in DINOv2 grouped-cv baseline",
        "optimizer": "AdamW", "learning_rate": args.lr, "weight_decay": args.weight_decay,
        "loss": "weighted cross entropy; class weight = normalized train count^(-0.5)",
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "selection": "best validation macro-F1 across seven crop classes; test evaluated once",
        "gpu_memory_before_start_mib": gpu_mem, "script_sha256": script_hash,
        "folds": {fold: {"source_manifests": [str(p) for p in rec["paths"]],
            "manifest_sha256": rec["hashes"], "crop_counts": [len(x) for x in rec["rows"]],
            "site_tile_audit": rec["integrity"]} for fold, rec in split_records.items()},
    }, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "gpu_memory_before_start_mib": gpu_mem,
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "backbone_id": BACKBONE_ID, "checkpoint_sha256": published_hash,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr}, indent=2), flush=True)

    all_results = []
    for fold_index, fold in enumerate(cv.FOLDS):
        train_rows, val_rows, test_rows = split_records[fold]["rows"]
        fold_seed = args.seed  # matches the original run, which reset seed 43 per fold
        random.seed(fold_seed); np.random.seed(fold_seed); torch.manual_seed(fold_seed); torch.cuda.manual_seed_all(fold_seed)
        fold_out = args.output / fold
        fold_out.mkdir()
        for src, name in zip(split_records[fold]["paths"], ("train_manifest.csv", "validation_manifest.csv", "test_manifest.csv")):
            shutil.copy2(src, fold_out / name)
        counts = np.bincount([int(row["target_id"]) for row in train_rows], minlength=N_CLASSES)
        cw = np.power(np.maximum(counts, 1), -args.class_weight_power)
        cw = cw / cw.mean()
        model = create_model(published_path, torch.device("cuda"))
        model_revision = getattr(model.encoder.config, "_commit_hash", None)
        protocol = {"fold": fold, "seed": fold_seed, "model_revision": model_revision,
            "published_checkpoint_sha256": published_hash,
            "train_manifest_sha256": split_records[fold]["hashes"][split_records[fold]["paths"][0].name],
            "validation_manifest_sha256": split_records[fold]["hashes"][split_records[fold]["paths"][1].name],
            "test_manifest_sha256": split_records[fold]["hashes"][split_records[fold]["paths"][2].name],
            "crop_counts": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
            "split_integrity": split_records[fold]["integrity"],
            "class_counts": counts.tolist(), "class_weights": cw.tolist(),
            "trainable_parameters": sum(x.numel() for x in model.parameters() if x.requires_grad),
            "total_parameters": sum(x.numel() for x in model.parameters()),
        }
        (fold_out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        print(f"{fold}: train/val/test = {len(train_rows)}/{len(val_rows)}/{len(test_rows)}; loading DINOv3", flush=True)

        train_loader = DataLoader(CropDataset(train_rows, transform, True), batch_size=args.batch_size,
            shuffle=True, num_workers=args.workers, pin_memory=True)
        val_loader = DataLoader(CropDataset(val_rows, transform), batch_size=args.batch_size,
            shuffle=False, num_workers=args.workers, pin_memory=True)
        test_loader = DataLoader(CropDataset(test_rows, transform), batch_size=args.batch_size,
            shuffle=False, num_workers=args.workers, pin_memory=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device="cuda"))
        history=[]; best_f1=-1.0; best_epoch=0; started=time.time()
        for epoch in range(1, args.epochs + 1):
            model.train(); total_loss=0.0; correct=seen=0
            for x,y in train_loader:
                x=x.to("cuda", non_blocking=True); y=y.to("cuda", non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits=model(x); loss=loss_fn(logits, y)
                loss.backward(); optimizer.step()
                total_loss += float(loss.detach()) * len(y)
                correct += int((logits.argmax(1) == y).sum().item()); seen += len(y)
            vy,vp=evaluate(model,val_loader,torch.device("cuda"))
            val_f1=float(f1_score(vy,vp,average="macro",labels=list(range(N_CLASSES)),zero_division=0))
            val_acc=float(accuracy_score(vy,vp))
            record={"epoch":epoch,"train_loss":total_loss/seen,"train_accuracy":correct/seen,
                    "validation_macro_f1":val_f1,"validation_accuracy":val_acc}
            history.append(record)
            print(json.dumps({"fold":fold,**record}),flush=True)
            if val_f1 > best_f1:
                best_f1,best_epoch=val_f1,epoch
                torch.save({"model_state_dict":model.state_dict(),"model_id":MODEL_ID,
                    "backbone_id":BACKBONE_ID,"class_names":CLASS_NAMES,"epoch":epoch,
                    "validation_macro_f1":val_f1,"seed":fold_seed,"protocol":protocol},fold_out/"best_model.pt")
        (fold_out/"history.json").write_text(json.dumps(history,indent=2)+"\n")
        state=torch.load(fold_out/"best_model.pt",map_location="cuda",weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        ty,tp=evaluate(model,test_loader,torch.device("cuda"))
        report=classification_report(ty,tp,labels=list(range(N_CLASSES)),target_names=CLASS_NAMES,
            zero_division=0,output_dict=True)
        metrics={"fold":fold,"n_crops":len(ty),"accuracy":float(accuracy_score(ty,tp)),
            "macro_f1":float(f1_score(ty,tp,average="macro",labels=list(range(N_CLASSES)),zero_division=0)),
            "class_names":CLASS_NAMES,"classification_report":report,
            "confusion_matrix":confusion_matrix(ty,tp,labels=list(range(N_CLASSES))).tolist(),
            "best_epoch":best_epoch,"validation_best_macro_f1":best_f1,
            "elapsed_seconds":time.time()-started,"protocol":protocol}
        (fold_out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
        with (fold_out/"test_predictions.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["image_path","target_id","predicted_id","correct"])
            w.writerows((row["image_path"],y,pred,y==pred) for row,y,pred in zip(test_rows,ty,tp))
        all_results.append(metrics)
        print(json.dumps({"fold_complete":fold,"test_accuracy":metrics["accuracy"],
            "test_macro_f1":metrics["macro_f1"],"best_epoch":best_epoch,
            "elapsed_seconds":metrics["elapsed_seconds"]},indent=2),flush=True)
        del model,optimizer,train_loader,val_loader,test_loader
        torch.cuda.empty_cache()

    metric_keys=("accuracy","macro_f1")
    aggregate={"model_id":MODEL_ID,"backbone_id":BACKBONE_ID,"fold_count":len(all_results),
        "test_crop_count":sum(x["n_crops"] for x in all_results),
        "fold_metrics":{k:cv.mean_sd([x[k] for x in all_results]) for k in metric_keys},
        "per_class":{},"folds":all_results}
    for c,name in enumerate(CLASS_NAMES):
        aggregate["per_class"][name]={}
        for metric in ("precision","recall","f1-score"):
            key="f1" if metric=="f1-score" else metric
            aggregate["per_class"][name][key]=cv.mean_sd([x["classification_report"][name][metric] for x in all_results])
    # Summarize the matched DINOv2 full-fine-tuning reference.
    old=[]
    for fold in cv.FOLDS:
        path=RUN_ROOT/fold/SOURCE_METHOD/"fold_metrics.json"
        d=json.loads(path.read_text())
        old.append(d)
    aggregate["dinoV2_reference"]={
        "description":"PlantNet ViT-B/14 DINOv2, full fine-tuning, matched saved CV5 manifests",
        "fold_metrics":{"accuracy":cv.mean_sd([x["accuracy"] for x in old]),
                        "macro_f1":cv.mean_sd([x["macro_f1"] for x in old])},
        "per_class":{name:{"f1":cv.mean_sd([x["classification_report"][name]["f1-score"] for x in old])}
                     for name in CLASS_NAMES}}
    (args.output/"aggregate_metrics.json").write_text(json.dumps(aggregate,indent=2)+"\n")
    print(json.dumps({"aggregate_file":str(args.output/"aggregate_metrics.json"),
        "DINOv3_macro_f1":aggregate["fold_metrics"]["macro_f1"],
        "DINOv2_macro_f1":aggregate["dinoV2_reference"]["fold_metrics"]["macro_f1"]},indent=2),flush=True)

if __name__=="__main__": main()
