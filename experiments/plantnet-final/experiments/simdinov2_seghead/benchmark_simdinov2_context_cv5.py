#!/usr/bin/env python3
'SimDINOv2 CV5 run with 1024 px context and unchanged 512 px score regions.'
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_DIR = REPO_ROOT / "experiments" / "simdinov2_seghead"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HELPER_DIR))

from experiments.simdinov2_seghead.train_seghead_cv3 import (  # noqa: E402
    CLASS_NAMES, N_CLASSES, MEAN, STD, SegmentationHead, batch_confusion,
    extract_patch_map, metrics_from_confusion, read_rows,
)
from experiments.simdinov2_seghead.benchmark_seghead_grouped_cv5 import (  # noqa: E402
    DATA_ROOT, FOLDS, VAL_FOLD, assert_split_integrity, class_pixel_weights,
    sha256, split_paths,
)

MODEL_ID = "PlantNet/simdinov2-vit-large-pn22m-in1k"
MODEL_REVISION = "4b717825bfc1cfc56b0643500e8e960f6fdd8fb4"
TARGET_SIZE = 512
CONTEXT_SIZE = 1024
MEAN_NP = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD_NP = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class ContextCropDataset(Dataset):
    """Return a 1024 px context image and the manifest's 512 px central mask."""
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        y0, x0, y1, x1 = (int(row[k]) for k in ("y0", "x0", "y1", "x1"))
        if (y1-y0, x1-x0) != (TARGET_SIZE, TARGET_SIZE):
            raise ValueError(f"Expected a {TARGET_SIZE}px crop, got {row}")
        cy, cx = y0 + TARGET_SIZE//2, x0 + TARGET_SIZE//2
        top, left = cy-CONTEXT_SIZE//2, cx-CONTEXT_SIZE//2
        with rasterio.open(row["image_path"]) as src:
            read_top, read_left = max(0, top), max(0, left)
            read_bottom, read_right = min(src.height, top+CONTEXT_SIZE), min(src.width, left+CONTEXT_SIZE)
            rgb = np.moveaxis(src.read((1,2,3), window=((read_top,read_bottom),(read_left,read_right))),0,-1)
        if rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB, got {rgb.dtype}: {row['image_path']}")
        pt, pl = read_top-top, read_left-left
        pb, pr = CONTEXT_SIZE-pt-rgb.shape[0], CONTEXT_SIZE-pl-rgb.shape[1]
        if min(pt,pl,pb,pr) < 0:
            raise ValueError("Negative context-padding size")
        if any((pt,pl,pb,pr)):
            rgb = np.pad(rgb, ((pt,pb),(pl,pr),(0,0)), mode="reflect")
        with rasterio.open(row["mask_path"]) as src:
            mask = src.read(1, window=((y0,y1),(x0,x1)))
        image = rgb.astype(np.float32)/255.0
        image = (image-MEAN_NP)/STD_NP
        target = mask.astype(np.int64,copy=True)
        target[(target==254)|(target==255)] = 255
        return torch.from_numpy(image).permute(2,0,1), torch.from_numpy(target)


def check_gpu():
    used = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).splitlines()[0].strip()
    pids = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
    if int(used)>1024 or pids:
        raise SystemExit(f"GPU occupied ({used} MiB; PIDs {pids or 'none'}); refusing to start.")


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def forward_center(encoder, head, images, device):
    patch = int(encoder.config.patch_size)
    registers = int(getattr(encoder.config,"num_register_tokens",0))
    features = extract_patch_map(encoder, images, registers, patch)
    logits = head(features, (CONTEXT_SIZE, CONTEXT_SIZE))
    return logits[:,:,256:768,256:768]


def train_epoch(encoder, head, loader, optimizer, device, weights):
    head.train(); losses=[]
    for images, targets in loader:
        images=images.to(device,non_blocking=True); targets=targets.to(device,non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
            features=extract_patch_map(encoder,images,int(getattr(encoder.config,"num_register_tokens",0)),int(encoder.config.patch_size))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=head(features,(CONTEXT_SIZE,CONTEXT_SIZE))[:,:,256:768,256:768]
        loss=F.cross_entropy(logits.float(),targets,weight=weights,ignore_index=255)
        loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(encoder,head,loader,device,save_dir=None):
    head.eval(); confusion=np.zeros((N_CLASSES,N_CLASSES),dtype=np.int64); losses=[]; predictions=[]
    for images,targets in loader:
        images=images.to(device,non_blocking=True); targets=targets.to(device,non_blocking=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=forward_center(encoder,head,images,device)
        losses.append(float(F.cross_entropy(logits.float(),targets,ignore_index=255)))
        confusion += batch_confusion(logits,targets)
        if save_dir is not None: predictions.extend(logits.argmax(1).cpu().numpy())
    metrics=metrics_from_confusion(confusion); metrics["pixel_cross_entropy"]=float(np.mean(losses))
    if save_dir is not None:
        save_dir.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(save_dir/"test_predictions.npz",predictions=np.stack(predictions))
    return metrics


def mean_sd(values):
    return {"mean":float(np.mean(values)),"sd_sample":float(np.std(values,ddof=1)),"fold_values":[float(v) for v in values]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=31415)
    parser.add_argument("--epochs",type=int,default=5)
    parser.add_argument("--batch-size",type=int,default=2)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--lr",type=float,default=3e-4)
    args=parser.parse_args()
    if not torch.cuda.is_available(): raise SystemExit("CUDA is unavailable; no training was started.")
    check_gpu(); args.output=args.output.resolve(); args.output.mkdir(parents=True,exist_ok=False)
    code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    device=torch.device("cuda"); fold_results=[]
    for fold_index,fold in enumerate(FOLDS):
        fold_out=args.output/fold; fold_out.mkdir()
        paths=split_paths(fold); train_rows,val_rows,test_rows=(read_rows(p) for p in paths)
        split_info=assert_split_integrity(fold,train_rows,val_rows,test_rows)
        for src,name in zip(paths,("train_manifest.csv","validation_manifest.csv","test_manifest.csv")):
            (fold_out/name).write_bytes(src.read_bytes())
        seed=args.seed+fold_index; seed_everything(seed)
        counts,weights=class_pixel_weights(train_rows); weights=torch.tensor(weights,dtype=torch.float32,device=device)
        protocol={
            "model_id":MODEL_ID,"model_revision":MODEL_REVISION,
            "encoder_frozen":True,"trained_component":"new seven-class convolutional pixel head",
            "input_context_pixels":CONTEXT_SIZE,"scored_target_pixels":TARGET_SIZE,
            "context_padding":"reflection at tile boundaries",
            "scored_region":"central 512x512 only; same masks and pixels as prior benchmark",
            "fold":fold,"test_sites":list(FOLDS[fold]),"validation_fold":VAL_FOLD[fold],
            "validation_sites":list(FOLDS[VAL_FOLD[fold]]),"class_names":CLASS_NAMES,
            "ignored_mask_values":[254,255],"loss":"training-pixel square-root inverse-frequency weighted cross-entropy",
            "optimizer":"AdamW","learning_rate":args.lr,"epochs":args.epochs,
            "batch_size":args.batch_size,"seed":seed,"crop_counts":{"train":len(train_rows),"validation":len(val_rows),"test":len(test_rows)},
            "split_integrity":split_info,"source_manifests":{"train":str(paths[0]),"validation":str(paths[1]),"test":str(paths[2])},
            "source_manifest_sha256":{p.name:sha256(p) for p in paths},"code_sha256":code_hash,
            "comparison":"Only RGB input context expands from 512 to 1024; held-out scoring pixels are unchanged.",
        }
        (fold_out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
        print(f"{fold}: {len(train_rows)} train, {len(val_rows)} validation, {len(test_rows)} test; 1024 context.",flush=True)
        train_loader=DataLoader(ContextCropDataset(train_rows),batch_size=args.batch_size,shuffle=True,num_workers=args.workers,pin_memory=True)
        val_loader=DataLoader(ContextCropDataset(val_rows),batch_size=args.batch_size,shuffle=False,num_workers=args.workers,pin_memory=True)
        test_loader=DataLoader(ContextCropDataset(test_rows),batch_size=args.batch_size,shuffle=False,num_workers=args.workers,pin_memory=True)
        encoder=AutoModel.from_pretrained(MODEL_ID,revision=MODEL_REVISION).to(device).eval()
        for p in encoder.parameters(): p.requires_grad_(False)
        head=SegmentationHead(int(encoder.config.hidden_size)).to(device)
        optimizer=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=1e-4)
        best_score=-1.;best_epoch=0;history=[];started=time.time()
        for epoch in range(1,args.epochs+1):
            loss=train_epoch(encoder,head,train_loader,optimizer,device,weights)
            val=evaluate(encoder,head,val_loader,device)
            history.append({"epoch":epoch,"train_loss":loss,"validation":val})
            print(json.dumps({"fold":fold,"epoch":epoch,"train_loss":loss,"val_species_macro_f1":val["macro_f1_species"]}),flush=True)
            if val["macro_f1_species"]>best_score:
                best_score,best_epoch=val["macro_f1_species"],epoch
                torch.save({"model_id":MODEL_ID,"model_revision":MODEL_REVISION,"head_state_dict":head.state_dict(),
                            "class_names":CLASS_NAMES,"best_epoch":epoch,"seed":seed,"protocol":protocol},fold_out/"best_model.pt")
        checkpoint=torch.load(fold_out/"best_model.pt",map_location=device,weights_only=False)
        head.load_state_dict(checkpoint["head_state_dict"])
        test=evaluate(encoder,head,test_loader,device,fold_out/"test_outputs")
        result={"fold":fold,"best_epoch":best_epoch,"best_validation_macro_f1_species":best_score,
                "train_pixel_counts":counts.tolist(),"train_pixel_loss_weights":weights.cpu().tolist(),
                "test_metrics":test,"elapsed_seconds":time.time()-started}
        (fold_out/"history.json").write_text(json.dumps(history,indent=2)+"\n")
        (fold_out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
        fold_results.append(result)
        print(json.dumps({"completed_fold":fold,"best_epoch":best_epoch,"test_species_macro_f1":test["macro_f1_species"],
                          "test_species_macro_iou":test["macro_iou_species"]},indent=2),flush=True)
        del encoder,head,optimizer,train_loader,val_loader,test_loader;torch.cuda.empty_cache()
    keys=("pixel_accuracy","macro_f1_species","macro_iou_species","macro_f1_all","macro_iou_all")
    aggregate={"fold_count":len(fold_results),"test_crop_count":sum(len(read_rows(args.output/r["fold"]/"test_manifest.csv")) for r in fold_results),
               "fold_metrics":{k:mean_sd([r["test_metrics"][k] for r in fold_results]) for k in keys},"per_class":{}}
    for cid,name in enumerate(CLASS_NAMES):
        aggregate["per_class"][str(cid)]={"name":name}
        for metric in ("f1","iou","precision","recall"):
            vals=[r["test_metrics"]["per_class"][str(cid)][metric] or 0. for r in fold_results]
            aggregate["per_class"][str(cid)][metric]=mean_sd(vals)
    aggregate["protocol"]={"model_id":MODEL_ID,"model_revision":MODEL_REVISION,"encoder_frozen":True,
                            "context_px":CONTEXT_SIZE,"scored_px":TARGET_SIZE,
                            "same_splits_and_scored_pixels_as_512_baseline":True,"code_sha256":code_hash}
    (args.output/"aggregate_metrics.json").write_text(json.dumps(aggregate,indent=2)+"\n")
    with (args.output/"fold_summary.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["fold","test_crops","best_epoch","pixel_accuracy","species_macro_f1","species_macro_iou"])
        for r in fold_results:
            w.writerow([r["fold"],len(read_rows(args.output/r["fold"]/"test_manifest.csv")),r["best_epoch"],
                        r["test_metrics"]["pixel_accuracy"],r["test_metrics"]["macro_f1_species"],r["test_metrics"]["macro_iou_species"]])
    print(json.dumps({"output":str(args.output),"aggregate":aggregate["fold_metrics"]},indent=2),flush=True)


if __name__=="__main__": main()
