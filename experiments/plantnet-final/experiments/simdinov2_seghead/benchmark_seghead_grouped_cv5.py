#!/usr/bin/env python3
'Five-fold site-held-out benchmark for PlantNet SimDINOv2 + a trained pixel head.'
from __future__ import annotations
import argparse, csv, hashlib, json, random, shutil, subprocess, time
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel

from train_seghead_cv3 import (
    ROOT, CLASS_NAMES, N_CLASSES, MODEL_ID, BASELINE as _UNUSED,
    CropMaskDataset, SegmentationHead, train_epoch, evaluate,
    metrics_from_confusion, file_sha256, read_rows,
)

DATA_ROOT = ROOT / "results/plantnet_grouped_cv5_20261123"
FOLDS = {
    "cv1": ("Arlesheim_1", "Dietikon_1", "Basel_3", "Aarau_1"),
    "cv2": ("Aarau_3", "Olten_1", "Aarau_2", "Ardon_3"),
    "cv3": ("Dornach_1", "Rivera_1", "Basel_2", "Waltenschwil_1"),
    "cv4": ("Sion_1", "Rivera_2", "Dornach_2", "Ardon_1"),
    "cv5": ("Chamoson_1", "Ardon_2", "Basel_4", "Rueti_1"),
}
VAL_FOLD = {"cv1":"cv2", "cv2":"cv3", "cv3":"cv4", "cv4":"cv5", "cv5":"cv1"}
MODEL_REVISION = "4b717825bfc1cfc56b0643500e8e960f6fdd8fb4"
TRAIN_METHOD = "finetune_weighted_sqrt_seed43_strictsplit"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def split_paths(fold: str):
    base = DATA_ROOT / fold / TRAIN_METHOD
    return (base/"crop_manifest_train.csv", base/"crop_manifest_val.csv",
            DATA_ROOT/fold/"pretrained_eval/crop_manifest.csv")


def group_site(image_path: str) -> str:
    plot = Path(image_path).parents[2].name
    candidates = sorted((s for sites in FOLDS.values() for s in sites), key=len, reverse=True)
    for site in candidates:
        if plot == site or plot.startswith(site + "_"):
            return site
    raise ValueError(f"Cannot map site group from {image_path}")


def assert_split_integrity(fold, train_rows, val_rows, test_rows):
    tile_sets = [{r["image_path"] for r in rows} for rows in (train_rows,val_rows,test_rows)]
    site_sets = [{group_site(p) for p in tiles} for tiles in tile_sets]
    if tile_sets[0]&tile_sets[1] or tile_sets[0]&tile_sets[2] or tile_sets[1]&tile_sets[2]:
        raise ValueError(f"{fold}: source tile overlap across splits")
    if site_sets[0]&site_sets[1] or site_sets[0]&site_sets[2] or site_sets[1]&site_sets[2]:
        raise ValueError(f"{fold}: site overlap across splits: {site_sets}")
    expected_test=set(FOLDS[fold]); expected_val=set(FOLDS[VAL_FOLD[fold]])
    if not site_sets[2] or not site_sets[2].issubset(expected_test):
        raise ValueError(f"{fold}: test sites do not match expected holdout: {site_sets[2]}")
    if not site_sets[1] or not site_sets[1].issubset(expected_val):
        raise ValueError(f"{fold}: validation sites do not match expected fold: {site_sets[1]}")
    if not site_sets[0].isdisjoint(expected_test|expected_val):
        raise ValueError(f"{fold}: training sites overlap held-out/validation sites")
    return {
        "tiles": [len(s) for s in tile_sets],
        "sites": [sorted(s) for s in site_sets],
        "test_fold_sites": sorted(expected_test),
        "validation_fold_sites": sorted(expected_val),
    }


def class_pixel_weights(rows):
    counts=np.zeros(N_CLASSES,dtype=np.int64)
    for row in rows:
        y0,x0,y1,x1=(int(row[k]) for k in ("y0","x0","y1","x1"))
        with rasterio.open(row["mask_path"]) as src:
            mask=src.read(1,window=((y0,y1),(x0,x1)))
        valid=mask<N_CLASSES
        counts += np.bincount(mask[valid].astype(np.int64),minlength=N_CLASSES)
    present=counts>0
    weights=np.zeros(N_CLASSES,dtype=np.float32)
    weights[present]=np.sqrt(counts[present].sum()/counts[present])
    weights[present]/=weights[present].mean()
    return counts,weights


def mean_sd(values):
    return {"mean":float(np.mean(values)),
            "sd_sample":float(np.std(values,ddof=1)) if len(values)>1 else 0.0,
            "fold_values":[float(x) for x in values]}


def check_gpu():
    used=subprocess.check_output(
        ["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True
    ).splitlines()[0].strip()
    pids=subprocess.check_output(
        ["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True
    ).strip()
    if int(used)>1024 or pids:
        raise SystemExit(f"GPU occupied ({used} MiB; PIDs {pids or 'none'}); refusing to start.")
    return int(used)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,
        default=ROOT/"results/simdinov2_seghead_grouped_cv5_20261207")
    ap.add_argument("--seed",type=int,default=31415)
    ap.add_argument("--epochs",type=int,default=5)
    ap.add_argument("--batch-size",type=int,default=2)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--lr",type=float,default=3e-4)
    args=ap.parse_args()
    if not torch.cuda.is_available(): raise SystemExit("CUDA is unavailable; benchmark not started.")
    gpu_mem=check_gpu()
    args.output.mkdir(parents=True,exist_ok=False)
    script_path=Path(__file__).resolve()
    code_hash=sha256(script_path)
    helper_path=script_path.with_name("train_seghead_cv3.py")
    helper_hash=sha256(helper_path)
    print(json.dumps({"output":str(args.output),"gpu_memory_before_start_mib":gpu_mem,
                      "code_sha256":code_hash,"helper_sha256":helper_hash,
                      "model_id":MODEL_ID,"model_revision":MODEL_REVISION},indent=2),flush=True)

    fold_results=[]
    for fold_index,fold in enumerate(FOLDS):
        fold_out=args.output/fold
        fold_out.mkdir(parents=True)
        paths=split_paths(fold)
        for p in paths:
            if not p.is_file(): raise FileNotFoundError(p)
        train_path,val_path,test_path=paths
        train_rows,val_rows,test_rows=(read_rows(p) for p in paths)
        split_info=assert_split_integrity(fold,train_rows,val_rows,test_rows)
        if any(set(int(r["target_id"]) for r in rows)!=set(range(N_CLASSES))
               for rows in (train_rows,val_rows,test_rows)):
            raise ValueError(f"{fold}: a saved split does not contain all seven crop labels")
        # Preserve byte-identical copies of the selected manifests beside outputs.
        for source,name in zip(paths,("train_manifest.csv","validation_manifest.csv","test_manifest.csv")):
            shutil.copy2(source,fold_out/name)
        fold_seed=args.seed+fold_index
        random.seed(fold_seed); np.random.seed(fold_seed); torch.manual_seed(fold_seed)
        protocol={
            "fold":fold,"test_fold_sites":list(FOLDS[fold]),
            "validation_fold":VAL_FOLD[fold],"validation_sites":list(FOLDS[VAL_FOLD[fold]]),
            "train_sites":[s for f,sites in FOLDS.items() if f not in (fold,VAL_FOLD[fold]) for s in sites],
            "model_id":MODEL_ID,"model_revision":MODEL_REVISION,
            "encoder_frozen":True,"trained_component":"new convolutional seven-class segmentation head",
            "input":"512x512 RGB crop, first three TIFF bands, ImageNet mean/std normalization; no spatial resize",
            "mask_ids":{str(i):n for i,n in enumerate(CLASS_NAMES)},"ignored_mask_values":[254,255],
            "source_manifests":{name:str(path) for name,path in zip(("train","validation","test"),paths)},
            "source_manifest_sha256":{path.name:sha256(path) for path in paths},
            "copied_manifest_sha256":{name:sha256(fold_out/name) for name in
                ("train_manifest.csv","validation_manifest.csv","test_manifest.csv")},
            "crop_counts":{"train":len(train_rows),"validation":len(val_rows),"test":len(test_rows)},
            "split_integrity":split_info,"seed":fold_seed,"epochs":args.epochs,
            "batch_size":args.batch_size,"learning_rate":args.lr,
            "selection":"best validation macro-F1 over six species; test evaluated once",
            "code_sha256":code_hash,"helper_code_sha256":helper_hash,
        }
        (fold_out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
        print(f"{fold}: {len(train_rows)} train, {len(val_rows)} val, {len(test_rows)} fixed test crops; loading encoder.",flush=True)

        device=torch.device("cuda")
        backbone=AutoModel.from_pretrained(MODEL_ID,revision=MODEL_REVISION).to(device).eval()
        for param in backbone.parameters(): param.requires_grad_(False)
        patch=int(backbone.config.patch_size)
        nreg=int(getattr(backbone.config,"num_register_tokens",0))
        head=SegmentationHead(int(backbone.config.hidden_size)).to(device)
        pixel_counts,weights=class_pixel_weights(train_rows)
        weight_tensor=torch.tensor(weights,dtype=torch.float32,device=device)
        loader_opts={"num_workers":args.workers,"pin_memory":True}
        train_loader=DataLoader(CropMaskDataset(train_rows),batch_size=args.batch_size,shuffle=True,**loader_opts)
        val_loader=DataLoader(CropMaskDataset(val_rows),batch_size=args.batch_size,shuffle=False,**loader_opts)
        test_loader=DataLoader(CropMaskDataset(test_rows),batch_size=args.batch_size,shuffle=False,**loader_opts)
        optimizer=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=1e-4)
        history=[];best_score=-1.;best_epoch=0;fold_start=time.time()
        for epoch in range(1,args.epochs+1):
            train_loss=train_epoch(backbone,head,train_loader,optimizer,device,weight_tensor,nreg,patch)
            val_metrics=evaluate(backbone,head,val_loader,device,nreg,patch)
            history.append({"epoch":epoch,"train_loss":train_loss,"validation":val_metrics})
            print(json.dumps({"fold":fold,"epoch":epoch,"train_loss":train_loss,
                "val_macro_f1_species":val_metrics["macro_f1_species"],
                "val_macro_iou_species":val_metrics["macro_iou_species"]}),flush=True)
            if val_metrics["macro_f1_species"]>best_score:
                best_score=val_metrics["macro_f1_species"];best_epoch=epoch
                torch.save({"model_id":MODEL_ID,"model_revision":MODEL_REVISION,
                    "encoder_frozen":True,"head_state_dict":head.state_dict(),
                    "class_names":CLASS_NAMES,"patch_size":patch,"num_register_tokens":nreg,
                    "best_epoch":epoch,"seed":fold_seed,"protocol":protocol},
                    fold_out/"best_model.pt")
        checkpoint=torch.load(fold_out/"best_model.pt",map_location=device,weights_only=False)
        head.load_state_dict(checkpoint["head_state_dict"])
        test_metrics=evaluate(backbone,head,test_loader,device,nreg,patch,fold_out/"test_examples")
        elapsed=time.time()-fold_start
        result={"fold":fold,"best_epoch":best_epoch,"best_validation_macro_f1_species":best_score,
                "train_pixel_counts":pixel_counts.tolist(),"train_pixel_loss_weights":weights.tolist(),
                "test_metrics":test_metrics,"elapsed_seconds":elapsed}
        (fold_out/"history.json").write_text(json.dumps(history,indent=2)+"\n")
        (fold_out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
        fold_results.append(result)
        print(json.dumps({"completed_fold":fold,"best_epoch":best_epoch,
            "test_macro_f1_species":test_metrics["macro_f1_species"],
            "test_macro_iou_species":test_metrics["macro_iou_species"],
            "seconds":elapsed},indent=2),flush=True)
        del backbone,head,optimizer,train_loader,val_loader,test_loader
        torch.cuda.empty_cache()

    # Unweighted mean and sample SD across the five held-out-site folds.
    keys=("pixel_accuracy","macro_f1_species","macro_iou_species","macro_f1_all","macro_iou_all")
    aggregate={"fold_count":len(fold_results),"test_crop_count":sum(len(read_rows(args.output/r["fold"]/"test_manifest.csv")) for r in fold_results),
               "fold_metrics":{key:mean_sd([r["test_metrics"][key] for r in fold_results]) for key in keys}}
    aggregate["per_class"]={}
    for cid,name in enumerate(CLASS_NAMES):
        aggregate["per_class"][str(cid)]={"name":name}
        for metric in ("f1","iou","precision","recall"):
            vals=[r["test_metrics"]["per_class"][str(cid)][metric] for r in fold_results]
            vals=[0.0 if v is None else v for v in vals]
            aggregate["per_class"][str(cid)][metric]=mean_sd(vals)
    pooled_cm=np.sum([np.asarray(r["test_metrics"]["confusion_matrix_true_rows_pred_columns"],dtype=np.int64)
                      for r in fold_results],axis=0)
    aggregate["pooled_pixels"]=metrics_from_confusion(pooled_cm)
    aggregate["protocol"]={
        "encoder":"frozen PlantNet SimDINOv2 ViT-L/16 at pinned revision "+MODEL_REVISION,
        "head":"trained convolutional seven-class pixel decoder",
        "folds":"five site-held-out folds; each saved test crop evaluated only in its held-out fold",
        "primary_summary":"unweighted mean and sample SD of fold-level species macro-F1 and species macro-IoU",
        "test_crop_count_by_fold":{r["fold"]:len(read_rows(args.output/r["fold"]/"test_manifest.csv")) for r in fold_results},
        "total_test_crops":sum(len(read_rows(args.output/r["fold"]/"test_manifest.csv")) for r in fold_results),
        "code_sha256":code_hash,"helper_code_sha256":helper_hash,
        "warning":"This final benchmark is the frozen-encoder/head-training setup; do not compare pixel metrics directly with the earlier crop-level classification metrics.",
    }
    (args.output/"aggregate_metrics.json").write_text(json.dumps(aggregate,indent=2)+"\n")
    with (args.output/"fold_summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["fold","test_crops","best_epoch","pixel_accuracy","species_macro_f1","species_macro_iou"])
        for r in fold_results:
            w.writerow([r["fold"],len(read_rows(args.output/r["fold"]/"test_manifest.csv")),
                r["best_epoch"],r["test_metrics"]["pixel_accuracy"],
                r["test_metrics"]["macro_f1_species"],r["test_metrics"]["macro_iou_species"]])
    print(json.dumps({"output":str(args.output),"aggregate":aggregate["fold_metrics"],
        "per_class_f1":{v["name"]:v["f1"]["mean"] for v in aggregate["per_class"].values()},
        "test_crops":aggregate["protocol"]["test_crop_count_by_fold"]},indent=2),flush=True)


if __name__=="__main__":
    main()

