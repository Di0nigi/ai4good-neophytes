#!/usr/bin/env python3
'Secondary crop-label comparison using the same fixed five-fold test crops.'
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel
from train_seghead_cv3 import ROOT,CLASS_NAMES,N_CLASSES,CropMaskDataset,SegmentationHead,extract_patch_map,amp_context,read_rows
import benchmark_seghead_grouped_cv5 as bench
SOURCE_ROOT=ROOT/"results/plantnet_grouped_cv5_20261123"
MODEL_ID="PlantNet/simdinov2-vit-large-pn22m-in1k"
MODEL_REVISION="4b717825bfc1cfc56b0643500e8e960f6fdd8fb4"
BG_MAX_FG=0.02
BG_MIN_BG=0.90

def confusion(rows):
    cm=np.zeros((N_CLASSES,N_CLASSES),dtype=np.int64)
    for r in rows: cm[int(r["target_id"]),int(r["predicted_id"])]+=1
    return cm

def summarize(rows):
    cm=confusion(rows); tp=np.diag(cm).astype(float); support=cm.sum(1);pred=cm.sum(0)
    f1=np.divide(2*tp,support+pred,out=np.zeros_like(tp),where=support+pred>0)
    return {"accuracy":float(tp.sum()/max(cm.sum(),1)),
      "macro_f1_all":float(f1.mean()),"macro_f1_species":float(f1[1:].mean()),
      "per_class":{str(i):{"name":CLASS_NAMES[i],"support":int(support[i]),"f1":float(f1[i])} for i in range(N_CLASSES)},
      "confusion_matrix":cm.tolist()}

def mean_sd(v):
    return {"mean":float(np.mean(v)),"sd_sample":float(np.std(v,ddof=1)) if len(v)>1 else 0.0,"fold_values":[float(x) for x in v]}

def seg_class_from_pixel_counts(counts):
    valid=int(sum(counts)); bg=int(counts[0]); fg=int(sum(counts[1:]))
    if valid==0: return 0
    bg_fraction=bg/valid; fg_fraction=fg/valid
    if fg_fraction<=BG_MAX_FG and bg_fraction>=BG_MIN_BG: return 0
    # A categorical classifier must assign a label even when the dense mask is mixed.
    if fg==0: return 0
    return 1+int(np.argmax(counts[1:]))

def infer_fold(fold,runroot,device):
    fd=runroot/fold; test=read_rows(fd/"test_manifest.csv")
    ref_path=SOURCE_ROOT/fold/"finetune_tilebalanced_seed43_strictsplit/predictions.csv"
    reference=list(csv.DictReader(ref_path.open(newline="",encoding="utf-8")))
    if len(reference)!=len(test): raise ValueError(f"{fold}: prediction counts differ")
    for i,(a,b) in enumerate(zip(test,reference)):
        if a["image_path"]!=b["image_path"] or int(a["target_id"])!=int(b["target_id"]):
            raise ValueError(f"{fold}: ViT-B/test manifest mismatch at row {i}")
    ckpt=torch.load(fd/"best_model.pt",map_location=device,weights_only=False)
    backbone=AutoModel.from_pretrained(MODEL_ID,revision=MODEL_REVISION).to(device).eval()
    for p in backbone.parameters(): p.requires_grad_(False)
    head=SegmentationHead(int(backbone.config.hidden_size)).to(device)
    head.load_state_dict(ckpt["head_state_dict"]); head.eval()
    patch=int(backbone.config.patch_size);nreg=int(getattr(backbone.config,"num_register_tokens",0))
    loader=DataLoader(CropMaskDataset(test),batch_size=2,shuffle=False,num_workers=4,pin_memory=True)
    seg_rows=[];idx=0
    with torch.inference_mode():
        for images,masks in loader:
            images=images.to(device,non_blocking=True);masks=masks.to(device,non_blocking=True)
            with amp_context(device):
                feat=extract_patch_map(backbone,images,nreg,patch);logits=head(feat,masks.shape[-2:])
            pix=logits.argmax(1).cpu().numpy();gt=masks.cpu().numpy()
            for j in range(len(pix)):
                counts=np.bincount(pix[j][gt[j]!=255],minlength=N_CLASSES)
                seg_rows.append({"target_id":int(test[idx]["target_id"]),
                    "predicted_id":seg_class_from_pixel_counts(counts),
                    "pixel_counts":counts.tolist()})
                idx+=1
    del backbone,head,loader;torch.cuda.empty_cache()
    vit_rows=[{"target_id":int(r["target_id"]),"predicted_id":int(r["predicted_id"])} for r in reference]
    output=fd/"crop_level_predictions_rulematched.csv"
    with output.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["image_path","target_id","simdinov2_seghead_crop_label","vitb_tilebalanced_crop_label","simdinov2_correct","vitb_correct","simdinov2_pixel_counts"])
        for testrow,sr,vr in zip(test,seg_rows,vit_rows):
            w.writerow([testrow["image_path"],sr["target_id"],sr["predicted_id"],vr["predicted_id"],
                sr["predicted_id"]==sr["target_id"],vr["predicted_id"]==vr["target_id"],json.dumps(sr["pixel_counts"])])
    return {"fold":fold,"test_crops":len(test),"simdinov2_seghead_derived_crop_class":summarize(seg_rows),
        "vitb_tilebalanced_classifier":summarize(vit_rows),"predictions_csv":str(output)}

def pooled(rows):
    cm=confusion(rows);tp=np.diag(cm).astype(float);s=cm.sum(1);p=cm.sum(0)
    f1=np.divide(2*tp,s+p,out=np.zeros_like(tp),where=s+p>0)
    return {"accuracy":float(tp.sum()/max(cm.sum(),1)),"macro_f1_all":float(f1.mean()),
        "macro_f1_species":float(f1[1:].mean()),"confusion_matrix":cm.tolist()}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root",type=Path,default=ROOT/"results/simdinov2_seghead_grouped_cv5_20261207")
    args=ap.parse_args()
    if not torch.cuda.is_available():raise SystemExit("CUDA unavailable")
    device=torch.device("cuda")
    folds=[infer_fold(f,args.run_root,device) for f in bench.FOLDS]
    fields=("accuracy","macro_f1_all","macro_f1_species")
    agg={}
    for key in ("simdinov2_seghead_derived_crop_class","vitb_tilebalanced_classifier"):
        agg[key]={m:mean_sd([x[key][m] for x in folds]) for m in fields}
        agg[key]["per_class"]={}
        for cid,name in enumerate(CLASS_NAMES):
            vals=[x[key]["per_class"][str(cid)]["f1"] for x in folds]
            agg[key]["per_class"][str(cid)]={"name":name,"f1":mean_sd(vals)}
    seg_pooled=[];vit_pooled=[]
    for fold in folds:
        p=Path(fold["predictions_csv"])
        with p.open(newline="",encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seg_pooled.append({"target_id":int(r["target_id"]),"predicted_id":int(r["simdinov2_seghead_crop_label"])})
                vit_pooled.append({"target_id":int(r["target_id"]),"predicted_id":int(r["vitb_tilebalanced_crop_label"])})
    output={"protocol":{
      "same_test_rows":"Verified row-by-row equality with saved ViT-B tile-balanced predictions in all five folds.",
      "crop_label_rule":"Predicted background when foreground <=2% and background >=90%; otherwise choose the dominant predicted foreground species.",
      "purpose":"Secondary comparable one-label-per-crop metric; pixel-level metrics remain the primary segmentation results.",
      "folds":5,"test_crops":sum(x["test_crops"] for x in folds),"encoder_revision":MODEL_REVISION,
      "warning":"This projection discards mask geometry; it is only for a like-for-like crop-classification view."},
      "folds":folds,"mean_sd_across_folds":agg,
      "pooled_crop_metrics":{"simdinov2_seghead_derived_crop_class":pooled(seg_pooled),
                             "vitb_tilebalanced_classifier":pooled(vit_pooled)}}
    dst=args.run_root/"crop_level_comparison_rulematched.json"
    dst.write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps({"saved":str(dst),"test_crops":output["protocol"]["test_crops"],
      "mean_sd":{k:{m:v for m,v in d.items() if m!="per_class"} for k,d in agg.items()},
      "per_class_mean_f1":{k:{x["name"]:x["f1"]["mean"] for x in d["per_class"].values()} for k,d in agg.items()}},indent=2),flush=True)

if __name__=="__main__":main()

