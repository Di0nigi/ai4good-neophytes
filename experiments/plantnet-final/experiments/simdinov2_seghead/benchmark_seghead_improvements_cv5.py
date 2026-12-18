#!/usr/bin/env python3
'Controlled five-fold SimDINOv2 segmentation improvement experiments.'
from __future__ import annotations
import argparse, hashlib, json, random, shutil, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel

import train_seghead_cv3 as seg
import benchmark_seghead_grouped_cv5 as cv

MODEL_REVISION="4b717825bfc1cfc56b0643500e8e960f6fdd8fb4"
PLANTNET_MEAN=torch.tensor([0.442,0.469,0.326]).view(3,1,1)
PLANTNET_STD=torch.tensor([0.235,0.221,0.232]).view(3,1,1)
METHODS={
  "plantnetnorm_frozen":{
    "kind":"frozen_ce","label":"Official Pl@ntNet RGB stats; frozen encoder; weighted CE",
    "encoder_lr":None,"head_lr":3e-4,
  },
  "plantnetnorm_last4ft":{
    "kind":"last4_ce","label":"Official Pl@ntNet RGB stats; tune final 4 blocks + LayerNorm; weighted CE",
    "encoder_lr":1e-5,"head_lr":3e-4,
  },
  "plantnetnorm_cedice":{
    "kind":"frozen_cedice","label":"Official Pl@ntNet RGB stats; frozen encoder; 0.5 weighted CE + 0.5 species Dice",
    "encoder_lr":None,"head_lr":3e-4,
  },
}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def train_epoch_last4(backbone,head,loader,optimizer,device,weights,nreg,patch):
    backbone.eval();head.train();losses=[]
    for images,targets in loader:
        images=images.to(device,non_blocking=True);targets=targets.to(device,non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # Gradients pass through the final four encoder blocks and the pixel head.
        with seg.amp_context(device):
            features=seg.extract_patch_map(backbone,images,nreg,patch)
            logits=head(features,targets.shape[-2:])
        loss=F.cross_entropy(logits.float(),targets,weight=weights,ignore_index=255)
        loss.backward();optimizer.step();losses.append(float(loss.detach()))
    return float(np.mean(losses))


def train_epoch_cedice(backbone,head,loader,optimizer,device,weights,nreg,patch):
    backbone.eval();head.train();losses=[]
    for images,targets in loader:
        images=images.to(device,non_blocking=True);targets=targets.to(device,non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad(),seg.amp_context(device):
            features=seg.extract_patch_map(backbone,images,nreg,patch)
        with seg.amp_context(device):
            logits=head(features,targets.shape[-2:])
        logits=logits.float()
        ce=F.cross_entropy(logits,targets,weight=weights,ignore_index=255)
        probs=torch.softmax(logits,dim=1)
        valid=(targets!=255)
        species_dice=[]
        for class_id in range(1,seg.N_CLASSES):
            predicted=probs[:,class_id]*valid
            truth=(targets==class_id).float()
            intersection=(predicted*truth).sum()
            denominator=predicted.sum()+truth.sum()
            species_dice.append((2*intersection+1.0)/(denominator+1.0))
        dice_loss=1.0-torch.stack(species_dice).mean()
        loss=0.5*ce+0.5*dice_loss
        loss.backward();optimizer.step();losses.append(float(loss.detach()))
    return float(np.mean(losses))


def train_epoch_method(method,backbone,head,loader,optimizer,device,weights,nreg,patch):
    if method=="last4_ce":
        return train_epoch_last4(backbone,head,loader,optimizer,device,weights,nreg,patch)
    if method=="frozen_cedice":
        return train_epoch_cedice(backbone,head,loader,optimizer,device,weights,nreg,patch)
    return seg.train_epoch(backbone,head,loader,optimizer,device,weights,nreg,patch)


def enabled_encoder_names(backbone,kind):
    for p in backbone.parameters(): p.requires_grad_(False)
    if kind!="last4_ce": return set()
    trainable=set()
    for block in backbone.encoder.layer[-4:]:
        for name,p in block.named_parameters():
            p.requires_grad_(True)
    for p in backbone.layernorm.parameters(): p.requires_grad_(True)
    for name,p in backbone.named_parameters():
        if p.requires_grad: trainable.add(name)
    return trainable


def load_manifest_files(fold,fold_out):
    src_paths=cv.split_paths(fold)
    for p in src_paths:
        if not p.is_file(): raise FileNotFoundError(p)
    train_rows,val_rows,test_rows=(cv.read_rows(p) for p in src_paths)
    info=cv.assert_split_integrity(fold,train_rows,val_rows,test_rows)
    for source,name in zip(src_paths,("train_manifest.csv","validation_manifest.csv","test_manifest.csv")):
        shutil.copy2(source,fold_out/name)
    if any(set(int(r["target_id"]) for r in rows)!=set(range(seg.N_CLASSES))
           for rows in (train_rows,val_rows,test_rows)):
        raise ValueError(f"{fold}: missing crop class in manifest")
    return src_paths,train_rows,val_rows,test_rows,info


def run_method(method_key,config,out_root,args,script_hash,helper_hash,device):
    method_root=out_root/method_key
    method_root.mkdir(parents=True,exist_ok=False)
    fold_results=[]
    for fold_index,fold in enumerate(cv.FOLDS):
        fold_out=method_root/fold
        fold_out.mkdir()
        src_paths,train_rows,val_rows,test_rows,split_info=load_manifest_files(fold,fold_out)
        fold_seed=args.seed+fold_index
        random.seed(fold_seed);np.random.seed(fold_seed);torch.manual_seed(fold_seed)
        protocol={
            "method":method_key,"description":config["label"],
            "model_id":seg.MODEL_ID,"model_revision":MODEL_REVISION,
            "normalization":{"mean":[0.442,0.469,0.326],"std":[0.235,0.221,0.232]},
            "encoder_trainable":config["kind"]=="last4_ce",
            "trainable_encoder_layers":"blocks 20-23 and final LayerNorm" if config["kind"]=="last4_ce" else "none",
            "head":"same two 3x3 convolution blocks + seven-class 1x1 output as frozen baseline",
            "loss":"0.5 weighted cross-entropy + 0.5 soft Dice over species" if config["kind"]=="frozen_cedice" else "weighted cross-entropy",
            "input":"same 512x512 crops, same RGB bands, no resize",
            "source_manifests":{name:str(path) for name,path in zip(("train","validation","test"),src_paths)},
            "source_manifest_sha256":{path.name:sha256(path) for path in src_paths},
            "copied_manifest_sha256":{name:sha256(fold_out/name) for name in ("train_manifest.csv","validation_manifest.csv","test_manifest.csv")},
            "crop_counts":{"train":len(train_rows),"validation":len(val_rows),"test":len(test_rows)},
            "split_integrity":split_info,"seed":fold_seed,"epochs":args.epochs,"batch_size":args.batch_size,
            "head_lr":config["head_lr"],"encoder_lr":config["encoder_lr"],
            "selection":"best validation macro-F1 over six species; evaluate fixed test after selection",
            "code_sha256":script_hash,"helper_sha256":helper_hash,
        }
        (fold_out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
        print(json.dumps({"method":method_key,"fold":fold,"train":len(train_rows),"val":len(val_rows),
                          "test":len(test_rows),"trainable_encoder":protocol["encoder_trainable"]}),flush=True)

        backbone=AutoModel.from_pretrained(seg.MODEL_ID,revision=MODEL_REVISION).to(device).eval()
        trainable_names=enabled_encoder_names(backbone,config["kind"])
        head=seg.SegmentationHead(int(backbone.config.hidden_size)).to(device)
        patch=int(backbone.config.patch_size);nreg=int(getattr(backbone.config,"num_register_tokens",0))
        pixel_counts,pixel_weights=cv.class_pixel_weights(train_rows)
        weights=torch.tensor(pixel_weights,dtype=torch.float32,device=device)
        opts={"num_workers":args.workers,"pin_memory":True}
        train_loader=DataLoader(seg.CropMaskDataset(train_rows),batch_size=args.batch_size,shuffle=True,**opts)
        val_loader=DataLoader(seg.CropMaskDataset(val_rows),batch_size=args.batch_size,shuffle=False,**opts)
        test_loader=DataLoader(seg.CropMaskDataset(test_rows),batch_size=args.batch_size,shuffle=False,**opts)
        groups=[{"params":head.parameters(),"lr":config["head_lr"],"weight_decay":1e-4}]
        if trainable_names:
            enc_params=[p for p in backbone.parameters() if p.requires_grad]
            groups.append({"params":enc_params,"lr":config["encoder_lr"],"weight_decay":1e-4})
        optimizer=torch.optim.AdamW(groups)
        history=[];best_score=-1.;best_epoch=0;start=time.time()
        for epoch in range(1,args.epochs+1):
            tr=train_epoch_method(config["kind"],backbone,head,train_loader,optimizer,device,weights,nreg,patch)
            vm=seg.evaluate(backbone,head,val_loader,device,nreg,patch)
            history.append({"epoch":epoch,"train_loss":tr,"validation":vm})
            print(json.dumps({"method":method_key,"fold":fold,"epoch":epoch,"train_loss":tr,
                "val_species_macro_f1":vm["macro_f1_species"],"val_species_macro_iou":vm["macro_iou_species"]}),flush=True)
            if vm["macro_f1_species"]>best_score:
                best_score=vm["macro_f1_species"];best_epoch=epoch
                state=backbone.state_dict()
                tuned={name:state[name].detach().cpu() for name in trainable_names}
                torch.save({"model_id":seg.MODEL_ID,"model_revision":MODEL_REVISION,
                    "encoder_trainable":bool(trainable_names),"encoder_trainable_state_dict":tuned,
                    "trainable_encoder_parameter_names":sorted(trainable_names),
                    "head_state_dict":head.state_dict(),"class_names":seg.CLASS_NAMES,
                    "patch_size":patch,"num_register_tokens":nreg,"best_epoch":epoch,
                    "seed":fold_seed,"protocol":protocol},fold_out/"best_model.pt")
        ckpt=torch.load(fold_out/"best_model.pt",map_location=device,weights_only=False)
        head.load_state_dict(ckpt["head_state_dict"])
        if ckpt["encoder_trainable_state_dict"]:
            backbone.load_state_dict(ckpt["encoder_trainable_state_dict"],strict=False)
        test_metrics=seg.evaluate(backbone,head,test_loader,device,nreg,patch,fold_out/"test_examples")
        elapsed=time.time()-start
        result={"method":method_key,"fold":fold,"best_epoch":best_epoch,
                "best_validation_species_macro_f1":best_score,
                "train_pixel_counts":pixel_counts.tolist(),"train_pixel_weights":pixel_weights.tolist(),
                "test_metrics":test_metrics,"elapsed_seconds":elapsed}
        (fold_out/"history.json").write_text(json.dumps(history,indent=2)+"\n")
        (fold_out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
        fold_results.append(result)
        print(json.dumps({"method":method_key,"completed_fold":fold,"best_epoch":best_epoch,
             "test_macro_f1_species":test_metrics["macro_f1_species"],
             "test_macro_iou_species":test_metrics["macro_iou_species"],"seconds":elapsed},indent=2),flush=True)
        del backbone,head,optimizer,train_loader,val_loader,test_loader
        torch.cuda.empty_cache()
    keys=("pixel_accuracy","macro_f1_species","macro_iou_species","macro_f1_all","macro_iou_all")
    agg={"method":method_key,"description":config["label"],"fold_count":len(fold_results),
         "test_crop_count":sum(len(cv.read_rows(method_root/f/"test_manifest.csv")) for f in cv.FOLDS),
         "fold_metrics":{k:cv.mean_sd([r["test_metrics"][k] for r in fold_results]) for k in keys},
         "per_class":{},"folds":fold_results,
         "protocol":{"same_saved_CV5_manifests":True,"model_revision":MODEL_REVISION,
             "test_counts_by_fold":{f:len(cv.read_rows(method_root/f/"test_manifest.csv")) for f in cv.FOLDS},
             "script_sha256":script_hash,"helper_sha256":helper_hash}}
    for cid,name in enumerate(seg.CLASS_NAMES):
        agg["per_class"][str(cid)]={"name":name}
        for m in ("f1","iou"):
            agg["per_class"][str(cid)][m]=cv.mean_sd([r["test_metrics"]["per_class"][str(cid)][m] for r in fold_results])
    (method_root/"aggregate_metrics.json").write_text(json.dumps(agg,indent=2)+"\n")
    with (method_root/"fold_summary.csv").open("w",newline="",encoding="utf-8") as f:
        import csv
        w=csv.writer(f);w.writerow(["fold","test_crops","best_epoch","pixel_accuracy","species_macro_f1","species_macro_iou"])
        for r in fold_results:
            w.writerow([r["fold"],len(cv.read_rows(method_root/r["fold"]/"test_manifest.csv")),r["best_epoch"],
                r["test_metrics"]["pixel_accuracy"],r["test_metrics"]["macro_f1_species"],r["test_metrics"]["macro_iou_species"]])
    return agg


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-root",type=Path,default=seg.ROOT/"results/simdinov2_seghead_improvements_cv5_20261208")
    ap.add_argument("--seed",type=int,default=31415);ap.add_argument("--epochs",type=int,default=5)
    ap.add_argument("--batch-size",type=int,default=2);ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    if not torch.cuda.is_available():raise SystemExit("CUDA unavailable")
    used=cv.check_gpu()
    if args.output_root.exists():raise SystemExit(f"Output exists; refusing to overwrite: {args.output_root}")
    args.output_root.mkdir(parents=True)
    seg.MEAN=PLANTNET_MEAN;seg.STD=PLANTNET_STD
    script_hash=sha256(Path(__file__));helper_hash=sha256(Path(seg.__file__))
    print(json.dumps({"output_root":str(args.output_root),"gpu_memory_before_start_mib":used,
       "normalization_mean":PLANTNET_MEAN.flatten().tolist(),"normalization_std":PLANTNET_STD.flatten().tolist(),
       "model_revision":MODEL_REVISION,"script_sha256":script_hash,"helper_sha256":helper_hash},indent=2),flush=True)
    summaries=[]
    for key,config in METHODS.items():
        summaries.append(run_method(key,config,args.output_root,args,script_hash,helper_hash,torch.device("cuda")))
    # Include original frozen/ImageNet-normalized benchmark for context.
    old=json.loads((seg.ROOT/"results/simdinov2_seghead_grouped_cv5_20261207/aggregate_metrics.json").read_text())
    comparison={"methods":{x["method"]:{"description":x["description"],"fold_metrics":x["fold_metrics"],
       "per_class":x["per_class"]} for x in summaries},
       "previous_frozen_imagenet_norm":{"description":"Previous benchmark: frozen encoder, same head/loss/splits, ImageNet normalization",
       "fold_metrics":old["fold_metrics"],"per_class":old["per_class"]},
       "protocol":{"all_new_methods_use_exact_same_saved_manifests":True,
       "test_crops_by_fold":{"cv1":105,"cv2":98,"cv3":42,"cv4":63,"cv5":49},
       "site_and_tile_disjointness_rechecked":True,"model_revision":MODEL_REVISION}}
    comparison_path=args.output_root/"method_comparison.json"
    comparison_path.write_text(json.dumps(comparison,indent=2)+"\n")
    print(json.dumps({"comparison_file":str(comparison_path),
       "species_macro_f1":{k:v["fold_metrics"]["macro_f1_species"] for k,v in comparison["methods"].items()} |
          {"previous_frozen_imagenet_norm":old["fold_metrics"]["macro_f1_species"]},
       "species_macro_iou":{k:v["fold_metrics"]["macro_iou_species"] for k,v in comparison["methods"].items()} |
          {"previous_frozen_imagenet_norm":old["fold_metrics"]["macro_iou_species"]}},indent=2),flush=True)

if __name__=="__main__":main()

