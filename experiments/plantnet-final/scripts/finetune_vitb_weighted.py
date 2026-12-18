#!/usr/bin/env python3
'Fine-tune the PlantNet ViT-B classifier on annotated Neophytes crops.'
import argparse, csv, json, random, sys, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from PIL import Image
import timm
from timm.data import create_transform, resolve_data_config

ROOT = Path('/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment')
EVAL_SCRIPT = ROOT / 'scripts' / 'evaluate_pretrained_vitb.py'
sys.path.insert(0, str(ROOT / 'scripts'))
import evaluate_pretrained_vitb as ev

CV3 = {'Basel_2', 'Waltenschwil_1', 'Dornach_1', 'Rivera_1'}
VALID_SITES = {'Chamoson_1', 'Ardon_2', 'Basel_4', 'Rueti_1'}  # CV5
CLASS_NAMES = [ev.CLASS_NAMES[i] for i in range(7)]
MODEL_ID = ev.MODEL_ID

def site_matches(block, site):
    return block == site or block.startswith(site + '_')

def collect(split_dirs, args, max_per_class, seed):
    rng = random.Random(seed)
    by_class = {i: [] for i in range(7)}
    label_args = SimpleNamespace(min_species_pixel_fraction=0.02, min_dominant_foreground_fraction=0.80, max_foreground_fraction_for_background=0.02, min_background_fraction=0.90)
    n_pairs = 0
    for split_dir in sorted(split_dirs):
        try:
            pairs = ev.list_pairs(split_dir)
        except (FileNotFoundError, RuntimeError) as exc:
            print(f'Skipping {split_dir}: {exc}', flush=True); continue
        for image_path, mask_path in pairs:
            n_pairs += 1
            if n_pairs == 1 or n_pairs % 10 == 0:
               print("Crop scan: reading mask", n_pairs, Path(mask_path).name, flush=True)
            mask = ev.load_mask(mask_path)
            h, w = mask.shape
            for y0, x0, y1, x1 in ev.windows(h, w, 512):
                if y1-y0 != 512 or x1-x0 != 512: continue
                label, _ = ev.crop_target(mask[y0:y1, x0:x1], label_args)
                if label is not None:
                    by_class[label].append((str(image_path), str(mask_path), y0, x0, y1, x1, label, str(split_dir)))
    selected=[]
    for cls, rows in by_class.items():
        rng.shuffle(rows)
        selected.extend(rows[:max_per_class])
        print(f'{CLASS_NAMES[cls]}: {min(len(rows),max_per_class)} selected from {len(rows)} candidates', flush=True)
    rng.shuffle(selected)
    print(f'{len(split_dirs)} site partitions, {n_pairs} image/mask pairs, {len(selected)} crops total', flush=True)
    return selected

class CropDataset(Dataset):
    def __init__(self, rows, transform, train=False): self.rows,self.transform,self.train=rows,transform,train
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        image, _, y0,x0,y1,x1,label,_ = self.rows[i]
        arr=ev.load_rgb_crop(Path(image),y0,x0,y1,x1)
        if self.train and random.random()<0.5: arr=np.ascontiguousarray(arr[:,::-1])
        if self.train and random.random()<0.5: arr=np.ascontiguousarray(arr[::-1])
        return self.transform(Image.fromarray(arr)), int(label)

def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,y in loader:
            pred=model(x.to(device)).argmax(1).cpu().numpy(); ys.extend(y.numpy()); ps.extend(pred)
    return ys,ps

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',type=Path,default=Path('/zfs/ai4good/datasets/Neophytes'))
    p.add_argument('--output',type=Path,default=Path('results/vitb_finetune_cv3_seed42_20261119'))
    p.add_argument('--eval-manifest',type=Path,default=Path('results/plantnet_cv3_balanced_max10_seed42_vitb_20261119_gpu/selected_crops.csv'))
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--epochs',type=int,default=5); p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--max-per-class',type=int,default=400); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=2e-5); p.add_argument('--num-workers',type=int,default=4); p.add_argument("--class-weight-power",type=float,default=0.5)
    p.add_argument("--rtyphina-weight-multiplier", type=float, default=1.0, help="Extra loss multiplier for class 2 (R. typhina); 1.0 keeps existing behavior")
    a=p.parse_args(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    device=torch.device(a.device); a.output.mkdir(parents=True,exist_ok=False)
    splits=sorted(a.data_root.glob('*/*/train'))
    if not splits: raise RuntimeError(f'No */*/train partitions found under {a.data_root}')
    train_dirs=[d for d in splits if not any(site_matches(d.parent.name,s) for s in CV3|VALID_SITES)]
    val_dirs=[d for d in splits if any(site_matches(d.parent.name,s) for s in VALID_SITES)]
    if not train_dirs or not val_dirs: raise RuntimeError(f'Empty train/validation split: train={len(train_dirs)}, val={len(val_dirs)}')
    print(f'Training partitions: {len(train_dirs)}; validation partitions: {len(val_dirs)}; held-out partitions excluded: {sum(any(site_matches(d.parent.name,s) for s in CV3) for d in splits)}',flush=True)
    train_rows = collect(train_dirs, a, a.max_per_class, a.seed)
    val_rows = collect(val_dirs, a, a.max_per_class, a.seed + 1)
    test_rows = []
    with open(a.eval_manifest, newline="") as f:
        for r in csv.DictReader(f):
            test_rows.append((r["image_path"], r["mask_path"], int(r["y0"]), int(r["x0"]),
                              int(r["y1"]), int(r["x1"]), int(r["target_id"]), r["site_split"]))

    all_group_sites = set(globals().get("ALL_SITE_GROUPS", set(CV3) | set(VALID_SITES)))
    def group_for_dir(path):
        block = Path(path).parent.name
        return next((site for site in all_group_sites if site_matches(block, site)), block)
    def manifest_dir(row):
        path = Path(row[7])
        return (path if path.is_absolute() else a.data_root / path).resolve()
    train_images = {str(Path(r[0]).resolve()) for r in train_rows}
    val_images = {str(Path(r[0]).resolve()) for r in val_rows}
    test_images = {str(Path(r[0]).resolve()) for r in test_rows}
    train_groups = {group_for_dir(d) for d in train_dirs}
    val_groups = {group_for_dir(d) for d in val_dirs}
    test_groups = set(CV3)
    tile_overlap = {
        "train_test": len(train_images & test_images),
        "validation_test": len(val_images & test_images),
        "train_validation": len(train_images & val_images),
    }
    group_overlap = {
        "train_test": sorted(train_groups & test_groups),
        "validation_test": sorted(val_groups & test_groups),
        "train_validation": sorted(train_groups & val_groups),
    }
    if any(tile_overlap.values()) or any(group_overlap.values()):
        raise RuntimeError(f"Split leakage detected; refusing to train: tiles={tile_overlap}, sites={group_overlap}")
    split_audit = {
        "held_out_sites": sorted(test_groups),
        "validation_sites": sorted(val_groups),
        "training_sites": sorted(train_groups),
        "train_crops": len(train_rows), "validation_crops": len(val_rows), "test_crops": len(test_rows),
        "train_source_tiles": len(train_images), "validation_source_tiles": len(val_images),
        "test_source_tiles": len(test_images), "tile_overlap": tile_overlap,
        "site_group_overlap": group_overlap,
    }
    (a.output / "split_audit.json").write_text(json.dumps(split_audit, indent=2) + "\n")
    print(json.dumps({"split_audit": split_audit}, indent=2), flush=True)
    with open(a.output / "crop_manifest_train.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "mask_path", "y0", "x0", "y1", "x1", "target_id", "site_split"])
        w.writerows(train_rows)
    with open(a.output / "crop_manifest_val.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "mask_path", "y0", "x0", "y1", "x1", "target_id", "site_split"])
        w.writerows(val_rows)
    if len(train_rows)<70 or len(val_rows)<14: raise RuntimeError('Too few labeled crops; inspect counts above before training')
    with open(a.output/'crop_manifest_train.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['image_path','mask_path','y0','x0','y1','x1','target_id','site_split']); w.writerows(train_rows)
    with open(a.output/'crop_manifest_val.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['image_path','mask_path','y0','x0','y1','x1','target_id','site_split']); w.writerows(val_rows)
    print("START_MODEL_LOAD", flush=True)
    model=timm.create_model(f'hf-hub:{MODEL_ID}',pretrained=True,num_classes=7).to(device)
    transform=create_transform(**resolve_data_config(model.pretrained_cfg,model=model))
    tr=DataLoader(CropDataset(train_rows,transform,True),batch_size=a.batch_size,shuffle=True,num_workers=a.num_workers,pin_memory=(device.type=='cuda'))
    va=DataLoader(CropDataset(val_rows,transform),batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers,pin_memory=(device.type=='cuda'))
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.05); counts=np.bincount([int(row[6]) for row in train_rows],minlength=7); cw=np.power(np.maximum(counts,1),-a.class_weight_power); cw=cw/cw.mean(); cw[2] *= a.rtyphina_weight_multiplier; cw=cw/cw.mean(); loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(cw,dtype=torch.float32,device=device))
    best=-1; history=[]; start=time.time()
    for epoch in range(1,a.epochs+1):
        model.train(); total=0.; correct=0; seen=0
        for x,y in tr:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True); logits=model(x); loss=loss_fn(logits,y); loss.backward(); opt.step()
            total += loss.item()*len(y); correct += (logits.argmax(1)==y).sum().item(); seen+=len(y)
        vy,vp=evaluate(model,va,device); vf=f1_score(vy,vp,average='macro',labels=list(range(7)),zero_division=0); va_acc=accuracy_score(vy,vp)
        record={'epoch':epoch,'train_loss':total/seen,'train_accuracy':correct/seen,'val_accuracy':va_acc,'val_macro_f1':vf}
        history.append(record); print(json.dumps(record),flush=True)
        if vf>best:
            best=vf; torch.save({'model_state_dict':model.state_dict(),'model_id':MODEL_ID,'class_names':CLASS_NAMES,'epoch':epoch,'val_macro_f1':vf,'seed':a.seed},a.output/'best_model.pt')
    with open(a.output/'epoch_metrics.json','w') as f: json.dump(history,f,indent=2)
    # Final CV3 evaluation only after model selection; same fixed crops as pretrained run.
    model.load_state_dict(torch.load(a.output/'best_model.pt',map_location=device,weights_only=False)['model_state_dict'])
    te=DataLoader(CropDataset(test_rows,transform),batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers)
    ty,tpred=evaluate(model,te,device)
    result={'n_crops':len(ty),'accuracy':accuracy_score(ty,tpred),'macro_f1':f1_score(ty,tpred,average='macro',labels=list(range(7)),zero_division=0),'class_names':CLASS_NAMES,'classification_report':classification_report(ty,tpred,labels=list(range(7)),target_names=CLASS_NAMES,zero_division=0,output_dict=True),'confusion_matrix':confusion_matrix(ty,tpred,labels=list(range(7))).tolist(),'cv3_manifest':str(a.eval_manifest),'validation_best_macro_f1':best,'elapsed_seconds':time.time()-start,'note':'Crop-level classification diagnostic, not pixel segmentation.'}
    with open(a.output/'cv3_metrics.json','w') as f: json.dump(result,f,indent=2)
    with open(a.output/'cv3_predictions.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['image_path','target_id','predicted_id','correct']);w.writerows((r[0],y,p,y==p) for r,y,p in zip(test_rows,ty,tpred))
    print(json.dumps({'saved_to':str(a.output),'cv3_accuracy':result['accuracy'],'cv3_macro_f1':result['macro_f1'],'cv3_n':len(ty)},indent=2),flush=True)

if __name__=='__main__': main()
