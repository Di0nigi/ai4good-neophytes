'Evaluate a one-label ViT-B hard gate on the fixed five-fold SegFormer test crops.'
from __future__ import annotations
import csv, json, hashlib, time, re
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import timm
from timm.data import create_transform, resolve_data_config

ROOT = Path(__file__).resolve().parents[2]
SEG_ROOT = ROOT / 'results/segformer_mitb2_context1024_cv5_20261208'
CLS_ROOT = ROOT / 'results/plantnet_grouped_cv5_20261123'
CLS_RUN = 'finetune_weighted_sqrt_seed43_strictsplit'
OUT_ROOT = ROOT / 'results/segformer_one_label_gate_cv5_20261209'
MODEL_NAME = 'vit_base_patch14_reg4_dinov2'
CLASS_NAMES = ['Background', 'B. davidii', 'R. typhina', 'R. japonica', 'B. orientalis', 'S. inaequidens', 'A. altissima']
IGNORE_IDS = {254, 255}
FOLDS = [f'cv{i}' for i in range(1, 6)]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

import sys
sys.path.insert(0, str(ROOT))
from experiments.segformer.benchmark_segformer_context_cv5 import ContextCropDataset
from experiments.segformer.benchmark_segformer_cv5 import make_model

def read_csv(path):
    with Path(path).open(newline='') as f: return list(csv.DictReader(f))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def crop_key(r): return tuple(str(r[k]).strip() for k in ('image_path','mask_path','y0','x0','y1','x1','target_id'))
def site_of(r): return re.sub(r'_[0-9]+$', '', Path(r['image_path']).parents[2].name)

class ClassifierCropDataset(Dataset):
    """Read the same 512x512 RGB crop coordinates used by the fixed test manifest."""
    def __init__(self, rows, transform): self.rows, self.transform = rows, transform
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r=self.rows[i]; y0,x0,y1,x1=(int(r[k]) for k in ('y0','x0','y1','x1'))
        with rasterio.open(r['image_path']) as src:
            a=src.read([1,2,3], window=Window(x0,y0,x1-x0,y1-y0))
        a=np.moveaxis(a,0,-1)
        if a.dtype != np.uint8:
            raise TypeError(f'Expected uint8 RGB source; got {a.dtype} at {r["image_path"]}')
        return self.transform(Image.fromarray(a, mode='RGB'))

def confusion(pred, target):
    valid=np.ones(target.shape,dtype=bool)
    for z in IGNORE_IDS: valid &= target != z
    t=target[valid].astype(np.int64); p=pred[valid].astype(np.int64)
    ok=(t>=0)&(t<7)&(p>=0)&(p<7); t=t[ok]; p=p[ok]
    return np.bincount(t*7+p,minlength=49).reshape(7,7)
def metrics(cm):
    tp=np.diag(cm).astype(float); support=cm.sum(1); predicted=cm.sum(0)
    precision=np.divide(tp,predicted,out=np.zeros(7),where=predicted>0)
    recall=np.divide(tp,support,out=np.zeros(7),where=support>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(7),where=(precision+recall)>0)
    iou=np.divide(tp,support+predicted-tp,out=np.zeros(7),where=(support+predicted-tp)>0)
    present=support[1:]>0
    return {'pixel_accuracy':float(tp.sum()/max(cm.sum(),1)),
            'species_macro_f1':float(f1[1:][present].mean()) if present.any() else 0.,
            'species_macro_iou':float(iou[1:][present].mean()) if present.any() else 0.,
            'per_class':{CLASS_NAMES[j]:{'f1':float(f1[j]),'iou':float(iou[j]),'support_pixels':int(support[j]),'predicted_pixels':int(predicted[j])} for j in range(7)},
            'confusion_matrix_rows_true_columns_predicted':cm.tolist(),'valid_pixels':int(cm.sum())}

def site_audit(fold, test_rows):
    old=CLS_ROOT/fold/CLS_RUN
    proto=json.load((old/'fold_protocol.json').open())
    train=read_csv(old/'crop_manifest_train.csv'); val=read_csv(old/'crop_manifest_val.csv')
    train_sites={site_of(r) for r in train}; val_sites={site_of(r) for r in val}; test_sites={site_of(r) for r in test_rows}
    expected=set(proto.get('test_sites',[]))
    if expected and test_sites != expected:
        raise RuntimeError(f'{fold}: current test sites differ from one-label checkpoint protocol: {test_sites} != {expected}')
    overlap=(train_sites|val_sites)&test_sites
    if overlap: raise RuntimeError(f'{fold}: site leakage between old classifier training/validation and current test: {sorted(overlap)}')
    return {'checkpoint_protocol_test_sites':sorted(expected),'observed_test_sites':sorted(test_sites),
            'train_sites':sorted(train_sites),'validation_sites':sorted(val_sites),'site_overlap':sorted(overlap),
            'train_crop_manifest_sha256':sha(old/'crop_manifest_train.csv'),'validation_crop_manifest_sha256':sha(old/'crop_manifest_val.csv')}

def classifier_predictions(fold, rows):
    path=CLS_ROOT/fold/CLS_RUN/'best_model.pt'; ck=torch.load(path,map_location='cpu',weights_only=False)
    if ck.get('model_id') != 'PlantNet/vit_base_patch14_reg4_dinov2_lvd142m.pc24_all':
        raise RuntimeError(f'Unexpected single-label checkpoint model id: {ck.get("model_id")}')
    names=ck.get('class_names',[])
    expected=['other_background','Buddleja davidii','Rhus typhina','Reynoutria japonica','Bunias orientalis','Senecio inaequidens','Ailanthus altissima']
    if names != expected: raise RuntimeError(f'Classifier class order mismatch: {names}')
    model=timm.create_model(MODEL_NAME,pretrained=False,num_classes=7)
    model.load_state_dict(ck['model_state_dict'],strict=True)
    transform=create_transform(is_training=False,**resolve_data_config(model.pretrained_cfg,model=model))
    model.to(DEVICE).eval()
    loader=DataLoader(ClassifierCropDataset(rows,transform),batch_size=8,shuffle=False,num_workers=4,pin_memory=(DEVICE=='cuda'))
    preds=[]; probs=[]
    with torch.inference_mode():
        for x in loader:
            x=x.to(DEVICE,non_blocking=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=(DEVICE=='cuda')): z=model(x)
            p=z.float().softmax(1).cpu().numpy(); probs.append(p); preds.extend(p.argmax(1).tolist())
    del model,loader; torch.cuda.empty_cache() if DEVICE=='cuda' else None
    return np.asarray(preds,dtype=np.int64),np.concatenate(probs),path

def main():
    OUT_ROOT.mkdir(parents=True,exist_ok=True)
    results={}; fold_values={'segformer_only':[],'one_label_hard_gate':[]}; total={k:np.zeros((7,7),dtype=np.int64) for k in fold_values}
    for fold in FOLDS:
        print(f'[{fold}] auditing sites and reading fixed manifests',flush=True)
        seg=SEG_ROOT/fold; test_rows=read_csv(seg/'test_manifest.csv'); val_rows=read_csv(seg/'validation_manifest.csv')
        audit=site_audit(fold,test_rows)
        clspred,clsprob,cls_path=classifier_predictions(fold,test_rows)
        print(f'[{fold}] one-label predictions ready ({len(clspred)} crops); running SegFormer',flush=True)
        ck=torch.load(seg/'best_model.pt',map_location='cpu',weights_only=False)
        model=make_model(); model.load_state_dict(ck.get('model_state_dict',ck.get('state_dict',ck)),strict=True); model.to(DEVICE).eval()
        loader=DataLoader(ContextCropDataset(test_rows),batch_size=4,shuffle=False,num_workers=4,pin_memory=(DEVICE=='cuda'))
        cms={k:np.zeros((7,7),dtype=np.int64) for k in fold_values}; i=0
        with torch.inference_mode():
            for x,y in loader:
                x=x.to(DEVICE,non_blocking=True); y=y.numpy()
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=(DEVICE=='cuda')): z=model(x)
                z=z.float()
                off=(z.shape[-1]-y.shape[-1])//2
                z=z[:,:,off:off+y.shape[-2],off:off+y.shape[-1]]
                base=z.argmax(1).cpu().numpy()
                zg=z.clone()
                for b in range(len(y)):
                    chosen=int(clspred[i+b])
                    for klass in range(1,7):
                        if klass != chosen: zg[b,klass]=-1e4
                gated=zg.argmax(1).cpu().numpy()
                for b in range(len(y)):
                    cms['segformer_only']+=confusion(base[b],y[b])
                    cms['one_label_hard_gate']+=confusion(gated[b],y[b])
                i+=len(y)
        if i!=len(test_rows): raise RuntimeError(f'{fold}: prediction count mismatch {i} != {len(test_rows)}')
        fold_out={'fold':fold,'n_test_crops':len(test_rows),'site_audit':audit,'checkpoint':str(cls_path),
                  'classifier_model_id':'PlantNet/vit_base_patch14_reg4_dinov2_lvd142m.pc24_all','classifier_checkpoint_sha256':sha(cls_path),'classifier_input_transform':'timm eval transform resolved from the checkpoint backbone pretrained_cfg (518x518, bicubic, center crop, ImageNet mean/std)',
                  'classifier_predictions':{'accuracy_crop_label':float(np.mean(clspred==np.array([int(r['target_id']) for r in test_rows])) ) if 'target_id' in test_rows[0] else None,
                                            'prediction_counts':{CLASS_NAMES[j]:int((clspred==j).sum()) for j in range(7)}},'metrics':{}}
        # The classifier crop-level label accuracy is diagnostic only; segmentation metrics are the comparison target.
        for name,cm in cms.items():
            m=metrics(cm); fold_out['metrics'][name]=m; total[name]+=cm; fold_values[name].append(m)
            print(f'[{fold}] {name}: F1={100*m["species_macro_f1"]:.2f}% IoU={100*m["species_macro_iou"]:.2f}% pixel_acc={100*m["pixel_accuracy"]:.2f}%',flush=True)
        with (OUT_ROOT/f'{fold}_classifier_predictions.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['index','image_path','target_id','predicted_id','confidence',*[f'p_{n}' for n in CLASS_NAMES]])
            for j,(r,p) in enumerate(zip(test_rows,clsprob)):
                w.writerow([j,r['image_path'],r.get('target_id',''),int(clspred[j]),float(p.max()),*map(float,p)])
        (OUT_ROOT/f'{fold}_metrics.json').write_text(json.dumps(fold_out,indent=2)+'\n')
        results[fold]=fold_out
        del model,loader; torch.cuda.empty_cache() if DEVICE=='cuda' else None
    aggregate={}
    for name in fold_values:
        for met in ('species_macro_f1','species_macro_iou','pixel_accuracy'):
            v=np.array([x[met] for x in fold_values[name]],dtype=float)
            aggregate.setdefault(name,{})[met+'_fold_mean_percent']=float(v.mean()*100)
            aggregate[name][met+'_fold_sd_percent']=float(v.std(ddof=1)*100)
        aggregate[name]['pooled_metrics']=metrics(total[name])
    aggregate['delta_gate_minus_segformer_pp']={k:aggregate['one_label_hard_gate'][k+'_fold_mean_percent']-aggregate['segformer_only'][k+'_fold_mean_percent'] for k in ('species_macro_f1','species_macro_iou','pixel_accuracy')}
    results['aggregate']=aggregate
    (OUT_ROOT/'aggregate_metrics.json').write_text(json.dumps(results,indent=2)+'\n')
    protocol={'evaluation':'One-label PlantNet ViT-B gate over the same SegFormer CV5 held-out crops; no training or test-time tuning.',
              'script_sha256':sha(__file__),'one_label_checkpoint_root':str(CLS_ROOT),'checkpoint_run':CLS_RUN,'segformer_root':str(SEG_ROOT),
              'gate':'Keep background logit plus only the single species logit predicted by the crop classifier; if classifier predicts background, keep background only.',
              'folds':FOLDS,'device':DEVICE,'input_transform':'timm eval transform from the backbone pretrained_cfg; 518x518, bicubic, ImageNet normalization.',
              'site_audit_per_fold':{f:results[f]['site_audit'] for f in FOLDS},'test_manifest_sha256':{f:sha(SEG_ROOT/f/'test_manifest.csv') for f in FOLDS}}
    (OUT_ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('AGGREGATE',json.dumps(aggregate,indent=2),flush=True)
    print('OUTPUT',OUT_ROOT,flush=True)
if __name__=='__main__': main()
