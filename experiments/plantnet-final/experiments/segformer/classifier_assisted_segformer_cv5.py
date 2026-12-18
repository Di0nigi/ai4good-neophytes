#!/usr/bin/env python3
'Evaluate classifier-gated SegFormer MiT-B2 on fixed five-fold test sets.'
from __future__ import annotations
import csv, hashlib, json, sys, time, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
from experiments.segformer.benchmark_segformer_context_cv5 import ContextCropDataset
from experiments.segformer.benchmark_segformer_cv5 import make_model
from experiments.simdinov2_seghead.benchmark_seghead_grouped_cv5 import FOLDS
SEG_ROOT = ROOT / 'results/segformer_mitb2_context1024_cv5_20261208'
CLS_ROOT = ROOT / 'results/plantnet_vitb_multilabel_head_cv5_20261208'
OUT_ROOT = ROOT / 'results/segformer_mitb2_multilabel_assisted_cv5_20261209'
CLASSES = ['Background','B. davidii','R. typhina','R. japonica','B. orientalis','S. inaequidens','A. altissima']
SPECIES = CLASSES[1:]
KEYS = ('image_path','mask_path','y0','x0','y1','x1','target_id')
OFFSET = 256

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def read_csv(path):
    with Path(path).open(newline='') as f: return list(csv.DictReader(f))

def key(row): return tuple(str(row[k]).strip() for k in KEYS)

def check_rows(a,b,label):
    if len(a)!=len(b) or [key(x) for x in a]!=[key(x) for x in b]:
        raise RuntimeError(f'{label} crop manifests differ in content or row order')

def confusion(pred,target):
    valid=(target>=0)&(target<len(CLASSES))
    ids=target[valid].astype(np.int64)*len(CLASSES)+pred[valid].astype(np.int64)
    return np.bincount(ids,minlength=len(CLASSES)**2).reshape(len(CLASSES),len(CLASSES))

def scores(cm):
    tp=np.diag(cm).astype(float); support=cm.sum(1).astype(float); predicted=cm.sum(0).astype(float)
    p=np.divide(tp,predicted,out=np.zeros_like(tp),where=predicted>0)
    r=np.divide(tp,support,out=np.zeros_like(tp),where=support>0)
    f=np.divide(2*p*r,p+r,out=np.zeros_like(tp),where=(p+r)>0)
    i=np.divide(tp,support+predicted-tp,out=np.zeros_like(tp),where=(support+predicted-tp)>0)
    return {'pixel_accuracy':float(tp.sum()/max(cm.sum(),1)),
      'species_macro_f1':float(f[1:].mean()),'species_macro_iou':float(i[1:].mean()),
      'per_class':{CLASSES[j]:{'f1':float(f[j]),'iou':float(i[j]),'precision':float(p[j]),'recall':float(r[j]),'support_pixels':int(support[j]),'predicted_pixels':int(predicted[j])} for j in range(7)},
      'confusion_matrix_rows_true_columns_predicted':cm.tolist(),'valid_pixels':int(cm.sum())}

def write_json(path,obj): Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; refusing CPU run.')
    q=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True,check=True)
    active=[x.strip() for x in q.stdout.splitlines() if x.strip()]
    if active: raise RuntimeError('GPU has active compute processes; not launching: '+'; '.join(active))
    if OUT_ROOT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT_ROOT}')
    OUT_ROOT.mkdir(parents=True)
    names=('segmenter_only','validation_threshold_gate','fixed_0_5_gate')
    total={n:np.zeros((7,7),dtype=np.int64) for n in names}; fold_stats={n:[] for n in names}
    result={'protocol':'SegFormer MiT-B2 context1024; same grouped CV5 folds and crops as PlantNet ViT-B multi-label presence model.',
      'threshold_policy':'Per-species thresholds selected on validation are primary. Fixed 0.5 is a predefined sensitivity analysis. No test labels select thresholds.',
      'classes':CLASSES,'folds':{},'source_paths':{'segmenter':str(SEG_ROOT),'classifier':str(CLS_ROOT)}}
    for fold in FOLDS:
        print(f'[{fold}] checking manifests and loading checkpoint',flush=True)
        sd,cd=SEG_ROOT/fold,CLS_ROOT/fold
        st,ct=read_csv(sd/'test_manifest.csv'),read_csv(cd/'test_manifest.csv')
        sv,cv=read_csv(sd/'validation_manifest.csv'),read_csv(cd/'validation_manifest.csv')
        check_rows(st,ct,f'{fold} test'); check_rows(sv,cv,f'{fold} validation')
        pred_rows=read_csv(cd/'test_predictions.csv'); check_rows(st,pred_rows,f'{fold} classifier predictions')
        probs=np.asarray([[float(r[f'prob_{i}']) for i in range(1,7)] for r in pred_rows],dtype=np.float32)
        met=json.loads((cd/'metrics.json').read_text()); raw=met.get('validation_thresholds')
        if not isinstance(raw,dict): raise KeyError(f'No validation_thresholds in {cd}/metrics.json')
        thresh=np.asarray([float(raw[s]) for s in SPECIES],dtype=np.float32)
        val_keep=probs>=thresh[None,:]; fixed_keep=probs>=0.5
        ckpt=torch.load(sd/'best_model.pt',map_location='cpu',weights_only=False)
        model=make_model(); model.load_state_dict(ckpt['model_state_dict']); model.to('cuda').eval()
        loader=DataLoader(ContextCropDataset(st),batch_size=4,shuffle=False,num_workers=4,pin_memory=True)
        cms={n:np.zeros((7,7),dtype=np.int64) for n in names}; cursor=0; t0=time.time()
        with torch.inference_mode():
            for images,targets in loader:
                images=images.to('cuda',non_blocking=True); targets=targets.numpy()
                with torch.autocast('cuda',dtype=torch.bfloat16): logits=model(images)
                logits=logits[:,:,OFFSET:OFFSET+512,OFFSET:OFFSET+512].float()
                if logits.shape[-2:]!=targets.shape[-2:]:
                    logits=torch.nn.functional.interpolate(logits,size=targets.shape[-2:],mode='bilinear',align_corners=False)
                cms['segmenter_only']+=confusion(logits.argmax(1).cpu().numpy(),targets)
                b=len(targets)
                for name,keep in (('validation_threshold_gate',val_keep[cursor:cursor+b]),('fixed_0_5_gate',fixed_keep[cursor:cursor+b])):
                    gated=logits.clone(); absent=torch.as_tensor(~keep,device='cuda')
                    for si in range(6): gated[absent[:,si],si+1]=-torch.inf
                    cms[name]+=confusion(gated.argmax(1).cpu().numpy(),targets)
                cursor+=b
        if cursor!=len(st): raise RuntimeError(f'{fold}: processed {cursor}, expected {len(st)} crops')
        saved=np.load(sd/'test_outputs/test_predictions.npz')['predictions']
        fresult={'metadata':{'best_epoch':ckpt.get('best_epoch'),'model':ckpt.get('model'),'encoder':ckpt.get('encoder'),
          'checkpoint_sha256':sha(sd/'best_model.pt'),'segformer_test_manifest_sha256':sha(sd/'test_manifest.csv'),
          'classifier_test_predictions_sha256':sha(cd/'test_predictions.csv'),'classifier_metrics_sha256':sha(cd/'metrics.json'),
          'validation_manifest_sha256':sha(sd/'validation_manifest.csv'),'test_crops':len(st),'saved_prediction_shape':list(saved.shape),
          'thresholds':dict(zip(SPECIES,thresh.tolist())),'gate_crop_counts':{'validation_threshold':val_keep.sum(0).astype(int).tolist(),'fixed_0_5':fixed_keep.sum(0).astype(int).tolist()},'elapsed_seconds':round(time.time()-t0,2)},'metrics':{}}
        for n,cm in cms.items():
            fresult['metrics'][n]=scores(cm); total[n]+=cm; fold_stats[n].append(scores(cm))
        write_json(OUT_ROOT/f'{fold}_metrics.json',fresult); result['folds'][fold]=fresult
        with (OUT_ROOT/f'{fold}_gate_decisions.csv').open('w',newline='') as f:
            fields=list(pred_rows[0])+[f'val_keep_{i+1}' for i in range(6)]+[f'fixed05_keep_{i+1}' for i in range(6)]
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
            for r,vk,fk in zip(pred_rows,val_keep,fixed_keep):
                w.writerow({**r,**{f'val_keep_{i+1}':int(vk[i]) for i in range(6)},**{f'fixed05_keep_{i+1}':int(fk[i]) for i in range(6)}})
        for n in names: print(f'[{fold}] {n}: macroF1={fresult["metrics"][n]["species_macro_f1"]:.4f}, macroIoU={fresult["metrics"][n]["species_macro_iou"]:.4f}, acc={fresult["metrics"][n]["pixel_accuracy"]:.4f}',flush=True)
        del model,loader; torch.cuda.empty_cache()
    result['aggregate']={}
    for n in names:
        fs=fold_stats[n]
        result['aggregate'][n]={'fold_mean':{m:{'mean':float(np.mean([x[m] for x in fs])),'sd':float(np.std([x[m] for x in fs],ddof=1))} for m in ('species_macro_f1','species_macro_iou','pixel_accuracy')},'pooled_test':scores(total[n])}
    result['change_vs_segmenter_only']={n:{m:result['aggregate'][n]['fold_mean'][m]['mean']-result['aggregate']['segmenter_only']['fold_mean'][m]['mean'] for m in ('species_macro_f1','species_macro_iou','pixel_accuracy')} for n in names[1:]}
    write_json(OUT_ROOT/'aggregate_metrics.json',result)
    write_json(OUT_ROOT/'protocol.json',{'script_sha256':sha(Path(__file__)),'segmenter_context_script_sha256':sha(ROOT/'experiments/segformer/benchmark_segformer_context_cv5.py'),
      'same_validation_and_test_manifests_verified':True,'inference':'1024x1024 context input; score central 512x512; bfloat16 autocast; absent species logits set to -inf; background retained.',
      'metrics':'Pixel accuracy, species-only macro F1/IoU, per-class metrics, confusion matrices; fold mean±sample SD and pooled confusion.'})
    print(json.dumps(result['aggregate'],indent=2),flush=True); print('OUTPUT='+str(OUT_ROOT),flush=True)

if __name__=='__main__': main()
