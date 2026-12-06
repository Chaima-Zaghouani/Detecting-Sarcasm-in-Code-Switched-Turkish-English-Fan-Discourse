"""GPU fine-tuning; original-only grouped validation; no test-set access."""
import argparse, gc, hashlib, html, json, random, re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from tqdm.auto import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/augmentation_v5/finetuned_transformers'
MODELS = ROOT/'models/v5/finetuned'
LABELS = ['non-sarcastic','ambiguous','sarcastic']
SPECS = {'mbert':('bert-base-multilingual-cased','3f076fdb1ab68d5b2880cb87a0886f315b8146f8'), 'xlmr':('FacebookAI/xlm-roberta-base','e73636d4f797dec63c3081bb6ed5c7b0bb3f2089')}

def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',html.unescape(str(s))).casefold().split())
def label(s):
    return re.sub(r'[ _]+','-',str(s).strip().lower())
def read(path):
    d=pd.read_csv(path,dtype=str,keep_default_na=False)
    col=next((c for c in ['ground_truth','label'] if c in d),None)
    if col is None: raise ValueError(f'No label column: {path}')
    d['target']=d[col].map(label).map(dict(zip(LABELS,range(3))))
    if d.target.isna().any(): raise ValueError(f'Unknown labels: {d.loc[d.target.isna(),col].unique()}')
    d.target=d.target.astype(int)
    assert d.id.is_unique and d.reply.str.strip().ne('').all()
    return d

def seed():
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
class Rows(Dataset):
    def __init__(self,d): self.d=d.reset_index(drop=True)
    def __len__(self): return len(self.d)
    def __getitem__(self,i):
        r=self.d.iloc[i]; return r.parent_comment,r.reply,int(r.target)

def run(a, name, version, fold, tr, va):
    path=MODELS/f'{name}_{version}_fold{fold}'
    result=OUT/'private'/f'{name}_{version}_fold{fold}.json'
    config=dict(model=name,version=version,fold=int(fold),epochs=a.epochs,batch=a.batch,seed=42,revision=SPECS[name][1],data_hash=hashlib.sha256(pd.concat([tr,va]).to_csv(index=False).encode()).hexdigest())
    if result.exists() and (path/'config.json').exists() and (path/'model.safetensors').exists():
        old=json.loads(result.read_text())
        if old['config']!=config: raise RuntimeError(f'Existing run configuration differs: {result}; use a separate output or remove that run deliberately.')
        print('Skipping completed',path.name); return old
    seed(); model_id,revision=SPECS[name]
    tok=AutoTokenizer.from_pretrained(model_id,revision=revision)
    model=AutoModelForSequenceClassification.from_pretrained(model_id,revision=revision,num_labels=3,use_kernels=False,id2label=dict(enumerate(LABELS)),label2id=dict(zip(LABELS,range(3)))).cuda()
    model.set_use_kernels(False)

    assert not model.use_kernels, "Remote kernels must be disabled."

    print("Hugging Face remote kernels:", model.use_kernels)
    def collate(rows):
        p,r,y=zip(*rows); x=tok(list(p),list(r),padding=True,truncation=True,max_length=128,return_tensors='pt'); return x,torch.tensor(y,dtype=torch.long)
    train=DataLoader(Rows(tr),batch_size=a.batch,shuffle=True,collate_fn=collate,num_workers=0,generator=torch.Generator().manual_seed(42))
    val=DataLoader(Rows(va),batch_size=32,collate_fn=collate,num_workers=0)
    counts=np.bincount(tr.target,minlength=3); assert min(counts)>0
    weights=torch.tensor(len(tr)/(3*counts),dtype=torch.float32,device='cuda')
    loss_fn=torch.nn.CrossEntropyLoss(weight=weights)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    steps=len(train)*a.epochs; sched=get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    history=[]; best=-1.; best_pred=None; best_epoch=0
    for epoch in range(1,a.epochs+1):
        model.train(); losses=[]
        for x,y in tqdm(train,desc=f'{path.name} epoch {epoch}'):
            x={k:v.cuda() for k,v in x.items()}; y=y.cuda(); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): loss=loss_fn(model(**x).logits.float(),y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step(); losses.append(loss.item())
        model.eval(); pred=[]; vl=[]
        with torch.inference_mode():
            for x,y in val:
                x={k:v.cuda() for k,v in x.items()}; y=y.cuda()
                with torch.autocast('cuda',dtype=torch.bfloat16): logits=model(**x).logits.float(); loss=loss_fn(logits,y)
                pred.extend(logits.argmax(1).cpu().tolist()); vl.append(loss.item())
        score=f1_score(va.target,pred,labels=[0,1,2],average='macro',zero_division=0)
        history.append(dict(model=name,version=version,fold=int(fold),epoch=epoch,train_loss=float(np.mean(losses)),validation_loss=float(np.mean(vl)),macro_f1=float(score)))
        print(history[-1],flush=True)
        if score>best:
            best=float(score); best_pred=pred; best_epoch=epoch
            path.mkdir(parents=True,exist_ok=True); model.save_pretrained(path,safe_serialization=True); tok.save_pretrained(path)
    report=classification_report(va.target,best_pred,labels=[0,1,2],target_names=LABELS,output_dict=True,zero_division=0)
    obj=dict(config=config,history=history,metrics=dict(model=name,version=version,fold=int(fold),best_epoch=best_epoch,train_samples=len(tr),validation_samples=len(va),macro_f1=best,accuracy=float(accuracy_score(va.target,best_pred)),sarcastic_f1=report['sarcastic']['f1-score']),report=report,predictions=[dict(id=i,truth=int(y),prediction=int(p)) for i,y,p in zip(va.id,va.target,best_pred)])
    tmp=result.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(result)
    del model,opt,sched; gc.collect(); torch.cuda.empty_cache(); return obj

def summarize():
    runs=[json.loads(p.read_text()) for p in sorted((OUT/'private').glob('*_fold*.json'))]
    if not runs:return
    m=pd.DataFrame([r['metrics'] for r in runs]); m.to_csv(OUT/'cv_fold_metrics.csv',index=False)
    h=pd.DataFrame([v for r in runs for v in r['history']]); h.to_csv(OUT/'training_history.csv',index=False)
    rows=[]; pc=[]; predictions=[]
    for (name,version),g in m.groupby(['model','version']):
        rr=[r for r in runs if r['config']['model']==name and r['config']['version']==version]
        p=pd.DataFrame([v for r in rr for v in r['predictions']]); assert p.id.is_unique
        p['model']=name;p['version']=version;predictions.append(p)
        rep=classification_report(p.truth,p.prediction,labels=[0,1,2],target_names=LABELS,output_dict=True,zero_division=0)
        rows.append(dict(model=name,version=version,completed_folds=len(g),mean_cv_macro_f1=g.macro_f1.mean(),std_cv_macro_f1=g.macro_f1.std(ddof=0),pooled_macro_f1=rep['macro avg']['f1-score'],pooled_sarcastic_f1=rep['sarcastic']['f1-score'],accuracy=rep['accuracy']))
        for l in LABELS:pc.append(dict(model=name,version=version,label=l,**rep[l]))
        pd.DataFrame(confusion_matrix(p.truth,p.prediction,labels=[0,1,2]),index=LABELS,columns=LABELS).to_csv(OUT/f'confusion_{name}_{version}.csv')
    s=pd.DataFrame(rows).sort_values('mean_cv_macro_f1',ascending=False); s.to_csv(OUT/'cv_summary.csv',index=False); pd.DataFrame(pc).to_csv(OUT/'per_class_metrics.csv',index=False);pd.concat(predictions).to_csv(OUT/'private/oof_predictions.csv',index=False)
    complete=s[s.completed_folds==3]; complete.to_csv(OUT/'cv_complete_summary.csv',index=False); print(s.to_string(index=False))
    if len(complete):
        fig,ax=plt.subplots(figsize=(9,4));ax.barh(complete.model+' '+complete.version,complete.mean_cv_macro_f1);ax.axvline(.453577,linestyle='--',label='Previous hybrid LR CV');ax.set(xlabel='Mean validation macro-F1',xlim=(0,1));ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/cv_comparison.png',dpi=180);plt.close(fig)
    for (name,version,fold),g in h.groupby(['model','version','fold']):
        fig,ax=plt.subplots();ax.plot(g.epoch,g.train_loss,label='Train');ax.plot(g.epoch,g.validation_loss,label='Validation');ax.set(xlabel='Epoch',ylabel='Mean batch loss');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures'/f'loss_{name}_{version}_{fold}.png',dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['all',*SPECS],default='all');p.add_argument('--version',choices=['all','v1','v5'],default='all');p.add_argument('--fold',type=int,choices=[1,2,3]);p.add_argument('--batch',type=int,default=16);p.add_argument('--epochs',type=int,default=5);a=p.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA BF16 required'
    for d in [OUT/'private',OUT/'figures',MODELS]:d.mkdir(parents=True,exist_ok=True)
    base=read(ROOT/'data/train.csv'); assert len(base)==640
    folds=pd.read_csv(ROOT/'results/augmentation/training/validation_fold_assignments.csv',dtype={'id':str}); assert folds.id.is_unique and set(folds.id)==set(base.id)
    base=base.merge(folds[['id','validation_fold']],on='id',validate='one_to_one'); fs=sorted(base.validation_fold.unique());assert fs==[1,2,3]
    assert base.assign(group=base.parent_comment.map(norm)).groupby('group').validation_fold.nunique().max()==1,'Parent leakage in folds'
    for name in SPECS if a.model=='all' else [a.model]:
        for version in ['v1','v5'] if a.version=='all' else [a.version]:
            aug=base.iloc[:0].copy()
            if version!='v1':
                full=read(ROOT/'data/augmentation/v5/processed/train_v5.csv')
                expected=[528,106,96]
                assert np.bincount(full.target,minlength=3).tolist()==expected, 'Unexpected class distribution'
                orig=full[full.id.isin(base.id)].set_index('id').sort_index(); ref=base.set_index('id').sort_index(); assert orig[['parent_comment','reply','target']].equals(ref[['parent_comment','reply','target']]),'Original training rows changed'
                aug=full[~full.id.isin(base.id)].copy()
                assert len(aug)==90 and set(aug.target)=={2}
                for col in ['parent_comment','reply']:
                    assert not aug[col].map(norm).isin(base[col].map(norm)).any(), 'Original overlap'
                    assert aug[col].map(norm).is_unique, 'Duplicate augmentation'
                prov=pd.read_csv(ROOT/'data/augmentation/v5/provenance/augmentation_provenance.csv',dtype=str)
                assert set(aug.id).issubset(set(prov.id)), 'Missing provenance'
            for fold in fs:
                if a.fold is not None and fold!=a.fold:continue
                va=base[base.validation_fold==fold].copy(); tr=base[base.validation_fold!=fold].copy(); assert set(va.target)==set(tr.target)=={0,1,2}
                extra=aug[~aug.parent_comment.map(norm).isin(set(va.parent_comment.map(norm))) & ~aug.reply.map(norm).isin(set(va.reply.map(norm)))]
                tr=pd.concat([tr,extra],ignore_index=True);assert not set(tr.id)&set(va.id)
                print(f'{name} {version} fold {fold}: training={len(tr)}, augmented={len(extra)}, validation={len(va)}, class counts={np.bincount(tr.target,minlength=3).tolist()}',flush=True)
                run(a,name,version,fold,tr,va);summarize()
if __name__=='__main__':main()
