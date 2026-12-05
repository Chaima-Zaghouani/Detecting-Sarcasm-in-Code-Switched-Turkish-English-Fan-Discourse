"""Fixed-epoch mBERT fusion audit; no outer validation used in encoder training."""
import gc, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits
import train_finetuned_transformers as ft
import train_transformer_fusion as fusion
import train_hybrid_models as h

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/fusion_fixed_epochs'
EPOCHS = 5
BATCH = 16
LABELS = h.LABELS


def train_encoder(tr):
    ft.seed()
    model_id, revision = ft.SPECS['mbert']
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, num_labels=3, use_kernels=False,
        id2label=dict(enumerate(LABELS)), label2id=dict(zip(LABELS,range(3)))).cuda()
    model.set_use_kernels(False)
    assert not model.use_kernels
    def collate(rows):
        p,r,y = zip(*rows)
        return tok(list(p),list(r),padding=True,truncation=True,max_length=128,return_tensors='pt'), torch.tensor(y,dtype=torch.long)
    loader = DataLoader(ft.Rows(tr),batch_size=BATCH,shuffle=True,collate_fn=collate,num_workers=0,generator=torch.Generator().manual_seed(42))
    counts = np.bincount(tr.target,minlength=3)
    assert min(counts)>0
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(tr)/(3*counts),dtype=torch.float32,device='cuda'))
    opt = torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    steps = len(loader)*EPOCHS
    sched = get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    history=[]
    for epoch in range(1,EPOCHS+1):
        model.train(); losses=[]
        for x,y in loader:
            x={k:v.cuda() for k,v in x.items()}; y=y.cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=loss_fn(model(**x).logits.float(),y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step(); sched.step(); losses.append(loss.item())
        history.append(dict(epoch=epoch,train_loss=float(np.mean(losses))))
        print(history[-1],flush=True)
    del opt,sched
    model.eval()
    return model,tok,history


def main():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    (OUT/'private').mkdir(parents=True,exist_ok=True)
    base=ft.read(ROOT/'data/train.csv')
    folds=h.read(ROOT/'results/augmentation/training/validation_fold_assignments.csv')
    assert len(base)==640 and base.id.is_unique and folds.id.is_unique and set(base.id)==set(folds.id)
    base['validation_fold']=base.id.map(folds.set_index('id').validation_fold.astype(int))
    assert set(base.validation_fold)=={1,2,3}
    assert base.assign(group=base.parent_comment.map(h.norm)).groupby('group').validation_fold.nunique().max()==1
    rows=[]; preds=[]; history=[]
    for fold in [1,2,3]:
        tr=base[base.validation_fold!=fold].copy(); va=base[base.validation_fold==fold].copy()
        assert set(tr.ground_truth)==set(va.ground_truth)==set(LABELS)
        assert not set(tr.id)&set(va.id)
        print(f'Fold {fold}: training encoder for exactly {EPOCHS} epochs',flush=True)
        model,tok,logs=train_encoder(tr)
        history.extend(dict(fold=fold,**r) for r in logs)
        et=fusion.embeddings(model,tok,tr); ev=fusion.embeddings(model,tok,va)
        del model,tok; gc.collect(); torch.cuda.empty_cache()
        xt,xv=h.features(tr),h.features(va)
        y,yt=tr.ground_truth.to_numpy(),va.ground_truth.to_numpy()
        with threadpool_limits(limits=1):
            for candidate,kind,semantic in [('hybrid_lr','lr',False),('hybrid_svm','svm',False),('fusion_mbert_lr_fixed5','lr',True)]:
                pipe=h.build(y,kind,1,xt.shape[1]); transform=pipe.named_steps['features']
                a=transform.fit_transform(xt,y); b=transform.transform(xv)
                if semantic:
                    a=hstack([csr_matrix(a),csr_matrix(et)],format='csr')
                    b=hstack([csr_matrix(b),csr_matrix(ev)],format='csr')
                clf=pipe.named_steps['classifier']; clf.fit(a,y); pred=clf.predict(b)
                row=dict(candidate=candidate,fold=fold,macro_f1=f1_score(yt,pred,labels=LABELS,average='macro',zero_division=0),accuracy=accuracy_score(yt,pred))
                rows.append(row); print(row,flush=True)
                preds.extend(dict(candidate=candidate,fold=fold,id=i,truth=t,prediction=p) for i,t,p in zip(va.id,yt,pred))
    m=pd.DataFrame(rows); p=pd.DataFrame(preds); summary=[]; per=[]
    for name,g in p.groupby('candidate'):
        assert len(g)==640 and g.id.is_unique and set(g.id)==set(base.id)
        r=classification_report(g.truth,g.prediction,labels=LABELS,output_dict=True,zero_division=0)
        scores=m.loc[m.candidate==name,'macro_f1']
        summary.append(dict(candidate=name,completed_folds=len(scores),mean_cv_macro_f1=scores.mean(),std_cv_macro_f1=scores.std(ddof=0),pooled_macro_f1=r['macro avg']['f1-score'],pooled_sarcastic_f1=r['sarcastic']['f1-score'],accuracy=r['accuracy']))
        per.extend(dict(candidate=name,label=l,**r[l]) for l in LABELS)
        pd.DataFrame(confusion_matrix(g.truth,g.prediction,labels=LABELS),index=LABELS,columns=LABELS).to_csv(OUT/f'confusion_{name}.csv')
    s=pd.DataFrame(summary).sort_values('mean_cv_macro_f1',ascending=False)
    s.to_csv(OUT/'cv_summary.csv',index=False); pd.DataFrame(per).to_csv(OUT/'per_class_metrics.csv',index=False)
    m.to_csv(OUT/'cv_fold_metrics.csv',index=False); p.to_csv(OUT/'private/oof_predictions.csv',index=False)
    pd.DataFrame(history).to_csv(OUT/'training_history.csv',index=False)
    (OUT/'experiment_config.json').write_text(json.dumps(dict(epochs=EPOCHS,batch=BATCH,seed=42,semantic_weight=1.0,revision=ft.SPECS['mbert'][1],outer_validation_checkpoint_selection=False,test_access=False,retrospective_protocol=True,train_sha256=hashlib.sha256((ROOT/'data/train.csv').read_bytes()).hexdigest()),indent=2))
    print(s.to_string(index=False))

if __name__=='__main__': main()
