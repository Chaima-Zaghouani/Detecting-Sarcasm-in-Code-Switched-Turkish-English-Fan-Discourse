"""Nested grouped CV on original training data only; no deployment changes."""
import gc, json, hashlib, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import train_hybrid_models as h
import train_finetuned_transformers as ft
import validate_fusion_fixed_epochs as fixed
from train_transformer_fusion_v5 import embeddings

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ensemble'
LABELS=list(h.LABELS)
GRID=[0.5,1.,1.5,2.,3.,5.]
WEIGHTS=[0.,.25,.5,.75,1.]
NAMES=['hybrid_lr','hybrid_adjusted','fusion_lr','fusion_adjusted','ensemble_equal','ensemble_tuned']

def check_split(tr,va):
    assert set(tr.ground_truth)==set(va.ground_truth)==set(LABELS)
    assert not set(tr.id)&set(va.id)
    assert not set(tr.parent_comment.map(h.norm))&set(va.parent_comment.map(h.norm))

def fit_predict(tr,va):
    check_split(tr,va)
    model,tok,_=fixed.train_encoder(tr)
    et,ev=embeddings(model,tok,tr),embeddings(model,tok,va)
    del model,tok; gc.collect(); torch.cuda.empty_cache()
    x,v=h.features(tr),h.features(va)
    y=tr.ground_truth.to_numpy()
    with threadpool_limits(limits=1):
        pipe=h.build(y,'lr',1,x.shape[1]); pipe.fit(x,y)
        a=pipe.named_steps['features'].transform(x); b=pipe.named_steps['features'].transform(v)
        def ordered(clf,p):
            z=p[:,[list(clf.classes_).index(l) for l in LABELS]]
            assert np.isfinite(z).all() and np.allclose(z.sum(1),1)
            return z
        p=ordered(pipe,pipe.predict_proba(v))
        clf=h.build(y,'lr',1,x.shape[1]).named_steps['classifier']
        clf.fit(hstack([csr_matrix(a),csr_matrix(et)],format='csr'),y)
        q=ordered(clf,clf.predict_proba(hstack([csr_matrix(b),csr_matrix(ev)],format='csr')))
    return p,q

def scores(p,q,c):
    w,a,s=c
    z=((1-w)*p+w*q)*np.array([1.,a,s])
    return z/z.sum(1,keepdims=True)

def predict(z): return np.asarray(LABELS)[z.argmax(1)]
def macro(y,p): return f1_score(y,p,labels=LABELS,average='macro',zero_division=0)

def tune(parts,weights):
    # Mean inner-fold macro-F1; ties favor smaller adjustments and equal mixing.
    def key(c):
        w,a,s=c
        return (np.mean([macro(y,predict(scores(p,q,c))) for y,p,q in parts]),-abs(np.log(a))-abs(np.log(s)),-abs(w-.5))
    return max(itertools.product(weights,GRID,GRID),key=key)

def main():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert fixed.EPOCHS==5 and fixed.BATCH==16
    for d in [OUT,OUT/'private',OUT/'figures']: d.mkdir(parents=True,exist_ok=True)
    path=ROOT/'data/train.csv'; foldpath=ROOT/'results/augmentation/training/validation_fold_assignments.csv'
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [path,foldpath]}
    base=ft.read(path); folds=h.read(foldpath)
    assert len(base)==640 and base.id.is_unique and folds.id.is_unique and set(base.id)==set(folds.id)
    assert base.ground_truth.value_counts().to_dict()=={'non-sarcastic':528,'ambiguous':106,'sarcastic':6}
    base['validation_fold']=base.id.map(folds.set_index('id').validation_fold.astype(int))
    assert set(base.validation_fold)=={1,2,3}
    assert base.assign(group=base.parent_comment.map(h.norm)).groupby('group').validation_fold.nunique().max()==1
    rows=[]; records=[]; choices=[]; uncertainty=[]
    for outer in [1,2,3]:
        tr=base[base.validation_fold!=outer].copy(); va=base[base.validation_fold==outer].copy()
        parts=[]
        for inner in sorted(tr.validation_fold.unique()):
            it=tr[tr.validation_fold!=inner]; iv=tr[tr.validation_fold==inner]
            print(f'Outer {outer}: inner validation {inner}; train {len(it)}, validation {len(iv)}',flush=True)
            p,q=fit_predict(it,iv); parts.append((iv.ground_truth.to_numpy(),p,q))
        configs=dict(zip(NAMES,[(0.,1.,1.),tune(parts,[0.]),(1.,1.,1.),tune(parts,[1.]),(.5,1.,1.),tune(parts,WEIGHTS)]))
        print(f'Outer {outer} locked settings: {configs}',flush=True)
        p,q=fit_predict(tr,va); y=va.ground_truth.to_numpy()
        for name,c in configs.items():
            z=scores(p,q,c); pred=predict(z)
            row=dict(candidate=name,fold=outer,macro_f1=macro(y,pred),accuracy=accuracy_score(y,pred))
            rows.append(row); print(row,flush=True)
            choices.append(dict(candidate=name,fold=outer,fusion_weight=c[0],ambiguous_multiplier=c[1],sarcastic_multiplier=c[2]))
            for i,t,k,zz,pp,qq in zip(va.id,y,pred,z,p,q):
                records.append(dict(candidate=name,fold=outer,id=i,truth=t,prediction=k,non_sarcastic_score=zz[0],ambiguous_score=zz[1],sarcastic_score=zz[2],max_score=zz.max(),margin=np.sort(zz)[-1]-np.sort(zz)[-2],model_agreement=pp.argmax()==qq.argmax()))
    m=pd.DataFrame(rows); o=pd.DataFrame(records); summary=[]; per=[]
    for name,g in o.groupby('candidate'):
        assert len(g)==640 and g.id.is_unique and set(g.id)==set(base.id)
        r=classification_report(g.truth,g.prediction,labels=LABELS,output_dict=True,zero_division=0)
        f=m.loc[m.candidate==name,'macro_f1']
        summary.append(dict(candidate=name,mean_cv_macro_f1=f.mean(),std_cv_macro_f1=f.std(ddof=0),pooled_macro_f1=r['macro avg']['f1-score'],accuracy=r['accuracy'],sarcastic_f1=r['sarcastic']['f1-score'],ambiguous_f1=r['ambiguous']['f1-score'],non_sarcastic_f1=r['non-sarcastic']['f1-score']))
        per.extend(dict(candidate=name,label=l,**r[l]) for l in LABELS)
        pd.DataFrame(confusion_matrix(g.truth,g.prediction,labels=LABELS),index=LABELS,columns=LABELS).to_csv(OUT/f'confusion_{name}.csv')
        # Prespecified abstention rules, not optimized on outer labels.
        for cutoff in [.0,.1,.2,.3]:
            keep=g.margin>=cutoff; k=g[keep]
            uncertainty.append(dict(candidate=name,margin_threshold=cutoff,coverage=keep.mean(),accepted=len(k),accepted_accuracy=accuracy_score(k.truth,k.prediction) if len(k) else np.nan,accepted_macro_f1=macro(k.truth,k.prediction) if len(k) else np.nan,sarcastic_coverage=keep[g.truth=='sarcastic'].mean(),ambiguous_coverage=keep[g.truth=='ambiguous'].mean()))
    s=pd.DataFrame(summary).sort_values('mean_cv_macro_f1',ascending=False)
    s.to_csv(OUT/'cv_summary.csv',index=False); m.to_csv(OUT/'cv_fold_metrics.csv',index=False)
    pd.DataFrame(per).to_csv(OUT/'per_class_metrics.csv',index=False)
    pd.DataFrame(choices).to_csv(OUT/'selected_inner_settings.csv',index=False)
    pd.DataFrame(uncertainty).to_csv(OUT/'uncertainty_coverage.csv',index=False)
    o.to_csv(OUT/'private/oof_scores.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,5)); ax.barh(s.candidate,s.mean_cv_macro_f1); ax.invert_yaxis(); ax.set(xlim=(0,1),xlabel='Mean outer CV Macro-F1'); fig.tight_layout(); fig.savefig(OUT/'figures/cv_comparison.png',dpi=200); plt.close(fig)
    for p,d in hashes.items(): assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==d
    (OUT/'experiment_config.json').write_text(json.dumps(dict(dataset='V1',outer_folds=3,inner_folds=2,encoder_epochs=5,weight_grid=WEIGHTS,multiplier_grid=GRID,test_access=False,calibrated=False,retrospective_protocol=True,hashes=hashes),indent=2))
    print('\nENSEMBLE LEADERBOARD\n',s.to_string(index=False))
    print('\nINNER SETTINGS\n',pd.DataFrame(choices).to_string(index=False))
    print('\nCOMPLETE — no test access or deployment changes.')

if __name__=='__main__': main()
