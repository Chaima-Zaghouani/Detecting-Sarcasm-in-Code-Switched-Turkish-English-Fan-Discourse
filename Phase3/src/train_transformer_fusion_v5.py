"""Exploratory V1/V5 fusion using fold-specific fine-tuned encoders; no test access."""
import gc
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import train_hybrid_models as h
import train_finetuned_v5 as ft

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/augmentation_v5/transformer_fusion'
LABELS = h.LABELS
SEMANTIC_WEIGHT = 1.0

def embeddings(model, tokenizer, df):
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(df), 32):
            batch = df.iloc[start:start+32]
            x = tokenizer(batch.parent_comment.tolist(), batch.reply.tolist(),
                          padding=True, truncation=True, max_length=128, return_tensors='pt')
            x = {k:v.cuda() for k,v in x.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hidden = model.base_model(**x, return_dict=True).last_hidden_state.float()
                mask = x['attention_mask'].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            chunks.append(pooled.cpu().numpy())
    z = np.concatenate(chunks)
    if not np.isfinite(z).all(): raise ValueError('Nonfinite embeddings')
    return normalize(z, norm='l2')

def main():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    for p in [OUT, OUT/'private', OUT/'figures']: p.mkdir(parents=True, exist_ok=True)
    base = ft.read(ROOT/'data/train.csv')
    folds = pd.read_csv(ROOT/'results/augmentation/training/validation_fold_assignments.csv', dtype={'id':str})
    assert len(base)==640 and base.id.is_unique and folds.id.is_unique and set(base.id)==set(folds.id)
    base = base.merge(folds[['id','validation_fold']], on='id', validate='one_to_one')
    assert set(base.validation_fold)=={1,2,3}
    assert base.assign(group=base.parent_comment.map(ft.norm)).groupby('group').validation_fold.nunique().max()==1
    datasets = {'v1':base.iloc[:0].copy()}
    for version, rel, expected in [
        ('v5','data/augmentation/v5/processed/train_v5.csv',[528,106,96])]:
        full = ft.read(ROOT/rel)
        assert np.bincount(full.target,minlength=3).tolist()==expected
        cols=['parent_comment','reply','target']
        assert full[full.id.isin(base.id)].set_index('id').sort_index()[cols].equals(base.set_index('id').sort_index()[cols])
        datasets[version]=full[~full.id.isin(base.id)].copy()
        aug = datasets[version]
        assert len(aug)==90 and set(aug.target)=={2}
        for col in ['parent_comment','reply']:
            assert aug[col].map(ft.norm).is_unique, 'Duplicate augmentation'
            assert not aug[col].map(ft.norm).isin(base[col].map(ft.norm)).any(), 'Original overlap'
        prov = pd.read_csv(ROOT/'data/augmentation/v5/provenance/augmentation_provenance.csv',dtype=str)
        assert set(aug.id).issubset(set(prov.id)), 'Missing provenance'
    rows, predictions = [], []
    for name in ['mbert','xlmr']:
        for version in ['v1','v5']:
            for fold in [1,2,3]:
                tr = base[base.validation_fold!=fold].copy()
                va = base[base.validation_fold==fold].copy()
                aug=datasets[version]
                extra=aug[~aug.parent_comment.map(ft.norm).isin(set(va.parent_comment.map(ft.norm))) & ~aug.reply.map(ft.norm).isin(set(va.reply.map(ft.norm)))]
                tr=pd.concat([tr,extra],ignore_index=True)
                assert not set(tr.id)&set(va.id)
                assert set(tr.ground_truth)==set(va.ground_truth)==set(LABELS)
                path = ft.MODELS/f'{name}_{version}_fold{fold}'
                record = json.loads((ft.OUT/'private'/f'{name}_{version}_fold{fold}.json').read_text())
                cfg = record['config']
                assert cfg['model']==name and cfg['version']==version and cfg['fold']==fold
                assert cfg['epochs']==5 and cfg['batch']==16 and cfg['seed']==42
                assert cfg['revision']==ft.SPECS[name][1]
                digest = hashlib.sha256(pd.concat([tr,va]).to_csv(index=False).encode()).hexdigest()
                assert digest==cfg['data_hash'], f'Checkpoint data hash mismatch: {path}'
                assert set(v['id'] for v in record['predictions'])==set(va.id)
                print(f'Extracting {name}, {version}, fold {fold}', flush=True)
                tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, use_kernels=False).cuda()
                model.set_use_kernels(False)
                assert not model.use_kernels
                model.eval()
                et, ev = embeddings(model,tok,tr), embeddings(model,tok,va)
                del model, tok
                gc.collect(); torch.cuda.empty_cache()
                xt, xv = h.features(tr), h.features(va)
                y, yt = tr.ground_truth.to_numpy(), va.ground_truth.to_numpy()
                with threadpool_limits(limits=1):
                    for kind in ['lr','svm']:
                        pipe = h.build(y,kind,1,xt.shape[1])
                        transform = pipe.named_steps['features']
                        a = transform.fit_transform(xt,y); b = transform.transform(xv)
                        a = hstack([csr_matrix(a),csr_matrix(et*SEMANTIC_WEIGHT)],format='csr')
                        b = hstack([csr_matrix(b),csr_matrix(ev*SEMANTIC_WEIGHT)],format='csr')
                        clf = pipe.named_steps['classifier']; clf.fit(a,y); pred = clf.predict(b)
                        candidate = f'fusion_{name}_{kind}_{version}'
                        score = f1_score(yt,pred,labels=LABELS,average='macro',zero_division=0)
                        rows.append(dict(candidate=candidate,fold=fold,macro_f1=score,accuracy=accuracy_score(yt,pred),train_samples=len(tr),validation_samples=len(va)))
                        predictions.extend(dict(candidate=candidate,fold=fold,id=i,truth=t,prediction=p) for i,t,p in zip(va.id,yt,pred))
                        print(rows[-1],flush=True)
    m = pd.DataFrame(rows); p = pd.DataFrame(predictions)
    m.to_csv(OUT/'cv_fold_metrics.csv',index=False); p.to_csv(OUT/'private/oof_predictions.csv',index=False)
    summary, per = [], []
    for name,g in p.groupby('candidate'):
        assert len(g)==640 and g.id.is_unique and set(g.id)==set(base.id)
        r = classification_report(g.truth,g.prediction,labels=LABELS,output_dict=True,zero_division=0)
        scores = m.loc[m.candidate==name,'macro_f1']
        summary.append(dict(candidate=name,completed_folds=len(scores),mean_cv_macro_f1=scores.mean(),std_cv_macro_f1=scores.std(ddof=0),pooled_macro_f1=r['macro avg']['f1-score'],pooled_sarcastic_f1=r['sarcastic']['f1-score'],pooled_ambiguous_f1=r['ambiguous']['f1-score'],pooled_non_sarcastic_f1=r['non-sarcastic']['f1-score'],accuracy=r['accuracy']))
        per.extend(dict(candidate=name,label=l,**r[l]) for l in LABELS)
        pd.DataFrame(confusion_matrix(g.truth,g.prediction,labels=LABELS),index=LABELS,columns=LABELS).to_csv(OUT/f'confusion_{name}.csv')
    s = pd.DataFrame(summary).sort_values('mean_cv_macro_f1',ascending=False)
    s.to_csv(OUT/'cv_summary.csv',index=False); pd.DataFrame(per).to_csv(OUT/'per_class_metrics.csv',index=False)
    (OUT/'experiment_config.json').write_text(json.dumps(dict(datasets=['V1','V5'],human_verified_augmentation=False,semantic_weight=SEMANTIC_WEIGHT,pooling='attention-masked mean then L2 normalization',checkpoint_selection='existing validation-selected checkpoints; exploratory non-nested CV',test_access=False),indent=2))
    fig,ax=plt.subplots(figsize=(10,7)); ax.barh(s.candidate,s.mean_cv_macro_f1); ax.axvline(.453577,linestyle='--',label='Previous hybrid LR'); ax.axvline(.47023979,linestyle=':',label='Previous fixed-epoch mBERT fusion'); ax.set(xlim=(0,1),xlabel='Mean CV Macro-F1'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'figures/cv_comparison.png',dpi=180); plt.close(fig)
    print(s.to_string(index=False))
    print('FUSION CV COMPLETE — no test labels read or deployment model replaced.')

if __name__=='__main__': main()
