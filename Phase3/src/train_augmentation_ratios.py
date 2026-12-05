"""CV-only augmentation sensitivity experiment; run from Phase3."""
import argparse, hashlib, html, json, re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/augmentation_ratios'
PRIVATE = OUT / 'private'
PRIVATE.mkdir(parents=True, exist_ok=True)
LABELS = ['non-sarcastic', 'ambiguous', 'sarcastic']
RATIOS = [0, 10, 25, 50, 100, 150, 194]
MULTIPLIERS = [1, 2, 5]
SEED = 42

def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def norm(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', html.unescape(str(s))).casefold()).strip()

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

train = read(ROOT / 'data/train.csv')
v2 = read(ROOT / 'data/augmentation/processed/train_v2.csv')
v3 = read(ROOT / 'data/augmentation/processed/train_v3.csv')
folds = read(ROOT / 'results/augmentation/training/validation_fold_assignments.csv')
for df in (train, v2, v3, folds):
    require(df.id.is_unique, 'Duplicate IDs')
require(len(train)==640 and len(v2)==834 and len(v3)==928, 'Unexpected dataset sizes')
require(set(folds.id)==set(train.id), 'Fold IDs mismatch')
for df in (v2, v3):
    require(df.set_index('id').loc[train.id, train.columns.drop('id')].reset_index(drop=True).equals(train.drop(columns='id').reset_index(drop=True)), 'Original rows changed')
aug = v2[~v2.id.isin(train.id)].copy()
require(len(aug)==194 and aug.ground_truth.eq('sarcastic').all(), 'Invalid augmentation')
require(v3.set_index('id').loc[v2.id, ['parent_comment','reply','ground_truth']].reset_index(drop=True).equals(v2[['parent_comment','reply','ground_truth']].reset_index(drop=True)), 'V2/V3 mismatch')
require(train.ground_truth.isin(LABELS).all(), 'Invalid labels')
fold_map = folds.set_index('id').validation_fold.astype(int)
require(set(fold_map)=={1,2,3}, 'Invalid folds')
# Nested deterministic subsets; the same subsets are used by every architecture.
aug = aug.sample(frac=1, random_state=SEED).reset_index(drop=True)
idx = {s:i for i,s in enumerate(v3.id)}
meta = json.loads((ROOT/'results/transformer_models/experiment_summary.json').read_text(encoding='utf-8'))
embeddings = {}
for key in ['mbert','xlmr']:
    m = meta['encoders'][key]
    payload = {'model':m['model_name'], 'revision':m['revision'], 'max_length':m['max_length'], 'pooling':'attention_masked_mean', 'input':'parent_reply_pair', 'rows':v3[['id','parent_comment','reply']].to_dict(orient='records')}
    fingerprint = hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode('utf-8')).hexdigest()
    path = ROOT/'results/transformer_models/private/embedding_cache'/f'{key}_train_{fingerprint[:16]}.npy'
    require(path.exists(), f'Exact embedding cache missing: {path}')
    x = np.load(path,allow_pickle=False)
    require(x.shape==(len(v3),m['embedding_dimension']) and np.isfinite(x).all(), 'Invalid embeddings')
    embeddings[key]=x

def features(df, arch):
    if arch in embeddings:
        return embeddings[arch][[idx[s] for s in df.id]]
    return df[['reply','parent_comment']].apply(lambda c:c.str.strip()).to_numpy(dtype=object)

def build(arch, y, multiplier):
    weights = dict(zip(LABELS, compute_class_weight('balanced', classes=np.array(LABELS), y=y)))
    weights['sarcastic'] *= multiplier
    lr = LogisticRegression(C=1.0 if arch in embeddings else 2.0, class_weight=weights, max_iter=3000, random_state=SEED)
    if arch in embeddings:
        return Pipeline([('scaler',StandardScaler()),('lr',lr)])
    transformers=[('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),0),('char',TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,max_features=35000,sublinear_tf=True),0)]
    tw={}
    if arch=='context':
        transformers.append(('parent',TfidfVectorizer(ngram_range=(1,2),min_df=2),1))
        tw['parent']=0.5
    return Pipeline([('features',ColumnTransformer(transformers,transformer_weights=tw)),('lr',lr)])

def score(y,p):
    return f1_score(y,p,labels=LABELS,average='macro',zero_division=0)

rows=[]; oof=[]; summaries=[]
with threadpool_limits(limits=1):
    for arch in ['reply','context','mbert','xlmr']:
        for n in RATIOS:
            for mult in MULTIPLIERS:
                name=f'{arch}_aug{n}_weight{mult}'
                local=[]; actual=[]; predicted=[]
                for fold in [1,2,3]:
                    mask=train.id.map(fold_map).eq(fold)
                    tr=train[~mask]; va=train[mask]
                    vp=set(va.parent_comment.map(norm)); vr=set(va.reply.map(norm))
                    require(not set(tr.parent_comment.map(norm)) & vp, 'Grouped fold parent overlap')
                    a=aug.iloc[:n]
                    a=a[~a.parent_comment.map(norm).isin(vp)&~a.reply.map(norm).isin(vr)]
                    fit=pd.concat([tr,a],ignore_index=True)
                    y=fit.ground_truth.to_numpy(); yt=va.ground_truth.to_numpy()
                    require(set(y)==set(LABELS) and set(yt)==set(LABELS),'Missing class in fold')
                    model=build(arch,y,mult)
                    model.fit(features(fit,arch),y)
                    p=model.predict(features(va,arch))
                    f=score(yt,p); local.append(f); actual.extend(yt); predicted.extend(p)
                    rows.append(dict(candidate=name,architecture=arch,augmentation=n,multiplier=mult,fold=fold,synthetic_used=len(a),macro_f1=f,accuracy=accuracy_score(yt,p),sarcastic_f1=f1_score(yt,p,labels=['sarcastic'],average='macro',zero_division=0)))
                    oof.extend(dict(candidate=name,fold=fold,id=i,ground_truth=t,prediction=q) for i,t,q in zip(va.id,yt,p))
                pr,rc,fs,sup=precision_recall_fscore_support(actual,predicted,labels=LABELS,zero_division=0)
                summaries.append(dict(candidate=name,architecture=arch,augmentation=n,multiplier=mult,mean_macro_f1=np.mean(local),std_macro_f1=np.std(local,ddof=1),pooled_macro_f1=score(actual,predicted),sarcastic_f1=fs[2],sarcastic_precision=pr[2],sarcastic_recall=rc[2],sarcastic_support=sup[2],sarcastic_predicted=int(np.sum(np.array(predicted)=='sarcastic')),ambiguous_f1=fs[1],accuracy=accuracy_score(actual,predicted)))
                print(f'{name:30s} CV Macro-F1={np.mean(local):.6f} | Sarcastic F1={fs[2]:.6f}',flush=True)
                pd.DataFrame(rows).to_csv(OUT/'cv_folds.csv',index=False)
                pd.DataFrame(summaries).to_csv(OUT/'cv_summary_partial.csv',index=False)
summary=pd.DataFrame(summaries).sort_values(['mean_macro_f1','sarcastic_f1','candidate'],ascending=[False,False,True]).reset_index(drop=True)
summary.insert(0,'rank',np.arange(1,len(summary)+1))
summary.to_csv(OUT/'cv_leaderboard.csv',index=False)
pd.DataFrame(oof).to_csv(PRIVATE/'oof_predictions.csv',index=False)
aug[['id']].assign(subset_order=np.arange(1,len(aug)+1)).to_csv(PRIVATE/'augmentation_order.csv',index=False)
(OUT/'selection.json').write_text(json.dumps({'selected_candidate':summary.iloc[0].candidate,'selection_metric':'mean grouped CV macro F1','secondary_metric':'pooled sarcastic F1','test_labels_used':False,'synthetic_human_verified':False,'seed':SEED,'configurations':len(summary)},indent=2),encoding='utf-8')
print('\nTOP 15 CONFIGURATIONS\n',summary.head(15).to_string(index=False))
print('\nCONFIGURATIONS WITH NONZERO SARCASTIC F1\n',summary[summary.sarcastic_f1>0].head(15).to_string(index=False))
print('\nCV OPTIMIZATION COMPLETE — no test evaluation or deployment replacement performed.')
