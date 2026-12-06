"""Hybrid TF-IDF + bilingual linguistic cues; CV-only model selection."""
import html, json, re, hashlib, unicodedata, time
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/augmentation_v5/hybrid_models'
MODELS = ROOT / 'models/v5'
MODELS.mkdir(parents=True, exist_ok=True)
PRIVATE = OUT / 'private'
PRIVATE.mkdir(parents=True, exist_ok=True)
LABELS = ['non-sarcastic', 'ambiguous', 'sarcastic']
SEED = 42

def read(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)

def require(ok, msg):
    if not ok: raise ValueError(msg)

def norm(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', html.unescape(str(s))).casefold()).strip()

# Fixed, illustrative bilingual lexicons; not learned from test labels.
POS = set('good great amazing wonderful excellent perfect brilliant love happy nice best fantastic güzel harika mükemmel şahane süper iyi muhteşem müthiş'.split())
NEG = set('bad awful terrible horrible worst hate poor useless disaster stupid disappointing kötü berbat rezalet felaket saçma çöp başarısız'.split())
INTENSE = set('always never literally absolutely totally completely extremely every forever impossible unbelievable her zaman asla kesinlikle tamamen inanılmaz aşırı'.split())
IRONY = ['yeah right', 'as if', 'sure thing', 'of course', 'what a surprise', 'tabii ki', 'aynen öyle', 'hadi canım', 'sanki', 'güya']
TR = set('ama çünkü yani değil için çok biraz şimdi yine zaten bence böyle gerçekten nasıl neden bugün takım maç oyuncu'.split())
EN = set('the a an is are was were this that it they we you i and but because with for not very really just have has'.split())

def words(s): return re.findall(r'[^\W\d_]+', norm(s), flags=re.UNICODE)
def counts(tokens, lex): return sum(t in lex for t in tokens)
def cues(reply, parent):
    r, p = words(reply), words(parent)
    nr, np_ = max(1,len(r)), max(1,len(p))
    rp,rn,pp,pn = counts(r,POS),counts(r,NEG),counts(p,POS),counts(p,NEG)
    low = norm(reply)
    tr,en = counts(r,TR),counts(r,EN)
    return [np.log1p(len(reply)),np.log1p(len(r)),np.log1p(len(p)),rp/nr,rn/nr,pp/np_,pn/np_,
            float(rp>0 and pn>0),float(rn>0 and pp>0),float(rp>0 and rn>0),
            (rp-rn)/nr-(pp-pn)/np_,counts(r,INTENSE)/nr,
            sum(bool(re.search(r'(?<!\w)'+re.escape(x)+r'(?!\w)',low)) for x in IRONY),
            float(bool(re.search(r'(?<!\w)/s(?!\w)',low))),
            reply.count('!'),reply.count('?'),reply.count('...')+reply.count('…'),
            len(re.findall(r'[!?]{2,}',reply)),len(re.findall(r'(\w)\1{2,}',low)),
            sum(c.isupper() for c in reply)/max(1,sum(c.isalpha() for c in reply)),
            sum(c in '😂🤣🙄😏🤡😒' for c in reply),sum(c in '“”\"' for c in reply),
            tr/nr,en/nr,float(tr>0 and en>0),sum(c in 'çğıöşüÇĞİÖŞÜ' for c in reply)/max(1,len(reply))]

def features(df):
    pairs = df[['reply','parent_comment']].apply(lambda c:c.str.strip()).to_numpy(dtype=object)
    numeric = np.asarray([cues(r,p) for r,p in pairs],dtype=float)
    return np.column_stack([pairs,numeric])

def build(y, kind, mult, n_features):
    weights = dict(zip(LABELS,compute_class_weight('balanced',classes=np.array(LABELS),y=y)))
    weights['sarcastic'] *= mult
    blocks = [('rw',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),0),
              ('rc',TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,max_features=35000,sublinear_tf=True),0),
              ('pw',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),1),
              ('pc',TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,max_features=25000,sublinear_tf=True),1),
              ('linguistic',StandardScaler(),list(range(2,n_features)))]
    fusion = ColumnTransformer(blocks,transformer_weights={'pw':.5,'pc':.5,'linguistic':.25},sparse_threshold=1.0)
    clf = LogisticRegression(C=2,class_weight=weights,max_iter=3000,random_state=SEED) if kind=='lr' else LinearSVC(C=1,class_weight=weights,max_iter=10000,random_state=SEED)
    return Pipeline([('features',fusion),('classifier',clf)])

def macro(y,p): return f1_score(y,p,labels=LABELS,average='macro',zero_division=0)

def main():
    train_path=ROOT/'data/train.csv'
    test_path=ROOT/'data/test.csv'
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (train_path,test_path)}
    train=read(train_path); test=read(test_path)
    v5_path=ROOT/'data/augmentation/v5/processed/train_v5.csv'
    prov_path=ROOT/'data/augmentation/v5/provenance/augmentation_provenance.csv'
    datasets={'V1':train,'V5':read(v5_path)}
    prov=read(prov_path)
    require(prov.id.is_unique,'Duplicate provenance IDs')
    prov_ids=set(prov.loc[prov.accepted.str.lower().eq('true'),'id'])
    require(prov_ids==set(datasets['V5'].id)-set(train.id),'Provenance mismatch')
    for p in (v5_path,prov_path): hashes[p]=hashlib.sha256(p.read_bytes()).hexdigest()
    folds=read(ROOT/'results/augmentation/training/validation_fold_assignments.csv')
    require(folds.id.is_unique and set(folds.id)==set(train.id),'Invalid fold IDs')
    fmap=folds.set_index('id').validation_fold.astype(int)
    require(set(fmap)=={1,2,3},'Invalid folds')
    require(len(test)==160 and test.id.is_unique,'Invalid test set')
    expected={'V1':[528,106,6],'V5':[528,106,96]}
    for version,df in datasets.items():
        require(df.ground_truth.value_counts().reindex(LABELS,fill_value=0).tolist()==expected[version], 'Unexpected class counts '+version)
    aug={}
    for version,df in datasets.items():
        require(len(df)=={'V1':640,'V5':730}[version] and df.id.is_unique,'Invalid dataset '+version)
        require(df.ground_truth.isin(LABELS).all() and not df.id.isin(test.id).any(),'Invalid labels or test overlap')
        require(df.set_index('id').loc[train.id, train.columns.drop('id')].equals(train.set_index('id')),'Original rows changed')
        a=df[~df.id.isin(train.id)].copy()
        require(a.id.isin(prov_ids).all(),'Missing provenance')
        for c in ['reply','parent_comment']:
            require(not a[c].map(norm).isin(test[c].map(norm)).any(),'Augmentation test overlap')
            require(not a[c].map(norm).isin(train[c].map(norm)).any(),'Augmentation original train overlap')
            require(a[c].map(norm).is_unique,'Duplicate augmentation text')
        aug[version]=a
    rows=[]; oof=[]; summaries=[]; class_rows=[]
    with threadpool_limits(limits=1):
        for kind in ['lr','svm']:
            for version in datasets:
                for mult in [1,2,5]:
                    name=f'hybrid_{kind}_{version.lower()}_weight{mult}'
                    scores=[]; actual=[]; predicted=[]
                    for fold in [1,2,3]:
                        mask=train.id.map(fmap).eq(fold)
                        tr=train[~mask]; va=train[mask]
                        vp=set(va.parent_comment.map(norm)); vr=set(va.reply.map(norm))
                        require(not set(tr.parent_comment.map(norm)) & vp,'Parent leakage')
                        a=aug[version]; a=a[~a.parent_comment.map(norm).isin(vp)&~a.reply.map(norm).isin(vr)]
                        fit=pd.concat([tr,a],ignore_index=True)
                        require(not fit.id.isin(va.id).any(),'Validation leakage')
                        y=fit.ground_truth.to_numpy(); yt=va.ground_truth.to_numpy()
                        require(set(y)==set(yt)==set(LABELS),'Missing class')
                        X=features(fit); V=features(va)
                        model=build(y,kind,mult,X.shape[1]); start=time.perf_counter()
                        model.fit(X,y); elapsed=time.perf_counter()-start
                        pred=model.predict(V); score=macro(yt,pred); scores.append(score)
                        actual.extend(yt); predicted.extend(pred)
                        rows.append(dict(candidate=name,fold=fold,training_samples=len(fit),synthetic_samples=len(a),validation_samples=len(va),macro_f1=score,accuracy=accuracy_score(yt,pred),sarcastic_f1=f1_score(yt,pred,labels=['sarcastic'],average='macro',zero_division=0),training_seconds=elapsed))
                        oof.extend(dict(candidate=name,fold=fold,id=i,ground_truth=t,prediction=p) for i,t,p in zip(va.id,yt,pred))
                    p,r,f,s=precision_recall_fscore_support(actual,predicted,labels=LABELS,zero_division=0)
                    for label, pp, rr, ff, ss in zip(LABELS,p,r,f,s):
                        class_rows.append(dict(candidate=name,label=label,precision=pp,recall=rr,f1=ff,support=ss))
                    cm=confusion_matrix(actual,predicted,labels=LABELS)
                    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(OUT/f'{name}_confusion.csv')
                    summaries.append(dict(candidate=name,classifier=kind,dataset_version=version,multiplier=mult,mean_macro_f1=np.mean(scores),std_macro_f1=np.std(scores,ddof=1),pooled_macro_f1=macro(actual,predicted),accuracy=accuracy_score(actual,predicted),non_sarcastic_f1=f[0],ambiguous_f1=f[1],sarcastic_f1=f[2],sarcastic_precision=p[2],sarcastic_recall=r[2],sarcastic_support=s[2],sarcastic_predicted=predicted.count('sarcastic')))
                    print(f'{name:28s} CV Macro-F1={np.mean(scores):.6f} | Sarcastic F1={f[2]:.6f}',flush=True)
    leaderboard=pd.DataFrame(summaries).sort_values(['mean_macro_f1','sarcastic_f1','candidate'],ascending=[False,False,True]).reset_index(drop=True)
    leaderboard.insert(0,'rank',np.arange(1,len(leaderboard)+1))
    pd.DataFrame(rows).to_csv(OUT/'cv_folds.csv',index=False)
    o=pd.DataFrame(oof)
    require(not o.duplicated(['candidate','id']).any() and o.groupby('candidate').size().eq(len(train)).all(),'Invalid OOF coverage')
    o.to_csv(PRIVATE/'oof_predictions.csv',index=False)
    leaderboard.to_csv(OUT/'cv_leaderboard.csv',index=False)
    pd.DataFrame(class_rows).to_csv(OUT/'per_class_metrics.csv',index=False)
    # Refit the CV winner for each classifier/dataset pair, not on validation alone.
    winners=leaderboard.groupby(['classifier','dataset_version'],sort=False).head(1)
    winners.to_csv(OUT/'refit_candidates.csv',index=False)
    with threadpool_limits(limits=1):
        for row in winners.itertuples(index=False):
            fit=datasets[row.dataset_version]
            X=features(fit); y=fit.ground_truth.to_numpy()
            model=build(y,row.classifier,row.multiplier,X.shape[1])
            model.fit(X,y)
            joblib.dump(model,MODELS/f'{row.candidate}.joblib',compress=3)
    fig,ax=plt.subplots(figsize=(12,8))
    plot=leaderboard.sort_values('mean_macro_f1')
    ax.barh(plot.candidate,plot.mean_macro_f1)
    ax.set_xlabel('Mean grouped CV Macro-F1'); ax.set_xlim(0,1)
    fig.tight_layout(); fig.savefig(OUT/'cv_macro_f1.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,8))
    plot.set_index('candidate')[['non_sarcastic_f1','ambiguous_f1','sarcastic_f1']].plot.barh(ax=ax)
    ax.set_xlabel('Pooled out-of-fold F1'); ax.set_xlim(0,1)
    fig.tight_layout(); fig.savefig(OUT/'cv_per_class_f1.png',dpi=180); plt.close(fig)
    for path,digest in hashes.items(): require(hashlib.sha256(path.read_bytes()).hexdigest()==digest,'Original file changed')
    (OUT/'selection.json').write_text(json.dumps({'best_hybrid':str(leaderboard.iloc[0].candidate),'selection_metric':'mean_macro_f1','hybrid_configurations':len(leaderboard),'test_labels_used':False,'synthetic_human_verified':False,'linguistic_weight':.25,'limitations':['Exploratory repeated CV selection','Lexicon cues are heuristic','Original test previously examined','V5 labels and source provenance unverified; everyday-domain mismatch']},indent=2),encoding='utf-8')
    print('\nHYBRID LEADERBOARD\n',leaderboard.to_string(index=False))
    print('\nNONZERO SARCASTIC F1\n',leaderboard[leaderboard.sarcastic_f1>0].to_string(index=False))
    print('\nREFITTED MODELS\n',winners[['candidate','mean_macro_f1']].to_string(index=False))
    print('\nHYBRID CV COMPLETE — no test labels read or deployment model replaced.')

if __name__=='__main__': main()
