"""Final retrospective evaluation; reuse exact hybrid feature implementation."""
import json, time, hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score, f1_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import train_hybrid_models as h

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/final_models'
MODELS = ROOT/'models'
LABELS = h.LABELS
CANDIDATES = [('reply_aug0_weight1','reply','V1',1),('reply_aug0_weight2','reply','V1',2),('hybrid_svm_v1_weight1','svm','V1',1),('hybrid_lr_v1_weight1','lr','V1',1),('hybrid_lr_v2_weight1','lr','V2',1),('hybrid_lr_v3_weight1','lr','V3',1)]

def reply_features(df):
    return df[['reply','parent_comment']].apply(lambda c:c.str.strip()).to_numpy(dtype=object)

def reply_model(y,mult):
    weights=dict(zip(LABELS,compute_class_weight('balanced',classes=np.array(LABELS),y=y)))
    weights['sarcastic']*=mult
    return Pipeline([('features',ColumnTransformer([('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),0),('char',TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,max_features=35000,sublinear_tf=True),0)])),('lr',LogisticRegression(C=2,class_weight=weights,max_iter=3000,random_state=42))])

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save_json(p,d): p.write_text(json.dumps(d,indent=2),encoding='utf-8')

def main():
    for p in [OUT,OUT/'private',OUT/'figures',MODELS]: p.mkdir(parents=True,exist_ok=True)
    paths=[ROOT/'data/train.csv',ROOT/'data/test.csv',ROOT/'data/solution.csv']
    hashes={p:digest(p) for p in paths}
    train,test=map(h.read,paths[:2])
    datasets={'V1':train,'V2':h.read(ROOT/'data/augmentation/processed/train_v2.csv'),'V3':h.read(ROOT/'data/augmentation/processed/train_v3.csv')}
    prov=h.read(ROOT/'data/augmentation/processed/augmentation_provenance.csv')
    h.require(len(test)==160 and test.id.is_unique,'Invalid test')
    for v,df in datasets.items():
        h.require(len(df)=={'V1':640,'V2':834,'V3':928}[v] and df.id.is_unique,'Invalid dataset '+v)
        h.require(df.ground_truth.isin(LABELS).all() and not df.id.isin(test.id).any(),'Invalid labels or overlap')
        h.require(df[df.id.isin(train.id)].reset_index(drop=True).equals(train.reset_index(drop=True)),'Original rows changed')
        a=df[~df.id.isin(train.id)]
        h.require(a.id.isin(prov.id).all(),'Missing provenance')
        for c in ['reply','parent_comment']: h.require(not a[c].map(h.norm).isin(test[c].map(h.norm)).any(),'Synthetic overlap')
    cv=pd.concat([pd.read_csv(ROOT/'results/augmentation_ratios/cv_leaderboard.csv'),pd.read_csv(ROOT/'results/hybrid_models/cv_leaderboard.csv')],ignore_index=True).set_index('candidate')
    names=[c[0] for c in CANDIDATES]
    chosen=cv.loc[names].reset_index().sort_values(['mean_macro_f1','sarcastic_f1','candidate'],ascending=[False,False,True]).iloc[0].candidate
    save_json(OUT/'selection_before_test.json',{'selected_candidate':chosen,'criterion':'mean CV macro F1, pooled sarcastic F1, candidate name','retrospective':True})
    print('Validation-selected candidate:',chosen)
    # Fit every finalist before reading solution labels.
    fitted={}
    with threadpool_limits(limits=1):
        for name,kind,v,mult in CANDIDATES:
            df=datasets[v]; y=df.ground_truth.to_numpy(); fn=reply_features if kind=='reply' else h.features
            X=fn(df); model=reply_model(y,mult) if kind=='reply' else h.build(y,kind,mult,X.shape[1])
            start=time.perf_counter(); model.fit(X,y); seconds=time.perf_counter()-start
            path=MODELS/f'sarcasmlens_final_{name}.joblib'; joblib.dump(model,path,compress=3)
            fitted[name]=(joblib.load(path),fn,path,seconds,v,kind,mult)
    solution=h.read(paths[2]); h.require(solution.id.is_unique and set(solution.id)==set(test.id),'Solution mismatch')
    y=solution.set_index('id').loc[test.id,'ground_truth'].to_numpy(); h.require(set(y)==set(LABELS),'Invalid test labels')
    rows=[]; classes=[]; predictions=[]; timings=[]
    with threadpool_limits(limits=1):
        for name,(model,fn,path,seconds,v,kind,mult) in fitted.items():
            X=fn(test); pred=model.predict(X); proba=hasattr(model,'predict_proba')
            for i in range(10): model.predict(fn(test.iloc[[i]]))
            times=[]
            for repeat in range(3):
                for i in range(len(test)):
                    start=time.perf_counter_ns(); model.predict(fn(test.iloc[[i]])); ms=(time.perf_counter_ns()-start)/1e6
                    times.append(ms); timings.append(dict(candidate=name,repeat=repeat+1,latency_ms=ms))
            p,r,f,s=precision_recall_fscore_support(y,pred,labels=LABELS,zero_division=0)
            row=dict(candidate=name,dataset_version=v,training_samples=len(datasets[v]),mean_cv_macro_f1=float(cv.loc[name,'mean_macro_f1']),cv_sarcastic_f1=float(cv.loc[name,'sarcastic_f1']),test_macro_f1=f1_score(y,pred,labels=LABELS,average='macro',zero_division=0),accuracy=accuracy_score(y,pred),non_sarcastic_f1=f[0],ambiguous_f1=f[1],sarcastic_f1=f[2],sarcastic_precision=p[2],sarcastic_recall=r[2],mean_latency_ms=float(np.mean(times)),p95_latency_ms=float(np.percentile(times,95)),model_size_mib=path.stat().st_size/1024**2,training_seconds=seconds,supports_predict_proba=proba,selected_by_cv=name==chosen)
            rows.append(row)
            save_json(path.with_suffix('.json'),{**row,'model_file':path.name,'sha256':digest(path),'input_adapter':'reply_features' if kind=='reply' else 'train_hybrid_models.features','confidence_calibrated':False,'test_evaluation':'retrospective','synthetic_human_verified':False,'class_order':model.classes_.tolist(),'weight_multiplier':mult,'latency_operation':'input formatting + predict'})
            for j,label in enumerate(LABELS): classes.append(dict(candidate=name,label=label,precision=p[j],recall=r[j],f1=f[j],support=s[j]))
            predictions.extend(dict(candidate=name,id=i,ground_truth=t,prediction=z) for i,t,z in zip(test.id,y,pred))
            cm=confusion_matrix(y,pred,labels=LABELS); pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(OUT/f'confusion_matrix_{name}.csv')
            fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(3),LABELS,rotation=25,ha='right'); ax.set_yticks(range(3),LABELS); ax.set(xlabel='Predicted',ylabel='Actual',title=name)
            for i in range(3):
                for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
            fig.tight_layout(); fig.savefig(OUT/'figures'/f'confusion_matrix_{name}.png',dpi=200); plt.close(fig)
            print(name, f"Macro-F1={row['test_macro_f1']:.6f} | Sarcastic F1={f[2]:.6f} | Latency={row['mean_latency_ms']:.3f} ms",flush=True)
    result=pd.DataFrame(rows).sort_values('mean_cv_macro_f1',ascending=False)
    result.to_csv(OUT/'final_model_comparison.csv',index=False); pd.DataFrame(classes).to_csv(OUT/'per_class_metrics.csv',index=False); pd.DataFrame(predictions).to_csv(OUT/'private/test_predictions.csv',index=False); pd.DataFrame(timings).to_csv(OUT/'latency_measurements.csv',index=False)
    for metric in ['test_macro_f1','sarcastic_f1','mean_latency_ms']:
        fig,ax=plt.subplots(figsize=(9,4)); ax.barh(result.candidate,result[metric]); ax.invert_yaxis(); ax.set_xlabel(metric); fig.tight_layout(); fig.savefig(OUT/'figures'/f'{metric}.png',dpi=200); plt.close(fig)
    # Audit identical SVM weighting predictions from the existing CV run.
    oof=pd.read_csv(ROOT/'results/hybrid_models/private/oof_predictions.csv'); audit=oof[oof.candidate.isin([f'hybrid_svm_v1_weight{i}' for i in [1,2,5]])].pivot(index='id',columns='candidate',values='prediction'); h.require(len(audit)==640 and not audit.isna().any().any(),'Incomplete SVM audit')
    save_json(OUT/'svm_weight_audit.json',{'identical_oof_predictions':bool(audit.nunique(axis=1).eq(1).all()),'note':'Identical predictions do not establish identical fitted parameters.'})
    for path,sha in hashes.items(): h.require(digest(path)==sha,'Original file changed')
    print('\nFINAL MODEL COMPARISON\n',result.to_string(index=False)); print('\nCV-selected candidate:',chosen); print('Original files unchanged. Existing deployment model preserved.'); print('FINAL EVALUATION COMPLETE')

if __name__=='__main__': main()
