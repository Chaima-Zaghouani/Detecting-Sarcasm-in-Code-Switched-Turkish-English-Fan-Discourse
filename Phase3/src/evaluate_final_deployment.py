"""Frozen model comparison; training OOF adjustment, retrospective test diagnostics."""
from benchmark_final_fusion import ROOT, load_v2, load_v3, digest
import itertools, json, time, gc
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits
OUT=ROOT/'results/final_deployment'
LABELS=['non-sarcastic','ambiguous','sarcastic']
COLS=['non_sarcastic_score','ambiguous_score','sarcastic_score']
GRID=[.5,1,1.5,2,3,5]
def read(p): return pd.read_csv(p,dtype=str,keep_default_na=False)
def adjust(p,a,s):
    q=np.asarray(p)*[1,a,s]; return q/q.sum(axis=-1,keepdims=True)
def macro(y,p): return f1_score(y,p,labels=LABELS,average='macro',zero_division=0)
def select(d,train):
    assert len(d)==640 and d.id.is_unique and set(d.id)==set(train.id)
    assert d.set_index('id').truth.sort_index().equals(train.set_index('id').ground_truth.sort_index())
    p=d[COLS].to_numpy(float); assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
    assert np.array_equal(np.array(LABELS)[p.argmax(1)],d.prediction)
    assert set(d.fold.astype(int))=={1,2,3}
    rows=[]
    for a,s in itertools.product(GRID,repeat=2):
        pred=np.array(LABELS)[adjust(p,a,s).argmax(1)]
        rows.append(dict(a=a,s=s,mean_cv_macro_f1=np.mean([macro(d.truth[d.fold.astype(int)==f],pred[d.fold.astype(int)==f]) for f in [1,2,3]]),pooled_macro_f1=macro(d.truth,pred),adjustment_size=abs(np.log(a))+abs(np.log(s))))
    return pd.DataFrame(rows).sort_values(['mean_cv_macro_f1','adjustment_size','a','s'],ascending=[False,True,True,True])
def main():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'private').mkdir(exist_ok=True)
    train=read(ROOT/'data/train.csv'); oof=read(ROOT/'results/ensemble/private/oof_scores.csv')
    settings={}
    for name,c in [('v2','hybrid_lr'),('v3','fusion_lr')]:
        grid=select(oof[oof.candidate==c],train); grid.to_csv(OUT/f'{name}_multiplier_search.csv',index=False)
        best=grid.iloc[0]; settings[name]={'ambiguous_multiplier':float(best.a),'sarcastic_multiplier':float(best.s),'selection_oof_macro_f1':float(best.mean_cv_macro_f1)}
    (OUT/'locked_settings.json').write_text(json.dumps(dict(settings=settings,selection='exploratory training OOF optimization, not independent CV',oof_sha256=digest(ROOT/'results/ensemble/private/oof_scores.csv')),indent=2))
    print('LOCKED SETTINGS',settings,flush=True)
    test=read(ROOT/'data/test.csv'); demo=read(ROOT/'data/demonstration/candidate_examples.csv')
    assert len(test)==160 and len(demo)==60 and test.id.is_unique and demo.id.is_unique
    rows=[]
    for name,loader in [('v2',load_v2),('v3',load_v3)]:
        predict,classes,size=loader(); assert set(classes)==set(LABELS)
        order=[classes.index(l) for l in LABELS]; a=settings[name]['ambiguous_multiplier']; s=settings[name]['sarcastic_multiplier']
        with threadpool_limits(limits=1):
            for r in train.head(10).itertuples(index=False): predict(r.parent_comment.strip(),r.reply.strip())
            for dataset,df in [('historical_test',test),('illustrative_demo',demo)]:
                for i,r in enumerate(df.itertuples(index=False),1):
                    start=time.perf_counter_ns(); p=np.asarray(predict(r.parent_comment.strip(),r.reply.strip()),float)[order]; ms=(time.perf_counter_ns()-start)/1e6
                    assert p.shape==(3,) and np.isfinite(p).all() and (p>=0).all() and np.isclose(p.sum(),1)
                    start=time.perf_counter_ns(); q=adjust(p,a,s); extra=(time.perf_counter_ns()-start)/1e6
                    for variant,probs,latency in [(name,p,ms),(name+'_adjusted',q,ms+extra)]:
                        rows.append(dict(dataset=dataset,model=variant,id=r.id,prediction=LABELS[probs.argmax()],confidence=float(probs.max()),latency_ms=latency,artifact_mib=size/1024**2,**dict(zip(COLS,probs))))
                    if i%40==0 or i==len(df): print(name,dataset,i,len(df),flush=True)
        del predict; gc.collect()
    sol=read(ROOT/'data/solution.csv'); assert sol.id.is_unique and set(sol.id)==set(test.id)
    truth=pd.concat([sol[['id','ground_truth']].rename(columns={'ground_truth':'truth'}).assign(dataset='historical_test'),demo[['id','intended_label']].rename(columns={'intended_label':'truth'}).assign(dataset='illustrative_demo')])
    pred=pd.DataFrame(rows).merge(truth,on=['dataset','id'],validate='many_to_one'); assert len(pred)==880 and pred.truth.isin(LABELS).all()
    pred['correct']=pred.prediction.eq(pred.truth); pred.to_csv(OUT/'private/predictions.csv',index=False)
    summary=[]; per=[]
    for (dataset,model),d in pred.groupby(['dataset','model']):
        report=classification_report(d.truth,d.prediction,labels=LABELS,output_dict=True,zero_division=0)
        summary.append(dict(dataset=dataset,model=model,macro_f1=macro(d.truth,d.prediction),accuracy=accuracy_score(d.truth,d.prediction),sarcastic_f1=report['sarcastic']['f1-score'],ambiguous_f1=report['ambiguous']['f1-score'],sarcastic_correct=int((d.correct & d.truth.eq('sarcastic')).sum()),ambiguous_correct=int((d.correct & d.truth.eq('ambiguous')).sum()),mean_latency_ms=d.latency_ms.mean(),p95_latency_ms=d.latency_ms.quantile(.95),artifact_mib=d.artifact_mib.iloc[0]))
        per.extend(dict(dataset=dataset,model=model,label=l,**report[l]) for l in LABELS)
        pd.DataFrame(confusion_matrix(d.truth,d.prediction,labels=LABELS),index=LABELS,columns=LABELS).to_csv(OUT/f'{dataset}_{model}_confusion.csv')
    table=pd.DataFrame(summary); table.to_csv(OUT/'comparison.csv',index=False); pd.DataFrame(per).to_csv(OUT/'per_class_metrics.csv',index=False)
    print(table.to_string(index=False)); print('Retrospective test; illustrative labels unverified; deployment unchanged.')
if __name__=='__main__': main()
