"""Select lightweight adjustment on training OOF only; historical test diagnostics."""
import itertools,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,accuracy_score,classification_report,confusion_matrix
from inference import load_model,predict
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/deployment_adjustment'
LABELS=['non-sarcastic','ambiguous','sarcastic']
COLS=['non_sarcastic_score','ambiguous_score','sarcastic_score']
GRID=[.5,1,1.5,2,3,5]
def adjust(p,a,s):
    q=np.asarray(p,dtype=float)*[1,a,s]
    return q/q.sum(axis=-1,keepdims=True)
def labels(p): return np.array(LABELS)[p.argmax(axis=1)]
def macro(y,p): return f1_score(y,p,labels=LABELS,average='macro',zero_division=0)
def main():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'private').mkdir(exist_ok=True)
    d=pd.read_csv(ROOT/'results/ensemble/private/oof_scores.csv'); d=d[d.candidate=='hybrid_lr'].copy()
    train=pd.read_csv(ROOT/'data/train.csv',dtype={'id':str})
    assert len(d)==640 and d.id.is_unique and set(d.id)==set(train.id)
    assert d.set_index('id').truth.sort_index().equals(train.set_index('id').ground_truth.sort_index())
    p=d[COLS].to_numpy(); assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
    assert np.array_equal(labels(p),d.prediction.to_numpy())
    rows=[]
    for a,s in itertools.product(GRID,repeat=2):
        pred=labels(adjust(p,a,s)); scores=[macro(d.truth[d.fold==f],pred[d.fold==f]) for f in [1,2,3]]
        rows.append(dict(ambiguous_multiplier=a,sarcastic_multiplier=s,mean_cv_macro_f1=np.mean(scores),pooled_macro_f1=macro(d.truth,pred),accuracy=accuracy_score(d.truth,pred),adjustment_size=abs(np.log(a))+abs(np.log(s))))
    grid=pd.DataFrame(rows).sort_values(['mean_cv_macro_f1','adjustment_size','ambiguous_multiplier','sarcastic_multiplier'],ascending=[False,True,True,True]); grid.to_csv(OUT/'multiplier_search.csv',index=False)
    best=grid.iloc[0]; a,s=float(best.ambiguous_multiplier),float(best.sarcastic_multiplier)
    config=dict(ambiguous_multiplier=a,sarcastic_multiplier=s,non_sarcastic_multiplier=1,margin_threshold=.1,selection='original training OOF; exploratory refit selection',confidence_calibrated=False)
    model,meta=load_model(); config['model_sha256']=meta['sha256']; (OUT/'candidate_config.json').write_text(json.dumps(config,indent=2))
    print('LOCKED SETTINGS',config,flush=True)
    test=pd.read_csv(ROOT/'data/test.csv',keep_default_na=False); sol=pd.read_csv(ROOT/'data/solution.csv',keep_default_na=False)
    assert len(test)==len(sol)==160 and test.id.is_unique and sol.id.is_unique and set(test.id)==set(sol.id)
    test=test.merge(sol[['id','ground_truth']],on='id',validate='one_to_one')
    demo=pd.read_csv(ROOT/'data/demonstration/candidate_examples.csv',keep_default_na=False)
    summary=[]; per=[]; coverage=[]
    for name,df,target in [('historical_test',test,'ground_truth'),('illustrative_demo',demo,'intended_label')]:
        assert df.id.is_unique and df[target].isin(LABELS).all()
        records=[]
        for r in df.itertuples(index=False):
            result=predict(model,r.parent_comment,r.reply); raw=np.array([result['probabilities'][l] for l in LABELS]); start=time.perf_counter_ns(); q=adjust(raw,a,s); elapsed=(time.perf_counter_ns()-start)/1e6
            records.append(dict(id=r.id,truth=getattr(r,target),original=LABELS[raw.argmax()],adjusted=LABELS[q.argmax()],original_margin=float(np.sort(raw)[-1]-np.sort(raw)[-2]),adjusted_margin=float(np.sort(q)[-1]-np.sort(q)[-2]),original_latency_ms=result['latency_ms'],adjusted_latency_ms=result['latency_ms']+elapsed,**dict(zip(COLS,q))))
        out=pd.DataFrame(records); out.to_csv(OUT/'private'/f'{name}_predictions.csv',index=False)
        for kind in ['original','adjusted']:
            y=out.truth; pred=out[kind]; report=classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0)
            summary.append(dict(dataset=name,model=kind,macro_f1=macro(y,pred),accuracy=accuracy_score(y,pred),sarcastic_f1=report['sarcastic']['f1-score'],ambiguous_f1=report['ambiguous']['f1-score'],mean_latency_ms=out[kind+'_latency_ms'].mean(),p95_latency_ms=out[kind+'_latency_ms'].quantile(.95)))
            per.extend(dict(dataset=name,model=kind,label=l,**report[l]) for l in LABELS)
            pd.DataFrame(confusion_matrix(y,pred,labels=LABELS),index=LABELS,columns=LABELS).to_csv(OUT/f'{name}_{kind}_confusion.csv')
            for threshold in [0,.1,.2,.3]:
                mask=out[kind+'_margin']>=threshold
                coverage.append(dict(dataset=name,model=kind,threshold=threshold,coverage=mask.mean(),accepted=int(mask.sum()),accepted_accuracy=accuracy_score(y[mask],pred[mask]) if mask.any() else None))
    table=pd.DataFrame(summary); table.to_csv(OUT/'comparison.csv',index=False); pd.DataFrame(per).to_csv(OUT/'per_class_metrics.csv',index=False); pd.DataFrame(coverage).to_csv(OUT/'uncertainty_coverage.csv',index=False)
    print(table.to_string(index=False)); print('COMPLETE — historical test is retrospective; demo labels unverified; deployment unchanged.')
if __name__=='__main__': main()
