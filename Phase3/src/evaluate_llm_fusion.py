from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from itertools import product
ROOT=Path(__file__).resolve().parents[1]
LABELS=['non-sarcastic','ambiguous','sarcastic']
COLS=['non_sarcastic_score','ambiguous_score','sarcastic_score']
def run(a,b,out):
    out.mkdir(parents=True,exist_ok=True)
    a=a[a.candidate=='hybrid_lr'].copy()
    assert len(a)==640 and a.id.is_unique
    assert np.allclose(a[COLS].sum(axis=1),1)
    assert np.isfinite(a[COLS]).all().all()
    rows=[]; settings=[]; preds=[]
    for name in sorted(b.candidate.unique()):
        q=b[b.candidate==name]
        assert len(q)==640 and q.id.is_unique
        d=a.merge(q,on=['id','fold','truth'],validate='one_to_one',suffixes=('_lr','_llm'))
        assert len(d)==640
        p=d[COLS].to_numpy(); y=d.truth.to_numpy(); z=np.array([LABELS.index(x) for x in d.prediction_llm]); one=np.eye(3)[z]
        def predict(w,margin,amb,sarc):
            s=p*np.array([1,amb,sarc]); s=s/s.sum(1,keepdims=True)
            ss=np.sort(s,axis=1); gate=(ss[:,-1]-ss[:,-2]<=margin)
            v=s*(1-w*gate[:,None])+one*w*gate[:,None]
            return np.array(LABELS)[v.argmax(1)],gate
        for fold in sorted(d.fold.unique()):
            tr=d.fold.to_numpy()!=fold; va=~tr
            grid=list(product([0,.05,.1,.2,.3,.5],[.1,.3,1.0],[1,1.5,2],[.5,1,2]))
            def score(t): return f1_score(y[tr],predict(*t)[0][tr],labels=LABELS,average='macro',zero_division=0)
            best=max(grid,key=score)
            settings.append(dict(candidate=name,fold=fold,weight=best[0],margin=best[1],amb_multiplier=best[2],sarc_multiplier=best[3],selection_f1=score(best)))
            for method,t in [('original',(0,1,1,1)),('adjusted',(0,1,1.5,.5)),('fusion',best)]:
                pred,gate=predict(*t); yy=y[va]; pp=pred[va]
                f=f1_score(yy,pp,labels=LABELS,average=None,zero_division=0)
                rows.append(dict(candidate=name,method=method,fold=fold,macro_f1=f.mean(),accuracy=accuracy_score(yy,pp),sarcastic_f1=f[2],ambiguous_f1=f[1],consultation_rate=gate[va].mean() if t[0]>0 else 0))
                preds.extend(dict(candidate=name,method=method,fold=fold,id=i,truth=j,prediction=k) for i,j,k in zip(d.id[va],yy,pp))
    r=pd.DataFrame(rows); r.to_csv(out/'fold_metrics.csv',index=False)
    pd.DataFrame(settings).to_csv(out/'selected_settings.csv',index=False)
    (out/'private').mkdir(exist_ok=True); pd.DataFrame(preds).to_csv(out/'private/predictions.csv',index=False)
    s=r.groupby(['candidate','method']).mean(numeric_only=True).drop(columns='fold').sort_values('macro_f1',ascending=False); s.to_csv(out/'summary.csv'); print(s.to_string())
if __name__=='__main__':
    run(pd.read_csv(ROOT/'results/ensemble/private/oof_scores.csv'),pd.read_csv(ROOT/'results/local_llm/evaluation/private/predictions.csv'),ROOT/'results/llm_fusion')
