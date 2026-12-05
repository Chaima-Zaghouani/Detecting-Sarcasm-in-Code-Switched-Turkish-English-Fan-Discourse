"""Retrospective evaluation of frozen V2/V3; no fitting or tuning."""
from benchmark_final_fusion import ROOT, load_v2, load_v3, digest
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = ROOT / 'results/final_fusion_evaluation'
LABELS = ['non-sarcastic', 'ambiguous', 'sarcastic']

def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def main():
    test = read(ROOT/'data/test.csv')
    truth = read(ROOT/'data/solution.csv')
    require(len(test)==160 and test.id.is_unique, 'Unexpected test IDs')
    require(truth.id.is_unique and set(truth.id)==set(test.id), 'Solution ID mismatch')
    require(set(truth.ground_truth)==set(LABELS), 'Unexpected labels')
    require(truth.Usage.value_counts().to_dict()=={'Public':80,'Private':80}, 'Unexpected splits')
    require(not test.reply.str.strip().eq('').any(), 'Empty test reply')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'private').mkdir(exist_ok=True)
    (OUT/'figures').mkdir(exist_ok=True)
    rows=[]
    # Generate all predictions before joining ground truth.
    for name, loader in [('v2',load_v2),('v3',load_v3)]:
        predict, classes, _ = loader()
        require(set(classes)==set(LABELS), 'Class mismatch')
        with threadpool_limits(limits=1):
            for i,r in enumerate(test.itertuples(index=False),1):
                p=np.asarray(predict(r.parent_comment.strip(),r.reply.strip()),dtype=float)
                require(p.shape==(3,) and np.isfinite(p).all() and (p>=0).all() and np.isclose(p.sum(),1), 'Invalid probabilities: '+r.id)
                rows.append(dict(model=name,id=r.id,prediction=classes[int(p.argmax())],confidence=float(p.max()),**{f'prob_{c}':float(v) for c,v in zip(classes,p)}))
                if i%40==0: print(f'{name}: {i}/160',flush=True)
        del predict
    pred=pd.DataFrame(rows)
    require(len(pred)==320 and not pred.duplicated(['model','id']).any(),'Incomplete predictions')
    pred=pred.merge(truth[['id','ground_truth','Usage']],on='id',validate='many_to_one')
    pred['correct']=pred.prediction.eq(pred.ground_truth)
    pred.to_csv(OUT/'private/test_predictions.csv',index=False)
    pred[~pred.correct].to_csv(OUT/'private/errors.csv',index=False)
    metrics=[]; per=[]
    for name in ['v2','v3']:
        for split in ['Full','Public','Private']:
            d=pred[pred.model.eq(name)]
            if split!='Full': d=d[d.Usage.eq(split)]
            y,p=d.ground_truth,d.prediction
            report=classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0)
            metrics.append(dict(model=name,split=split,samples=len(d),correct=int(d.correct.sum()),macro_f1=f1_score(y,p,labels=LABELS,average='macro',zero_division=0),accuracy=accuracy_score(y,p),weighted_f1=f1_score(y,p,labels=LABELS,average='weighted',zero_division=0),**{c.replace('-','_')+'_f1':report[c]['f1-score'] for c in LABELS}))
            for c in LABELS: per.append(dict(model=name,split=split,label=c,**report[c]))
            cm=confusion_matrix(y,p,labels=LABELS)
            pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(OUT/f'confusion_{name}_{split.lower()}.csv')
            if split=='Full':
                fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax)
                ax.set_xticks(range(3),LABELS,rotation=25,ha='right'); ax.set_yticks(range(3),LABELS)
                ax.set(xlabel='Predicted',ylabel='Actual',title=f'SarcasmLens {name.upper()} — full test')
                for i in range(3):
                    for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
                fig.tight_layout(); fig.savefig(OUT/'figures'/f'confusion_{name}.png',dpi=180); plt.close(fig)
    m=pd.DataFrame(metrics); m.to_csv(OUT/'all_metrics.csv',index=False)
    pd.DataFrame(per).to_csv(OUT/'per_class_metrics.csv',index=False)
    full=m[m.split.eq('Full')].copy()
    bench=pd.read_csv(ROOT/'results/final_fusion_benchmark/benchmark_comparison.csv')
    comparison=full.merge(bench,on='model',validate='one_to_one',suffixes=('','_benchmark'))
    comparison.to_csv(OUT/'final_model_comparison.csv',index=False)
    a=pred[pred.model.eq('v2')]; b=pred[pred.model.eq('v3')]
    pair=a.merge(b,on=['id','ground_truth','Usage'],validate='one_to_one',suffixes=('_v2','_v3'))
    pair.to_csv(OUT/'private/paired_predictions.csv',index=False)
    transitions=dict(both_correct=int((pair.correct_v2 & pair.correct_v3).sum()),v2_only_correct=int((pair.correct_v2 & ~pair.correct_v3).sum()),v3_only_correct=int((~pair.correct_v2 & pair.correct_v3).sum()),both_wrong=int((~pair.correct_v2 & ~pair.correct_v3).sum()),prediction_agreement=float(pair.prediction_v2.eq(pair.prediction_v3).mean()))
    # Check against previously recorded V2 deployment predictions, if available.
    refpath=ROOT/'results/deployment_audit/private/all_test_predictions.csv'
    parity=None
    if refpath.exists():
        ref=read(refpath); require(ref.id.is_unique and set(ref.id)==set(test.id),'Reference IDs mismatch')
        parity=bool(a.set_index('id').prediction.eq(ref.set_index('id').prediction.reindex(a.id).set_axis(a.id)).all())
    summary=dict(evaluation='retrospective; test previously examined',test_samples=160,training_or_tuning=False,device='CPU FP32',threads=1,labels=LABELS,probabilities_calibrated=False,test_sha256=digest(ROOT/'data/test.csv'),solution_sha256=digest(ROOT/'data/solution.csv'),v2_reference_prediction_parity=parity,**transitions)
    (OUT/'evaluation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,4)); full.set_index('model')[['macro_f1','non_sarcastic_f1','ambiguous_f1','sarcastic_f1']].T.plot.bar(ax=ax); ax.set_ylim(0,1); ax.set_ylabel('F1'); ax.tick_params(axis='x',rotation=15); fig.tight_layout(); fig.savefig(OUT/'figures/f1_comparison.png',dpi=180); plt.close(fig)
    print('\nFULL TEST AND SPLITS\n',m.to_string(index=False)); print('\n',json.dumps(summary,indent=2)); print('Saved:',OUT)
    if parity is False: print('WARNING: V2 predictions differ from prior deployment audit; investigate before selecting a model.')

if __name__=='__main__': main()
