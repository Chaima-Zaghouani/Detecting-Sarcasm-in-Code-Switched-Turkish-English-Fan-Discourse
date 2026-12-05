"""Isolated CPU benchmark, original training inputs only; no test labels."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse, hashlib, json, subprocess, sys, time, threading, platform
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/final_fusion_benchmark'

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def load_v3():
    import torch, joblib
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from scipy.sparse import csr_matrix,hstack
    from sklearn.preprocessing import normalize
    from sarcasm_features import features
    torch.set_num_threads(1)
    path=ROOT/'models/sarcasmlens_v3'
    meta=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
    for name,sha in meta['artifact_sha256'].items():
        if digest(path/name.replace('\\','/'))!=sha: raise ValueError('Checksum mismatch: '+name)
    model=AutoModelForSequenceClassification.from_pretrained(path/'encoder',local_files_only=True,use_kernels=False).cpu().float().eval()
    model.set_use_kernels(False)
    tok=AutoTokenizer.from_pretrained(path/'encoder',local_files_only=True)
    b=joblib.load(path/'fusion_classifier.joblib')
    clf=b['classifier']
    if list(clf.classes_)!=meta['classes']: raise ValueError('Class order mismatch')
    def predict(parent,reply):
        df=pd.DataFrame([dict(parent_comment=parent,reply=reply)])
        x=tok([parent],[reply],padding=True,truncation=True,max_length=128,return_tensors='pt')
        with torch.inference_mode():
            hidden=model.base_model(**x,return_dict=True).last_hidden_state.float()
            mask=x['attention_mask'].unsqueeze(-1).float()
            z=normalize(((hidden*mask).sum(1)/mask.sum(1).clamp_min(1)).numpy())
        a=b['transformer'].transform(features(df))
        p=clf.predict_proba(hstack([csr_matrix(a),csr_matrix(z*b['semantic_weight'])],format='csr'))[0]
        return p
    return predict,list(clf.classes_),sum(p.stat().st_size for p in path.rglob('*') if p.is_file())

def load_v2():
    from inference import load_model
    from sarcasm_features import features
    model,_=load_model()
    def predict(parent,reply):
        return model.predict_proba(features(pd.DataFrame([dict(parent_comment=parent,reply=reply)])))[0]
    return predict,list(model.classes_),sum((ROOT/'models'/n).stat().st_size for n in ['sarcasmlens_v2.joblib','sarcasmlens_v2_metadata.json'])

def worker(name):
    df=pd.read_csv(ROOT/'data/train.csv',usecols=['id','parent_comment','reply'],dtype=str,keep_default_na=False)
    df=df[df.reply.str.strip().map(lambda s:any(c.isalnum() for c in s)) & df.reply.str.len().le(5000) & df.parent_comment.str.len().le(5000)]
    df=df.sample(n=min(100,len(df)),random_state=42)
    inputs=[(r.id,r.parent_comment.strip(),r.reply.strip()) for r in df.itertuples(index=False)]
    if not inputs: raise ValueError('No eligible inputs')
    proc=psutil.Process(); mib=lambda:proc.memory_info().rss/1024**2
    baseline=mib(); peak=[baseline]; stop=threading.Event()
    def monitor():
        while not stop.wait(.01): peak[0]=max(peak[0],mib())
    t=threading.Thread(target=monitor,daemon=True); t.start()
    try:
        start=time.perf_counter(); predict,classes,size=(load_v2 if name=='v2' else load_v3)(); load=time.perf_counter()-start
        loaded=mib(); rows=[]; refs={}; delta=0.
        with threadpool_limits(limits=1):
            for _,p,r in inputs[:10]: predict(p,r)
            for rep in range(3):
                for i,p,r in inputs:
                    start=time.perf_counter_ns(); probs=np.asarray(predict(p,r)); ms=(time.perf_counter_ns()-start)/1e6
                    if probs.shape!=(3,) or not np.isfinite(probs).all() or not np.isclose(probs.sum(),1): raise ValueError('Invalid probabilities')
                    if i in refs: delta=max(delta,float(np.max(np.abs(refs[i]-probs))))
                    else: refs[i]=probs.copy()
                    rows.append(dict(model=name,id=i,repeat=rep+1,latency_ms=ms,prediction=classes[int(probs.argmax())]))
        end=mib()
    finally: stop.set(); t.join()
    times=np.array([r['latency_ms'] for r in rows]); peak[0]=max(peak[0],end,loaded)
    result=dict(model=name,artifact_mib=size/1024**2,load_seconds=load,baseline_rss_mib=baseline,loaded_rss_mib=loaded,peak_sampled_rss_mib=peak[0],incremental_peak_rss_mib=peak[0]-baseline,mean_ms=float(times.mean()),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),samples=len(inputs),measurements=len(times),repeat_max_probability_difference=delta,repeat_parity=delta<=1e-6)
    (OUT/'private').mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'private'/f'{name}_latency.csv',index=False)
    (OUT/f'{name}_summary.json').write_text(json.dumps(result,indent=2)); print(result,flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--worker',choices=['v2','v3']); args=parser.parse_args()
    if args.worker: worker(args.worker); return
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ['v2','v3']: subprocess.run([sys.executable,__file__,'--worker',name],check=True)
    summary=pd.DataFrame([json.loads((OUT/f'{n}_summary.json').read_text()) for n in ['v2','v3']]); summary.to_csv(OUT/'benchmark_comparison.csv',index=False)
    a,b=[pd.read_csv(OUT/'private'/f'{n}_latency.csv') for n in ['v2','v3']]
    joined=a.merge(b,on=['id','repeat'],validate='one_to_one'); agreement=float((joined.prediction_x==joined.prediction_y).mean())
    (OUT/'benchmark_config.json').write_text(json.dumps(dict(platform=platform.platform(),processor=platform.processor(),python=sys.version,threads=1,precision='CPU FP32 for encoder',source='original train inputs only',seed=42,repeats=3,warmups=10,cross_model_prediction_agreement=agreement,test_access=False,notes='Loading includes imports and checksum verification; OS file cache not cleared. RSS sampled every 10 ms; not hosted latency. Repeat parity is not GPU/CPU parity.'),indent=2))
    print(summary.to_string(index=False)); print('Cross-model prediction agreement:',agreement)
if __name__=='__main__': main()
