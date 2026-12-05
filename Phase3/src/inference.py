"""Reusable local inference for SarcasmLens V2."""
import hashlib
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sarcasm_features import features

ROOT=Path(__file__).resolve().parents[1]
MAX_CHARS=5000

def load_model():
    path=ROOT/'models/sarcasmlens_v2.joblib'
    metadata=json.loads((ROOT/'models/sarcasmlens_v2_metadata.json').read_text(encoding='utf-8'))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['sha256']:
        raise ValueError('Model checksum mismatch')
    adapter=Path(__file__).with_name('sarcasm_features.py')
    if hashlib.sha256(adapter.read_bytes()).hexdigest()!=metadata['feature_adapter_sha256']:
        raise ValueError('Feature adapter checksum mismatch')
    model=joblib.load(path) # Only load trusted local artifacts.
    if list(model.classes_)!=metadata['class_order']:
        raise ValueError('Class order mismatch')
    return model,metadata

def predict(model, parent_comment, reply):
    if not isinstance(parent_comment,str) or not isinstance(reply,str):
        raise ValueError('Both inputs must be text.')
    parent_comment,reply=parent_comment.strip(),reply.strip()
    if not reply or not any(c.isalnum() for c in reply):
        raise ValueError('Enter a reply containing letters or numbers.')
    if max(len(parent_comment),len(reply))>MAX_CHARS:
        raise ValueError(f'Each input must contain at most {MAX_CHARS} characters.')
    start=time.perf_counter_ns()
    with threadpool_limits(limits=1):
        x=features(pd.DataFrame([{'reply':reply,'parent_comment':parent_comment}]))
        p=model.predict_proba(x)[0]
    if not np.isfinite(p).all() or not np.isclose(p.sum(),1):
        raise ValueError('Invalid model probabilities')
    i=int(np.argmax(p))
    return {'prediction':str(model.classes_[i]),'probabilities':{str(k):float(v) for k,v in zip(model.classes_,p)},'confidence':float(p[i]),'confidence_calibrated':False,'context_missing':not bool(parent_comment),'latency_ms':(time.perf_counter_ns()-start)/1e6}
