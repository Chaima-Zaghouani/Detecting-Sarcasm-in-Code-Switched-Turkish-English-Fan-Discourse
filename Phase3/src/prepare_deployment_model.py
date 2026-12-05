"""Package the existing hybrid LR model without retraining or reading test labels."""
import hashlib
import json
import shutil
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
import sarcasm_features as sf

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
SOURCE = MODELS / 'sarcasmlens_final_hybrid_lr_v1_weight1.joblib'
TARGET = MODELS / 'sarcasmlens_v2.joblib'
META = MODELS / 'sarcasmlens_v2_metadata.json'
LABELS = {'non-sarcastic', 'ambiguous', 'sarcastic'}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    original = json.loads(SOURCE.with_suffix('.json').read_text(encoding='utf-8'))
    require(digest(SOURCE) == original['sha256'], 'Source model checksum mismatch')
    require(original['candidate'] == 'hybrid_lr_v1_weight1', 'Wrong model')
    require(original['training_samples'] == 640, 'Unexpected training size')
    model = joblib.load(SOURCE)
    require(set(model.classes_) == LABELS and hasattr(model, 'predict_proba'), 'Invalid classifier')
    # Newly authored examples; not a test of classification accuracy.
    examples = pd.DataFrame([
        {'parent_comment':'Takım yine kaybetti.', 'reply':'Harika, another perfect performance!'},
        {'parent_comment':'Yeni bölüm nasıl?', 'reply':'Bence it was really good.'},
        {'parent_comment':'Maç hakkında ne düşünüyorsun?', 'reply':'Interesting, bakalım.'},
        {'parent_comment':'', 'reply':'Bence good game.'},
    ])
    # Verify exact adapter parity on all original training inputs (no labels used).
    import train_hybrid_models as h
    train = pd.read_csv(ROOT/'data/train.csv', dtype=str, keep_default_na=False)
    require(len(train)==640, 'Unexpected original train size')
    require(np.array_equal(sf.features(train), h.features(train)), 'Feature adapter mismatch')
    X = sf.features(examples)
    require(X.shape == (4,28), 'Unexpected feature shape')
    with threadpool_limits(limits=1):
        probs = model.predict_proba(X)
        pred = model.predict(X)
        require(np.isfinite(probs).all() and (probs>=0).all() and (probs<=1).all(), 'Invalid probabilities')
        require(np.allclose(probs.sum(axis=1),1), 'Probability sums invalid')
        require(np.array_equal(pred, model.classes_[probs.argmax(axis=1)]), 'Prediction mismatch')
        for _ in range(5): model.predict_proba(sf.features(examples.iloc[[0]]))
        timings=[]
        for _ in range(30):
            for i in range(len(examples)):
                start=time.perf_counter_ns()
                model.predict_proba(sf.features(examples.iloc[[i]]))
                timings.append((time.perf_counter_ns()-start)/1e6)
    if TARGET.exists():
        require(digest(TARGET)==digest(SOURCE), 'Existing V2 differs; refusing overwrite')
    else:
        shutil.copy2(SOURCE,TARGET)
    require(digest(TARGET)==digest(SOURCE), 'Copy checksum mismatch')
    reloaded=joblib.load(TARGET)
    require(np.allclose(reloaded.predict_proba(X),probs), 'Reload mismatch')
    metadata={**original, 'model_file':TARGET.name, 'sha256':digest(TARGET),
        'deployment_version':'2.0', 'input_adapter':'sarcasm_features.features',
        'feature_adapter_sha256':digest(Path(sf.__file__)), 'input_fields':['parent_comment','reply'],
        'synthetic_training_samples':0, 'confidence_calibrated':False,
        'selection_note':'Retrospective deployment choice based on observed test performance and probability support; CV winner was hybrid_svm_v1_weight1.',
        'limitations':['Only two sarcastic original test samples','Uncalibrated probabilities','Low ambiguous-class F1','Heuristic linguistic features','Independent evaluation needed'],
        'sklearn_version':sklearn.__version__, 'numpy_version':np.__version__, 'pandas_version':pd.__version__, 'joblib_version':joblib.__version__,
        'local_probability_latency_mean_ms':float(np.mean(timings)), 'local_probability_latency_p95_ms':float(np.percentile(timings,95)),
        'local_probability_latency_count':len(timings), 'deployed_latency_ms':None, 'public_release_permission_verified':False}
    META.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('Feature parity: PASS (640 original training inputs)')
    print('Checksum and reload: PASS')
    print('Class order:', model.classes_.tolist())
    for i,label in enumerate(pred):
        print(f'Example {i+1}: {label} | estimated probabilities:', dict(zip(model.classes_,probs[i].round(4))))
    print('Local probability latency mean:',round(np.mean(timings),3),'ms')
    print('Local probability latency p95:',round(np.percentile(timings,95),3),'ms')
    print('Saved:',TARGET, META, sep='\n')
    print('V1 preserved. No retraining or test label evaluation.')
    print('DEPLOYMENT PREPARATION COMPLETE')

if __name__=='__main__': main()
