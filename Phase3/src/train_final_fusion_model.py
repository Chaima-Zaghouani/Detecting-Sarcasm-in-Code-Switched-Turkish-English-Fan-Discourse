"""Train V3 on original training data only; preserve V2 and test set."""
import gc
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.sparse import csr_matrix, hstack
from threadpoolctl import threadpool_limits
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import train_finetuned_transformers as ft
import train_transformer_fusion as fusion
import train_hybrid_models as h
import validate_fusion_fixed_epochs as fixed

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'models/sarcasmlens_v3'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if DEST.exists():
        raise FileExistsError(f'{DEST} already exists; archive it before retraining.')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA with BF16 support is required for this training protocol.')
    train_path = ROOT / 'data/train.csv'
    train_hash = digest(train_path)
    tr = ft.read(train_path)
    if len(tr) != 640 or not tr.id.is_unique or tr.ground_truth.value_counts().to_dict() != {'non-sarcastic':528,'ambiguous':106,'sarcastic':6}:
        raise ValueError('Unexpected original training dataset.')
    if ft.LABELS != h.LABELS or fixed.EPOCHS != 5 or fixed.BATCH != 16:
        raise ValueError('Training configuration differs from fixed-epoch validation.')
    DEST.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.v3_training_', dir=DEST.parent))
    started = time.perf_counter()
    try:
        model, tok, history = fixed.train_encoder(tr)
        z = fusion.embeddings(model, tok, tr)
        if z.shape != (640,768):
            raise ValueError(f'Unexpected embedding shape: {z.shape}')
        x = h.features(tr)
        y = tr.ground_truth.to_numpy()
        with threadpool_limits(limits=1):
            pipe = h.build(y,'lr',1,x.shape[1])
            transform = pipe.named_steps['features']
            lexical = transform.fit_transform(x,y)
            a = hstack([csr_matrix(lexical),csr_matrix(z)],format='csr')
            clf = pipe.named_steps['classifier']
            clf.fit(a,y)
            reference = clf.predict_proba(a)
        model.save_pretrained(stage/'encoder',safe_serialization=True)
        tok.save_pretrained(stage/'encoder')
        joblib.dump({'transformer':transform,'classifier':clf,'semantic_weight':1.0,'embedding_dim':768},stage/'fusion_classifier.joblib',compress=3)
        del model,tok
        gc.collect(); torch.cuda.empty_cache()
        # Reload both artifacts and check a small training-only subset.
        model = AutoModelForSequenceClassification.from_pretrained(stage/'encoder',local_files_only=True,use_kernels=False).cuda()
        model.set_use_kernels(False); model.eval()
        tok = AutoTokenizer.from_pretrained(stage/'encoder',local_files_only=True)
        bundle = joblib.load(stage/'fusion_classifier.joblib')
        # Same batch composition as the original extraction.
        zz = fusion.embeddings(model,tok,tr.iloc[:32])
        aa = hstack([csr_matrix(bundle['transformer'].transform(x[:32])),csr_matrix(zz)],format='csr')
        probs = bundle['classifier'].predict_proba(aa)
        delta = float(np.max(np.abs(probs-reference[:32])))
        if not np.allclose(probs,reference[:32],atol=1e-4,rtol=1e-4):
            raise RuntimeError(f'Reload probability parity failed: {delta}')
        if digest(train_path)!=train_hash:
            raise RuntimeError('Training data changed during execution.')
        metadata = dict(model_id='sarcasmlens_v3_candidate',status='trained_pending_benchmark_and_evaluation',training_samples=640,training_class_counts=tr.ground_truth.value_counts().to_dict(),encoder=ft.SPECS['mbert'][0],revision=ft.SPECS['mbert'][1],epochs=5,batch_size=16,learning_rate=2e-5,weight_decay=.01,max_length=128,seed=42,semantic_weight=1.0,embedding_dim=768,pooling='attention_masked_mean_l2',linguistic_features=26,classifier='class_weighted_logistic_regression',classes=clf.classes_.tolist(),train_sha256=train_hash,test_access=False,augmentation=False,training_seconds=time.perf_counter()-started,reload_max_probability_difference=delta,training_history=history,probabilities_calibrated=False)
        metadata['artifact_sha256']={str(p.relative_to(stage)):digest(p) for p in stage.rglob('*') if p.is_file()}
        (stage/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        stage.rename(DEST)
        print(json.dumps(metadata,indent=2))
        print('Artifact size MiB:',sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file())/1024**2)
        print('Saved:',DEST,'\nReload parity: PASS\nTest access: NONE')
    finally:
        if stage.exists(): shutil.rmtree(stage)

if __name__=='__main__':
    main()
