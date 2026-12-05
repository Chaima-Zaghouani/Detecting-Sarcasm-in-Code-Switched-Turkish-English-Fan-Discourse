"""Audit the actual SarcasmLens inference interface; no fitting or tuning."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from inference import load_model, predict, MAX_CHARS
from sarcasm_features import cues, POS, NEG, words

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/deployment_audit'
LABELS = ['non-sarcastic', 'ambiguous', 'sarcastic']
CANDIDATE = 'hybrid_lr_v1_weight1'

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def main():
    model, meta = load_model()
    require(meta['candidate'] == CANDIDATE, 'Wrong deployment candidate')
    test = read(ROOT / 'data/test.csv')
    truth = read(ROOT / 'data/solution.csv')
    ref = read(ROOT / 'results/final_models/private/test_predictions.csv')
    ref = ref[ref.candidate == CANDIDATE]
    require(len(test) == 160 and test.id.is_unique, 'Unexpected test dataset')
    for df in (truth, ref):
        require(df.id.is_unique and set(df.id) == set(test.id), 'ID mismatch')
    y = truth.set_index('id').loc[test.id, 'ground_truth'].to_numpy()
    ref = ref.set_index('id').loc[test.id]
    require(np.array_equal(y, ref.ground_truth.to_numpy()), 'Reference label mismatch')
    require(set(y) == set(LABELS), 'Unexpected labels')
    OUT.mkdir(parents=True, exist_ok=True)
    private = OUT / 'private'
    private.mkdir(exist_ok=True)
    rows = []
    for r, label, previous in zip(test.itertuples(index=False), y, ref.prediction):
        row = dict(id=r.id, parent_comment=r.parent_comment, reply=r.reply,
                   ground_truth=label, reference_prediction=previous)
        try:
            result = predict(model, r.parent_comment, r.reply)
            row.update(prediction=result['prediction'], confidence=result['confidence'],
                       latency_ms=result['latency_ms'], error='')
            row.update({f'prob_{k}': v for k,v in result['probabilities'].items()})
        except Exception as exc:
            row.update(prediction='', error=str(exc))
        rows.append(row)
    audit = pd.DataFrame(rows)
    audit.to_csv(private/'all_test_predictions.csv', index=False)
    valid = audit[audit.error.eq('')].copy()
    valid['correct'] = valid.prediction.eq(valid.ground_truth)
    valid['parity'] = valid.prediction.eq(valid.reference_prediction)
    valid[~valid.parity].to_csv(private/'prediction_mismatches.csv', index=False)
    audit[audit.error.ne('')].to_csv(private/'rejected_inputs.csv', index=False)
    valid[valid.correct & valid.ground_truth.eq('sarcastic')].to_csv(private/'correct_sarcastic.csv', index=False)
    valid[valid.correct & valid.ground_truth.eq('ambiguous')].to_csv(private/'correct_ambiguous.csv', index=False)
    valid[~valid.correct].to_csv(private/'incorrect_predictions.csv', index=False)
    examples = [
        ('Literal praise','Yeni bölüm nasıldı?','Bence it was really good.','non-sarcastic'),
        ('Ambiguous reaction','Yeni transfer hakkında ne düşünüyorsun?','Interesting choice, bakalım.','ambiguous'),
        ('Mock praise','Takım yine kaybetti.','Harika, another perfect performance!','sarcastic'),
        ('Explicit irony marker','Takım son sırada.','Tabii ki we are the best team ever /s','sarcastic'),
        ('Sentiment contrast diagnostic','Takım berbat oynadı.','Harika, what a perfect game!','sarcastic'),
    ]
    diagnostics=[]
    for name,p,r,label in examples:
        c=cues(r,p); result=predict(model,p,r)
        diagnostics.append(dict(example=name,parent_comment=p,reply=r,intended_label=label,
            prediction=result['prediction'],confidence=result['confidence'],latency_ms=result['latency_ms'],
            explicit_s_marker=bool(c[13]),irony_phrase_count=int(c[12]),
            sentiment_contrast=bool(c[7] or c[8]),
            parent_negative_tokens='; '.join(t for t in words(p) if t in NEG),
            reply_positive_tokens='; '.join(t for t in words(r) if t in POS),
            **{f'prob_{k}':v for k,v in result['probabilities'].items()}))
    d=pd.DataFrame(diagnostics)
    d.to_csv(OUT/'linguistic_diagnostics.csv',index=False)
    print('\nLINGUISTIC DIAGNOSTICS\n',d[['example','prediction','explicit_s_marker','sentiment_contrast']].to_string(index=False))
    checks=[]
    for name,p,r,expected in [('empty','','',False),('whitespace','test','   ',False),('punctuation','','!!!',False),('too long','','a'*(MAX_CHARS+1),False),('missing context','','Bence good game.',True),('valid','Takım kazandı.','Bence good game.',True)]:
        try:
            predict(model,p,r); accepted=True; error=''
        except ValueError as exc:
            accepted=False; error=str(exc)
        checks.append(dict(case=name,expected_accept=expected,accepted=accepted,passed=accepted==expected,error=error))
    checks=pd.DataFrame(checks); checks.to_csv(OUT/'input_validation.csv',index=False)
    summary=dict(candidate=CANDIDATE,total_test_samples=len(test),accepted_samples=len(valid),rejected_samples=len(test)-len(valid),
                 prediction_matches=int(valid.parity.sum()),full_prediction_parity=bool(len(valid)==160 and valid.parity.all()),
                 correct_sarcastic=int((valid.correct & valid.ground_truth.eq('sarcastic')).sum()),
                 correct_ambiguous=int((valid.correct & valid.ground_truth.eq('ambiguous')).sum()),
                 input_checks_passed=int(checks.passed.sum()),input_checks_total=len(checks),
                 evaluation_type='retrospective deployment parity; not independent validation')
    if len(valid)==160:
        score=f1_score(valid.ground_truth,valid.prediction,labels=LABELS,average='macro',zero_division=0)
        expected=f1_score(y,ref.prediction,labels=LABELS,average='macro',zero_division=0)
        summary.update(macro_f1=float(score),reference_macro_f1=float(expected),macro_f1_matches=bool(np.isclose(score,expected)),
                       accuracy=float(accuracy_score(valid.ground_truth,valid.prediction)))
        pd.DataFrame(classification_report(valid.ground_truth,valid.prediction,labels=LABELS,output_dict=True,zero_division=0)).T.to_csv(OUT/'classification_report.csv')
        pd.DataFrame(confusion_matrix(valid.ground_truth,valid.prediction,labels=LABELS),index=LABELS,columns=LABELS).to_csv(OUT/'confusion_matrix.csv')
    # Warm benchmark on authored inputs, independent of test labels.
    for _,p,r,_ in examples: predict(model,p,r)
    times=[predict(model,p,r)['latency_ms'] for _ in range(20) for _,p,r,_ in examples]
    pd.DataFrame({'latency_ms':times}).to_csv(OUT/'warm_latency.csv',index=False)
    summary.update(warm_latency_count=len(times),warm_latency_mean_ms=float(np.mean(times)),warm_latency_p95_ms=float(np.percentile(times,95)))
    (OUT/'audit_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\nDEPLOYMENT AUDIT SUMMARY\n'+json.dumps(summary,indent=2))
    print('Private examples saved locally; do not publish without permission.')
    print('AUDIT COMPLETE' if summary['full_prediction_parity'] else 'AUDIT COMPLETE — PARITY FAILURE OR REJECTED INPUTS')

if __name__=='__main__':
    main()
