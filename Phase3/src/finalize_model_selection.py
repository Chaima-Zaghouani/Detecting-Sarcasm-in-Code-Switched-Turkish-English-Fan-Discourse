"""Record retrospective deployment selection; never fit or overwrite models."""
import ast
import hashlib
import json
from pathlib import Path
import pandas as pd
from inference import load_model, predict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/final_selection'

def read_json(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    paths = ['results/fusion_fixed_epochs/cv_summary.csv',
             'results/final_fusion_evaluation/all_metrics.csv',
             'results/final_fusion_benchmark/benchmark_comparison.csv',
             'results/final_fusion_evaluation/evaluation_summary.json']
    cv, test, bench = [pd.read_csv(ROOT / p) for p in paths[:3]]
    summary = read_json(paths[3])
    require(summary['v2_reference_prediction_parity'] is True, 'V2 reference parity not confirmed')
    require(summary['test_samples'] == 160 and not summary['training_or_tuning'], 'Unexpected evaluation protocol')
    require(digest(ROOT/'data/test.csv') == summary['test_sha256'], 'Test file changed')
    require(digest(ROOT/'data/solution.csv') == summary['solution_sha256'], 'Solution changed')
    rows = []
    for name, candidate in [('v2','hybrid_lr'), ('v3','fusion_mbert_lr_fixed5')]:
        c = cv.loc[cv.candidate.eq(candidate)].squeeze(axis=0)
        b = bench.loc[bench.model.eq(name)].squeeze(axis=0)
        t = test.loc[test.model.eq(name) & test.split.eq('Full')].squeeze(axis=0)
        require(int(c.completed_folds)==3 and int(t.samples)==160, 'Incomplete results')
        require(str(b.repeat_parity).lower()=='true', 'Benchmark parity failed')
        row = dict(model=name, candidate=candidate, selected=name=='v2', mean_cv_macro_f1=float(c.mean_cv_macro_f1), cv_std=float(c.std_cv_macro_f1), pooled_cv_macro_f1=float(c.pooled_macro_f1), cv_sarcastic_f1=float(c.pooled_sarcastic_f1))
        for key in ['macro_f1','accuracy','weighted_f1','non_sarcastic_f1','ambiguous_f1','sarcastic_f1','correct']:
            row['test_'+key]=float(t[key])
        for split in ['Public','Private']:
            row[split.lower()+'_macro_f1']=float(test.loc[test.model.eq(name)&test.split.eq(split),'macro_f1'].item())
        for key in ['artifact_mib','load_seconds','mean_ms','median_ms','p95_ms','peak_sampled_rss_mib']:
            row[key]=float(b[key])
        rows.append(row)
    a,b=rows
    require(a['test_macro_f1']>b['test_macro_f1'] and a['mean_ms']<b['mean_ms'] and a['artifact_mib']<b['artifact_mib'] and a['peak_sampled_rss_mib']<b['peak_sampled_rss_mib'], 'Selection rationale no longer supported')
    model, meta = load_model()  # verifies artifact and feature adapter hashes
    require(meta['model_file']=='sarcasmlens_v2.joblib', 'Unexpected deployment artifact')
    tree=ast.parse((ROOT/'app.py').read_text(encoding='utf-8'))
    require(any(isinstance(n,ast.ImportFrom) and n.module=='inference' and {'load_model','predict'}.issubset({a.name for a in n.names}) for n in ast.walk(tree)), 'App inference import changed')
    require(any(isinstance(n,ast.FunctionDef) and n.name=='get_model' and any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='load_model' for x in ast.walk(n)) for n in ast.walk(tree)), 'App loader changed')
    result=predict(model,'Yeni bölüm nasıldı?','Bence it was really good.')
    require(result['prediction'] in meta['class_order'] and abs(sum(result['probabilities'].values())-1)<1e-6,'Smoke test failed')
    decision=dict(selected_model='sarcasmlens_v2', selected_candidate='hybrid_lr_v1_weight1', selection_type='retrospective deployment selection', cv_winner_among_final_pair='v3', rationale='V2 has higher observed full-test Macro-F1 and lower CPU latency, storage and sampled peak RSS.', test_macro_f1_gain_pp=100*(a['test_macro_f1']-b['test_macro_f1']), speedup=b['mean_ms']/a['mean_ms'], storage_ratio=b['artifact_mib']/a['artifact_mib'], peak_rss_ratio=b['peak_sampled_rss_mib']/a['peak_sampled_rss_mib'], paired_evaluation={k:summary[k] for k in ['both_correct','v2_only_correct','v3_only_correct','both_wrong','prediction_agreement']}, artifact_sha256=meta['sha256'], app_static_loader_check=True, local_inference_smoke_test=True, hosted_app_verified=False, probabilities_calibrated=False, limitations=['Test previously examined; not independent validation.','Only two sarcastic test samples.','Low ambiguous-class recall.','CPU benchmark is local, not hosted.','Data and artifact redistribution permissions require review.'], source_sha256={p:digest(ROOT/p) for p in paths}, models=rows)
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'final_model_comparison.csv',index=False)
    (OUT/'selection_decision.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
    (OUT/'selection_rationale.md').write_text(f'''# Final deployment selection\n\nSarcasmLens V2 (hybrid Logistic Regression) is selected for deployment. V3 achieved higher mean grouped CV Macro-F1 ({b['mean_cv_macro_f1']:.2%} versus {a['mean_cv_macro_f1']:.2%}), but V2 achieved higher retrospective full-test Macro-F1 ({a['test_macro_f1']:.2%} versus {b['test_macro_f1']:.2%}). V2 also had {decision['speedup']:.2f} times faster mean local CPU inference and {decision['storage_ratio']:.2f} times smaller artifacts (V3/V2 ratio).\n\nThe test was previously examined and contains only two sarcastic samples. Probabilities are uncalibrated. Local benchmarking does not establish cloud performance. V3 is retained as a research candidate. No model was retrained or modified. Public deployment and permissions remain pending.\n''',encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False))
    print('Selected: SarcasmLens V2\nArtifact integrity: PASS\nApp static loader check: PASS\nLocal inference smoke test: PASS\nHosted app verification: PENDING')
    print('Saved:',OUT)

if __name__=='__main__':
    main()
