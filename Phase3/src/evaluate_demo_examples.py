"""Evaluate illustrative candidates without training or accessing test labels."""
import csv
import json
from pathlib import Path
from collections import Counter
from inference import load_model, predict

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'data/demonstration/candidate_examples.csv'
OUT = ROOT / 'results/demonstration'


def save_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with INPUT.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60 and len({r['id'] for r in rows}) == 60
    assert Counter(r['intended_label'] for r in rows) == {'sarcastic': 30, 'ambiguous': 30}
    model, metadata = load_model()
    results = []
    for r in rows:
        p = predict(model, r['parent_comment'], r['reply'])
        results.append({**r, 'prediction': p['prediction'],
                        'confidence': p['confidence'],
                        **{f'prob_{k}': v for k, v in p['probabilities'].items()},
                        'match': p['prediction'] == r['intended_label'],
                        'latency_ms': p['latency_ms']})
    fields = list(results[0])
    save_csv(OUT / 'all_predictions.csv', results, fields)
    summary = {'model': metadata['model_file'], 'total': len(results),
               'purpose': 'Prediction-selected demonstrations, not independent evaluation',
               'human_annotation_verified': False, 'retrained': False,
               'prediction_distribution': dict(Counter(r['prediction'] for r in results)),
               'matches_by_intended_label': {}}
    for label in ('sarcastic', 'ambiguous'):
        matched = sorted((r for r in results if r['intended_label'] == label and r['match']),
                         key=lambda r: r['confidence'], reverse=True)
        save_csv(OUT / f'correct_{label}.csv', matched, fields)
        summary['matches_by_intended_label'][label] = len(matched)
        print(f'{label}: {len(matched)}/30 intended-label matches')
        for r in matched[:3]:
            print(r['id'], f"{r['confidence']:.2%}", r['reply'])
    (OUT / 'demonstration_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('Saved results to:', OUT)


if __name__ == '__main__':
    main()
