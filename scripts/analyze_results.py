"""Describe a frozen benchmark; this script never selects or refits a model."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve
from benchmark import ROOT, metrics, select_threshold, add_engineered_features

def bootstrap_ap(y, scores, repeats=1000, seed=2026):
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(y == label) for label in (0, 1)]
    samples = []
    for _ in range(repeats):
        idx = np.concatenate([rng.choice(c, len(c), replace=True) for c in classes])
        samples.append(average_precision_score(y[idx], scores[idx]))
    return np.quantile(samples, [.025, .975]).tolist()

def main():
    source = ROOT / 'artifacts/benchmark'
    report = json.loads((source / 'report.json').read_text())
    import hashlib
    data_path = ROOT / 'data/ai4i2020.csv'
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != report['dataset_sha256']:
        raise ValueError('Dataset changed since benchmark')
    df = add_engineered_features(pd.read_csv(data_path))
    bundle = joblib.load(source / 'bundle.joblib')
    test = df.iloc[report['split_indices']['test']]
    val = df.iloc[report['split_indices']['validation']]
    y = test['Machine failure'].to_numpy()
    scores = bundle['model'].predict_proba(test[bundle['features']])[:, 1]
    val_scores = bundle['model'].predict_proba(val[bundle['features']])[:, 1]
    interval = bootstrap_ap(y, scores)
    out = ROOT / 'reports'
    out.mkdir(exist_ok=True)
    sensitivity = []
    for ratio in [1, 2, 5, 10, 20]:
        threshold = select_threshold(val['Machine failure'], val_scores, ratio)
        m = metrics(y, scores, threshold)
        cm = m['confusion_matrix']
        sensitivity.append(dict(ratio=ratio, threshold=threshold, recall=m['recall'], precision=m['precision'], missed=cm[1][0], false_alarms=cm[0][1], test_cost=cm[0][1]+ratio*cm[1][0]))
    precision, recall, _ = precision_recall_curve(y, scores)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(recall, precision, label='Engineered forest')
    ax.axhline(y.mean(), linestyle='--', color='gray', label='Failure prevalence')
    ax.set(xlabel='Recall', ylabel='Precision', title='Frozen test set: precision–recall')
    ax.legend(); fig.tight_layout(); fig.savefig(out / 'precision_recall.png', dpi=160); plt.close(fig)
    lines = ['# Experiment results', '', 'Generated from the frozen benchmark report; model selection uses validation cost.', '', '| Model | Test AP | Precision | Recall | F1 |', '|---|---:|---:|---:|---:|']
    for row in report['results']:
        m = row['test']
        lines.append(f"| {row['name']} | {m['average_precision']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")
    lines += ['', f'Selected model: {report["selected"]}. Threshold: {bundle["threshold"]:.2f}.', '', f'Test AP 95% stratified bootstrap interval: [{interval[0]:.3f}, {interval[1]:.3f}] (1,000 resamples). This conditions on the fitted model and observed class counts; it does not measure training or domain uncertainty.', '', '![Precision–recall](precision_recall.png)', '', '## Cost sensitivity', '', 'Each threshold below is chosen on validation data. These are scenario assumptions, not real financial costs. The trained model is held fixed.', '', '| Missed failure / false alarm cost | Threshold | Test precision | Test recall | Test cost |', '|---|---:|---:|---:|---:|']
    for row in sensitivity:
        lines.append(f"| {row['ratio']} | {row['threshold']:.2f} | {row['precision']:.3f} | {row['recall']:.3f} | {row['test_cost']} |")
    lines += ['', '## Interpretation', '', 'The engineered features improve ranking on this split. Increasing the penalty for missed failures generally favors a more sensitive threshold, but validation noise can make changes uneven. Predictions are model scores, not calibrated failure probabilities.', '', 'AI4I is synthetic. Randomly split rows are not a deployment study across time or factories. No causal, real-world savings or remaining-useful-life claims are supported. These exploratory test results have now been inspected: further model development needs a fresh external evaluation.', '', '## Reproduce', '', '`python scripts/benchmark.py` then `python scripts/analyze_results.py`.', '', f'Dataset SHA256: `{report["dataset_sha256"]}`']
    (out / 'RESULTS.md').write_text('\n'.join(lines)+'\n')
    (out / 'analysis.json').write_text(json.dumps(dict(ap_interval=interval, sensitivity=sensitivity), indent=2))
    print(out / 'RESULTS.md')

if __name__ == '__main__':
    main()
