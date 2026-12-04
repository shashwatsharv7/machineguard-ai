"""Reproducible baseline/feature ablation; test data never selects a model."""
import hashlib
import json
import platform
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from machineguard.features import add_engineered_features
from machineguard.modeling import FEATURE_COLS, ENGINEERED_FEATURE_COLS, build_random_forest_model

def select_threshold(y, probabilities, missed_failure_cost=10):
    # Cost ratio is a declared scenario assumption, not measured business value.
    choices = []
    for threshold in np.linspace(0, 1, 101):
        tn, fp, fn, tp = confusion_matrix(y, probabilities >= threshold, labels=[0, 1]).ravel()
        choices.append((int(fp + missed_failure_cost * fn), float(threshold)))
    return min(choices)[1]

def metrics(y, probabilities, threshold):
    pred = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(average_precision=float(average_precision_score(y, probabilities)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                scenario_cost=int(fp + 10 * fn), confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])

def main():
    path = ROOT / 'data/ai4i2020.csv'
    df = add_engineered_features(pd.read_csv(path))
    if df[ENGINEERED_FEATURE_COLS + ['Machine failure']].isna().any().any():
        raise ValueError('Missing values require explicit handling')
    indices = np.arange(len(df))
    trainval, test = train_test_split(indices, test_size=.2, random_state=42, stratify=df['Machine failure'])
    train, val = train_test_split(trainval, test_size=.25, random_state=42, stratify=df.iloc[trainval]['Machine failure'])
    candidates = []
    for name, cols in [('dummy', FEATURE_COLS), ('logistic', FEATURE_COLS), ('forest_raw', FEATURE_COLS), ('forest_engineered', ENGINEERED_FEATURE_COLS)]:
        model = build_random_forest_model(cols)
        if name == 'dummy':
            model.set_params(classifier=DummyClassifier(strategy='prior'))
        if name == 'logistic':
            model.set_params(classifier=Pipeline([('scale', StandardScaler()), ('lr', LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42))]))
        model.fit(df.iloc[train][cols], df.iloc[train]['Machine failure'])
        prob = model.predict_proba(df.iloc[val][cols])[:, 1]
        threshold = select_threshold(df.iloc[val]['Machine failure'], prob)
        candidates.append((name, cols, model, threshold, metrics(df.iloc[val]['Machine failure'], prob, threshold)))
    winner = min(candidates, key=lambda c: c[4]['scenario_cost'])
    results = []
    for name, cols, model, threshold, validation in candidates:
        results.append(dict(name=name, features=cols, threshold=threshold, validation=validation,
                            test=metrics(df.iloc[test]['Machine failure'], model.predict_proba(df.iloc[test][cols])[:, 1], threshold)))
    out = ROOT / 'artifacts/benchmark'
    out.mkdir(parents=True, exist_ok=True)
    report = dict(dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seed=42,
                  python=platform.python_version(), sklearn=sklearn.__version__,
                  split_indices=dict(train=train.tolist(), validation=val.tolist(), test=test.tolist()),
                  cost_assumption='False negative = 10; false positive = 1', selected=winner[0], results=results,
                  limitations=['Synthetic dataset', 'Random split is not temporal validation', 'Single split; uncertainty not estimated', 'Test results are descriptive; model selected on validation cost'])
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    joblib.dump(dict(model=winner[2], features=winner[1], threshold=winner[3]), out / 'bundle.joblib')
    print(json.dumps(dict(selected=winner[0], results=results), indent=2))

if __name__ == '__main__':
    main()
