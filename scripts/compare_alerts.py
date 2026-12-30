"""Inspect the published threshold study without loading a model or the dataset."""
import argparse
import json
from pathlib import Path


def counts(row):
    missed, false_alarms = row['missed'], row['false_alarms']
    if min(missed, false_alarms) < 0:
        raise ValueError('Counts must be nonnegative')
    if false_alarms + missed * row['ratio'] != row['test_cost']:
        raise ValueError('Counts disagree with the published split. Regenerate the report.')
    return missed, false_alarms


def compare(rows, penalty):
    if penalty <= 0:
        raise ValueError('Penalty must be positive')
    seen = set()
    for row in rows:
        if row['threshold'] in seen:
            continue
        seen.add(row['threshold'])
        missed, false_alarms = counts(row)
        yield row['threshold'], missed, false_alarms, missed * penalty + false_alarms


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--penalty', type=int, default=10,
                        help='Cost of one miss in units of one false alarm')
    args = parser.parse_args()
    if args.penalty < 1:
        parser.error('Use a positive integer for --penalty')
    report = Path(__file__).resolve().parents[1] / 'reports' / 'analysis.json'
    rows = json.loads(report.read_text())['sensitivity']
    print('Threshold   Missed   False alarms   Scenario cost')
    for threshold, missed, alarms, cost in compare(rows, args.penalty):
        print(f'{threshold:9.2f} {missed:8} {alarms:14} {cost:15}')
