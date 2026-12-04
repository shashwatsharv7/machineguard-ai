# Experiment results

Generated from the frozen benchmark report; model selection uses validation cost.

| Model | Test AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| dummy | 0.034 | 0.000 | 0.000 | 0.000 |
| logistic | 0.393 | 0.292 | 0.618 | 0.396 |
| forest_raw | 0.736 | 0.622 | 0.750 | 0.680 |
| forest_engineered | 0.849 | 0.522 | 0.882 | 0.656 |

Selected model: forest_engineered. Threshold: 0.12.

Test AP 95% stratified bootstrap interval: [0.773, 0.917] (1,000 resamples). This conditions on the fitted model and observed class counts; it does not measure training or domain uncertainty.

![Precision–recall](precision_recall.png)

## Cost sensitivity

Each threshold below is chosen on validation data. These are scenario assumptions, not real financial costs. The trained model is held fixed.

| Missed failure / false alarm cost | Threshold | Test precision | Test recall | Test cost |
|---|---:|---:|---:|---:|
| 1 | 0.30 | 0.855 | 0.779 | 24 |
| 2 | 0.30 | 0.855 | 0.779 | 39 |
| 5 | 0.30 | 0.855 | 0.779 | 84 |
| 10 | 0.12 | 0.522 | 0.882 | 135 |
| 20 | 0.12 | 0.522 | 0.882 | 215 |

## Interpretation

The engineered features improve ranking on this split. Increasing the penalty for missed failures generally favors a more sensitive threshold, but validation noise can make changes uneven. Predictions are model scores, not calibrated failure probabilities.

AI4I is synthetic. Randomly split rows are not a deployment study across time or factories. No causal, real-world savings or remaining-useful-life claims are supported. These exploratory test results have now been inspected: further model development needs a fresh external evaluation.

## Reproduce

`python scripts/benchmark.py` then `python scripts/analyze_results.py`.

Dataset SHA256: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`
