# MachineGuard AI

An applied predictive-maintenance study on the [AI4I 2020 synthetic dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset). Failures are rare (3.4% of records), so an always-healthy prediction looks accurate while missing every failure. This project compares simple and more capable models, then studies how the alert threshold changes missed failures and false alarms.

The main question: **does adding two operationally motivated features improve failure ranking, and what alert tradeoff follows from a stated cost assumption?** The answer for one fixed split is in [the experiment report](reports/RESULTS.md). The code also exposes the selected model through a small FastAPI service.

## What the experiment does

The six input measurements are machine type, air and process temperatures, rotational speed, torque and tool wear. `src/machineguard/features.py` adds process-minus-air temperature and torque-times-speed as a load proxy. Identifiers and failure-mode columns are excluded because they would leak information about the target.

`scripts/benchmark.py` uses a fixed stratified 60/20/20 train/validation/test split. It fits a prior-only dummy classifier, logistic regression, a random forest using raw measurements and a forest using the two added features. Validation data selects each model's threshold and the winning model under an illustrative cost: one missed failure counts as ten false alarms. The test split is then used for descriptive comparison. The ratio is a scenario assumption, not a measured maintenance cost.

The engineered-feature forest had the lowest validation cost. On the held-out test split its average precision was **0.849**, recall **0.882**, precision **0.522** and F1 **0.656** at a threshold of **0.12**. That threshold catches 60 of 68 failures and produces 55 false alarms. At a 1:1 cost ratio, validation instead selects threshold 0.30 for the same model: test recall falls to 0.779 while precision rises to 0.855. See the report for the other models, uncertainty estimate and full sensitivity table. Scores are not calibrated failure probabilities.

## Run locally

Requires Python 3.12. Download the AI4I CSV from the link above and place it at `data/ai4i2020.csv`. The dataset and new benchmark bundle stay out of Git. The repository retains an older model artifact and metrics file from its previous workflow; those are not served by the current API. The generated report records the dataset SHA256 and split indices.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/benchmark.py
python scripts/analyze_results.py
python -m unittest discover -s tests -v
python scripts/predict_one.py
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` and submit this JSON to `POST /predict`:

```json
{"type":"L","air_temperature":298.1,"process_temperature":308.6,"rotational_speed":1551,"torque":42.8,"tool_wear":0}
```

Temperature is in Kelvin, speed in rpm, torque in Nm and tool wear in minutes. Invalid types, non-finite values, negative measurements and extra fields receive HTTP 422. The root endpoint reports whether a model bundle was loaded; prediction returns HTTP 503 if it is absent. The API returns a model score, an alert decision and the selected threshold. To reproduce an old fixed-threshold experiment, see `scripts/train_model.py`; it is retained for historical comparison and is **not** the model served by this API.

## Docker

Build the image from a fresh clone, then mount the bundle you generated locally. The image intentionally contains no dataset or model file.

```bash
docker build -t machineguard-ai .
docker run --rm -p 8000:8000 -v "$PWD/artifacts/benchmark:/app/artifacts/benchmark:ro" machineguard-ai
```

Without the mount, the service starts with `model_loaded: false`, and predictions return 503. Docker needs a running daemon; the image has not been verified on this machine.

## Repository guide

| Path | Purpose |
|---|---|
| `src/machineguard/` | Feature construction and scikit-learn model pipeline |
| `scripts/benchmark.py` | Main model comparison and validation-based selection |
| `scripts/analyze_results.py` | Frozen-test report, plot, bootstrap interval and cost sensitivity |
| `app/main.py` | Validated prediction API using the selected model bundle |
| `tests/` | Decision logic and HTTP behavior checks |
| `reports/` | Readable results and generated plot |
| `notebooks/` | Earlier exploratory work; not the reproducible benchmark |
| `scripts/train_model.py` | Legacy fixed-threshold experiment, kept for provenance |
| `.github/workflows/` | Dataset-free unit and HTTP checks on push |

## Limits

The dataset is synthetic. A random row split cannot establish performance on future measurements, unseen machines or other factories. The bootstrap interval in the report conditions on one fitted model and observed class balance; it does not capture training variability or deployment shift. The app is a local demonstration and has no production authentication, monitoring or calibration. Real deployment would first require independent operational data, an appropriate time- or machine-based evaluation, measured costs, calibration and monitoring. Avoid interpreting the model as a remaining-useful-life estimator or evidence of commercial savings.

Only load model bundles you generated or trust: `joblib` loading can execute code.
