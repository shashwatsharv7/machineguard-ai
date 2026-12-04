"""Run one local prediction with the selected benchmark model."""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from machineguard.features import add_engineered_features

MODEL_PATH = ROOT / "artifacts/benchmark/bundle.joblib"

machine = {
    "Type": "L",
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1551,
    "Torque [Nm]": 42.8,
    "Tool wear [min]": 0,
}

if not MODEL_PATH.exists():
    raise SystemExit("Model bundle missing. Run: python scripts/benchmark.py")
bundle = joblib.load(MODEL_PATH)  # Load only a bundle you generated or trust.

machine_df = pd.DataFrame([machine])
machine_df = add_engineered_features(machine_df)

X = machine_df[bundle["features"]]

failure_score = float(bundle["model"].predict_proba(X)[0, 1])
predicted_failure = int(failure_score >= bundle["threshold"])

print("Failure score:", round(failure_score, 4))
print("Alert:", predicted_failure)
print("Threshold:", bundle["threshold"])
