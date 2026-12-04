import sys
from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from machineguard.features import add_engineered_features
from machineguard.modeling import ENGINEERED_FEATURE_COLS

MODEL_PATH = ROOT / "artifacts/benchmark/bundle.joblib"

app = FastAPI(title="MachineGuard AI")
bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

class MachineInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    type: Literal['L', 'M', 'H']
    air_temperature: float = Field(gt=0)
    process_temperature: float = Field(gt=0)
    rotational_speed: float = Field(ge=0)
    torque: float = Field(ge=0)
    tool_wear: float = Field(ge=0)

@app.get("/")
def health_check():
    return {"status": "ok", "model_loaded": bundle is not None}

@app.post("/predict")
def predict_failure(machine:MachineInput):
    from fastapi import HTTPException
    if bundle is None:
        raise HTTPException(503, "Model unavailable; run scripts/benchmark.py before starting the service")
    machine_data = {
        "Type": machine.type,
        "Air temperature [K]": machine.air_temperature,
        "Process temperature [K]": machine.process_temperature,
        "Rotational speed [rpm]": machine.rotational_speed,
        "Torque [Nm]": machine.torque,
        "Tool wear [min]": machine.tool_wear
    } 
    machine_df = pd.DataFrame([machine_data])
    machine_df = add_engineered_features(machine_df)
    X = machine_df[bundle['features']]

    failure_prob = bundle['model'].predict_proba(X)[:,1][0]
    predicted_failure = int(failure_prob >= bundle['threshold'])

    return{
        "failure_probability": round(float(failure_prob),4),
        "predicted_failure": predicted_failure,
        "threshold":bundle['threshold']
    }
