"""Real-time scoring API.  Run:  uvicorn api.app:app --reload   (docs at http://127.0.0.1:8000/docs)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from scoring import score, get_config

app = FastAPI(title="UPI Fraud Detection API", version="1.0")

class Transaction(BaseModel):
    amount: float = Field(..., gt=0, description="Amount in INR")
    hour: int = Field(..., ge=0, le=23)
    is_new_beneficiary: int = Field(0, ge=0, le=1)
    device_changed: int = Field(0, ge=0, le=1)
    txns_last_hour: int = Field(0, ge=0)
    failed_attempts_last_hour: int = Field(0, ge=0)
    is_collect_request: int = Field(0, ge=0, le=1)
    beneficiary_age_days: float = Field(365, ge=0)
    user_avg_amount: float = Field(500, gt=0)
    balance_drain_ratio: float = Field(0.05, ge=0, le=1)
    merchant_category: str = "other"

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/config")
def config():
    return get_config()

@app.post("/predict")
def predict(txn: Transaction):
    return score(pd.DataFrame([txn.model_dump()]))[0]

@app.post("/predict_batch")
def predict_batch(txns: list[Transaction]):
    return score(pd.DataFrame([t.model_dump() for t in txns]))
