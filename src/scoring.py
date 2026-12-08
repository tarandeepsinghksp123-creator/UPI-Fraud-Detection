"""Load the trained artifacts and score transactions (shared by API + dashboard)."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from features import build_features, FEATURES, REASON_TEXT

ROOT = Path(__file__).resolve().parent.parent
_cache = {}

def _load():
    if not _cache:
        _cache["bundle"] = joblib.load(ROOT / "models" / "model.joblib")
        _cache["cfg"] = json.load(open(ROOT / "models" / "config.json"))
    return _cache["bundle"], _cache["cfg"]

def get_config():
    return _load()[1]

def decide(p, amount, cfg):
    """True = block. Two policies: one global tuned threshold, or amount-aware Bayes rule."""
    p, amount = np.asarray(p, float), np.asarray(amount, float)
    if cfg["policy"] == "amount_aware":
        return p > cfg["fp_cost"] / (cfg["fp_cost"] + amount)
    return p >= cfg["threshold"]

def _reasons(model, X, k=3):
    """Top-k features pushing the score towards fraud (XGBoost native SHAP-style contributions)."""
    try:
        import xgboost as xgb
        contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    except Exception:
        return [[] for _ in range(len(X))]
    out = []
    for row in contrib:
        idx = np.argsort(row)[::-1][:k]
        out.append([{"feature": FEATURES[i], "reason": REASON_TEXT[FEATURES[i]], "impact": round(float(row[i]), 3)}
                    for i in idx if row[i] > 0])
    return out

def score(df_raw: pd.DataFrame):
    bundle, cfg = _load()
    X = build_features(df_raw)
    raw = bundle["model"].predict_proba(X)[:, 1]
    p = bundle["calibrator"].predict(raw)
    block = decide(p, df_raw["amount"].values, cfg)
    reasons = _reasons(bundle["model"], X)
    return [{"fraud_probability": float(pi), "decision": "BLOCK" if b else "ALLOW", "reasons": r}
            for pi, b, r in zip(p, block, reasons)]
