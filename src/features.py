"""Shared feature definitions: used by training, the API and the dashboard."""
import numpy as np
import pandas as pd

CATEGORIES = ["grocery", "food", "utilities", "shopping", "p2p_transfer", "travel", "gaming", "other"]

BASE_FIELDS = [
    "amount", "hour", "is_new_beneficiary", "device_changed", "txns_last_hour",
    "failed_attempts_last_hour", "is_collect_request", "beneficiary_age_days",
    "user_avg_amount", "balance_drain_ratio", "merchant_category",
]

FEATURES = [
    "amount", "log_amount", "amount_vs_avg", "hour", "is_odd_hour", "is_new_beneficiary",
    "device_changed", "txns_last_hour", "failed_attempts_last_hour", "is_collect_request",
    "beneficiary_age_days", "balance_drain_ratio", "category_code",
]

REASON_TEXT = {
    "amount": "high transaction amount",
    "log_amount": "unusually large amount",
    "amount_vs_avg": "amount far above this user's normal spend",
    "hour": "unusual time of day",
    "is_odd_hour": "late-night transaction",
    "is_new_beneficiary": "payment to a new beneficiary",
    "device_changed": "new / unrecognised device",
    "txns_last_hour": "burst of transactions in the last hour",
    "failed_attempts_last_hour": "multiple failed attempts recently",
    "is_collect_request": "UPI collect request (common scam vector)",
    "beneficiary_age_days": "very new beneficiary account",
    "balance_drain_ratio": "draining most of the account balance",
    "category_code": "merchant category",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["amount"] = df["amount"].astype(float)
    out["log_amount"] = np.log1p(out["amount"])
    out["amount_vs_avg"] = out["amount"] / df["user_avg_amount"].clip(lower=1.0)
    out["hour"] = df["hour"].astype(int)
    out["is_odd_hour"] = df["hour"].between(0, 5).astype(int)
    for c in ["is_new_beneficiary", "device_changed", "is_collect_request"]:
        out[c] = df[c].astype(int)
    out["txns_last_hour"] = df["txns_last_hour"].astype(int)
    out["failed_attempts_last_hour"] = df["failed_attempts_last_hour"].astype(int)
    out["beneficiary_age_days"] = df["beneficiary_age_days"].astype(float)
    out["balance_drain_ratio"] = df["balance_drain_ratio"].astype(float)
    out["category_code"] = df["merchant_category"].map({c: i for i, c in enumerate(CATEGORIES)}).fillna(len(CATEGORIES) - 1).astype(int)
    return out[FEATURES]
