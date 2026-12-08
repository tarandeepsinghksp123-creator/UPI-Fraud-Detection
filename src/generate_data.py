"""Synthetic UPI transaction generator (~1% fraud, i.e. ~99:1 imbalance).

Fraud types simulated: account takeover, collect-request scam, mule-account
transfer and velocity bursts. Noise is added so the problem is not trivial.
Rows are in time order so we can do a realistic time-based split.
"""
import numpy as np
import pandas as pd
from features import CATEGORIES

def generate(n=200_000, fraud_rate=0.01, seed=42):
    rng = np.random.default_rng(seed)
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    def legit(m):
        avg = rng.lognormal(6.0, 0.7, m)                     # user's typical spend (~Rs 400)
        amount = avg * rng.lognormal(0, 0.6, m)
        return pd.DataFrame({
            "amount": amount.round(2),
            "hour": rng.choice(24, m, p=_hour_probs()),
            "is_new_beneficiary": rng.binomial(1, 0.12, m),
            "device_changed": rng.binomial(1, 0.02, m),
            "txns_last_hour": rng.poisson(0.5, m),
            "failed_attempts_last_hour": rng.poisson(0.05, m),
            "is_collect_request": rng.binomial(1, 0.03, m),
            "beneficiary_age_days": rng.exponential(400, m).round(),
            "user_avg_amount": avg.round(2),
            "balance_drain_ratio": np.clip(rng.beta(1.2, 12, m), 0, 1).round(3),
            "merchant_category": rng.choice(CATEGORIES, m, p=[.22, .2, .12, .14, .22, .04, .03, .03]),
            "is_fraud": 0,
        })

    def fraud(m):
        df = legit(m)
        kind = rng.choice(4, m, p=[.35, .3, .2, .15])
        for i, k in enumerate(kind):
            j = df.index[i]
            if k == 0:   # account takeover
                df.loc[j, ["device_changed", "is_new_beneficiary"]] = [1, 1]
                df.loc[j, "amount"] = df.loc[j, "user_avg_amount"] * rng.uniform(4, 25)
                df.loc[j, "hour"] = rng.choice([0, 1, 2, 3, 4, 23])
                df.loc[j, "balance_drain_ratio"] = rng.uniform(0.4, 0.95)
            elif k == 1:  # collect-request scam
                df.loc[j, "is_collect_request"] = 1
                df.loc[j, "amount"] = df.loc[j, "user_avg_amount"] * rng.uniform(2, 10)
                df.loc[j, "is_new_beneficiary"] = 1
            elif k == 2:  # mule account
                df.loc[j, "beneficiary_age_days"] = rng.integers(0, 7)
                df.loc[j, "is_new_beneficiary"] = 1
                df.loc[j, "amount"] = df.loc[j, "user_avg_amount"] * rng.uniform(3, 12)
                df.loc[j, "merchant_category"] = "p2p_transfer"
            else:         # velocity burst
                df.loc[j, "txns_last_hour"] = rng.integers(5, 15)
                df.loc[j, "failed_attempts_last_hour"] = rng.integers(1, 6)
                df.loc[j, "amount"] = df.loc[j, "user_avg_amount"] * rng.uniform(1, 5)
        df["is_fraud"] = 1
        return df

    df = pd.concat([legit(n_legit), fraud(n_fraud)], ignore_index=True)
    # make ~15% of fraud look nearly normal (hard cases) so the model can't be perfect
    hard = df[df.is_fraud == 1].sample(frac=0.15, random_state=seed).index
    df.loc[hard, ["device_changed", "txns_last_hour", "is_collect_request", "failed_attempts_last_hour"]] = 0
    df.loc[hard, "amount"] = df.loc[hard, "user_avg_amount"] * rng.uniform(0.8, 2.5, len(hard))
    df["amount"] = df["amount"].round(2)

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)   # shuffle, then assign time order
    df.insert(0, "timestamp", pd.date_range("2026-01-01", periods=len(df), freq="20s"))
    return df

def _hour_probs():
    w = np.array([1, .5, .3, .3, .4, .8, 2, 4, 6, 7, 7, 7, 7, 7, 6, 6, 6, 7, 8, 8, 7, 5, 3, 2], float)
    return w / w.sum()

if __name__ == "__main__":
    import os
    df = generate()
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/upi_transactions.csv", index=False)
    print(df.is_fraud.value_counts().to_string(), f"\nfraud rate: {df.is_fraud.mean():.3%}")
