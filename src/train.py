"""Train, compare, calibrate, and cost-tune the fraud model.  Run:  python src/train.py"""
import json, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from features import build_features, FEATURES, BASE_FIELDS

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
FP_COST = 50.0     # Rs lost per falsely declined genuine payment (support call, friction, churn risk)
                   # A missed fraud costs the full transaction amount.

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False
    print("!! xgboost not installed -> falling back to sklearn HistGradientBoosting (install xgboost for final run)")
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    SMOTE = None
    print("!! imbalanced-learn not installed -> skipping SMOTE variant")

def make_gb(spw=1.0):
    if HAVE_XGB:
        return XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.07, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
                             n_jobs=-1, random_state=42)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.07, max_depth=5, random_state=42,
                                          class_weight=None if spw == 1.0 else {0: 1.0, 1: spw})

def total_cost(y, amount, block):
    fn = ((~block) & (y == 1))
    fp = (block & (y == 0))
    return float((amount * fn).sum() + FP_COST * fp.sum())

def main():
    df = pd.read_csv(ROOT / "data" / "upi_transactions.csv", parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    print(f"Rows: {len(df):,} | fraud rate: {df.is_fraud.mean():.2%} (~{(1-df.is_fraud.mean())/df.is_fraud.mean():.0f}:1)")

    # ---- time-based split: train on the past, validate/test on the future
    n = len(df); i1, i2 = int(n * .6), int(n * .8)
    tr, va, te = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
    va_cal, va_thr = train_test_split(va, test_size=0.5, stratify=va.is_fraud, random_state=42)
    X_tr, y_tr = build_features(tr), tr.is_fraud.values
    X_va, X_cal, X_thr, X_te = (build_features(d) for d in (va, va_cal, va_thr, te))
    y_va, y_cal, y_thr, y_te = va.is_fraud.values, va_cal.is_fraud.values, va_thr.is_fraud.values, te.is_fraud.values
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()

    # ---- compare approaches (imbalance handling)
    models = {"RandomForest (class_weight)": RandomForestClassifier(n_estimators=250, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=42).fit(X_tr, y_tr),
              "Boosting (scale_pos_weight)": make_gb(spw).fit(X_tr, y_tr),
              "Boosting (no imbalance fix)": make_gb(1.0).fit(X_tr, y_tr)}
    if SMOTE is not None:
        X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_tr, y_tr)     # SMOTE on TRAIN only
        models["Boosting (SMOTE)"] = make_gb(1.0).fit(X_sm, y_sm)

    rows, test_probs = [], {}
    for name, m in models.items():
        pv, pt = m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
        test_probs[name] = pt
        rows.append({"model": name, "val_pr_auc": round(average_precision_score(y_va, pv), 4),
                     "test_pr_auc": round(average_precision_score(y_te, pt), 4)})
    comp = pd.DataFrame(rows); print("\n", comp.to_string(index=False))

    boost = comp[comp.model.str.startswith("Boosting")].sort_values("val_pr_auc", ascending=False)
    best_name = boost.iloc[0].model; best = models[best_name]
    print(f"\nSelected: {best_name}")

    # ---- calibrate (resampling / weighting distorts probabilities, and the cost maths needs real probabilities)
    iso = IsotonicRegression(out_of_bounds="clip").fit(best.predict_proba(X_cal)[:, 1], y_cal)
    p_thr = iso.predict(best.predict_proba(X_thr)[:, 1])
    p_te = iso.predict(best.predict_proba(X_te)[:, 1])

    # ---- cost-sensitive policy tuning on a held-out validation half
    amt_thr, amt_te = va_thr.amount.values, te.amount.values
    ts = np.linspace(0.005, 0.995, 199)
    costs = [total_cost(y_thr, amt_thr, p_thr >= t) for t in ts]
    best_t = float(ts[int(np.argmin(costs))])
    cost_global = min(costs)
    cost_aware = total_cost(y_thr, amt_thr, p_thr > FP_COST / (FP_COST + amt_thr))
    policy = "amount_aware" if cost_aware < cost_global else "global_threshold"
    cfg = {"policy": policy, "threshold": best_t, "fp_cost": FP_COST, "model": best_name, "features": FEATURES}
    print(f"Tuned global threshold: {best_t:.3f} | val cost global={cost_global:,.0f} amount-aware={cost_aware:,.0f} -> policy: {policy}")

    from scoring import decide
    block = decide(p_te, amt_te, cfg)

    # ---- final test report
    baseline_none = total_cost(y_te, amt_te, np.zeros(len(te), bool))
    default_05 = total_cost(y_te, amt_te, p_te >= 0.5)
    tuned = total_cost(y_te, amt_te, block)
    metrics = {
        "selected_model": best_name, "policy": policy, "threshold": best_t, "fp_cost_rs": FP_COST,
        "test_precision": round(precision_score(y_te, block), 4), "test_recall": round(recall_score(y_te, block), 4),
        "test_f1": round(f1_score(y_te, block), 4), "test_pr_auc": round(average_precision_score(y_te, p_te), 4),
        "confusion": {"TP": int((block & (y_te == 1)).sum()), "FP": int((block & (y_te == 0)).sum()),
                      "FN": int(((~block) & (y_te == 1)).sum()), "TN": int(((~block) & (y_te == 0)).sum())},
        "cost_no_model_rs": baseline_none, "cost_default_0.5_rs": default_05, "cost_tuned_rs": tuned,
        "savings_vs_no_model_pct": round(100 * (1 - tuned / baseline_none), 1),
        "savings_vs_default_pct": round(100 * (1 - tuned / default_05), 1) if default_05 else None,
        "comparison": rows,
    }
    print(json.dumps(metrics, indent=2))

    # ---- save artifacts
    (ROOT / "models").mkdir(exist_ok=True); (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump({"model": best, "calibrator": iso}, ROOT / "models" / "model.joblib")
    json.dump(cfg, open(ROOT / "models" / "config.json", "w"), indent=2)
    json.dump(metrics, open(ROOT / "reports" / "metrics.json", "w"), indent=2)
    out = te[BASE_FIELDS + ["timestamp", "is_fraud"]].copy(); out["proba"] = p_te
    out.to_csv(ROOT / "reports" / "test_scored.csv", index=False)

    # ---- plots
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, pt in test_probs.items():
        pr, rc, _ = precision_recall_curve(y_te, pt); ax.plot(rc, pr, label=f"{name} (AP={average_precision_score(y_te, pt):.3f})")
    ax.axhline(y_te.mean(), ls="--", c="gray", label="No-skill (fraud rate)")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (test, time-based split)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "pr_curve.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ts, costs); ax.axvline(best_t, c="r", ls="--", label=f"best threshold = {best_t:.2f}"); ax.axvline(0.5, c="gray", ls=":", label="default 0.5")
    ax.set(xlabel="Decision threshold", ylabel="Total cost (Rs)", title="Business cost vs threshold (validation)"); ax.legend()
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "cost_curve.png", dpi=150); plt.close(fig)
    print("\nSaved model, config, metrics and plots.")

if __name__ == "__main__":
    main()
