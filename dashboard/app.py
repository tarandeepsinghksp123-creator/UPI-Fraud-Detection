"""Demo dashboard.  Run:  streamlit run dashboard/app.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import streamlit as st
from features import CATEGORIES
from scoring import score, get_config

st.set_page_config(page_title="UPI Fraud Shield", page_icon="🛡️", layout="wide")
cfg, metrics = get_config(), json.load(open(ROOT / "reports" / "metrics.json"))
test = pd.read_csv(ROOT / "reports" / "test_scored.csv")
FP_COST = cfg["fp_cost"]

PRESETS = {
    "Custom": {},
    "Normal grocery payment": dict(amount=420.0, hour=18, merchant_category="grocery"),
    "Account takeover": dict(amount=18000.0, hour=3, is_new_beneficiary=1, device_changed=1, balance_drain_ratio=0.8, merchant_category="p2p_transfer"),
    "Collect-request scam": dict(amount=3500.0, hour=14, is_collect_request=1, is_new_beneficiary=1, merchant_category="p2p_transfer"),
    "Mule account transfer": dict(amount=6000.0, hour=11, is_new_beneficiary=1, beneficiary_age_days=2, merchant_category="p2p_transfer"),
    "Velocity burst": dict(amount=900.0, hour=22, txns_last_hour=9, failed_attempts_last_hour=3),
}
DEFAULTS = dict(amount=500.0, hour=12, is_new_beneficiary=0, device_changed=0, txns_last_hour=0, failed_attempts_last_hour=0,
                is_collect_request=0, beneficiary_age_days=365.0, user_avg_amount=500.0, balance_drain_ratio=0.05, merchant_category="other")

st.title("🛡️ UPI Fraud Shield — real-time transaction screening")
st.caption(f"Model: {cfg['model']} · Decision policy: {cfg['policy'].replace('_', ' ')} · "
           f"Cost of a false decline: ₹{FP_COST:.0f} · Cost of missed fraud: full transaction amount")
tab1, tab2, tab3 = st.tabs(["🔍 Score a transaction", "📡 Live feed simulation", "📊 Model & business cost"])

# ---------------------------------------------------------------- Tab 1
with tab1:
    preset = st.selectbox("Scenario", list(PRESETS))
    v = {**DEFAULTS, **PRESETS[preset]}
    k = preset.replace(" ", "_")
    c1, c2, c3 = st.columns(3)
    with c1:
        amount = st.number_input("Amount (₹)", 1.0, 1_000_000.0, float(v["amount"]), key=f"a_{k}")
        user_avg = st.number_input("User's average spend (₹)", 1.0, 100_000.0, float(v["user_avg_amount"]), key=f"u_{k}")
        hour = st.slider("Hour of day", 0, 23, int(v["hour"]), key=f"h_{k}")
        cat = st.selectbox("Merchant category", CATEGORIES, CATEGORIES.index(v["merchant_category"]), key=f"c_{k}")
    with c2:
        new_b = st.checkbox("New beneficiary", bool(v["is_new_beneficiary"]), key=f"nb_{k}")
        dev = st.checkbox("New / changed device", bool(v["device_changed"]), key=f"d_{k}")
        coll = st.checkbox("UPI collect request", bool(v["is_collect_request"]), key=f"cr_{k}")
        ben_age = st.number_input("Beneficiary account age (days)", 0.0, 5000.0, float(v["beneficiary_age_days"]), key=f"ba_{k}")
    with c3:
        tx1h = st.slider("Transactions in last hour", 0, 20, int(v["txns_last_hour"]), key=f"t_{k}")
        fails = st.slider("Failed attempts in last hour", 0, 10, int(v["failed_attempts_last_hour"]), key=f"f_{k}")
        drain = st.slider("Share of balance being sent", 0.0, 1.0, float(v["balance_drain_ratio"]), 0.01, key=f"dr_{k}")

    row = pd.DataFrame([dict(amount=amount, hour=hour, is_new_beneficiary=int(new_b), device_changed=int(dev), txns_last_hour=tx1h,
                             failed_attempts_last_hour=fails, is_collect_request=int(coll), beneficiary_age_days=ben_age,
                             user_avg_amount=user_avg, balance_drain_ratio=drain, merchant_category=cat)])
    res = score(row)[0]
    st.divider()
    a, b = st.columns([1, 2])
    a.metric("Fraud probability", f"{res['fraud_probability']:.1%}")
    a.progress(min(1.0, res["fraud_probability"]))
    if res["decision"] == "BLOCK":
        b.error(f"### 🚫 BLOCK  — ₹{amount:,.0f} payment held for verification")
    else:
        b.success(f"### ✅ ALLOW  — ₹{amount:,.0f} payment approved")
    if res["reasons"]:
        b.markdown("**Why the model is suspicious:**")
        for r in res["reasons"]:
            b.markdown(f"- {r['reason']}  _(impact {r['impact']:+.2f})_")

# ---------------------------------------------------------------- Tab 2
with tab2:
    st.write("Replays unseen (future) transactions through the model, like a live payment stream.")
    boost = st.checkbox("Boost fraud share for the demo (real rate is ~1%)", True)
    if "stats" not in st.session_state:
        st.session_state.stats = dict(n=0, blocked=0, tp=0, fp=0, fn=0, saved=0.0, lost=0.0)
        st.session_state.feed = pd.DataFrame()
    if st.button("▶ Process next 25 transactions", type="primary"):
        fr, lg = test[test.is_fraud == 1], test[test.is_fraud == 0]
        nf = 6 if boost else 0
        batch = pd.concat([fr.sample(nf), lg.sample(25 - nf)]).sample(frac=1)
        out = score(batch)
        batch = batch.assign(prob=[o["fraud_probability"] for o in out], decision=[o["decision"] for o in out],
                             top_reason=[o["reasons"][0]["reason"] if o["reasons"] else "" for o in out])
        s = st.session_state.stats
        for _, r in batch.iterrows():
            s["n"] += 1; blocked = r.decision == "BLOCK"; s["blocked"] += blocked
            if blocked and r.is_fraud: s["tp"] += 1; s["saved"] += r.amount
            elif blocked: s["fp"] += 1
            elif r.is_fraud: s["fn"] += 1; s["lost"] += r.amount
        st.session_state.feed = pd.concat([batch, st.session_state.feed]).head(100)
    s = st.session_state.stats
    m = st.columns(5)
    m[0].metric("Processed", s["n"]); m[1].metric("Blocked", s["blocked"])
    m[2].metric("Fraud stopped", s["tp"]); m[3].metric("Fraud missed", s["fn"])
    m[4].metric("Net ₹ saved", f"{s['saved'] - FP_COST * s['fp'] - s['lost']:,.0f}",
                help="Fraud amount stopped − false-decline cost − fraud amount missed")
    if len(st.session_state.feed):
        f = st.session_state.feed[["timestamp", "amount", "merchant_category", "hour", "prob", "decision", "is_fraud", "top_reason"]]
        st.dataframe(f.style.format({"prob": "{:.1%}", "amount": "₹{:,.0f}"}).apply(
            lambda r: ["background-color: #5c1a1a" if r.decision == "BLOCK" else "" for _ in r], axis=1), use_container_width=True, height=420)

# ---------------------------------------------------------------- Tab 3
with tab3:
    c = st.columns(4)
    c[0].metric("Test PR-AUC", metrics["test_pr_auc"]); c[1].metric("Precision", metrics["test_precision"])
    c[2].metric("Recall", metrics["test_recall"]); c[3].metric("F1", metrics["test_f1"])
    cm = metrics["confusion"]
    st.write(f"**Confusion matrix (test):** caught fraud {cm['TP']} · missed fraud {cm['FN']} · false declines {cm['FP']} · correct approvals {cm['TN']:,}")
    s1, s2, s3 = st.columns(3)
    s1.metric("Cost with no model", f"₹{metrics['cost_no_model_rs']:,.0f}")
    s2.metric("Cost at default 0.5 threshold", f"₹{metrics['cost_default_0.5_rs']:,.0f}")
    s3.metric("Cost with tuned policy", f"₹{metrics['cost_tuned_rs']:,.0f}", f"-{metrics['savings_vs_no_model_pct']}% vs no model", delta_color="inverse")

    st.subheader("Try your own threshold")
    t = st.slider("Decision threshold", 0.01, 0.99, float(cfg["threshold"]), 0.01)
    fpc = st.number_input("Cost of a false decline (₹)", 1.0, 5000.0, float(FP_COST))
    blk = test.proba.values >= t; y = test.is_fraud.values; am = test.amount.values
    cost = (am * ((~blk) & (y == 1))).sum() + fpc * (blk & (y == 0)).sum()
    d = st.columns(3)
    d[0].metric("Total cost at this threshold", f"₹{cost:,.0f}")
    d[1].metric("Frauds caught", f"{(blk & (y == 1)).sum()} / {y.sum()}")
    d[2].metric("Genuine users wrongly blocked", int((blk & (y == 0)).sum()))

    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame(metrics["comparison"]), use_container_width=True)
    p1, p2 = st.columns(2)
    p1.image(str(ROOT / "reports" / "pr_curve.png")); p2.image(str(ROOT / "reports" / "cost_curve.png"))
