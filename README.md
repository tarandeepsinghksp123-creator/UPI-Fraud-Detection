# UPI Fraud Shield: Real-Time Credit Card & UPI Fraud Detection

Cost-sensitive fraud classifier (99:1 imbalance) with a scoring API and a live demo dashboard.

## Run it (5 commands)
```bash
pip install -r requirements.txt
python src/generate_data.py        # creates data/upi_transactions.csv (200k txns, 1% fraud)
python src/train.py                # trains, compares, calibrates, tunes threshold, saves plots + metrics
uvicorn api.app:app --reload       # API  -> http://127.0.0.1:8000/docs
streamlit run dashboard/app.py     # demo -> http://localhost:8501
```
`train.py` must run before the API or dashboard. Run the API and dashboard in separate terminals.

## What is implemented (maps to the syllabus)
| Syllabus concept | Where |
|---|---|
| Data preprocessing + feature engineering | `src/features.py` (amount vs user average, odd hour, velocity, new beneficiary, device change...) |
| Class imbalance | `train.py`: class weights, `scale_pos_weight`, SMOTE (train split only) |
| Classification / advanced ML | Random Forest baseline, XGBoost (final model) |
| Evaluation | Precision, Recall, F1, PR-AUC, PR curve (`reports/pr_curve.png`) |
| Time-based split | Train on the past, validate and test on the future (no leakage) |
| Calibration | Isotonic regression, so probabilities are trustworthy for cost maths |
| Threshold tuning with a cost matrix | Missed fraud costs the transaction amount; a false decline costs a fixed amount (`FP_COST` in `train.py`). `reports/cost_curve.png` |
| Explainability | Top reasons per flagged transaction (XGBoost native contributions) |
| Real-time | FastAPI `/predict`, Streamlit live feed |

## Key design decisions (use these in your report and viva)
- **Why not accuracy?** At 99:1, predicting "never fraud" is 99% accurate and useless. We use PR-AUC and business cost.
- **Why time-based split?** Fraud patterns drift; a random split overstates performance.
- **Why SMOTE only on train?** Resampling before the split leaks synthetic copies of test rows into training.
- **Why calibrate?** Class weights and SMOTE distort probabilities, and cost-optimal thresholds need real probabilities.
- **Cost matrix:** FN = transaction amount (money lost); FP = Rs 50 (support cost, friction, churn). Justify your own numbers.
- **Two policies compared:** one global tuned threshold vs an amount-aware rule (block if p > FP_COST / (FP_COST + amount)). The better one on validation is used.

## API example
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"amount":18000,"hour":3,"is_new_beneficiary":1,"device_changed":1,"balance_drain_ratio":0.8,"merchant_category":"p2p_transfer"}'
```

## Honest limitations (say these before the judges do)
- Data is **synthetic** (real UPI data is private), so scores are optimistic. Evaluate on PaySim or the Kaggle credit-card dataset too, for credibility.
- Fraud evolves: a production system needs monitoring and scheduled retraining.
- Cost values are assumptions; the pipeline recomputes the best threshold if you change them.

## Demo script (3 minutes)
1. State the problem in rupees (the "Model & business cost" tab).
2. Tab 1: score "Normal grocery payment" (ALLOW), then "Account takeover" (BLOCK, with reasons).
3. Tab 2: process batches live and watch "Net saved" grow.
4. Tab 3: move the threshold slider and show the cost curve minimum.
