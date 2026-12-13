# FraudLens

Explainable machine learning for detecting money mule accounts in retail banking.

Mule accounts are bank accounts that criminals use to receive stolen money and move it on before anyone notices. Rule-based alerts catch some of them, but they also flag so many genuine customers that analysts stop trusting the alerts. FraudLens scores every account for mule risk and, for each score, shows which behaviours pushed the risk up or down, so an analyst can check the reason instead of just a number.

This repository is the code behind the paper:

> K Srisai Kedar, Aashrita Das, Sai Prashanth Mallellu. "FraudLens: Explainable Machine Learning Framework for Real-Time Mule Account Detection in Retail Banking." IEEE TEMSMET 2026.

## About the data

The results in the paper come from a 3,924-feature retail banking dataset that is confidential and cannot be shared. In the paper, the model reached an AUC-ROC of 0.91, a mule recall of 0.84 and 56% fewer false positives than rule-based monitoring.

So that the pipeline can still be run end to end, this repository includes a **synthetic data generator** (`data/generate_mock_data.py`). It creates 3,000 accounts over a 90-day window, about 6% of them mules, with realistic mule behaviour such as bursts of incoming credits that are paid out again within hours. The numbers below come from this synthetic data, not from the bank data, and should not be read as the paper's results.

## How it works

1. **Transactions to account features** (`src/feature_engineering.py`). Each account's transactions are turned into 11 behavioural features:

   | Feature | What it captures |
   |---|---|
   | `pass_through_rate_48h` | Share of incoming money sent out again within 48 hours |
   | `dormancy_to_burst_ratio` | Busiest day in the last 30 days compared with the account's usual daily activity |
   | `velocity_7d`, `velocity_30d`, `velocity_90d` | Number of transactions in each window |
   | `time_of_day_entropy` | How spread out activity is across the day (mules often trade at odd hours) |
   | `debit_credit_ratio` | Money out compared with money in |
   | `total_txn_count`, `total_credit_amount`, `total_debit_amount`, `avg_txn_amount` | Overall account activity |

2. **Classifier** (`src/train_model.py`). An XGBoost model trained on a stratified 80/20 split. Mules are rare, so SMOTE oversamples them in the training set only; the test set keeps the real class balance. The decision threshold is chosen to maximise F1 on the mule class.

3. **Explanations** (`src/explain.py`). SHAP values from a tree explainer give the top features behind each account's score, turned into a risk score (0 to 100), a risk tier (Low, Medium, High, Critical) and a plain-language reason.

4. **Scoring API** (`api/main.py`). A FastAPI service with single and batch scoring.

5. **Analyst dashboard** (`app/dashboard.py`). A Streamlit app for browsing flagged accounts and their explanations.

## Results on the synthetic data

Held-out test set of 600 accounts (46 mules). To stop the synthetic data from looking unrealistically clean, 2% of labels are flipped before training.

| Metric | Value |
|---|---|
| AUC-ROC | 0.91 |
| AUC-PR | 0.86 |
| Mule precision | 0.97 |
| Mule recall | 0.80 |
| Mule F1 | 0.88 |

## Running it

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt

# 1. Generate synthetic transactions and labels (optional: the CSVs are already in data/)
python data/generate_mock_data.py

# 2. Build account-level features
python src/feature_engineering.py

# 3. Train the model and print the metrics
python src/train_model.py

# 4. Explain the highest-risk account and save a SHAP waterfall plot
python src/explain.py

# 5. Start the scoring API (docs at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload

# 6. Start the analyst dashboard
streamlit run app/dashboard.py
```

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks that the model is loaded |
| POST | `/score` | Scores one account |
| POST | `/score/batch` | Scores up to 1,000 accounts |

Example request:

```json
{
  "account_id": "A00001",
  "features": {
    "velocity_7d": 3, "velocity_30d": 14, "velocity_90d": 41,
    "dormancy_to_burst_ratio": 2.1, "time_of_day_entropy": 1.6,
    "pass_through_rate_48h": 0.12, "debit_credit_ratio": 0.94,
    "total_txn_count": 41, "total_credit_amount": 81250.0,
    "total_debit_amount": 76375.0, "avg_txn_amount": 3845.2
  }
}
```

Each response contains the risk score, the risk tier, the top five contributing features with their SHAP impact, and a one-line rationale.

## Project structure

```
FraudLens/
├── api/main.py                  FastAPI scoring service
├── app/dashboard.py             Streamlit analyst dashboard
├── data/generate_mock_data.py   Synthetic transaction generator
├── src/feature_engineering.py   Transactions to account features
├── src/train_model.py           XGBoost + SMOTE training
├── src/explain.py               SHAP explanations and risk tiers
├── models/                      Trained model and feature schema
└── requirements.txt
```

## Limitations

- The public code runs on synthetic data, so its numbers are not comparable with the paper's results on real bank data.
- The synthetic mules follow patterns we designed, so the model may find them easier to spot than real ones.
- The model looks at each account on its own. Mule networks, where money moves through several linked accounts, would need graph features.

## License

MIT. See [LICENSE](LICENSE).
