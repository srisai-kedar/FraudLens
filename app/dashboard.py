import sys, os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.explain import explain_account, risk_tier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = PROJECT_ROOT / "data" / "features.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "fraudlens_xgb.joblib"
FEATURE_SCHEMA_PATH = PROJECT_ROOT / "models" / "feature_columns.json"


st.set_page_config(page_title="FraudLens - Mule Account Risk Dashboard", layout="wide")


@st.cache_resource
def load_model_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(FEATURE_SCHEMA_PATH, "r", encoding="utf-8") as schema_file:
        schema = json.load(schema_file)

    feature_columns = schema["feature_columns"]
    threshold = float(schema["threshold"])
    explainer = shap.TreeExplainer(model)
    return model, explainer, feature_columns, threshold


def load_input_data(uploaded_file):
    if uploaded_file is None:
        st.info("No CSV uploaded. Loading bundled demo data from data/features.csv.")
        return pd.read_csv(FEATURES_PATH)

    return pd.read_csv(uploaded_file)


def validate_schema(df, feature_columns):
    missing_columns = [column for column in feature_columns if column not in df.columns]
    if missing_columns:
        st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_columns)}")
        st.stop()


def score_accounts(df, model, feature_columns):
    scored = df.copy()
    if "account_id" not in scored.columns:
        scored.insert(0, "account_id", [f"ROW_{idx + 1:05d}" for idx in range(len(scored))])

    probabilities = model.predict_proba(scored[feature_columns])[:, 1]
    scored["risk_score"] = (probabilities * 100).round(1)
    scored["risk_tier"] = scored["risk_score"].apply(risk_tier)
    return scored


def render_metrics(scored):
    critical_count = int((scored["risk_tier"] == "Critical").sum())
    high_count = int((scored["risk_tier"] == "High").sum())
    flag_count = int(scored["risk_tier"].isin(["Critical", "High"]).sum())
    flag_rate = flag_count / len(scored) * 100 if len(scored) else 0

    col_accounts, col_critical, col_high, col_flag_rate = st.columns(4)
    col_accounts.metric("Accounts Scored", f"{len(scored):,}")
    col_critical.metric("Critical", f"{critical_count:,}")
    col_high.metric("High", f"{high_count:,}")
    col_flag_rate.metric("Flag Rate", f"{flag_rate:.1f}%")


def render_flagged_table(scored, feature_columns):
    st.subheader("Flagged Accounts (sorted by risk)")
    sorted_accounts = scored.sort_values("risk_score", ascending=False)
    display_columns = ["account_id", "risk_score", "risk_tier", *feature_columns]
    st.dataframe(sorted_accounts[display_columns].head(100), use_container_width=True)
    return sorted_accounts


def render_shap_drilldown(sorted_accounts, model, explainer, feature_columns):
    st.subheader("Per-Account SHAP Explanation")
    top_accounts = sorted_accounts.head(50)
    selected_account_id = st.selectbox("Account", top_accounts["account_id"].astype(str).tolist())
    selected_row = top_accounts[top_accounts["account_id"].astype(str) == selected_account_id].iloc[0]
    explanation = explain_account(selected_row, model, explainer, feature_columns)

    st.markdown(f"**Risk Score:** {explanation['risk_score']:.1f} | **Tier:** {explanation['risk_tier']}")

    contributors = list(reversed(explanation["top_contributors"]))
    feature_names = [feature for feature, _impact in contributors]
    impacts = [impact for _feature, impact in contributors]
    colors = ["#d62728" if impact >= 0 else "#2ca02c" for impact in impacts]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(feature_names, impacts, color=colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_title(f"Top drivers for {selected_account_id}")
    ax.set_xlabel("SHAP impact")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.write(explanation["rationale"])


def main():
    model, explainer, feature_columns, _threshold = load_model_artifacts()

    st.title("🔍 FraudLens — Mule Account Risk Dashboard")
    st.caption("Batch-scores account behavior and explains the strongest risk drivers for analyst review.")

    uploaded_file = st.file_uploader("Upload account features CSV", type="csv")
    df = load_input_data(uploaded_file)
    validate_schema(df, feature_columns)

    with st.spinner("Scoring accounts..."):
        scored = score_accounts(df, model, feature_columns)

    render_metrics(scored)
    sorted_accounts = render_flagged_table(scored, feature_columns)
    render_shap_drilldown(sorted_accounts, model, explainer, feature_columns)


if __name__ == "__main__":
    main()
