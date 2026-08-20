import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import shap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "fraudlens_xgb.joblib"
FEATURE_SCHEMA_PATH = PROJECT_ROOT / "models" / "feature_columns.json"
FEATURES_PATH = PROJECT_ROOT / "data" / "features.csv"
SAMPLE_WATERFALL_PATH = PROJECT_ROOT / "data" / "sample_waterfall.png"


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(FEATURE_SCHEMA_PATH, "r", encoding="utf-8") as schema_file:
        schema = json.load(schema_file)

    feature_columns = schema["feature_columns"]
    threshold = float(schema["threshold"])
    explainer = shap.TreeExplainer(model)
    return model, explainer, feature_columns, threshold


def risk_tier(score) -> str:
    if score >= 80:
        return "Critical"
    if score >= 60:
        return "High"
    if score >= 35:
        return "Medium"
    return "Low"


def _feature_frame(row: pd.Series, feature_cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame([row.loc[feature_cols].astype(float).to_dict()], columns=feature_cols)


def explain_account(row, model, explainer, feature_cols, top_n=5) -> dict:
    account_id = row.get("account_id", "UNKNOWN")
    x = _feature_frame(row, feature_cols)

    probability = float(model.predict_proba(x)[:, 1][0])
    risk_score = round(probability * 100, 1)
    shap_values = explainer.shap_values(x)[0]

    contributors = sorted(
        zip(feature_cols, [float(value) for value in shap_values]),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:top_n]

    rationale_parts = []
    for feature_name, impact in contributors:
        direction = "increased" if impact >= 0 else "decreased"
        rationale_parts.append(f"{feature_name} {direction} risk (impact {impact:+.3f})")

    return {
        "account_id": account_id,
        "risk_score": risk_score,
        "risk_tier": risk_tier(risk_score),
        "top_contributors": contributors,
        "rationale": "; ".join(rationale_parts),
    }


def waterfall_png(row, model, explainer, feature_cols, out_path="waterfall.png"):
    x = _feature_frame(row, feature_cols)
    explanation = explainer(x)
    shap.plots.waterfall(explanation[0], show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    return out_path


def main() -> None:
    model, explainer, feature_columns, _threshold = load_artifacts()
    features = pd.read_csv(FEATURES_PATH)
    demo_row = features.loc[features["is_mule"] == 1].iloc[0]

    explanation = explain_account(demo_row, model, explainer, feature_columns)
    printable = {
        "account_id": explanation["account_id"],
        "risk_score": explanation["risk_score"],
        "risk_tier": explanation["risk_tier"],
        "rationale": explanation["rationale"],
    }
    print(json.dumps(printable, indent=2))

    out_path = waterfall_png(demo_row, model, explainer, feature_columns, SAMPLE_WATERFALL_PATH)
    print(f"Saved waterfall plot to {out_path}")


if __name__ == "__main__":
    main()
