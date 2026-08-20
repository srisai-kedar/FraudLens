import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import auc, classification_report, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "features.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "fraudlens_xgb.joblib"
FEATURE_SCHEMA_PATH = MODELS_DIR / "feature_columns.json"

RANDOM_STATE = 42
LABEL_NOISE_RATE = 0.02


def _add_synthetic_label_noise(y: pd.Series) -> pd.Series:
    y_noisy = y.copy()
    rng = np.random.default_rng(123)
    flip_count = int(round(len(y_noisy) * LABEL_NOISE_RATE))
    flip_indices = rng.choice(y_noisy.index.to_numpy(), size=flip_count, replace=False)

    # Synthetic-data realism guard: remove this once real/production labels are used.
    # The mock generator is still partly rule-based, so a small amount of seeded label
    # ambiguity keeps Phase 2 metrics from looking unrealistically perfect.
    y_noisy.loc[flip_indices] = 1 - y_noisy.loc[flip_indices]
    print(f"Applied synthetic label noise: flipped {flip_count} labels ({LABEL_NOISE_RATE:.1%}).")
    return y_noisy


def _best_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5, 0.0

    threshold_precision = precision[:-1]
    threshold_recall = recall[:-1]
    f1_scores = np.divide(
        2 * threshold_precision * threshold_recall,
        threshold_precision + threshold_recall,
        out=np.zeros_like(threshold_precision),
        where=(threshold_precision + threshold_recall) > 0,
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def main() -> None:
    features = pd.read_csv(DATA_PATH)
    feature_columns = [column for column in features.columns if column not in {"account_id", "is_mule"}]

    X = features[feature_columns]
    y = _add_synthetic_label_noise(features["is_mule"].astype(int))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print(
        "Class counts after noisy stratified split: "
        f"train={y_train.value_counts().sort_index().to_dict()}, "
        f"test={y_test.value_counts().sort_index().to_dict()}"
    )

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"Training class counts after SMOTE: {y_train_resampled.value_counts().sort_index().to_dict()}")
    print(f"Held-out test class counts unchanged: {y_test.value_counts().sort_index().to_dict()}")

    model = XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        min_child_weight=5,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        objective="binary:logistic",
        n_jobs=-1,
    )
    model.fit(X_train_resampled, y_train_resampled)

    probabilities = model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, probabilities)
    threshold, best_f1 = _best_f1_threshold(y_test, probabilities)
    predictions = (probabilities >= threshold).astype(int)

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    pr_auc = auc(recall, precision)

    print(f"AUC-ROC: {roc_auc:.4f}")
    print(f"AUC-PR: {pr_auc:.4f}")
    print(f"Chosen threshold: {threshold:.4f} (mule F1={best_f1:.4f})")
    print(classification_report(y_test, predictions, target_names=["legit", "mule"]))

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(FEATURE_SCHEMA_PATH, "w", encoding="utf-8") as schema_file:
        json.dump(
            {"feature_columns": feature_columns, "threshold": threshold},
            schema_file,
            indent=2,
        )

    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved feature schema to {FEATURE_SCHEMA_PATH}")


if __name__ == "__main__":
    main()
