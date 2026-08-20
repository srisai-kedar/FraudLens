from pathlib import Path

import numpy as np
import pandas as pd


RNG = np.random.default_rng(42)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
EPSILON = 1e-6


def _entropy_by_time_of_day(timestamps: pd.Series) -> float:
    hours = timestamps.dt.hour
    bins = pd.cut(hours, bins=[-1, 5, 11, 17, 23], labels=False)
    probabilities = bins.value_counts(normalize=True).to_numpy()
    probabilities = probabilities[probabilities > 0]
    return float(-(probabilities * np.log2(probabilities)).sum())


def _velocity(timestamps: pd.Series, days: int) -> int:
    latest = timestamps.max()
    cutoff = latest - pd.Timedelta(days=days)
    return int((timestamps >= cutoff).sum())


def _dormancy_to_burst_ratio(group: pd.DataFrame) -> float:
    latest = group["timestamp"].max()
    trailing = group[group["timestamp"] >= latest - pd.Timedelta(days=30)].copy()
    if trailing.empty:
        return 0.0

    daily_counts = trailing.groupby(trailing["timestamp"].dt.date).size()
    max_single_day = float(daily_counts.max())
    mean_daily_volume = len(trailing) / 30.0
    return max_single_day / (mean_daily_volume + EPSILON)


def _pass_through_rate_48h(group: pd.DataFrame) -> float:
    ordered = group.sort_values("timestamp")
    credits = ordered[ordered["direction"] == "CREDIT"]
    debits = ordered[ordered["direction"] == "DEBIT"]
    total_credit = float(credits["amount"].sum())
    if total_credit <= 0 or credits.empty or debits.empty:
        return 0.0

    matched_amount = 0.0
    debit_times = debits["timestamp"].to_numpy(dtype="datetime64[ns]")
    debit_amounts = debits["amount"].to_numpy(dtype=float)
    cumulative_debits = np.concatenate([[0.0], np.cumsum(debit_amounts)])

    for credit in credits.itertuples(index=False):
        credit_time = np.datetime64(credit.timestamp)
        window_end = credit_time + np.timedelta64(48, "h")
        start_idx = np.searchsorted(debit_times, credit_time, side="right")
        end_idx = np.searchsorted(debit_times, window_end, side="right")
        debit_sum = cumulative_debits[end_idx] - cumulative_debits[start_idx]
        matched_amount += min(float(debit_sum), float(credit.amount))

    return float(np.clip(matched_amount / (total_credit + EPSILON), 0.0, 1.0))


def _account_features(group: pd.DataFrame) -> pd.Series:
    credit_amount = float(group.loc[group["direction"] == "CREDIT", "amount"].sum())
    debit_amount = float(group.loc[group["direction"] == "DEBIT", "amount"].sum())

    return pd.Series(
        {
            "velocity_7d": _velocity(group["timestamp"], 7),
            "velocity_30d": _velocity(group["timestamp"], 30),
            "velocity_90d": _velocity(group["timestamp"], 90),
            "dormancy_to_burst_ratio": _dormancy_to_burst_ratio(group),
            "time_of_day_entropy": _entropy_by_time_of_day(group["timestamp"]),
            "pass_through_rate_48h": _pass_through_rate_48h(group),
            "debit_credit_ratio": debit_amount / (credit_amount + EPSILON),
            "total_txn_count": int(len(group)),
            "total_credit_amount": credit_amount,
            "total_debit_amount": debit_amount,
            "avg_txn_amount": float(group["amount"].mean()),
        }
    )


def _add_realism_noise(features: pd.DataFrame) -> pd.DataFrame:
    noisy_columns = ["dormancy_to_burst_ratio", "time_of_day_entropy", "pass_through_rate_48h"]
    features = features.copy()

    for column in noisy_columns:
        std = float(features[column].std(ddof=0))
        if std == 0:
            continue
        noise_scale = std * float(RNG.uniform(0.15, 0.35))
        features[column] = (features[column] + RNG.normal(0, noise_scale, len(features))).clip(lower=0)

    features["pass_through_rate_48h"] = features["pass_through_rate_48h"].clip(upper=1)
    return features


def main() -> None:
    transactions_path = DATA_DIR / "transactions.csv"
    labels_path = DATA_DIR / "labels.csv"

    transactions = pd.read_csv(transactions_path, parse_dates=["timestamp"])
    labels = pd.read_csv(labels_path)

    features = (
        transactions.groupby("account_id", sort=True)[["timestamp", "direction", "amount"]]
        .apply(_account_features)
        .reset_index()
    )
    features = _add_realism_noise(features)
    features = features.merge(labels, on="account_id", how="left")
    features.to_csv(DATA_DIR / "features.csv", index=False)

    print(f"features.csv shape: {features.shape[0]:,} rows x {features.shape[1]:,} columns")
    print(features.groupby("is_mule").mean(numeric_only=True).round(3))
    print()
    print("Selected feature spread by class:")
    print(
        features.groupby("is_mule")[
            ["pass_through_rate_48h", "dormancy_to_burst_ratio", "time_of_day_entropy"]
        ]
        .agg(["mean", "std", "min", "max"])
        .round(3)
    )


if __name__ == "__main__":
    main()
