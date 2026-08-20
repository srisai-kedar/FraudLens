from pathlib import Path

import numpy as np
import pandas as pd


RNG = np.random.default_rng(42)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

ACCOUNT_COUNT = 3_000
MULE_RATE = 0.06
START_TS = pd.Timestamp("2026-01-01")
WINDOW_DAYS = 90


def _random_timestamp(day: int, hour: int) -> pd.Timestamp:
    minute = int(RNG.integers(0, 60))
    second = int(RNG.integers(0, 60))
    return START_TS + pd.Timedelta(days=int(day), hours=int(hour), minutes=minute, seconds=second)


def _normal_hour() -> int:
    return int(np.clip(np.rint(RNG.normal(14, 3)), 0, 23))


def _odd_hour() -> int:
    return int(RNG.choice([0, 1, 2, 3, 4, 22, 23]))


def _transaction(account_id: str, timestamp: pd.Timestamp, direction: str, amount: float) -> dict:
    return {
        "account_id": account_id,
        "timestamp": timestamp,
        "direction": direction,
        "amount": round(float(max(amount, 1.0)), 2),
    }


def _generate_legit_account(account_id: str) -> list[dict]:
    transactions = []
    txn_count = int(RNG.integers(15, 61))
    base_days = np.linspace(0, WINDOW_DAYS - 1, txn_count)
    days = np.clip(np.rint(base_days + RNG.normal(0, 2.5, txn_count)), 0, WINDOW_DAYS - 1).astype(int)

    for day in days:
        direction = str(RNG.choice(["CREDIT", "DEBIT"]))
        amount = RNG.lognormal(mean=7.5, sigma=0.8)
        transactions.append(_transaction(account_id, _random_timestamp(day, _normal_hour()), direction, amount))

    if RNG.random() < 0.30:
        event_day = int(RNG.integers(12, WINDOW_DAYS - 12))
        large_credit = RNG.lognormal(mean=9.0, sigma=0.55)
        transactions.append(
            _transaction(account_id, _random_timestamp(event_day, _normal_hour()), "CREDIT", large_credit)
        )

        payout_count = int(RNG.integers(1, 4))
        remaining_fraction = float(RNG.uniform(0.25, 0.75))
        payout_amounts = RNG.dirichlet(np.ones(payout_count)) * large_credit * remaining_fraction
        for offset, amount in zip(RNG.integers(2, 15, payout_count), payout_amounts):
            payout_day = min(event_day + int(offset), WINDOW_DAYS - 1)
            transactions.append(
                _transaction(account_id, _random_timestamp(payout_day, _normal_hour()), "DEBIT", amount)
            )

    return transactions


def _generate_mule_account(account_id: str) -> list[dict]:
    transactions = []
    burst_count = int(RNG.integers(1, 4))
    burst_starts = np.sort(RNG.choice(np.arange(5, WINDOW_DAYS - 5), size=burst_count, replace=False))

    for burst_day in burst_starts:
        credit_count = int(RNG.integers(5, 16))
        credit_amounts = RNG.lognormal(mean=7.85, sigma=0.9, size=credit_count)
        credit_times = []

        for _ in range(credit_count):
            day = int(np.clip(burst_day + RNG.integers(0, 3), 0, WINDOW_DAYS - 1))
            ts = _random_timestamp(day, _odd_hour())
            credit_times.append(ts)
            transactions.append(_transaction(account_id, ts, "CREDIT", float(RNG.choice([1.0, 0.6]) * RNG.choice(credit_amounts))))

        total_credit = sum(txn["amount"] for txn in transactions if txn["direction"] == "CREDIT")
        debit_count = int(RNG.integers(3, 9))
        passthrough_fraction = float(RNG.uniform(0.25, 0.97))
        debit_amounts = RNG.dirichlet(np.ones(debit_count)) * total_credit * passthrough_fraction
        anchor_time = min(credit_times)

        for amount in debit_amounts:
            spillover_hours = float(max(1.0, RNG.normal(24, 18)))
            if RNG.random() < 0.18:
                spillover_hours += float(RNG.uniform(24, 72))
            ts = anchor_time + pd.Timedelta(hours=spillover_hours)
            ts = min(ts, START_TS + pd.Timedelta(days=WINDOW_DAYS - 1, hours=23, minutes=59))
            hour = _odd_hour() if RNG.random() < 0.55 else _normal_hour()
            ts = ts.replace(hour=hour, minute=int(RNG.integers(0, 60)), second=int(RNG.integers(0, 60)))
            transactions.append(_transaction(account_id, ts, "DEBIT", amount))

    noise_count = int(RNG.integers(2, 9))
    for _ in range(noise_count):
        day = int(RNG.integers(0, WINDOW_DAYS))
        direction = str(RNG.choice(["CREDIT", "DEBIT"]))
        amount = RNG.lognormal(mean=7.2, sigma=0.75)
        hour = _normal_hour() if RNG.random() < 0.65 else _odd_hour()
        transactions.append(_transaction(account_id, _random_timestamp(day, hour), direction, amount))

    return transactions


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    account_ids = [f"A{idx:05d}" for idx in range(1, ACCOUNT_COUNT + 1)]
    mule_count = int(round(ACCOUNT_COUNT * MULE_RATE))
    mule_accounts = set(RNG.choice(account_ids, size=mule_count, replace=False))

    labels = []
    transactions = []
    for account_id in account_ids:
        is_mule = int(account_id in mule_accounts)
        labels.append({"account_id": account_id, "is_mule": is_mule})
        if is_mule:
            transactions.extend(_generate_mule_account(account_id))
        else:
            transactions.extend(_generate_legit_account(account_id))

    transactions_df = pd.DataFrame(transactions).sort_values(["account_id", "timestamp"])
    labels_df = pd.DataFrame(labels)

    transactions_df.to_csv(DATA_DIR / "transactions.csv", index=False)
    labels_df.to_csv(DATA_DIR / "labels.csv", index=False)

    print(
        f"Generated {len(transactions_df):,} transactions for "
        f"{len(labels_df):,} accounts ({labels_df['is_mule'].sum():,} mule accounts)."
    )


if __name__ == "__main__":
    main()
