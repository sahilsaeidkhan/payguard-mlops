import json
from pathlib import Path

import pandas as pd

from src.data import make_data

FEATURES = ["amount_ratio", "buyer_age_days", "buyer_orders", "country_mismatch", "buyer_disputes"]
LOG_PATH = Path("logs/predictions.jsonl")
DRIFT_LIMIT = 0.5  # A shift bigger than half a standard deviation counts as drift.
MIN_ROWS = 10      # Below this, the live sample is too small to judge.


def load_live_data():
    """Read the prediction log written by the API."""
    if not LOG_PATH.exists():
        return None
    rows = [json.loads(line) for line in LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def feature_shifts(live, reference):
    """Compare live traffic with the training data, one feature at a time."""
    rows = []
    for feature in FEATURES:
        ref_mean = reference[feature].mean()
        ref_std = reference[feature].std()
        live_mean = live[feature].mean()
        shift = abs(live_mean - ref_mean) / ref_std if ref_std else 0.0
        rows.append({
            "feature": feature,
            "ref_mean": ref_mean,
            "live_mean": live_mean,
            "shift": shift,
            "drift": shift > DRIFT_LIMIT,
        })
    return rows


def main():
    live = load_live_data()
    if live is None or live.empty:
        print("No prediction log found. Run the API and send some predictions first.")
        return

    # The reference is the same data the model was trained on.
    reference = make_data(n_rows=5000, seed=42)

    print(f"Live predictions: {len(live)}")
    print(f"Risky share in live traffic: {live['risky'].mean():.1%}")
    if len(live) < MIN_ROWS:
        print(f"Warning: fewer than {MIN_ROWS} predictions, so the drift verdict is rough.\n")

    rows = feature_shifts(live, reference)
    print(f"{'feature':<18} {'train mean':>10} {'live mean':>10} {'shift':>7}  status")
    for row in rows:
        status = "DRIFT" if row["drift"] else "ok"
        print(f"{row['feature']:<18} {row['ref_mean']:>10.3f} {row['live_mean']:>10.3f} {row['shift']:>7.2f}  {status}")

    drifted = [row["feature"] for row in rows if row["drift"]]
    if drifted:
        print(f"\nVerdict: DRIFT detected in {', '.join(drifted)}. Time to retrain.")
    else:
        print("\nVerdict: No drift. Live data still looks like the training data.")


if __name__ == "__main__":
    main()