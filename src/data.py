import numpy as np
import pandas as pd


def make_data(n_rows=5000, seed=42):
    """Create synthetic payment data with a risky label."""
    rng = np.random.RandomState(seed)

    data = pd.DataFrame({
        "amount_ratio": np.round(rng.lognormal(0, 0.6, n_rows), 3),
        "buyer_age_days": rng.randint(0, 1500, n_rows),
        "buyer_orders": rng.poisson(6, n_rows),
        "country_mismatch": rng.binomial(1, 0.18, n_rows),
        "buyer_disputes": rng.poisson(0.4, n_rows),
    })

    # Documented risk rule: each signal adds weight to the risk score.
    risk = (
        1.2 * (data["buyer_age_days"] < 30)
        + 1.1 * data["country_mismatch"]
        + 0.8 * data["buyer_disputes"]
        + 0.9 * np.log1p(data["amount_ratio"])
        + 0.7 * (data["buyer_orders"] == 0)
        - 2.8
    )
    prob = 1 / (1 + np.exp(-1.7 * risk))
    data["risky"] = (rng.random_sample(n_rows) < prob).astype(int)
    return data