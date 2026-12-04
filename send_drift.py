import json
import urllib.request

API = "http://localhost:8000/predict"

# Strange payments that look nothing like the training data.
PAYMENTS = [
    {"amount_ratio": 9.0, "buyer_age_days": 3, "buyer_orders": 0, "country_mismatch": 1, "buyer_disputes": 4},
    {"amount_ratio": 11.0, "buyer_age_days": 10, "buyer_orders": 0, "country_mismatch": 1, "buyer_disputes": 3},
    {"amount_ratio": 8.5, "buyer_age_days": 5, "buyer_orders": 0, "country_mismatch": 1, "buyer_disputes": 5},
    {"amount_ratio": 10.0, "buyer_age_days": 2, "buyer_orders": 0, "country_mismatch": 1, "buyer_disputes": 4},
    {"amount_ratio": 12.0, "buyer_age_days": 15, "buyer_orders": 0, "country_mismatch": 1, "buyer_disputes": 3},
    {"amount_ratio": 9.5, "buyer_age_days": 7, "buyer_orders": 0, "country_mismatch": 1, "buyer_disputes": 5},
    {"amount_ratio": 8.0, "buyer_age_days": 4, "buyer_orders": 0, "country_mismatch": 1, "buyer_disputes": 4},
    {"amount_ratio": 10.5, "buyer_age_days": 12, "buyer_orders": 0, "country_mismatch": 1, "buyer_disputes": 3},
    {"amount_ratio": 11.5, "buyer_age_days": 6, "buyer_orders": 0, "country_mismatch": 1, "buyer_disputes": 5},
    {"amount_ratio": 9.2, "buyer_age_days": 9, "buyer_orders": 0, "country_mismatch": 1, "buyer_disputes": 4},
]

for i, payment in enumerate(PAYMENTS, start=1):
    request = urllib.request.Request(
        API,
        data=json.dumps(payment).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        print(i, json.loads(response.read()))