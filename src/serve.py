import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_URI = "models:/payguard-risk-model@production"
FEATURES = ["amount_ratio", "buyer_age_days", "buyer_orders", "country_mismatch", "buyer_disputes"]
LOG_PATH = Path("logs/predictions.jsonl")

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the production model once when the server starts.
    state["model"] = mlflow.sklearn.load_model(MODEL_URI)
    yield
    state.clear()


app = FastAPI(title="PayGuard Risk API", lifespan=lifespan)


class Payment(BaseModel):
    amount_ratio: float
    buyer_age_days: int
    buyer_orders: int
    country_mismatch: int
    buyer_disputes: int


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_URI}


@app.post("/predict")
def predict(payment: Payment):
    # Build the feature row in the same order used during training.
    row = pd.DataFrame([[getattr(payment, f) for f in FEATURES]], columns=FEATURES)
    score = float(state["model"].predict_proba(row)[0][1])
    result = {"risk_score": round(score, 4), "risky": score >= 0.5}

    # Log every prediction so monitoring can study live traffic later.
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "time": datetime.now(timezone.utc).isoformat(),
        **payment.model_dump(),
        **result,
    }
    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")

    return result