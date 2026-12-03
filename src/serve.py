from contextlib import asynccontextmanager

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

FEATURES = [
    "amount_ratio",
    "buyer_age_days",
    "buyer_orders",
    "country_mismatch",
    "buyer_disputes",
]

MODEL_URI = "models:/payguard-risk-model@production"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the production model once, when the server starts.
    state["model"] = mlflow.sklearn.load_model(MODEL_URI)
    yield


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
    row = pd.DataFrame([payment.model_dump()], columns=FEATURES)
    score = float(state["model"].predict_proba(row)[0, 1])
    return {"risk_score": round(score, 4), "risky": score >= 0.5}