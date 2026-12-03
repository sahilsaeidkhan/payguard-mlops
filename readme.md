# PayGuard MLOps

An end-to-end MLOps pipeline for a payment fraud-risk model. It trains the model, tracks experiments, checks quality, serves predictions as an API, and runs live on AWS.

**Live API:** http://proofrag.duckdns.org:8001/health · Docs: http://proofrag.duckdns.org:8001/docs

## How it works

1. **Training** (`src/train.py`) generates synthetic payment data, trains a Random Forest model, and calculates accuracy and ROC-AUC.
2. **Tracking and registry** (MLflow) logs every run. The trained model is registered as `payguard-risk-model` with version numbers.
3. **Quality gate** (`src/gate.py`) promotes a new model to production only if its accuracy is at least 0.80 and its ROC-AUC is not worse than the model already live.
4. **Serving** (`src/serve.py`) is a FastAPI app that loads the production model from the registry. `GET /health` shows status, `POST /predict` returns a risk score for a payment.
5. **Docker and AWS**: the container trains the model once when it starts, then starts the API. It runs on an EC2 instance in Mumbai.

## Results

On the synthetic test split:

- Accuracy: **0.88**
- ROC-AUC: **0.7796**

## Run it locally

```bash
pip install -r requirements.txt
python -m src.train
uvicorn src.serve:app --port 8000
```

With Docker:

```bash
docker build -t payguard-mlops .
docker run -p 8001:8000 payguard-mlops
```

Tests run with `pytest` and on every push through GitHub Actions.

## Project structure

- `configs/train.yaml` — training settings (seed, rows, model params)
- `src/data.py` — synthetic data generation
- `src/train.py` — training pipeline with MLflow logging and registration
- `src/evaluate.py` — accuracy and ROC-AUC
- `src/gate.py` — production promotion checks
- `src/serve.py` — FastAPI prediction service
- `tests/` — unit tests for the gate and data

## Limitations

- The data is synthetic, generated in code. No real payment data is used yet, so the metrics show the pipeline works, not real-world fraud performance.
- It runs on a single small EC2 instance, which is enough for a demo but not for heavy traffic.
- Prediction logging and data-drift monitoring are in progress.
