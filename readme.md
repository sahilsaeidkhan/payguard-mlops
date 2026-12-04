# PayGuard MLOps

An end-to-end MLOps pipeline for a payment fraud-risk model. It trains the model, tracks experiments, checks quality before promotion, serves predictions as an API, watches live traffic for drift, and retrains when the data changes. It runs live on AWS.

**Live API:** http://proofrag.duckdns.org:8001/health · Docs: http://proofrag.duckdns.org:8001/docs

## How it works

1. **Training** (`src/train.py`) generates synthetic payment data, trains a Random Forest model, and calculates accuracy and ROC-AUC.
2. **Tracking and registry** (MLflow) logs every run. The trained model is registered as `payguard-risk-model` with version numbers and a `production` alias.
3. **Quality gate** (`src/gate.py`) promotes a new model to production only if its accuracy is at least 0.80 and its ROC-AUC is not worse than the model already live.
4. **Serving** (`src/serve.py`) is a FastAPI app that loads the production model from the registry. `GET /health` shows status, `POST /predict` returns a risk score for a payment. Every prediction is also logged to a file.
5. **Monitoring** (`src/monitor.py`) compares recent live predictions with the training data. If a feature's average has shifted too far from what the model was trained on, it reports drift.
6. **Retraining** (`src/retrain.py`) checks for drift and, if drift is found, runs training again on its own. The gate then decides whether the new model replaces the live one.
7. **Docker and AWS**: training and serving are separate. Training runs as a one-time container and stores the registry in a Docker volume; the serving container only loads the model from that volume, so restarts take seconds instead of retraining every time. It runs on an EC2 instance in Mumbai.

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

With Docker (train once, then serve):

```bash
docker build -t payguard-mlops .
docker volume create payguard-data
docker run --rm -v payguard-data:/app/data payguard-mlops python -m src.train
docker run -d -p 8001:8000 -v payguard-data:/app/data payguard-mlops
```

The Dockerfile sets `MLFLOW_TRACKING_URI` and `MLFLOW_ARTIFACT_ROOT` so the registry is stored inside the volume, not inside the containers.

Tests run with `pytest`. Deployment is fully automatic: every push to `main` runs the tests on GitHub Actions, builds the Docker image and pushes it to GHCR, and a self-hosted runner on the EC2 server pulls the new image and restarts the container. A push that fails the tests never reaches the server.

## Project structure

- `configs/train.yaml` — training settings (seed, rows, model params)
- `src/data.py` — synthetic data generation
- `src/train.py` — training pipeline with MLflow logging and registration
- `src/evaluate.py` — accuracy and ROC-AUC
- `src/gate.py` — production promotion checks
- `src/serve.py` — FastAPI prediction service with prediction logging
- `src/monitor.py` — drift check on live predictions
- `src/retrain.py` — drift-triggered retraining
- `tests/` — unit tests for the gate and data

## Limitations

- The data is synthetic, generated in code. The metrics show the pipeline works end to end, not real-world fraud performance. A real dataset (IEEE-CIS fraud detection) is the planned next step.
- It runs on a single small EC2 instance, and the registry volume lives on that same server. If the instance is lost, the registry is lost too and the model has to be retrained. Real production setups keep the registry in a central place, such as an MLflow server with S3 storage or a managed registry.
- Drift detection is a simple per-feature mean-shift check. It is easy to understand and it works, but it is not a full statistical drift suite.
