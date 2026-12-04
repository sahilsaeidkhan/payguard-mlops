FROM python:3.13-slim

WORKDIR /app

# Install dependencies first so Docker can cache this layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ ./configs/
COPY src/ ./src/

# The model registry lives in a volume, not inside the container.
ENV MLFLOW_TRACKING_URI=sqlite:////app/data/mlflow.db
ENV MLFLOW_ARTIFACT_ROOT=/app/data/artifacts
ENV GIT_PYTHON_REFRESH=quiet

EXPOSE 8000

# Serve only. Training runs as a separate one-time container.
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]