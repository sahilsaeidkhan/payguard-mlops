import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.data import make_data
from src.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((ROOT / "configs" / "train.yaml").read_text())
    seed = config["seed"]

    data = make_data(n_rows=config["data"]["n_rows"], seed=seed)
    X = data.drop(columns=["risky"])
    y = data["risky"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["data"]["test_size"], random_state=seed
    )

    model = RandomForestClassifier(
        n_estimators=config["model"]["n_estimators"], random_state=seed
    )
    model.fit(X_train, y_train)

    metrics = evaluate(model, X_test, y_test)

    # Log everything about this run to MLflow: settings, scores, model.
    mlflow.set_experiment("payguard-risk")
    with mlflow.start_run():
        mlflow.log_param("seed", seed)
        mlflow.log_param("n_rows", config["data"]["n_rows"])
        mlflow.log_param("n_estimators", config["model"]["n_estimators"])
        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("roc_auc", metrics["roc_auc"])
        mlflow.sklearn.log_model(model, name="model")

    model_path = ROOT / config["paths"]["model"]
    metrics_path = ROOT / config["paths"]["metrics"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()