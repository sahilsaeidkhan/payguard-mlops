import mlflow.sklearn

from src.data import make_data


def main():
    # Load the live model from the registry, not from a file.
    model = mlflow.sklearn.load_model("models:/payguard-risk-model@production")
    sample = make_data(n_rows=5).drop(columns=["risky"])
    print(model.predict_proba(sample)[:, 1])


if __name__ == "__main__":
    main()