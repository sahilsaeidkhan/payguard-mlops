import subprocess
import sys

from src.data import make_data
from src.monitor import feature_shifts, load_live_data


def main():
    live = load_live_data()
    if live is None or live.empty:
        print("No prediction log found. Nothing to check.")
        return

    reference = make_data(n_rows=5000, seed=42)
    drifted = [row["feature"] for row in feature_shifts(live, reference) if row["drift"]]

    if not drifted:
        print("No drift. Retraining is not needed.")
        return

    print(f"Drift found in: {', '.join(drifted)}")
    print("Starting retraining. The gate inside training will decide promotion.")
    result = subprocess.run([sys.executable, "-m", "src.train"])
    if result.returncode == 0:
        print("Retraining finished. Check MLflow for the new version and gate result.")
    else:
        print("Retraining failed. Read the training output above for the reason.")


if __name__ == "__main__":
    main()