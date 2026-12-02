from sklearn.metrics import accuracy_score, roc_auc_score


def evaluate(model, X_test, y_test):
    """Return accuracy and ROC-AUC for a trained model."""
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
    }