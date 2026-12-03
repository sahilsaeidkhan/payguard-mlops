def passes_gate(new_metrics, live_metrics, min_accuracy=0.80):

    if new_metrics["accuracy"] < min_accuracy:
        return False, "accuracy below the floor"

    if live_metrics is None:
        return True, "no live model yet"

    if new_metrics["roc_auc"] < live_metrics["roc_auc"]:
        return False, "roc_auc worse than the live model"

    return True, "matches or beats the live model"