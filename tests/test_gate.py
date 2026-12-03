from src.gate import passes_gate


def test_first_model_is_allowed():
    allowed, _ = passes_gate({"accuracy": 0.88, "roc_auc": 0.78}, None)
    assert allowed is True


def test_worse_model_is_blocked():
    new = {"accuracy": 0.88, "roc_auc": 0.70}
    live = {"accuracy": 0.88, "roc_auc": 0.78}
    allowed, _ = passes_gate(new, live)
    assert allowed is False


def test_low_accuracy_is_blocked():
    allowed, _ = passes_gate({"accuracy": 0.60, "roc_auc": 0.95}, None)
    assert allowed is False