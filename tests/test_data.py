from src.data import make_data


def test_data_shape_and_labels():
    data = make_data(n_rows=100, seed=42)
    assert len(data) == 100
    assert set(data["risky"].unique()) <= {0, 1}