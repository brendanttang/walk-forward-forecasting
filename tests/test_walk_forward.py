import math
import numpy as np
import pytest
from walk_forward_forecasting.baselines import last_fc
from walk_forward_forecasting.data import make_folds
from walk_forward_forecasting.walk_forward import walk_forward, mse, dir_acc, score, score_folds

def test_walk_forward_order():
    y = np.arange(100.0)
    folds = make_folds(100, 4, 10)
    assert walk_forward(y, folds, last_fc).tolist() == list(range(59, 99))

def test_walk_forward_hides_later_folds():
    sizes = []
    def spy(y, tr, te):
        sizes.append((len(y), te[-1] + 1))
        return np.zeros(len(te))
    walk_forward(np.arange(100.0), make_folds(100, 4, 10), spy)
    assert len(sizes) == 4
    assert all(a == b for a, b in sizes)

def test_walk_forward_bad_forecast():
    folds = make_folds(100, 4, 10)
    for bad in [np.zeros(3), np.full(10, np.nan)]:
        with pytest.raises(ValueError):
            walk_forward(np.arange(100.0), folds, lambda y, tr, te: bad)

def test_metrics():
    y = np.array([1.0, -1.0, 2.0, -2.0])
    p = np.array([1.0, 1.0, 1.0, -1.0])
    assert mse(y, p) == pytest.approx(1.5)
    assert dir_acc(y, p) == 0.75
    assert math.isnan(dir_acc(y, np.zeros(4)))

def test_score():
    y = np.array([1.0, -1.0])
    df = score(y, {"arima": np.zeros(2), "good": y * 0.5}).set_index("model")
    assert df.loc["arima", "mse_cut"] == 0
    assert df.loc["good", "mse_cut"] == pytest.approx(0.75)

def test_score_folds():
    y = np.array([1.0, 1.0, 2.0, 2.0])
    df = score_folds(y, {"zero": np.zeros(4)}, np.array([0, 0, 1, 1]))
    assert df["mse"].tolist() == [1.0, 4.0]
