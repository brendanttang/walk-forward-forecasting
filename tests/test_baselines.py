import numpy as np
import pytest
from walk_forward_forecasting.baselines import zero_fc, mean_fc, last_fc, ma_fc, ridge_fc, make_arima_fc, make_lags, pick_order
from walk_forward_forecasting.data import make_folds

def make_y(n=400, seed=0):
    return np.random.default_rng(seed).normal(size=n)

def make_ar(n=2000, phi=0.6, seed=0):
    e = np.random.default_rng(seed).normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + e[t]
    return y

FCS = [zero_fc, mean_fc, last_fc, ma_fc, ridge_fc, make_arima_fc((1, 0, 1))]

def test_zero_last_ma():
    y = np.arange(100.0)
    tr, te = np.arange(90), np.arange(90, 100)
    assert (zero_fc(y, tr, te) == 0).all()
    assert (mean_fc(y, tr, te) == np.arange(90).mean()).all()
    assert last_fc(y, tr, te).tolist() == list(range(89, 99))
    assert ma_fc(y, tr, te)[0] == pytest.approx(np.arange(70, 90).mean())

def test_make_lags():
    x = make_lags(np.arange(10.0), np.array([3, 4]), lags=3)
    assert x.tolist() == [[0, 1, 2], [1, 2, 3]]

def test_no_future_leak():
    y = make_y()
    tr, te = make_folds(len(y), 2, 50)[-1]
    cut = te[20]
    y2 = y.copy()
    y2[cut:] += 100
    for fc in FCS:
        a = fc(y, tr, te)
        b = fc(y2, tr, te)
        assert np.allclose(a[:21], b[:21])

def test_uses_new_days():
    y = make_y()
    tr, te = make_folds(len(y), 2, 50)[-1]
    y2 = y.copy()
    y2[te[20]] += 100
    for fc in FCS[2:]:
        assert abs(fc(y, tr, te)[21] - fc(y2, tr, te)[21]) > 1e-9

def test_arima_matches_ar1_by_hand():
    y = make_ar()
    tr, te = make_folds(len(y), 2, 100)[-1]
    p = make_arima_fc((1, 0, 0))(y, tr, te)
    slope, icpt = np.polyfit(y[tr][:-1], y[tr][1:], 1)
    assert np.allclose(p, icpt + slope * y[te - 1], atol=0.02)

def test_models_beat_zero_on_ar1():
    y = make_ar()
    tr, te = make_folds(len(y), 2, 500)[-1]
    zero = (y[te] ** 2).mean()
    for fc in [ridge_fc, make_arima_fc((1, 0, 0))]:
        assert ((y[te] - fc(y, tr, te)) ** 2).mean() < 0.8 * zero

def test_pick_order():
    p, d, q = pick_order(make_ar(1000))
    assert d == 0
    assert p >= 1
