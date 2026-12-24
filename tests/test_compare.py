import numpy as np
import pytest
from scipy.stats import ttest_1samp
from walk_forward_forecasting.compare import dm_test, positions, trades, strat_returns, sharpe

def make_data(n=500, seed=0):
    g = np.random.default_rng(seed)
    y = g.normal(size=n)
    return y, y + g.normal(size=n) * 0.5, y + g.normal(size=n)

def test_dm_sign_and_symmetry():
    y, good, bad = make_data()
    dm, p = dm_test(y, good, bad)
    dm2, p2 = dm_test(y, bad, good)
    assert dm < 0
    assert p < 0.001
    assert dm2 == pytest.approx(-dm)
    assert p2 == pytest.approx(p)

def test_dm_matches_paired_t_test():
    y, a, b = make_data(50)
    dm, p = dm_test(y, a, b)
    res = ttest_1samp((y - a) ** 2 - (y - b) ** 2, 0)
    assert dm == pytest.approx(res.statistic)
    assert p == pytest.approx(res.pvalue)

def test_dm_false_alarm_rate():
    hits = 0
    for seed in range(1000):
        g = np.random.default_rng(seed)
        y = g.normal(size=200)
        _, p = dm_test(y, g.normal(size=200) * 0.3, g.normal(size=200) * 0.3)
        hits += p < 0.05
    assert 25 <= hits <= 75

def test_dm_same_forecast():
    y, a, _ = make_data()
    with pytest.raises(ValueError):
        dm_test(y, a, a)

def test_positions():
    assert positions(np.array([0.2, 0.0, -0.1])).tolist() == [1, -1, -1]

def test_trades():
    assert trades(np.array([1.0, 1.0, -1.0, 1.0])).tolist() == [1, 0, 2, 2]

def test_strat_returns():
    y = np.array([1.0, 2.0, -3.0])
    pos = np.array([1.0, 1.0, -1.0])
    assert strat_returns(y, pos).tolist() == [1, 2, 3]
    assert np.allclose(strat_returns(y, pos, 0.05), [0.95, 2.0, 2.9])

def test_sharpe():
    r = np.array([1.0, 2.0, 3.0])
    assert sharpe(r) == pytest.approx(2 * np.sqrt(252))
    assert sharpe(-r) == pytest.approx(-sharpe(r))
