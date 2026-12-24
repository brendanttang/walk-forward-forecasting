import numpy as np
import pytest
import torch
import torch.nn.functional as F
from walk_forward_forecasting.data import make_folds
from walk_forward_forecasting.model import Config, RNN, make_windows, split_val, predict, train, make_nn_fc

torch.set_num_threads(1)
KINDS = ["lstm", "gru"]

def tiny_cfg(kind="lstm", seed=0, max_ep=2):
    return Config(kind=kind, win=10, hid=8, bs=32, max_ep=max_ep, seed=seed)

def make_y(n=400, seed=0):
    return np.random.default_rng(seed).normal(size=n)

def make_ar(n=2000, phi=0.6, seed=0):
    e = np.random.default_rng(seed).normal(size=n)
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = phi * y[i - 1] + e[i]
    return y

def make_sets(cfg, y):
    fit, val = split_val(np.arange(len(y)), cfg.win, cfg.val_frac)
    t = torch.tensor(y, dtype=torch.float32)
    return make_windows(y, fit, cfg.win), t[fit], make_windows(y, val, cfg.win), t[val]

def test_config():
    cfg = Config()
    assert (cfg.win, cfg.hid, cfg.layers, cfg.bs, cfg.patience, cfg.max_ep) == (60, 32, 1, 128, 5, 30)
    for bad in [{"kind": "rnn"}, {"val_frac": 0}, {"val_frac": 1}]:
        with pytest.raises(ValueError):
            Config(**bad)

def test_windows():
    x = make_windows(np.arange(10.0), np.array([3, 4]), 3)
    assert x.shape == (2, 3, 1)
    assert x.dtype == torch.float32
    assert x[:, :, 0].tolist() == [[0, 1, 2], [1, 2, 3]]

def test_split_val():
    fit, val = split_val(np.arange(110), 10, 0.2)
    assert fit.tolist() == list(range(10, 90))
    assert val.tolist() == list(range(90, 110))
    with pytest.raises(ValueError):
        split_val(np.arange(12), 10, 0.2)

def test_model_shape_and_size():
    for kind, n in [("lstm", 4513), ("gru", 3393)]:
        model = RNN(Config(kind=kind))
        assert model(torch.zeros(5, 60, 1)).shape == (5,)
        assert sum(p.numel() for p in model.parameters()) == n

def test_best_weights_restored():
    cfg = Config(win=10, hid=8, bs=32, lr=0.03, max_ep=30, patience=3)
    x, t, xv, tv = make_sets(cfg, make_y())
    model, hist = train(cfg, x, t, xv, tv)
    vals = [h["val"] for h in hist]
    assert len(hist) < cfg.max_ep
    assert vals.index(min(vals)) == len(vals) - 1 - cfg.patience
    assert F.mse_loss(predict(model, xv), tv).item() == pytest.approx(min(vals), rel=1e-5)

def test_no_future_leak():
    y = make_y()
    tr, te = make_folds(len(y), 2, 50)[-1]
    y2 = y.copy()
    y2[te[20]:] += 100
    for kind in KINDS:
        fc = make_nn_fc(tiny_cfg(kind))
        a, b = fc(y, tr, te), fc(y2, tr, te)
        assert np.allclose(a[:21], b[:21])
        assert abs(a[21] - b[21]) > 1e-6

def test_scale_ignores_val_and_test():
    y = make_y()
    tr, te = make_folds(len(y), 2, 50)[-1]
    fit, val = split_val(tr, 10, 0.2)
    seen = []
    def spy(cfg, x, t, xv, tv):
        seen.append((x, t))
        return train(cfg, x, t, xv, tv)
    y2 = y.copy()
    y2[val[0]:] += 100
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("walk_forward_forecasting.model.train", spy)
        for s in [y, y2]:
            make_nn_fc(tiny_cfg())(s, tr, te)
    assert torch.equal(seen[0][0], seen[1][0])
    assert torch.equal(seen[0][1], seen[1][1])

def test_seeds():
    y = make_y()
    tr, te = make_folds(len(y), 2, 50)[-1]
    for kind in KINDS:
        a = make_nn_fc(tiny_cfg(kind, seed=1))(y, tr, te)
        b = make_nn_fc(tiny_cfg(kind, seed=1))(y, tr, te)
        c = make_nn_fc(tiny_cfg(kind, seed=2))(y, tr, te)
        assert np.array_equal(a, b)
        assert not np.allclose(a, c)

def test_learns_real_pattern():
    y = make_ar()
    tr, te = make_folds(len(y), 2, 500)[-1]
    zero = (y[te] ** 2).mean()
    for kind in KINDS:
        p = make_nn_fc(tiny_cfg(kind, max_ep=20))(y, tr, te)
        assert ((y[te] - p) ** 2).mean() < 0.8 * zero

def test_log():
    y = make_y()
    log = []
    tr, te = make_folds(len(y), 2, 50)[-1]
    make_nn_fc(tiny_cfg(), log)(y, tr, te)
    assert len(log) == 1
    assert 1 <= log[0]["best_ep"] <= log[0]["epochs"] <= 2
