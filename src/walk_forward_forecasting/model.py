import copy
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from walk_forward_forecasting.baselines import make_lags

class Config:
    kind: str = "lstm"
    win: int = 60
    hid: int = 32
    layers: int = 1
    lr: float = 1e-3
    bs: int = 128
    val_frac: float = 0.2
    patience: int = 5
    max_ep: int = 30
    seed: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("lstm", "gru"):
            raise ValueError("kind must be lstm or gru")
        if not 0 < self.val_frac < 1:
            raise ValueError("val_frac must be between 0 and 1")

Config = dataclass(Config)

class RNN(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        if cfg.kind == "lstm":
            self.rnn = nn.LSTM(1, cfg.hid, cfg.layers, batch_first=True)
        else:
            self.rnn = nn.GRU(1, cfg.hid, cfg.layers, batch_first=True)
        self.head = nn.Linear(cfg.hid, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)

def make_windows(z: np.ndarray, idx: np.ndarray, win: int) -> torch.Tensor:
    x = make_lags(z, idx, win)
    return torch.tensor(x, dtype=torch.float32).unsqueeze(-1)

def split_val(tr: np.ndarray, win: int, val_frac: float) -> tuple[np.ndarray, np.ndarray]:
    idx = tr[win:]
    n_val = int(len(idx) * val_frac)
    if n_val == 0:
        raise ValueError("not enough training days")
    return idx[:-n_val], idx[-n_val:]

def predict(model: RNN, x: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return model(x)

def train(cfg: Config, x: torch.Tensor, t: torch.Tensor, xv: torch.Tensor, tv: torch.Tensor) -> tuple[RNN, list[dict]]:
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    model = RNN(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    best = float("inf")
    best_w = None
    bad = 0
    hist: list[dict] = []
    for ep in range(1, cfg.max_ep + 1):
        model.train()
        total = 0.0
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), cfg.bs):
            b = perm[i:i + cfg.bs]
            loss = F.mse_loss(model(x[b]), t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        val = F.mse_loss(predict(model, xv), tv).item()
        hist.append({"ep": ep, "train": total / len(x), "val": val})
        if val < best:
            best = val
            best_w = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad == cfg.patience:
                break
    if best_w is None:
        raise ValueError("training diverged")
    model.load_state_dict(best_w)
    return model, hist

def make_nn_fc(cfg: Config, log: list[dict] | None = None):
    def nn_fc(y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
        fit, val = split_val(tr, cfg.win, cfg.val_frac)
        past = y[:val[0]]
        mu, sd = past.mean(), past.std()
        z = (y - mu) / sd
        t = torch.tensor(z, dtype=torch.float32)
        x, xv = make_windows(z, fit, cfg.win), make_windows(z, val, cfg.win)
        model, hist = train(cfg, x, t[fit], xv, t[val])
        if log is not None:
            best = min(hist, key=lambda h: h["val"])
            log.append({"model": cfg.kind, "seed": cfg.seed, "n_fit": len(fit), "n_val": len(val), "epochs": len(hist), "best_ep": best["ep"], "val": best["val"]})
        p = predict(model, make_windows(z, te, cfg.win)).numpy()
        return p * sd + mu
    return nn_fc
