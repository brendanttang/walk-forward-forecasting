import numpy as np
import pandas as pd

def walk_forward(y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]], fc) -> np.ndarray:
    preds = []
    for tr, te in folds:
        seen = y[:te[-1] + 1]
        p = fc(seen, tr, te)
        if len(p) != len(te) or not np.isfinite(p).all():
            raise ValueError("bad forecast")
        preds.append(p)
    return np.concatenate(preds)

def mse(y: np.ndarray, p: np.ndarray) -> float:
    return float(((y - p) ** 2).mean())

def dir_acc(y: np.ndarray, p: np.ndarray) -> float:
    if (p == 0).all():
        return float("nan")
    return float(((p > 0) == (y > 0)).mean())

def score(y: np.ndarray, preds: dict[str, np.ndarray], base: str = "arima") -> pd.DataFrame:
    base_mse = mse(y, preds[base])
    rows = []
    for name, p in preds.items():
        m = mse(y, p)
        rows.append({"model": name, "mse": m, "mse_cut": 1 - m / base_mse, "dir_acc": dir_acc(y, p)})
    return pd.DataFrame(rows)

def score_folds(y: np.ndarray, preds: dict[str, np.ndarray], fold: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in np.unique(fold):
        i = fold == k
        for name, p in preds.items():
            rows.append({"fold": int(k), "model": name, "mse": mse(y[i], p[i]), "dir_acc": dir_acc(y[i], p[i])})
    return pd.DataFrame(rows)
