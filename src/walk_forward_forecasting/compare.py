import math
import numpy as np
from scipy.stats import t as t_dist

DAYS: int = 252
COST: float = 0.05

def dm_test(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = (y - a) ** 2 - (y - b) ** 2
    n = len(d)
    var = ((d - d.mean()) ** 2).mean()
    if var == 0:
        raise ValueError("the two forecasts have the same errors")
    dm = d.mean() / math.sqrt(var / n)
    dm = dm * math.sqrt((n - 1) / n)
    p = 2 * t_dist.sf(abs(dm), df=n - 1)
    return float(dm), float(p)

def positions(p: np.ndarray) -> np.ndarray:
    return np.where(p > 0, 1.0, -1.0)

def trades(pos: np.ndarray) -> np.ndarray:
    return np.abs(np.diff(pos, prepend=0.0))

def strat_returns(y: np.ndarray, pos: np.ndarray, cost: float = 0.0) -> np.ndarray:
    return pos * y - cost * trades(pos)

def sharpe(r: np.ndarray) -> float:
    return float(r.mean() / r.std(ddof=1) * math.sqrt(DAYS))
