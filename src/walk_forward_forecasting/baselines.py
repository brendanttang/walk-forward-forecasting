import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.arima.model import ARIMA

MA_N: int = 20
LAGS: int = 20
ALPHAS: np.ndarray = np.logspace(-2, 5, 8)

def zero_fc(y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    return np.zeros(len(te))

def mean_fc(y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    return np.full(len(te), y[tr].mean())

def last_fc(y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    return y[te - 1]

def ma_fc(y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    preds = []
    for t in te:
        preds.append(y[t - MA_N:t].mean())
    return np.array(preds)

def pick_order(y_tr: np.ndarray, max_p: int = 2, max_q: int = 2) -> tuple[int, int, int]:
    best_aic = float("inf")
    best = (0, 0, 0)
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            aic = ARIMA(y_tr, order=(p, 0, q)).fit().aic
            if aic < best_aic:
                best_aic = aic
                best = (p, 0, q)
    return best

def make_arima_fc(order: tuple[int, int, int]):
    def arima_fc(y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
        res = ARIMA(y[tr], order=order).fit()
        res = res.append(y[te], refit=False)
        return res.predict(start=te[0], end=te[-1])
    return arima_fc

def make_lags(y: np.ndarray, idx: np.ndarray, lags: int = LAGS) -> np.ndarray:
    rows = []
    for t in idx:
        rows.append(y[t - lags:t])
    return np.array(rows)

def ridge_fc(y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    tr = tr[LAGS:]
    model = RidgeCV(alphas=ALPHAS, cv=TimeSeriesSplit(n_splits=5))
    model.fit(make_lags(y, tr), y[tr])
    return model.predict(make_lags(y, te))
