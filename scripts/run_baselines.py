import time
from pathlib import Path
import numpy as np
import pandas as pd
from walk_forward_forecasting.baselines import zero_fc, mean_fc, last_fc, ma_fc, ridge_fc, pick_order, make_arima_fc
from walk_forward_forecasting.data import load_data, make_folds
from walk_forward_forecasting.walk_forward import walk_forward, score, score_folds

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

def main():
    df = load_data(DATA_DIR / "ff_daily.zip")
    y = df["mkt"].to_numpy()
    folds = make_folds(len(y))
    te = np.concatenate([f[1] for f in folds])
    fold = np.repeat(np.arange(len(folds)), len(folds[0][1]))
    dates = df["date"].iloc[te]
    print(f"{len(folds)} folds, {len(te)} test days, {dates.iloc[0].date()} to {dates.iloc[-1].date()}")
    order = pick_order(y[folds[0][0]])
    print(f"arima order {order}")
    fcs = {"zero": zero_fc, "mean": mean_fc, "last": last_fc, "ma20": ma_fc, "arima": make_arima_fc(order), "ridge": ridge_fc}
    preds = {}
    for name, fc in fcs.items():
        t0 = time.time()
        preds[name] = walk_forward(y, folds, fc)
        print(f"{name}: {time.time() - t0:.1f}s")
    table = score(y[te], preds)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "baselines.csv", index=False)
    score_folds(y[te], preds, fold).to_csv(RESULTS_DIR / "baselines_folds.csv", index=False)
    out = pd.DataFrame({"date": dates.to_numpy(), "fold": fold, "y": y[te], **preds})
    out.to_csv(DATA_DIR / "preds_baselines.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(f"up days: {(y[te] > 0).mean():.4f}")

if __name__ == "__main__":
    main()
