import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from walk_forward_forecasting.data import load_data, make_folds
from walk_forward_forecasting.model import Config, make_nn_fc
from walk_forward_forecasting.walk_forward import walk_forward, score, score_folds

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    y = load_data(DATA_DIR / "ff_daily.zip")["mkt"].to_numpy()
    folds = make_folds(len(y))
    if args.quick:
        t0 = time.time()
        walk_forward(y, folds[-1:], make_nn_fc(Config()))
        print(f"quick check ok: last fold, lstm, seed 0, {time.time() - t0:.1f}s, nothing saved")
        return
    base = pd.read_csv(DATA_DIR / "preds_baselines.csv")
    te = np.concatenate([f[1] for f in folds])
    if not np.allclose(base["y"], y[te]):
        raise ValueError("preds_baselines.csv is out of date, run run_baselines.py again")
    fold = base["fold"].to_numpy()
    preds = {}
    log = []
    for kind in ["lstm", "gru"]:
        runs = []
        for seed in args.seeds:
            t0 = time.time()
            p = walk_forward(y, folds, make_nn_fc(Config(kind=kind, seed=seed), log))
            runs.append(p)
            preds[f"{kind}_{seed}"] = p
            print(f"{kind} seed {seed}: {time.time() - t0:.1f}s", flush=True)
        preds[f"{kind}_avg"] = np.mean(runs, axis=0)
    out = pd.DataFrame({"date": base["date"], "fold": fold, "y": y[te], **preds})
    out.to_csv(DATA_DIR / "preds_nn.csv", index=False)
    both = {"zero": base["zero"].to_numpy(), "arima": base["arima"].to_numpy(), **preds}
    table = score(y[te], both)
    table["cut_zero"] = 1 - table["mse"] / table["mse"].iloc[0]
    table.to_csv(RESULTS_DIR / "nn.csv", index=False)
    score_folds(y[te], both, fold).to_csv(RESULTS_DIR / "nn_folds.csv", index=False)
    logs = pd.DataFrame(log)
    logs.insert(2, "fold", logs.groupby(["model", "seed"]).cumcount())
    logs.to_csv(RESULTS_DIR / "nn_train.csv", index=False)
    print(table.round(4).to_string(index=False))
    for kind in ["lstm", "gru"]:
        rows = table[table["model"].isin([f"{kind}_{s}" for s in args.seeds])]
        eps = logs[logs["model"] == kind]["best_ep"]
        print(f"{kind}: mse {rows['mse'].mean():.4f} +- {rows['mse'].std():.4f}, dir_acc {rows['dir_acc'].mean():.4f} +- {rows['dir_acc'].std():.4f}, median best epoch {eps.median():.0f}")

if __name__ == "__main__":
    main()
