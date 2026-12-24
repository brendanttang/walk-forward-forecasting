from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from walk_forward_forecasting.compare import COST, DAYS, dm_test, positions, trades, strat_returns, sharpe
from walk_forward_forecasting.walk_forward import mse, dir_acc

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
BASES = ["zero", "mean", "last", "ma20", "arima", "ridge"]
KINDS = ["lstm", "gru"]
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#52514e"

def load_preds():
    a = pd.read_csv(DATA_DIR / "preds_baselines.csv")
    b = pd.read_csv(DATA_DIR / "preds_nn.csv")
    if "mean" not in a.columns:
        raise ValueError("run run_baselines.py again, the mean baseline is missing")
    if not a["date"].equals(b["date"]) or not np.allclose(a["y"], b["y"]):
        raise ValueError("the two prediction files cover different days")
    return a.merge(b.drop(columns=["fold", "y"]), on="date")

def make_table(df, cols):
    y = df["y"].to_numpy()
    rows = []
    for c in cols:
        p = df[c].to_numpy()
        row = {"model": c, "mse": mse(y, p), "cut_arima": 1 - mse(y, p) / mse(y, df["arima"]), "cut_zero": 1 - mse(y, p) / mse(y, df["zero"]), "dir_acc": dir_acc(y, p)}
        if c != "zero":
            pos = positions(p)
            row["sharpe"] = sharpe(strat_returns(y, pos))
            row["sharpe_cost"] = sharpe(strat_returns(y, pos, COST))
            row["flips_yr"] = trades(pos).sum() / 2 / (len(y) / DAYS)
        rows.append(row)
    return pd.DataFrame(rows)

def make_dm(df):
    y = df["y"].to_numpy()
    rows = []
    for kind in KINDS:
        for b in ["arima", "zero", "mean", "ridge"]:
            dm, p = dm_test(y, df[f"{kind}_avg"].to_numpy(), df[b].to_numpy())
            rows.append({"model": f"{kind}_avg", "base": b, "dm": dm, "p": p})
    return pd.DataFrame(rows)

def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{name}.png", dpi=150)
    fig.savefig(RESULTS_DIR / f"{name}.pdf")
    plt.close(fig)

def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

def plot_cum(df):
    y = df["y"].to_numpy()
    d = pd.to_datetime(df["date"])
    pos = positions(df["lstm_avg"].to_numpy())
    fig, ax = plt.subplots(figsize=(9, 5))
    lines = [("buy and hold", y, GRAY, "-"), ("LSTM average, no costs", strat_returns(y, pos), BLUE, "--"), ("LSTM average, after costs", strat_returns(y, pos, COST), BLUE, "-"), ("ARIMA, after costs", strat_returns(y, positions(df["arima"].to_numpy()), COST), ORANGE, "-")]
    for name, r, color, style in lines:
        ax.plot(d, r.cumsum(), color=color, linestyle=style, linewidth=1.6, label=name)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("total excess return (sum of daily %, fixed bet)")
    ax.set_title("Trading the forecasts against buying and holding")
    ax.legend(loc="upper left", frameon=False)
    clean(ax)
    save_fig(fig, "cum_returns")

def plot_folds(df):
    folds = sorted(df["fold"].unique())
    x = np.arange(len(folds))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for j, (c, name, color) in enumerate([("lstm_avg", "LSTM average", BLUE), ("arima", "ARIMA", ORANGE)]):
        cuts = []
        for k in folds:
            f = df[df["fold"] == k]
            cuts.append(100 * (1 - mse(f["y"], f[c]) / mse(f["y"], f["zero"])))
        ax.bar(x + (j - 0.5) * 0.4, cuts, width=0.36, color=color, label=name)
    labels = [d[:7] for d in df.groupby("fold")["date"].min()]
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_xlabel("first month of each test year")
    ax.set_ylabel("error cut against guessing 0 (%)")
    ax.set_title("Error in each walk-forward year, above 0 is better")
    ax.legend(loc="lower right", frameon=False)
    clean(ax)
    save_fig(fig, "fold_errors")

def main():
    df = load_preds()
    y = df["y"].to_numpy()
    runs = [c for c in df.columns if c.startswith(("lstm", "gru"))]
    table = make_table(df, BASES + runs)
    dm = make_dm(df)
    hold = sharpe(y)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "final.csv", index=False)
    dm.to_csv(RESULTS_DIR / "dm.csv", index=False)
    plot_cum(df)
    plot_folds(df)
    print(table.round(4).to_string(index=False))
    print(dm.round(4).to_string(index=False))
    print(f"buy and hold sharpe {hold:.2f}")
    for kind in KINDS:
        t = table[table["model"].isin([c for c in runs if c.startswith(kind) and not c.endswith("avg")])]
        print(f"{kind} mean of {len(t)} seeds: mse cut vs arima {100 * t['cut_arima'].mean():.2f}%, sharpe {t['sharpe'].mean():.2f} +- {t['sharpe'].std():.2f}, after costs {t['sharpe_cost'].mean():.2f} +- {t['sharpe_cost'].std():.2f}")

if __name__ == "__main__":
    main()
