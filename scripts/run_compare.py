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
BLUE, LIGHT, ORANGE, GRAY = "#2a78d6", "#8fbdf0", "#eb6834", "#52514e"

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
    pos_ar = positions(df["arima"].to_numpy())
    lines = [("Buy and hold", y, GRAY), ("LSTM, before costs", strat_returns(y, pos), LIGHT), ("LSTM, after costs", strat_returns(y, pos, COST), BLUE), ("ARIMA, after costs", strat_returns(y, pos_ar, COST), ORANGE)]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(0, color="black", linewidth=0.8)
    for name, r, color in lines:
        cum = r.cumsum()
        ax.plot(d, cum, color=color, linewidth=1.3)
        ax.plot(d.iloc[-1], cum[-1], "o", color=color, markersize=6, clip_on=False)
        ax.annotate(f"{name}\n{cum[-1]:+.0f}%", (d.iloc[-1], cum[-1]), xytext=(9, 0), textcoords="offset points", va="center")
    ax.set_xlim(d.iloc[0], d.iloc[-1])
    ax.set_ylabel("total return above the risk-free rate (%)")
    ax.set_title("Buying and holding beat trading on the forecasts", loc="left")
    clean(ax)
    save_fig(fig, "cum_returns")

def plot_folds(df):
    folds = sorted(df["fold"].unique())
    x = np.arange(len(folds))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    wins = 0
    for j, (c, name, color) in enumerate([("lstm_avg", "LSTM", BLUE), ("arima", "ARIMA", ORANGE)]):
        cuts = []
        for k in folds:
            f = df[df["fold"] == k]
            cuts.append(100 * (1 - mse(f["y"], f[c]) / mse(f["y"], f["zero"])))
        ax.bar(x + (j - 0.5) * 0.4, cuts, width=0.36, color=color, label=name)
        if c == "lstm_avg":
            wins = sum(cut > 0 for cut in cuts)
    labels = [d[:4] for d in df.groupby("fold")["date"].min()]
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_xlabel("test year, starting in October")
    ax.set_ylabel("error reduction vs. guessing 0 (%)")
    ax.set_title(f"The LSTM had lower error than guessing 0 in {wins} of {len(folds)} test years", loc="left")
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
