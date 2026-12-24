# Walk-Forward Forecasting

Do neural networks beat simple baselines at forecasting the next day's stock market return, and would trading on their forecasts make money?

Daily stock returns are mostly noise, and a forecasting test can look good by accident if the model sees data from after the day it is predicting. This repository compares two recurrent neural networks (models that read data in order), an LSTM and a GRU, with six simple baselines on nearly 27 years of US market returns. It uses walk-forward validation: each model trains only on the past, forecasts each day of the following year, then retrains with that year included. Over 16 test years (2010 to 2026), the LSTM's squared error is 1.2% lower than that of ARIMA, a standard statistical forecasting model (p = 0.018). It is not significantly better than always guessing 0 (p = 0.16), and trading on it earns far less than buying and holding the market.

## Results

The LSTM has the lowest error of the eight forecasters, but buy and hold gives the best return for its risk. The table covers 4,032 test days, from 20 October 2010 to 30 October 2026. The LSTM and GRU rows are means over 3 training seeds.

| Forecaster | Squared error | Error vs. guessing 0 | Correct direction | Sharpe ratio | Sharpe after costs |
|---|---|---|---|---|---|
| guess 0 | 1.220 | n/a | n/a | n/a | n/a |
| average of past returns (buy and hold) | 1.218 | -0.13% | 54.2% | 0.77 | 0.76 |
| yesterday's return | 2.692 | +120.7% | 49.1% | -0.31 | -1.05 |
| 20-day moving average | 1.282 | +5.1% | 51.5% | 0.10 | -0.03 |
| ARIMA | 1.225 | +0.40% | 51.0% | 0.18 | -0.39 |
| ridge regression | 1.220 | +0.05% | 51.4% | 0.23 | -0.35 |
| GRU | 1.214 | -0.47% | 51.8% | 0.31 | -0.06 |
| **LSTM** | **1.210** | **-0.77%** | 51.4% | 0.44 | 0.06 |

- **Squared error** is the mean squared difference between the forecast and the actual return, in percent squared. Lower is better.
- **Correct direction** is the share of days on which the forecast had the right sign.
- **Sharpe ratio** is yearly return divided by its volatility, so higher means more return for the risk taken. The strategy holds the market when the forecast is positive and bets against it otherwise. Costs are 0.05% of each amount traded, so switching sides costs 0.10%.

The plot below shows the total return from trading each forecast with a fixed bet: buy and hold in grey, the LSTM in blue (light before costs, dark after) and ARIMA in orange. Buy and hold ends at +214%. The LSTM ends at +87% before costs and -23% after them, and ARIMA ends at -110% after costs. The LSTM lines use the average of the three seeds' forecasts, so they differ from the table (Sharpe ratio 0.31 before costs, -0.08 after).

![Total return above the risk-free rate from 2010 to 2026 for buy and hold, the LSTM before and after trading costs, and ARIMA after costs. Buy and hold rises to about 214%, while the LSTM after costs ends below zero and ARIMA falls furthest.](results/cum_returns.png)

- **The LSTM beats ARIMA, but not a guess of 0.** The LSTM's average forecast has lower error than ARIMA (p = 0.018), but its lead over guessing 0 could be chance (p = 0.16; below 0.05 is the usual bar). The GRU gives the same pattern (p = 0.021 and 0.22).
- **Trading costs remove almost all of the LSTM's profit.** It switches sides about 66 times a year, which cuts its Sharpe ratio from 0.44 to 0.06. Buy and hold almost never trades and keeps 0.76.
- **51% correct is not skill here.** The return was positive on 54.2% of test days, so always predicting a positive return is right more often than either network.
- **Much of the gain comes from one year.** The LSTM has lower error than guessing 0 in 14 of 16 test years, but about half of its total gain comes from the year containing the COVID crash, when returns and errors were largest ([percentage change in error by year](results/fold_errors.png)).

## Method

- **Data** (`data.py`): the daily US market return minus the risk-free rate (one-month Treasury bills), 3 January 2000 to 30 October 2026 (6,748 days), from the Kenneth R. French Data Library [1].
- **Validation** (`data.py`, `walk_forward.py`): 16 folds of 252 trading days (about a year each). The training period grows with each fold and always ends before the test year starts. A unit test changes future returns and checks that earlier forecasts stay the same.
- **Baselines** (`baselines.py`): the six in the table. ARIMA's order, (2, 0, 1), is chosen by AIC on the first training period only. Ridge regression uses the last 20 returns, with its penalty chosen by cross-validation inside the training period.
- **Networks** (`model.py`): one layer of 32 hidden units reads the last 60 returns and forecasts the next one (4,513 parameters for the LSTM, 3,393 for the GRU). Training uses Adam and stops early based on the latest 20% of the training days. A new network is trained for every fold and seed, 96 in total.
- **Comparison** (`compare.py`): the p-values come from a two-sided Diebold-Mariano test, which asks whether two forecasters' errors differ by more than chance. It uses the average of the three seeds' forecasts.

## Reproduce

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). Run from the repository root.

```
uv sync
uv run python scripts/get_data.py
uv run python scripts/run_baselines.py
uv run python scripts/run_nn.py
uv run python scripts/run_compare.py
uv run pytest
```

The first script downloads the data into `data/`, which is not in the repository because the source does not allow redistribution. The source updates its file over time, so a later download may give slightly different numbers. Summary tables and plots are saved in `results/`. Training all 96 networks takes about 8 minutes on a CPU.

## Layout

```
src/walk_forward_forecasting/   data, baselines, networks, walk-forward loop, comparison
scripts/                        download, baselines, network training, final comparison
tests/                          unit tests, including the check for future data
results/                        summary tables (CSV) and plots (PNG, PDF)
```

## Limitations

- One market, forecast only from its own past returns. The results may not carry over to single stocks, other countries or models with more inputs.
- The LSTM and GRU see 60 past days and ridge regression sees 20, so the comparison does not isolate the effect of the network itself.
- The three seeds vary training only. The LSTM's Sharpe ratio before costs ranges from 0.16 to 0.63 across them, so its trading results are uncertain.
- Eight significance tests were run. The LSTM's p = 0.018 against ARIMA would not pass a strict correction for that many tests (0.05 / 8 = 0.006).
- Trading costs leave out borrowing fees for betting against the market, so real results would likely be worse.

## References

[1] Kenneth R. French, [Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), "Fama/French 3 Factors [Daily]", Tuck School of Business at Dartmouth. October 2026 release (CRSP database 202610), downloaded 23 December 2026. Copyright 2026 Eugene F. Fama and Kenneth R. French.
