from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

URL: str = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
START: str = "2000-01-03"
END: str = "2026-10-30"
N_FOLDS: int = 16
TEST_SIZE: int = 252

def load_data(path: Path, start: str = START, end: str = END) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=3)
    df = df.rename(columns={df.columns[0]: "date", "Mkt-RF": "mkt", "RF": "rf"})
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date"])
    df = df[(df["date"] >= start) & (df["date"] <= end)]
    df = df[["date", "mkt", "rf"]].reset_index(drop=True)
    check_data(df)
    return df

def check_data(df: pd.DataFrame) -> None:
    if len(df) == 0:
        raise ValueError("no rows")
    if df.isna().any().any():
        raise ValueError("missing values")
    if (df[["mkt", "rf"]] <= -99).any().any():
        raise ValueError("missing value codes")
    if not df["date"].is_monotonic_increasing or not df["date"].is_unique:
        raise ValueError("dates out of order or repeated")

def make_folds(n: int, n_folds: int = N_FOLDS, test_size: int = TEST_SIZE) -> list[tuple[np.ndarray, np.ndarray]]:
    tscv = TimeSeriesSplit(n_splits=n_folds, test_size=test_size)
    return list(tscv.split(np.zeros(n)))
