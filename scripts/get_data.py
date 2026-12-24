from pathlib import Path
from urllib.request import urlretrieve
from walk_forward_forecasting.data import URL, load_data

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "ff_daily.zip"
    urlretrieve(URL, path)
    df = load_data(path)
    print(f"{len(df)} days, {df['date'].iloc[0].date()} to {df['date'].iloc[-1].date()}")
    print(f"mkt mean {df['mkt'].mean():.4f}, std {df['mkt'].std():.4f} (percent per day)")

if __name__ == "__main__":
    main()
