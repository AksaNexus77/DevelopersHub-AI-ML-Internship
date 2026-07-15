"""
data_loader.py

Handles fetching historical stock data via the yfinance API.

Since sandboxed / CI environments often cannot reach external network
endpoints (including Yahoo Finance), this module transparently falls back
to a realistic synthetic OHLCV generator (Geometric Brownian Motion) so the
rest of the pipeline is always runnable and testable. When run in a normal
environment with internet access, real data from yfinance is used
automatically.

Author: DevelopersHub AI/ML Engineering Internship - Task 2
"""

import numpy as np
import pandas as pd
import yfinance as yf


def fetch_stock_data(
    ticker: str = "AAPL",
    period: str = "2y",
    interval: str = "1d",
) -> tuple[pd.DataFrame, bool]:
    """
    Fetch historical OHLCV data for a given ticker using yfinance.
    Falls back to a synthetic dataset if the network/API is unavailable.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol, e.g. "AAPL", "TSLA".
    period : str
        Lookback period accepted by yfinance (e.g. "1y", "2y", "5y").
    interval : str
        Data interval accepted by yfinance (e.g. "1d", "1h").

    Returns
    -------
    tuple[pd.DataFrame, bool]
        The OHLCV dataframe (columns: Open, High, Low, Close, Volume,
        indexed by Date) and a boolean flag `is_synthetic` indicating
        whether synthetic fallback data was used.
    """
    try:
        df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        if df is None or df.empty:
            raise ValueError("Empty dataframe returned by yfinance")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        print(f"Fetched {len(df)} rows of real data for {ticker} from Yahoo Finance.")
        return df, False
    except Exception as exc:
        print(f"[WARNING] Could not fetch live data from yfinance ({exc}).")
        print(f"Falling back to synthetic OHLCV data for {ticker}.")
        df = generate_synthetic_stock_data(ticker=ticker, n_days=504)
        return df, True


def generate_synthetic_stock_data(
    ticker: str = "AAPL",
    n_days: int = 504,
    start_price: float = 180.0,
    annual_drift: float = 0.10,
    annual_volatility: float = 0.28,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic daily OHLCV series using Geometric
    Brownian Motion for the closing price, with Open/High/Low/Volume
    derived to look like genuine market data.

    Parameters
    ----------
    ticker : str
        Ticker symbol, used only for a deterministic seed offset.
    n_days : int
        Number of trading days to simulate (~2 years of trading days).
    start_price : float
        Starting closing price.
    annual_drift : float
        Annualized expected return (drift).
    annual_volatility : float
        Annualized volatility.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Synthetic OHLCV dataframe indexed by business-day Date.
    """
    rng = np.random.default_rng(seed + sum(ord(c) for c in ticker))

    dt = 1 / 252
    drift = (annual_drift - 0.5 * annual_volatility ** 2) * dt
    shocks = rng.normal(loc=drift, scale=annual_volatility * np.sqrt(dt), size=n_days)
    log_returns = np.cumsum(shocks)
    close = start_price * np.exp(log_returns)

    # Derive Open as previous close plus small overnight gap
    overnight_gap = rng.normal(loc=0.0, scale=0.004, size=n_days)
    open_price = np.roll(close, 1)
    open_price[0] = start_price
    open_price = open_price * (1 + overnight_gap)

    # Derive intraday High/Low around max/min of open & close plus noise
    intraday_range = np.abs(rng.normal(loc=0.012, scale=0.006, size=n_days))
    high = np.maximum(open_price, close) * (1 + intraday_range)
    low = np.minimum(open_price, close) * (1 - intraday_range)

    # Synthetic volume: baseline plus noise, mildly correlated with |return|
    abs_returns = np.abs(shocks)
    base_volume = 55_000_000
    volume = base_volume * (1 + 8 * abs_returns) * (1 + rng.normal(0, 0.15, size=n_days))
    volume = np.clip(volume, 5_000_000, None).astype(int)

    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    n_days = len(dates)  # guard against any off-by-one from bdate_range edge cases

    df = pd.DataFrame(
        {
            "Open": open_price[:n_days],
            "High": high[:n_days],
            "Low": low[:n_days],
            "Close": close[:n_days],
            "Volume": volume[:n_days],
        },
        index=dates,
    )
    df.index.name = "Date"
    return df.round(2)


def save_dataset_locally(df: pd.DataFrame, path: str = "data/stock_data.csv") -> None:
    """Persist the OHLCV dataset to disk as a CSV file."""
    df.to_csv(path)


def inspect_dataset(df: pd.DataFrame, is_synthetic: bool) -> dict:
    """
    Print and return a standard set of inspection routines for the
    stock dataset.
    """
    print("=" * 70)
    print("DATA SOURCE")
    print("=" * 70)
    print("SYNTHETIC (offline fallback)" if is_synthetic else "LIVE (Yahoo Finance via yfinance)")

    print("\n" + "=" * 70)
    print("SHAPE")
    print("=" * 70)
    print(df.shape)

    print("\n" + "=" * 70)
    print("DATE RANGE")
    print("=" * 70)
    print(f"{df.index.min().date()} to {df.index.max().date()}")

    print("\n" + "=" * 70)
    print("HEAD")
    print("=" * 70)
    print(df.head())

    print("\n" + "=" * 70)
    print("DESCRIBE")
    print("=" * 70)
    print(df.describe())

    print("\n" + "=" * 70)
    print("MISSING VALUES")
    print("=" * 70)
    print(df.isnull().sum())

    return {
        "is_synthetic": is_synthetic,
        "shape": df.shape,
        "date_start": str(df.index.min().date()),
        "date_end": str(df.index.max().date()),
        "missing_values": int(df.isnull().sum().sum()),
    }
