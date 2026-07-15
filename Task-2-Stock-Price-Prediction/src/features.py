"""
features.py

Feature engineering and time-aware train/test splitting for the
next-day closing-price prediction task.

Author: DevelopersHub AI/ML Engineering Internship - Task 2
"""

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the feature set used to predict the next day's closing price.

    Base features (as required by the task): Open, High, Low, Volume.
    A few standard technical-indicator features are added since they
    are cheap to compute from the same OHLCV columns and materially
    improve short-term price prediction without introducing lookahead
    bias (all are computed strictly from past/current-day data).

    Target: `Target_Close` = next trading day's Close price (shifted -1).

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV dataframe indexed by Date.

    Returns
    -------
    pd.DataFrame
        Feature-engineered dataframe with the target column, NaNs from
        rolling windows and the shift dropped.
    """
    data = df.copy()

    # Core required features
    data["Open"] = data["Open"]
    data["High"] = data["High"]
    data["Low"] = data["Low"]
    data["Volume"] = data["Volume"]

    # Extra engineered features (still only using info available "today")
    data["Daily_Return"] = data["Close"].pct_change()
    data["HL_Spread"] = data["High"] - data["Low"]
    data["OC_Spread"] = data["Close"] - data["Open"]
    data["MA_5"] = data["Close"].rolling(window=5).mean()
    data["MA_10"] = data["Close"].rolling(window=10).mean()
    data["Volatility_5"] = data["Close"].rolling(window=5).std()

    # Target: next day's close
    data["Target_Close"] = data["Close"].shift(-1)

    data = data.dropna()
    return data


FEATURE_COLUMNS = [
    "Open", "High", "Low", "Volume",
    "Daily_Return", "HL_Spread", "OC_Spread",
    "MA_5", "MA_10", "Volatility_5",
]
TARGET_COLUMN = "Target_Close"


def time_series_train_test_split(
    data: pd.DataFrame,
    test_size: float = 0.2,
    feature_columns: list[str] = None,
    target_column: str = TARGET_COLUMN,
):
    """
    Perform a chronological (non-shuffled) train/test split, which is
    the only valid way to split time series data — a random split would
    leak future information into the training set.

    Parameters
    ----------
    data : pd.DataFrame
        Feature-engineered dataframe (output of build_features).
    test_size : float
        Fraction of the most recent rows to hold out for testing.
    feature_columns : list[str]
        Columns to use as model inputs.
    target_column : str
        Column to use as the prediction target.

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test, test_dates
    """
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS

    split_idx = int(len(data) * (1 - test_size))

    X = data[feature_columns]
    y = data[target_column]

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    test_dates = data.index[split_idx:]

    return X_train, X_test, y_train, y_test, test_dates
