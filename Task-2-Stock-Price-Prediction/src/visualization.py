"""
visualization.py

Generates and saves all visualizations for the stock price prediction task.

Author: DevelopersHub AI/ML Engineering Internship - Task 2
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
FIGURE_DPI = 150


def _save(fig, filename: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_price_history(df: pd.DataFrame, ticker: str, output_dir: str) -> None:
    """Plot the full historical closing price series."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df.index, df["Close"], color="#1f77b4", linewidth=1.3)
    ax.set_title(f"{ticker} — Historical Closing Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price (USD)")
    fig.autofmt_xdate()
    _save(fig, "01_price_history.png", output_dir)


def plot_volume(df: pd.DataFrame, ticker: str, output_dir: str) -> None:
    """Plot the trading volume series."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(df.index, df["Volume"], color="#7f7f7f", width=1.0)
    ax.set_title(f"{ticker} — Trading Volume")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volume")
    fig.autofmt_xdate()
    _save(fig, "02_volume.png", output_dir)


def plot_actual_vs_predicted(
    test_dates, y_test, predictions: dict, ticker: str, output_dir: str
) -> None:
    """
    Plot actual vs predicted closing prices for one or more models.

    Parameters
    ----------
    test_dates : array-like
        Dates corresponding to the test set.
    y_test : array-like
        Actual closing prices.
    predictions : dict
        Mapping of model display name -> predicted values array.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(test_dates, y_test.values, label="Actual Close", color="black", linewidth=2)
    colors = ["#d62728", "#2ca02c", "#ff7f0e"]
    for i, (name, preds) in enumerate(predictions.items()):
        ax.plot(test_dates, preds, label=f"Predicted ({name})", linestyle="--", color=colors[i % len(colors)])
    ax.set_title(f"{ticker} — Actual vs Predicted Next-Day Close")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price (USD)")
    ax.legend()
    fig.autofmt_xdate()
    _save(fig, "03_actual_vs_predicted.png", output_dir)


def plot_residuals(test_dates, y_test, predictions: dict, output_dir: str) -> None:
    """Plot prediction residuals (actual - predicted) over time for each model."""
    fig, axes = plt.subplots(len(predictions), 1, figsize=(12, 4 * len(predictions)), sharex=True)
    if len(predictions) == 1:
        axes = [axes]
    for ax, (name, preds) in zip(axes, predictions.items()):
        residuals = y_test.values - preds
        ax.scatter(test_dates, residuals, alpha=0.6, s=20)
        ax.axhline(0, color="red", linestyle="--", linewidth=1)
        ax.set_title(f"Residuals — {name}")
        ax.set_ylabel("Actual - Predicted (USD)")
    axes[-1].set_xlabel("Date")
    fig.autofmt_xdate()
    _save(fig, "04_residuals.png", output_dir)


def plot_feature_importance(importance: pd.Series, output_dir: str) -> None:
    """Plot Random Forest feature importances as a horizontal bar chart."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=importance.values, y=importance.index, hue=importance.index, legend=False, ax=ax, palette="viridis")
    ax.set_title("Random Forest — Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    _save(fig, "05_feature_importance.png", output_dir)


def plot_correlation_heatmap(data: pd.DataFrame, feature_columns: list[str], output_dir: str) -> None:
    """Heatmap of correlations between engineered features and the target."""
    cols = feature_columns + ["Target_Close"]
    corr = data[cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True, ax=ax)
    ax.set_title("Feature Correlation Matrix")
    _save(fig, "06_correlation_heatmap.png", output_dir)
