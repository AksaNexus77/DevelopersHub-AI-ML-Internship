"""
main.py

Entry point that runs the full stock price prediction pipeline:
fetch -> inspect -> engineer features -> split -> train -> evaluate ->
visualize -> report.

Usage:
    python -m src.main [--ticker AAPL] [--period 2y]

Author: DevelopersHub AI/ML Engineering Internship - Task 2
"""

import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import fetch_stock_data, save_dataset_locally, inspect_dataset
from src.features import build_features, time_series_train_test_split, FEATURE_COLUMNS
from src.models import run_model_comparison, get_feature_importance
from src.visualization import (
    plot_price_history, plot_volume, plot_actual_vs_predicted,
    plot_residuals, plot_feature_importance, plot_correlation_heatmap,
)
from src.analysis import generate_report


def parse_args():
    parser = argparse.ArgumentParser(description="Short-term stock price prediction pipeline")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Stock ticker symbol")
    parser.add_argument("--period", type=str, default="2y", help="yfinance lookback period")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ticker = args.ticker
    print(f"Fetching data for {ticker}...")
    df, is_synthetic = fetch_stock_data(ticker=ticker, period=args.period)

    save_dataset_locally(df, path="data/stock_data.csv")

    print("\nRunning dataset inspection...\n")
    inspection = inspect_dataset(df, is_synthetic)

    print("\nGenerating price/volume visualizations...\n")
    plot_price_history(df, ticker, output_dir="outputs/figures")
    plot_volume(df, ticker, output_dir="outputs/figures")

    print("\nEngineering features...\n")
    data = build_features(df)
    print(f"Feature-engineered dataset shape: {data.shape}")

    print("\nSplitting chronologically into train/test (80/20)...\n")
    X_train, X_test, y_train, y_test, test_dates = time_series_train_test_split(data)
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    plot_correlation_heatmap(data, FEATURE_COLUMNS, output_dir="outputs/figures")

    print("\nTraining and evaluating models...\n")
    results = run_model_comparison(X_train, X_test, y_train, y_test)

    predictions = {
        "Linear Regression": results["linear_regression"]["predictions"],
        "Random Forest": results["random_forest"]["predictions"],
    }
    plot_actual_vs_predicted(test_dates, y_test, predictions, ticker, output_dir="outputs/figures")
    plot_residuals(test_dates, y_test, predictions, output_dir="outputs/figures")

    importance = get_feature_importance(results["random_forest"]["model"], FEATURE_COLUMNS)
    plot_feature_importance(importance, output_dir="outputs/figures")

    print("\nGenerating insights report...\n")
    generate_report(ticker, inspection, results, importance, output_path="outputs/report/insights.md")

    print("\nPipeline complete. See outputs/figures/ and outputs/report/insights.md")


if __name__ == "__main__":
    main()
