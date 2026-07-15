"""
main.py

Entry point that runs the full Heart Disease prediction pipeline:
fetch -> inspect -> clean -> EDA visuals -> split/scale -> train ->
evaluate -> visualize -> report.

Usage:
    python -m src.main

Author: DevelopersHub AI/ML Engineering Internship - Task 3
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import fetch_heart_disease_data, save_dataset_locally, inspect_dataset
from src.preprocessing import clean_dataset, split_and_scale, FEATURE_COLUMNS
from src.models import (
    run_model_comparison, get_logistic_regression_importance, get_decision_tree_importance,
)
from src.visualization import (
    plot_target_distribution, plot_age_distribution, plot_correlation_heatmap,
    plot_boxplots_by_target, plot_chest_pain_vs_target, plot_confusion_matrices,
    plot_roc_curves, plot_feature_importance,
)
from src.analysis import generate_report


def main() -> None:
    print("Fetching Heart Disease dataset...")
    df, is_synthetic = fetch_heart_disease_data()

    save_dataset_locally(df, path="data/heart.csv")

    print("\nRunning dataset inspection...\n")
    inspection = inspect_dataset(df, is_synthetic)

    print("\nCleaning dataset (duplicates, missing values)...\n")
    df_clean = clean_dataset(df)
    print(f"Shape after cleaning: {df_clean.shape}")

    print("\nGenerating EDA visualizations...\n")
    plot_target_distribution(df_clean, output_dir="outputs/figures")
    plot_age_distribution(df_clean, output_dir="outputs/figures")
    plot_correlation_heatmap(df_clean, output_dir="outputs/figures")
    plot_boxplots_by_target(df_clean, output_dir="outputs/figures")
    plot_chest_pain_vs_target(df_clean, output_dir="outputs/figures")

    print("\nSplitting (stratified 80/20) and scaling features...\n")
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, X_train, X_test = split_and_scale(df_clean)
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    print("\nTraining and evaluating models...\n")
    results = run_model_comparison(X_train_scaled, X_test_scaled, X_train, X_test, y_train, y_test)

    print("\nGenerating evaluation visualizations...\n")
    plot_confusion_matrices(results, output_dir="outputs/figures")
    plot_roc_curves(y_test, results, output_dir="outputs/figures")

    lr_importance = get_logistic_regression_importance(results["logistic_regression"]["model"], FEATURE_COLUMNS)
    dt_importance = get_decision_tree_importance(results["decision_tree"]["model"], FEATURE_COLUMNS)
    plot_feature_importance(lr_importance, "Logistic Regression", "08_lr_feature_importance.png", output_dir="outputs/figures")
    plot_feature_importance(dt_importance, "Decision Tree", "09_dt_feature_importance.png", output_dir="outputs/figures")

    print("\nGenerating insights report...\n")
    generate_report(inspection, results, lr_importance, dt_importance, output_path="outputs/report/insights.md")

    print("\nPipeline complete. See outputs/figures/ and outputs/report/insights.md")


if __name__ == "__main__":
    main()
