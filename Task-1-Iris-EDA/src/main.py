"""
main.py

Entry point that runs the full Iris EDA pipeline:
load -> inspect -> visualize -> analyze -> report.

Usage:
    python -m src.main

Author: DevelopersHub AI/ML Engineering Internship - Task 1
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_iris_dataset, save_dataset_locally, inspect_dataset
from src.visualization import generate_all_visualizations
from src.analysis import generate_report


def main() -> None:
    """Run the complete Iris dataset EDA pipeline end-to-end."""
    print("Loading Iris dataset...")
    df = load_iris_dataset()

    print("Saving raw dataset to data/iris.csv...")
    save_dataset_locally(df, path="data/iris.csv")

    print("\nRunning dataset inspection...\n")
    inspection = inspect_dataset(df)

    print("\nGenerating visualizations...\n")
    generate_all_visualizations(df, output_dir="outputs/figures")

    print("\nGenerating insights report...\n")
    generate_report(df, inspection, output_path="outputs/report/insights.md")

    print("\nPipeline complete. See outputs/figures/ and outputs/report/insights.md")


if __name__ == "__main__":
    main()
