"""
data_loader.py

Handles loading and initial inspection of the Iris dataset.

Author: DevelopersHub AI/ML Engineering Internship - Task 1
"""

import pandas as pd
import seaborn as sns


def load_iris_dataset() -> pd.DataFrame:
    """
    Load the Iris dataset using seaborn's built-in dataset loader.

    Returns
    -------
    pd.DataFrame
        The Iris dataset with columns:
        sepal_length, sepal_width, petal_length, petal_width, species
    """
    df = sns.load_dataset("iris")
    return df


def save_dataset_locally(df: pd.DataFrame, path: str = "data/iris.csv") -> None:
    """
    Persist the dataset to disk as a CSV file for reproducibility.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to save.
    path : str
        Destination file path.
    """
    df.to_csv(path, index=False)


def inspect_dataset(df: pd.DataFrame) -> dict:
    """
    Run a standard set of inspection routines on the dataset and
    print the results to stdout, while also returning them in a dict
    for programmatic use (e.g. report generation).

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to inspect.

    Returns
    -------
    dict
        A dictionary containing the key inspection artifacts.
    """
    print("=" * 70)
    print("DATASET SHAPE")
    print("=" * 70)
    print(df.shape)

    print("\n" + "=" * 70)
    print("COLUMN NAMES")
    print("=" * 70)
    print(list(df.columns))

    print("\n" + "=" * 70)
    print("HEAD (first 5 rows)")
    print("=" * 70)
    print(df.head())

    print("\n" + "=" * 70)
    print("TAIL (last 5 rows)")
    print("=" * 70)
    print(df.tail())

    print("\n" + "=" * 70)
    print("INFO")
    print("=" * 70)
    df.info()

    print("\n" + "=" * 70)
    print("DESCRIBE (summary statistics)")
    print("=" * 70)
    print(df.describe())

    print("\n" + "=" * 70)
    print("MISSING VALUES PER COLUMN")
    print("=" * 70)
    missing = df.isnull().sum()
    print(missing)

    print("\n" + "=" * 70)
    print("DUPLICATE ROWS")
    print("=" * 70)
    duplicates = df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicates}")

    print("\n" + "=" * 70)
    print("DATA TYPES")
    print("=" * 70)
    print(df.dtypes)

    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "missing_values": missing.to_dict(),
        "duplicate_rows": int(duplicates),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }
