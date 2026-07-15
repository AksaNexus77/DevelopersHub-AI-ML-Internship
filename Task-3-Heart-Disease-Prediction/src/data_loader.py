"""
data_loader.py

Loads the Heart Disease UCI dataset. Attempts to fetch the well-known
Cleveland Heart Disease dataset (303 rows, 13 features) from a public
GitHub mirror. Falls back to a realistic synthetic generator if the
network is unavailable, so the pipeline is always runnable.

Column reference (standard UCI Heart Disease schema):
    age       - age in years
    sex       - 1 = male, 0 = female
    cp        - chest pain type (0-3)
    trestbps  - resting blood pressure (mm Hg)
    chol      - serum cholesterol (mg/dl)
    fbs       - fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
    restecg   - resting electrocardiographic results (0-2)
    thalach   - maximum heart rate achieved
    exang     - exercise-induced angina (1 = yes, 0 = no)
    oldpeak   - ST depression induced by exercise relative to rest
    slope     - slope of the peak exercise ST segment (0-2)
    ca        - number of major vessels colored by fluoroscopy (0-4)
    thal      - thalassemia (1 = normal, 2 = fixed defect, 3 = reversible defect)
    target    - 1 = heart disease present, 0 = absent

Author: DevelopersHub AI/ML Engineering Internship - Task 3
"""

import numpy as np
import pandas as pd

DATASET_URLS = [
    "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv",
    "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv",
]

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]


def fetch_heart_disease_data() -> tuple[pd.DataFrame, bool]:
    """
    Attempt to download the real UCI Heart Disease dataset from a public
    mirror. Falls back to a realistic synthetic dataset if unreachable.

    Returns
    -------
    tuple[pd.DataFrame, bool]
        The dataset and a boolean flag `is_synthetic`.
    """
    for url in DATASET_URLS:
        try:
            df = pd.read_csv(url)
            df.columns = [c.strip().lower() for c in df.columns]
            missing_cols = set(COLUMN_NAMES) - set(df.columns)
            if missing_cols:
                raise ValueError(f"Unexpected schema, missing columns: {missing_cols}")
            df = df[COLUMN_NAMES]
            print(f"Fetched {len(df)} rows of real data from {url}")
            return df, False
        except Exception as exc:
            print(f"[WARNING] Could not fetch from {url}: {exc}")

    print("Falling back to synthetic Heart Disease dataset.")
    return generate_synthetic_heart_data(n_samples=303), True


def generate_synthetic_heart_data(n_samples: int = 303, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic heart-disease dataset that mirrors the
    statistical structure (feature ranges, class balance, and feature-target
    relationships) of the classic UCI Cleveland Heart Disease dataset.
    """
    rng = np.random.default_rng(seed)

    target = rng.binomial(1, 0.46, size=n_samples)

    age = np.where(
        target == 1,
        rng.normal(56, 8, n_samples),
        rng.normal(52, 9, n_samples),
    ).clip(29, 77).round().astype(int)

    sex = rng.binomial(1, 0.68, size=n_samples)

    cp = np.where(
        target == 1,
        rng.choice([0, 1, 2, 3], size=n_samples, p=[0.55, 0.15, 0.15, 0.15]),
        rng.choice([0, 1, 2, 3], size=n_samples, p=[0.2, 0.3, 0.3, 0.2]),
    )

    trestbps = np.where(
        target == 1,
        rng.normal(134, 18, n_samples),
        rng.normal(129, 16, n_samples),
    ).clip(94, 200).round().astype(int)

    chol = np.where(
        target == 1,
        rng.normal(251, 52, n_samples),
        rng.normal(242, 45, n_samples),
    ).clip(126, 564).round().astype(int)

    fbs = rng.binomial(1, 0.15, size=n_samples)

    restecg = rng.choice([0, 1, 2], size=n_samples, p=[0.48, 0.5, 0.02])

    thalach = np.where(
        target == 1,
        rng.normal(139, 22, n_samples),
        rng.normal(158, 19, n_samples),
    ).clip(71, 202).round().astype(int)

    exang = np.where(
        target == 1,
        rng.binomial(1, 0.55, n_samples),
        rng.binomial(1, 0.14, n_samples),
    )

    oldpeak = np.where(
        target == 1,
        rng.exponential(1.5, n_samples),
        rng.exponential(0.6, n_samples),
    ).clip(0, 6.2).round(1)

    slope = np.where(
        target == 1,
        rng.choice([0, 1, 2], size=n_samples, p=[0.35, 0.45, 0.2]),
        rng.choice([0, 1, 2], size=n_samples, p=[0.05, 0.4, 0.55]),
    )

    ca = np.where(
        target == 1,
        rng.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.35, 0.25, 0.2, 0.15, 0.05]),
        rng.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.75, 0.15, 0.06, 0.03, 0.01]),
    )

    thal = np.where(
        target == 1,
        rng.choice([1, 2, 3], size=n_samples, p=[0.1, 0.15, 0.75]),
        rng.choice([1, 2, 3], size=n_samples, p=[0.1, 0.75, 0.15]),
    )

    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal, "target": target,
    })
    return df


def save_dataset_locally(df: pd.DataFrame, path: str = "data/heart.csv") -> None:
    """Persist the dataset to disk as a CSV file."""
    df.to_csv(path, index=False)


def inspect_dataset(df: pd.DataFrame, is_synthetic: bool) -> dict:
    """Print and return a standard set of inspection routines."""
    print("=" * 70)
    print("DATA SOURCE")
    print("=" * 70)
    print("SYNTHETIC (offline fallback)" if is_synthetic else "REAL (UCI Cleveland Heart Disease dataset)")

    print("\n" + "=" * 70)
    print("SHAPE")
    print("=" * 70)
    print(df.shape)

    print("\n" + "=" * 70)
    print("HEAD")
    print("=" * 70)
    print(df.head())

    print("\n" + "=" * 70)
    print("INFO")
    print("=" * 70)
    df.info()

    print("\n" + "=" * 70)
    print("DESCRIBE")
    print("=" * 70)
    print(df.describe())

    print("\n" + "=" * 70)
    print("MISSING VALUES")
    print("=" * 70)
    missing = df.isnull().sum()
    print(missing)

    print("\n" + "=" * 70)
    print("DUPLICATE ROWS")
    print("=" * 70)
    duplicates = df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicates}")

    print("\n" + "=" * 70)
    print("TARGET CLASS BALANCE")
    print("=" * 70)
    print(df["target"].value_counts())

    return {
        "is_synthetic": is_synthetic,
        "shape": df.shape,
        "missing_values": int(missing.sum()),
        "duplicate_rows": int(duplicates),
        "class_balance": df["target"].value_counts().to_dict(),
    }
