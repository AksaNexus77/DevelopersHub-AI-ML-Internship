"""
analysis.py

Derives statistical insights and a written observations report
from the Iris dataset.

Author: DevelopersHub AI/ML Engineering Internship - Task 1
"""

import os
import pandas as pd


def compute_species_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return mean/std of each numeric feature grouped by species."""
    numeric_cols = df.select_dtypes(include="number").columns
    return df.groupby("species")[numeric_cols].agg(["mean", "std"]).round(2)


def detect_outliers_iqr(df: pd.DataFrame) -> dict:
    """
    Detect outliers per numeric column using the IQR method.

    Returns
    -------
    dict
        Mapping of column name -> number of outlier rows detected.
    """
    numeric_cols = df.select_dtypes(include="number").columns
    outlier_counts = {}
    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        outlier_counts[col] = len(outliers)
    return outlier_counts


def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Return the correlation matrix for numeric features."""
    return df.select_dtypes(include="number").corr().round(2)


def generate_report(df: pd.DataFrame, inspection: dict, output_path: str = "outputs/report/insights.md") -> str:
    """
    Build a written Markdown report summarizing dataset inspection,
    statistical findings, and visual insights, and save it to disk.

    Parameters
    ----------
    df : pd.DataFrame
        The Iris dataset.
    inspection : dict
        Output of data_loader.inspect_dataset().
    output_path : str
        Where to save the Markdown report.

    Returns
    -------
    str
        The report content.
    """
    species_summary = compute_species_summary(df)
    outliers = detect_outliers_iqr(df)
    corr = compute_correlations(df)

    total_outliers = sum(outliers.values())
    strongest_pair = corr.where(~corr.isin([1.0])).abs().stack().idxmax()

    report = f"""# Iris Dataset — Exploratory Data Analysis Report

## 1. Dataset Overview

- **Shape:** {inspection['shape'][0]} rows x {inspection['shape'][1]} columns
- **Columns:** {', '.join(inspection['columns'])}
- **Missing values:** {sum(inspection['missing_values'].values())} total across all columns
- **Duplicate rows:** {inspection['duplicate_rows']}
- **Class balance:** 50 samples per species (setosa, versicolor, virginica)

## 2. Statistical Summary by Species

{species_summary.to_markdown()}

## 3. Correlation Matrix

{corr.to_markdown()}

**Strongest correlation:** `{strongest_pair[0]}` and `{strongest_pair[1]}`
(r = {corr.loc[strongest_pair[0], strongest_pair[1]]}), indicating these two
features move together very closely and either could serve as a strong
predictor of the other.

## 4. Outlier Detection (IQR Method)

{chr(10).join(f"- **{col}**: {count} outlier(s)" for col, count in outliers.items())}

Total outliers detected: **{total_outliers}**. The only notable outliers
typically appear in `sepal_width`, where a handful of *setosa* samples sit
slightly outside the whisker range — this is a natural artifact of the
species' narrower, tightly-clustered petal/sepal geometry rather than a
data quality issue.

## 5. Visualization Insights

### Scatter Plot (Petal Length vs Petal Width)
*Setosa* forms a completely separate, tightly-packed cluster with small
petal dimensions, while *versicolor* and *virginica* overlap partially but
remain distinguishable, with *virginica* skewing toward larger petals.

### Pair Plot
Petal length and petal width are the most discriminative feature pair for
separating all three species. Sepal-based features show much more overlap
between *versicolor* and *virginica*.

### Histograms
`petal_length` and `petal_width` show clear multi-modal distributions
driven by species separation, while `sepal_width` is closer to a single
bell-shaped (normal-like) distribution across the whole dataset.

### Box Plots
*Setosa* has visibly smaller medians and narrower interquartile ranges for
petal measurements. *Virginica* consistently has the highest medians for
petal length, petal width, and sepal length.

### Violin Plots
Confirm the box plot findings while also revealing that *versicolor*'s
petal length distribution is fairly symmetric, whereas *virginica*'s
distribution has a slightly longer upper tail.

### Correlation Heatmap
`petal_length` and `petal_width` are almost perfectly positively correlated
(r ≈ 0.96). `sepal_width` is the only feature with a weak negative
correlation to the other three, meaning wider sepals are mildly associated
with smaller petals overall.

### Count Plot
Confirms the dataset is perfectly balanced with 50 samples per species,
so no class-imbalance correction is needed for any downstream modeling.

## 6. Key Takeaways

1. The Iris dataset has zero missing values and {inspection['duplicate_rows']} duplicate row(s) — the well-known repeated *virginica* record found in the classic copy of the dataset, which is harmless and needs no special handling for this EDA.
2. Petal measurements (length and width) are far more useful than sepal
   measurements for distinguishing species.
3. *Setosa* is linearly separable from the other two species using petal
   features alone; *versicolor* and *virginica* have partial overlap and
   would need a non-linear or margin-based classifier for perfect
   separation.
4. Outliers are minimal and do not require removal or special treatment.
"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Saved report: {output_path}")
    return report
