"""
visualization.py

Generates and saves all Iris dataset visualizations used in the EDA.

Author: DevelopersHub AI/ML Engineering Internship - Task 1
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
FIGURE_DPI = 150


def _save(fig, filename: str, output_dir: str) -> None:
    """Helper to save a matplotlib figure to the output directory."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_scatter(df: pd.DataFrame, output_dir: str) -> None:
    """Scatter plot of petal length vs petal width, colored by species."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=df, x="petal_length", y="petal_width",
        hue="species", style="species", s=80, ax=ax
    )
    ax.set_title("Petal Length vs Petal Width by Species")
    ax.set_xlabel("Petal Length (cm)")
    ax.set_ylabel("Petal Width (cm)")
    _save(fig, "01_scatter_petal_length_width.png", output_dir)


def plot_pairplot(df: pd.DataFrame, output_dir: str) -> None:
    """Pair plot of all numeric features, colored by species."""
    g = sns.pairplot(df, hue="species", diag_kind="kde", corner=False)
    g.fig.suptitle("Pairwise Feature Relationships", y=1.02)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "02_pairplot.png")
    g.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(g.fig)
    print(f"Saved: {path}")


def plot_histograms(df: pd.DataFrame, output_dir: str) -> None:
    """Histograms for each numeric feature showing value distributions."""
    numeric_cols = df.select_dtypes(include="number").columns
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        sns.histplot(data=df, x=col, hue="species", kde=True, ax=axes[i], element="step")
        axes[i].set_title(f"Distribution of {col.replace('_', ' ').title()}")
    fig.suptitle("Feature Distributions (Histograms)", fontsize=14)
    fig.tight_layout()
    _save(fig, "03_histograms.png", output_dir)


def plot_boxplots(df: pd.DataFrame, output_dir: str) -> None:
    """Box plots for each numeric feature grouped by species, to spot outliers."""
    numeric_cols = df.select_dtypes(include="number").columns
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        sns.boxplot(data=df, x="species", y=col, ax=axes[i])
        axes[i].set_title(f"{col.replace('_', ' ').title()} by Species")
    fig.suptitle("Box Plots (Outlier Detection)", fontsize=14)
    fig.tight_layout()
    _save(fig, "04_boxplots.png", output_dir)


def plot_violin(df: pd.DataFrame, output_dir: str) -> None:
    """Violin plots for each numeric feature grouped by species."""
    numeric_cols = df.select_dtypes(include="number").columns
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        sns.violinplot(data=df, x="species", y=col, ax=axes[i], inner="quartile")
        axes[i].set_title(f"{col.replace('_', ' ').title()} Distribution Shape")
    fig.suptitle("Violin Plots (Distribution Shape by Species)", fontsize=14)
    fig.tight_layout()
    _save(fig, "05_violinplots.png", output_dir)


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str) -> None:
    """Heatmap of the correlation matrix between numeric features."""
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True, ax=ax)
    ax.set_title("Correlation Matrix Heatmap")
    _save(fig, "06_correlation_heatmap.png", output_dir)


def plot_countplot(df: pd.DataFrame, output_dir: str) -> None:
    """Count plot showing the number of samples per species (class balance)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=df, x="species", hue="species", legend=False, ax=ax)
    ax.set_title("Number of Samples per Species (Class Balance)")
    ax.set_xlabel("Species")
    ax.set_ylabel("Count")
    _save(fig, "07_countplot.png", output_dir)


def generate_all_visualizations(df: pd.DataFrame, output_dir: str = "outputs/figures") -> None:
    """
    Run every visualization function and save all figures to output_dir.

    Parameters
    ----------
    df : pd.DataFrame
        The Iris dataset.
    output_dir : str
        Directory where figures will be saved.
    """
    plot_scatter(df, output_dir)
    plot_pairplot(df, output_dir)
    plot_histograms(df, output_dir)
    plot_boxplots(df, output_dir)
    plot_violin(df, output_dir)
    plot_correlation_heatmap(df, output_dir)
    plot_countplot(df, output_dir)
