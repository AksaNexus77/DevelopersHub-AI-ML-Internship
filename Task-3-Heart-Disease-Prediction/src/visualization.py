"""
visualization.py

Generates and saves all EDA and model-evaluation visualizations for the
Heart Disease prediction task.

Author: DevelopersHub AI/ML Engineering Internship - Task 3
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve

sns.set_theme(style="whitegrid", palette="deep")
FIGURE_DPI = 150


def _save(fig, filename: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_target_distribution(df: pd.DataFrame, output_dir: str) -> None:
    """Count plot of the target class balance."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.countplot(data=df, x="target", hue="target", legend=False, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Disease (0)", "Disease (1)"])
    ax.set_title("Target Class Balance")
    ax.set_xlabel("")
    ax.set_ylabel("Count")
    _save(fig, "01_target_distribution.png", output_dir)


def plot_age_distribution(df: pd.DataFrame, output_dir: str) -> None:
    """Histogram of age split by disease status."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=df, x="age", hue="target", kde=True, element="step", ax=ax)
    ax.set_title("Age Distribution by Heart Disease Status")
    ax.set_xlabel("Age")
    _save(fig, "02_age_distribution.png", output_dir)


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str) -> None:
    """Heatmap of correlations between all features and the target."""
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Matrix")
    _save(fig, "03_correlation_heatmap.png", output_dir)


def plot_boxplots_by_target(df: pd.DataFrame, output_dir: str) -> None:
    """Box plots of key numeric features grouped by target class."""
    key_features = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(1, len(key_features), figsize=(20, 5))
    for ax, col in zip(axes, key_features):
        sns.boxplot(data=df, x="target", y=col, hue="target", legend=False, ax=ax)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No Disease", "Disease"])
        ax.set_title(col)
        ax.set_xlabel("")
    fig.suptitle("Key Feature Distributions by Diagnosis", fontsize=14)
    fig.tight_layout()
    _save(fig, "04_boxplots_by_target.png", output_dir)


def plot_chest_pain_vs_target(df: pd.DataFrame, output_dir: str) -> None:
    """Count plot of chest pain type vs target."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(data=df, x="cp", hue="target", ax=ax)
    ax.set_title("Chest Pain Type vs Heart Disease")
    ax.set_xlabel("Chest Pain Type (cp)")
    ax.legend(title="Target", labels=["No Disease", "Disease"])
    _save(fig, "05_chest_pain_vs_target.png", output_dir)


def plot_confusion_matrices(results: dict, output_dir: str) -> None:
    """Side-by-side confusion matrices for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (key, label) in zip(axes, [("logistic_regression", "Logistic Regression"), ("decision_tree", "Decision Tree")]):
        cm = results[key]["confusion_matrix"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Disease", "Disease"], yticklabels=["No Disease", "Disease"])
        ax.set_title(f"Confusion Matrix — {label}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    _save(fig, "06_confusion_matrices.png", output_dir)


def plot_roc_curves(y_test, results: dict, output_dir: str) -> None:
    """ROC curves for both models on the same axes."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for key, label, color in [
        ("logistic_regression", "Logistic Regression", "#1f77b4"),
        ("decision_tree", "Decision Tree", "#d62728"),
    ]:
        proba = results[key]["probabilities"]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = results[key]["metrics"]["ROC_AUC"]
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc:.3f})", color=color, linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    ax.set_title("ROC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    _save(fig, "07_roc_curves.png", output_dir)


def plot_feature_importance(importance: pd.Series, model_name: str, filename: str, output_dir: str) -> None:
    """Horizontal bar chart of feature importance for a given model."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=importance.values, y=importance.index, hue=importance.index, legend=False, ax=ax, palette="viridis")
    ax.set_title(f"{model_name} — Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    _save(fig, filename, output_dir)
