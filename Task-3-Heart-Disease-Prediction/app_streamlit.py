"""app_streamlit.py

Streamlit UI for the Heart Disease Prediction task.

Run:
    streamlit run app_streamlit.py

Features:
- Runs the full pipeline (dataset fetch/synthetic fallback, cleaning,
  training, evaluation) and shows metrics.
- Displays saved figures from the pipeline.
- Allows the user to enter clinical features and predicts heart disease
  risk using the best-performing model.

Note: This is educational only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import fetch_heart_disease_data, save_dataset_locally
from src.preprocessing import clean_dataset, split_and_scale, FEATURE_COLUMNS, TARGET_COLUMN
from src.models import (
    run_model_comparison,
    get_logistic_regression_importance,
    get_decision_tree_importance,
)


APP_TITLE = "Heart Disease Prediction (Task 3)"


@dataclass
class PipelineArtifacts:
    is_synthetic: bool
    inspection: dict[str, Any]
    results: dict[str, Any]
    lr_importance: pd.Series
    dt_importance: pd.Series
    scaler: Any
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series


def _default_feature_values() -> dict[str, Any]:
    # Reasonable defaults within typical dataset ranges.
    return {
        "age": 55,
        "sex": 1,
        "cp": 1,
        "trestbps": 130,
        "chol": 250,
        "fbs": 0,
        "restecg": 1,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 1,
        "ca": 0,
        "thal": 2,
    }


def _build_feature_df(values: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{k: values[k] for k in FEATURE_COLUMNS}])


@st.cache_data(show_spinner=False)
def run_pipeline_cached() -> PipelineArtifacts:
    # Run the same steps as src.main but return artifacts for prediction.
    st.write("Running pipeline (this can take ~10-20 seconds)...")

    df, is_synthetic = fetch_heart_disease_data()
    save_dataset_locally(df, path="data/heart.csv")

    inspection = {
        "is_synthetic": is_synthetic,
        "shape": df.shape,
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_balance": df[TARGET_COLUMN].value_counts().to_dict(),
    }

    df_clean = clean_dataset(df)

    X_train_scaled, X_test_scaled, y_train, y_test, scaler, X_train, X_test = split_and_scale(
        df_clean
    )

    results = run_model_comparison(
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )

    lr_importance = get_logistic_regression_importance(
        results["logistic_regression"]["model"], FEATURE_COLUMNS
    )
    dt_importance = get_decision_tree_importance(
        results["decision_tree"]["model"], FEATURE_COLUMNS
    )

    return PipelineArtifacts(
        is_synthetic=is_synthetic,
        inspection=inspection,
        results=results,
        lr_importance=lr_importance,
        dt_importance=dt_importance,
        scaler=scaler,
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
    )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)

    st.caption("Educational use only. Not medical advice.")

    if st.button("Run / Re-run pipeline", type="primary"):
        st.cache_data.clear()

    artifacts = run_pipeline_cached()

    # Sidebar inputs
    st.sidebar.header("Input Patient Features")
    defaults = _default_feature_values()

    def int_select(name: str, min_v: int, max_v: int, default: int):
        return st.sidebar.number_input(name, min_value=min_v, max_value=max_v, value=default)

    def float_select(name: str, min_v: float, max_v: float, default: float):
        return st.sidebar.number_input(
            name, min_value=min_v, max_value=max_v, value=default, step=0.1
        )

    values = {
        "age": int_select("age", 29, 77, int(defaults["age"])),
        "sex": int_select("sex (1=male,0=female)", 0, 1, int(defaults["sex"])),
        "cp": int_select("cp (0-3)", 0, 3, int(defaults["cp"])),
        "trestbps": int_select("trestbps", 94, 200, int(defaults["trestbps"])),
        "chol": int_select("chol", 126, 564, int(defaults["chol"])),
        "fbs": int_select("fbs (0/1)", 0, 1, int(defaults["fbs"])),
        "restecg": int_select("restecg (0-2)", 0, 2, int(defaults["restecg"])),
        "thalach": int_select("thalach", 71, 202, int(defaults["thalach"])),
        "exang": int_select("exang (0/1)", 0, 1, int(defaults["exang"])),
        "oldpeak": float_select("oldpeak", 0.0, 6.2, float(defaults["oldpeak"])),
        "slope": int_select("slope (0-2)", 0, 2, int(defaults["slope"])),
        "ca": int_select("ca (0-4)", 0, 4, int(defaults["ca"])),
        "thal": int_select("thal (1-3)", 1, 3, int(defaults["thal"])),
    }

    feat_df = _build_feature_df(values)

    # Predictions
    best_model_key = artifacts.results["best_model"]
    st.subheader("Prediction")

    if best_model_key == "logistic_regression":
        model = artifacts.results["logistic_regression"]["model"]
        X_scaled = artifacts.scaler.transform(feat_df)
        proba = float(model.predict_proba(X_scaled)[0, 1])
        pred = int(proba >= 0.5)
    else:
        model = artifacts.results["decision_tree"]["model"]
        proba = float(model.predict_proba(feat_df)[0, 1])
        pred = int(proba >= 0.5)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Predicted class", "Disease (1)" if pred == 1 else "No disease (0)")
    with col2:
        st.metric("Risk probability", f"{proba:.3f}")

    st.write("**Best model selected**:", best_model_key.replace("_", " ").title())

    st.divider()

    # Metrics
    st.subheader("Model Metrics (Test Set)")
    lr_metrics = artifacts.results["logistic_regression"]["metrics"]
    dt_metrics = artifacts.results["decision_tree"]["metrics"]

    m1, m2 = st.columns(2)
    with m1:
        st.write("### Logistic Regression")
        st.json(lr_metrics)
    with m2:
        st.write("### Decision Tree")
        st.json(dt_metrics)

    st.subheader("Figures")
    fig_dir = "outputs/figures"
    figs = [
        "01_target_distribution.png",
        "02_age_distribution.png",
        "03_correlation_heatmap.png",
        "04_boxplots_by_target.png",
        "05_chest_pain_vs_target.png",
        "06_confusion_matrices.png",
        "07_roc_curves.png",
        "08_lr_feature_importance.png",
        "09_dt_feature_importance.png",
    ]

    if os.path.isdir(fig_dir):
        cols = st.columns(3)
        for i, fn in enumerate(figs):
            path = os.path.join(fig_dir, fn)
            if not os.path.exists(path):
                continue
            with cols[i % 3]:
                st.image(path, width="stretch", caption=fn)

    else:
        st.info("Run src.main.py once to generate outputs/figures.")

    st.divider()

    st.subheader("Dataset Source")
    if artifacts.inspection["is_synthetic"]:
        st.warning("Using synthetic fallback dataset (offline mode).")
    else:
        st.success("Using real dataset (online mode).")

    st.write("Class balance:", artifacts.inspection["class_balance"])


if __name__ == "__main__":
    main()

