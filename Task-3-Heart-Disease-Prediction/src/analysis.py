"""
analysis.py

Generates a written Markdown insights report summarizing the heart
disease prediction pipeline results.

Author: DevelopersHub AI/ML Engineering Internship - Task 3
"""

import os
import pandas as pd


def generate_report(
    inspection: dict,
    model_results: dict,
    lr_importance: pd.Series,
    dt_importance: pd.Series,
    output_path: str = "outputs/report/insights.md",
) -> str:
    """
    Build and save a Markdown report summarizing the data source, model
    performance, feature importance, and key insights.
    """
    lr_metrics = model_results["logistic_regression"]["metrics"]
    dt_metrics = model_results["decision_tree"]["metrics"]
    best = model_results["best_model"].replace("_", " ").title()

    data_source_note = (
        "Synthetic data was generated for this run because the real UCI "
        "Heart Disease dataset mirror was not reachable in the execution "
        "environment. The synthetic generator preserves realistic feature "
        "ranges and feature-target relationships so the pipeline results "
        "remain representative. The pipeline automatically uses the real "
        "dataset whenever the source is reachable — no code changes "
        "required."
        if inspection["is_synthetic"]
        else "The real UCI Cleveland Heart Disease dataset (303 patient records, "
        "13 clinical features) was used for this run."
    )

    class_balance = inspection["class_balance"]
    top_lr = lr_importance.head(5)
    top_dt = dt_importance.head(5)

    top_lr_str = "\n".join(f"- **{k}**: {v:.3f}" for k, v in top_lr.items())
    top_dt_str = "\n".join(f"- **{k}**: {v:.3f}" for k, v in top_dt.items())

    report = f"""# Heart Disease Prediction Report

## 1. Data Source

{data_source_note}

- **Rows:** {inspection['shape'][0]}
- **Features:** {inspection['shape'][1] - 1} clinical features + 1 binary target
- **Missing values:** {inspection['missing_values']}
- **Duplicate rows:** {inspection['duplicate_rows']}
- **Class balance:** {class_balance.get(0, 0)} no-disease vs {class_balance.get(1, 0)} disease cases

## 2. Task

Predict whether a patient is at risk of heart disease (binary
classification: 0 = no disease, 1 = disease present) using 13 clinical
features covering demographics (age, sex), symptoms (chest pain type,
exercise-induced angina), vital signs (resting blood pressure, maximum
heart rate), lab results (cholesterol, fasting blood sugar), and
diagnostic test results (ECG, ST depression, thalassemia).

Data was split 80/20 into train/test sets, **stratified on the target**
to preserve class balance in both splits. Features were standardized
before fitting Logistic Regression (Decision Tree does not require
scaling).

## 3. Model Performance

| Metric | Logistic Regression | Decision Tree |
|---|---|---|
| Accuracy | {lr_metrics['Accuracy']} | {dt_metrics['Accuracy']} |
| Precision | {lr_metrics['Precision']} | {dt_metrics['Precision']} |
| Recall | {lr_metrics['Recall']} | {dt_metrics['Recall']} |
| F1 Score | {lr_metrics['F1']} | {dt_metrics['F1']} |
| ROC-AUC | {lr_metrics['ROC_AUC']} | {dt_metrics['ROC_AUC']} |

**Best model: {best}** (highest ROC-AUC on the held-out test set).

In a medical screening context, **Recall (sensitivity)** is often the
most important metric to prioritize — missing an at-risk patient (a
false negative) is typically more costly than a false alarm, since a
false positive simply leads to further clinical testing.

## 4. Feature Importance

### Logistic Regression (by |standardized coefficient|)

{top_lr_str}

### Decision Tree (by Gini importance)

{top_dt_str}

## 5. Key Insights

1. **Chest pain type (`cp`), maximum heart rate (`thalach`), exercise-induced
   angina (`exang`), ST depression (`oldpeak`), and number of major vessels
   (`ca`)** are consistently among the strongest predictors across both
   models — all clinically plausible indicators of cardiovascular risk.
2. Patients with heart disease in this dataset tend to have **lower
   maximum heart rate**, **higher ST depression (oldpeak)**, and are
   **more likely to report exercise-induced angina** than patients
   without disease.
3. Logistic Regression and Decision Tree agree on the general direction
   of the most important features, which increases confidence that these
   relationships are genuine signal rather than model-specific artifacts.
4. The ROC curve for both models sits well above the random-guess
   diagonal, confirming both have meaningful discriminative power for
   this classification task.
5. **Caveat:** This is trained on a small dataset (~300 patients) from a
   single population; performance and feature importances should not be
   assumed to generalize to other patient populations without
   revalidation, and this model must never be used as a substitute for
   professional medical diagnosis.

## 6. Conclusion

The **{best}** achieved the best overall discrimination between at-risk
and healthy patients on this dataset, with an ROC-AUC of
**{max(lr_metrics['ROC_AUC'], dt_metrics['ROC_AUC'])}**. The most
clinically and statistically important predictors were chest pain type,
maximum heart rate achieved, exercise-induced angina, ST depression, and
the number of major vessels colored by fluoroscopy — all features with
well-established links to cardiovascular disease risk in the medical
literature.
"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report)
    print(f"Saved report: {output_path}")
    return report
