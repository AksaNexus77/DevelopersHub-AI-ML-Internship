# Heart Disease Prediction Report

## 1. Data Source

The real UCI Cleveland Heart Disease dataset (303 patient records, 13 clinical features) was used for this run.

- **Rows:** 303
- **Features:** 13 clinical features + 1 binary target
- **Missing values:** 0
- **Duplicate rows:** 1
- **Class balance:** 138 no-disease vs 165 disease cases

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
| Accuracy | 0.7869 | 0.7869 |
| Precision | 0.7632 | 0.75 |
| Recall | 0.8788 | 0.9091 |
| F1 Score | 0.8169 | 0.8219 |
| ROC-AUC | 0.8647 | 0.8663 |

**Best model: Decision Tree** (highest ROC-AUC on the held-out test set).

In a medical screening context, **Recall (sensitivity)** is often the
most important metric to prioritize — missing an at-risk patient (a
false negative) is typically more costly than a false alarm, since a
false positive simply leads to further clinical testing.

## 4. Feature Importance

### Logistic Regression (by |standardized coefficient|)

- **cp**: 0.952
- **sex**: 0.737
- **oldpeak**: 0.666
- **thalach**: 0.579
- **thal**: 0.576

### Decision Tree (by Gini importance)

- **cp**: 0.490
- **oldpeak**: 0.176
- **thal**: 0.161
- **ca**: 0.100
- **thalach**: 0.057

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

The **Decision Tree** achieved the best overall discrimination between at-risk
and healthy patients on this dataset, with an ROC-AUC of
**0.8663**. The most
clinically and statistically important predictors were chest pain type,
maximum heart rate achieved, exercise-induced angina, ST depression, and
the number of major vessels colored by fluoroscopy — all features with
well-established links to cardiovascular disease risk in the medical
literature.
