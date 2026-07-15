# Task 3 — Heart Disease Prediction

DevelopersHub Corporation — AI/ML Engineering Internship

## Project Overview

This project builds a binary classification pipeline to predict whether
a patient is at risk of **heart disease** based on 13 standard clinical
features. It compares **Logistic Regression** against a **Decision
Tree**, evaluates both with Accuracy, Precision, Recall, F1, and
**ROC-AUC**, and produces confusion matrices, ROC curves, and feature
importance rankings, alongside a full EDA and an auto-generated written
report.

**Goals:**
- Clean and explore the Heart Disease dataset.
- Train and compare Logistic Regression vs. Decision Tree classifiers.
- Evaluate using accuracy, ROC-AUC, and confusion matrix.
- Identify the clinical features most predictive of heart disease.

## Dataset

- **Name:** Heart Disease UCI Dataset (Cleveland)
- **Source:** Fetched from a public GitHub mirror of the classic UCI
  dataset (303 patient records, 13 clinical features + binary target).
- **Offline fallback:** If the dataset mirror is unreachable, the
  pipeline automatically generates a realistic **synthetic dataset**
  that preserves the same feature ranges and feature-target
  relationships, so the pipeline remains runnable end-to-end with zero
  code changes. Which source was used is always printed to the console
  and recorded in the generated report.
- **Features:** `age`, `sex`, `cp` (chest pain type), `trestbps` (resting
  blood pressure), `chol` (cholesterol), `fbs` (fasting blood sugar),
  `restecg` (resting ECG), `thalach` (max heart rate), `exang`
  (exercise-induced angina), `oldpeak` (ST depression), `slope`, `ca`
  (number of major vessels), `thal` (thalassemia).
- **Target:** `target` — 1 = heart disease present, 0 = absent.

## Folder Structure

```
Task-3-Heart-Disease-Prediction/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── notebooks/
│   └── Heart_Disease_Prediction.ipynb   # Fully executed notebook
├── src/
│   ├── data_loader.py                    # Dataset fetch + synthetic fallback
│   ├── preprocessing.py                  # Cleaning, split, scaling
│   ├── models.py                         # Logistic Regression + Decision Tree
│   ├── visualization.py                  # All plotting functions
│   ├── analysis.py                       # Markdown report generator
│   └── main.py                            # Pipeline entry point
├── outputs/
│   ├── figures/                           # 9 saved PNG visualizations
│   └── report/                            # Auto-generated insights.md
└── data/
    └── heart.csv                          # Cached dataset
```

## Installation

### Option A — Local (virtualenv)

```bash
git clone https://github.com/<your-username>/Task-3-Heart-Disease-Prediction.git
cd Task-3-Heart-Disease-Prediction
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Option B — Docker

```bash
docker compose build
```

## How to Run

### Run the full pipeline (script)

```bash
python -m src.main
```

This will:
1. Fetch (or synthesize) the Heart Disease dataset.
2. Cache it to `data/heart.csv`.
3. Print shape, head, info, describe, missing values, duplicates, and
   class balance.
4. Clean the data (drop duplicates, impute any missing values).
5. Generate 5 EDA visualizations to `outputs/figures/`.
6. Split the data 80/20 (stratified) and scale features.
7. Train Logistic Regression and Decision Tree models.
8. Evaluate both (Accuracy, Precision, Recall, F1, ROC-AUC).
9. Generate confusion matrices, ROC curves, and feature importance plots.
10. Generate a written insights report to `outputs/report/insights.md`.

### Run via Docker

```bash
docker compose run heart-disease-prediction
```

### Run the notebook

```bash
jupyter notebook notebooks/Heart_Disease_Prediction.ipynb
```

Or launch a containerized notebook server:

```bash
docker compose up heart-disease-notebook
# then open http://localhost:8888
```

## Visualizations

All figures are saved as high-resolution PNGs in `outputs/figures/`:

| File | Description |
|---|---|
| `01_target_distribution.png` | Class balance (disease vs. no disease) |
| `02_age_distribution.png` | Age distribution split by diagnosis |
| `03_correlation_heatmap.png` | Correlation matrix of all features and target |
| `04_boxplots_by_target.png` | Key feature distributions by diagnosis |
| `05_chest_pain_vs_target.png` | Chest pain type vs. diagnosis |
| `06_confusion_matrices.png` | Confusion matrices for both models |
| `07_roc_curves.png` | ROC curves with AUC for both models |
| `08_lr_feature_importance.png` | Logistic Regression feature importance |
| `09_dt_feature_importance.png` | Decision Tree feature importance |

## Results

- **Models compared:** Logistic Regression (scaled features) and
  Decision Tree (max depth 4).
- **Evaluation metrics:** Accuracy, Precision, Recall, F1, and ROC-AUC on
  a stratified 80/20 held-out test set.
- **Most important features (both models agree):** chest pain type
  (`cp`), number of major vessels (`ca`), ST depression (`oldpeak`),
  maximum heart rate (`thalach`), and exercise-induced angina (`exang`)
  — all clinically established cardiovascular risk indicators.
- The best-performing model (highest ROC-AUC) is selected automatically
  and reported in `outputs/report/insights.md`, along with a discussion
  of why Recall matters most in a medical screening context.

## Technologies

- **Python 3.12**
- **pandas / NumPy** — data loading, cleaning, and manipulation
- **scikit-learn** — Logistic Regression, Decision Tree, metrics, scaling
- **seaborn / matplotlib** — visualization
- **Jupyter Notebook** — interactive analysis and reporting
- **Docker / docker-compose** — reproducible execution environment

## Future Improvements

- Add Random Forest / Gradient Boosting / XGBoost to the model
  comparison, consistent with later AlgoHub internship tasks.
- Tune the classification decision threshold to prioritize Recall for a
  screening use case.
- Add SHAP explainability for individual patient-level predictions.
- Validate on an external heart disease dataset to test generalization.
- Add automated tests with `pytest` and a GitHub Actions CI workflow.
- Deploy as a Streamlit risk-assessment demo (educational use only, with
  a clear medical disclaimer).

## Disclaimer

This project is for **educational purposes only**. It is not a medical
device and must never be used as a substitute for professional medical
diagnosis or advice.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE)
for details.
