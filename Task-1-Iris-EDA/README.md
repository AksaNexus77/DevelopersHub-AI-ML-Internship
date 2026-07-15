# Task 1 — Exploring and Visualizing the Iris Dataset

DevelopersHub Corporation — AI/ML Engineering Internship

## Project Overview

This project performs a complete, production-style Exploratory Data
Analysis (EDA) on the classic **Iris flower dataset**. It covers dataset
loading and inspection, descriptive statistics, missing-value and
duplicate-row checks, outlier detection, and seven distinct types of
visualizations, all wrapped in clean, reusable, PEP8-compliant Python
modules, a fully executed Jupyter notebook, and a Dockerized runtime.

**Goals:**
- Understand data trends and distributions in the Iris dataset.
- Identify relationships between sepal/petal measurements and species.
- Detect data quality issues (missing values, duplicates, outliers).
- Produce a reusable, professional EDA pipeline others can build on.

## Dataset

- **Name:** Iris Dataset
- **Source:** Loaded via `seaborn.load_dataset("iris")` (equivalent to the
  classic UCI Iris dataset)
- **Size:** 150 rows × 5 columns
- **Features:** `sepal_length`, `sepal_width`, `petal_length`,
  `petal_width` (all in cm, `float64`), `species` (categorical: *setosa*,
  *versicolor*, *virginica*)
- **Class balance:** 50 samples per species

## Folder Structure

```
Task-1-Iris-EDA/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── notebooks/
│   └── Iris_EDA.ipynb        # Fully executed EDA notebook
├── src/
│   ├── data_loader.py        # Load + inspect the dataset
│   ├── visualization.py      # All plotting functions
│   ├── analysis.py           # Stats, outliers, Markdown report generator
│   └── main.py                # Pipeline entry point
├── outputs/
│   ├── figures/               # 7 saved PNG visualizations
│   └── report/                # Auto-generated insights.md
└── data/
    └── iris.csv                # Cached copy of the dataset
```

## Installation

### Option A — Local (virtualenv)

```bash
git clone https://github.com/<your-username>/Task-1-Iris-EDA.git
cd Task-1-Iris-EDA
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
1. Load the Iris dataset.
2. Cache it to `data/iris.csv`.
3. Print shape, head, tail, info, describe, missing values, duplicates,
   and dtypes to the console.
4. Generate and save 7 visualizations to `outputs/figures/`.
5. Generate a written insights report to `outputs/report/insights.md`.

### Run via Docker

```bash
docker compose run iris-eda
```

### Run the notebook

```bash
jupyter notebook notebooks/Iris_EDA.ipynb
```

Or launch a containerized notebook server:

```bash
docker compose up iris-notebook
# then open http://localhost:8888
```

## Visualizations

All figures are saved as high-resolution PNGs in `outputs/figures/`:

| File | Description |
|---|---|
| `01_scatter_petal_length_width.png` | Scatter plot of petal length vs. petal width, colored by species |
| `02_pairplot.png` | Pairwise relationships between all four numeric features |
| `03_histograms.png` | Distribution histograms for each feature |
| `04_boxplots.png` | Box plots per feature per species (outlier detection) |
| `05_violinplots.png` | Violin plots showing distribution shape per species |
| `06_correlation_heatmap.png` | Correlation matrix heatmap |
| `07_countplot.png` | Sample count per species (class balance) |

## Results

- **Data quality:** 0 missing values; 1 duplicate row (a well-known
  repeated *virginica* record in the classic dataset copy); all dtypes
  correct (`float64` for measurements, string for `species`).
- **Strongest correlation:** `petal_length` vs `petal_width`, r ≈ 0.96.
- **Weakest / negative correlation:** `sepal_width` is mildly negatively
  correlated with all other features.
- **Outliers:** 4 total, all in `sepal_width`; 0 in the other three
  features (detected via the IQR method).
- **Separability:** *Setosa* is linearly separable from the other two
  species using petal features alone. *Versicolor* and *virginica*
  overlap partially and would need a non-linear/margin-based classifier
  for perfect separation.

The full narrative report with all findings is auto-generated at
`outputs/report/insights.md` every time the pipeline runs.

## Technologies

- **Python 3.12**
- **pandas** — data loading, inspection, and manipulation
- **NumPy** — numerical operations
- **seaborn** & **matplotlib** — visualization
- **scikit-learn** — available for downstream modeling
- **Jupyter Notebook** — interactive analysis and reporting
- **Docker / docker-compose** — reproducible execution environment

## Future Improvements

- Add a classification model (e.g., Logistic Regression, SVM, or Random
  Forest) trained on this EDA's findings, with cross-validation and a
  confusion matrix.
- Add automated data-quality unit tests with `pytest`.
- Add a GitHub Actions CI workflow to run the pipeline and lint on every
  push.
- Parameterize `main.py` with CLI arguments (e.g., `argparse`) to support
  other tabular datasets beyond Iris.
- Convert the static Matplotlib/Seaborn figures to interactive Plotly
  visualizations for the notebook.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE)
for details.
