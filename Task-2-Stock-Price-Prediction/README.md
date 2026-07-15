# Task 2 — Predict Future Stock Prices (Short-Term)

DevelopersHub Corporation — AI/ML Engineering Internship

## Project Overview

This project predicts a stock's **next trading day's closing price**
using same-day Open, High, Low, and Volume (OHLCV) data plus a small set
of engineered technical indicators. It compares a **Linear Regression**
baseline against a **Random Forest Regressor**, using a strictly
**chronological train/test split** (the only valid split for time series
data), and produces full visualizations, residual analysis, feature
importance, and an auto-generated written report.

**Goals:**
- Fetch historical stock data via the `yfinance` API.
- Engineer predictive features from OHLCV data.
- Train and compare Linear Regression vs. Random Forest.
- Evaluate with MAE, RMSE, R², and MAPE.
- Visualize actual vs. predicted prices, residuals, and feature importance.

## Dataset

- **Source:** Yahoo Finance, via the `yfinance` Python library.
- **Ticker used by default:** `AAPL` (Apple Inc.) — configurable via CLI.
- **Lookback period:** 2 years of daily OHLCV data by default.
- **Offline fallback:** If Yahoo Finance is unreachable (e.g. a
  network-restricted sandbox or CI environment), the pipeline
  automatically generates a realistic **synthetic OHLCV series** using
  Geometric Brownian Motion so the full pipeline remains runnable and
  testable end-to-end with zero code changes. Which data source was used
  is always printed to the console and recorded in the generated report.

## Folder Structure

```
Task-2-Stock-Price-Prediction/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── notebooks/
│   └── Stock_Price_Prediction.ipynb   # Fully executed notebook
├── src/
│   ├── data_loader.py                  # yfinance fetch + synthetic fallback
│   ├── features.py                     # Feature engineering + time split
│   ├── models.py                       # Linear Regression + Random Forest
│   ├── visualization.py                # All plotting functions
│   ├── analysis.py                     # Markdown report generator
│   └── main.py                          # Pipeline entry point
├── outputs/
│   ├── figures/                         # 6 saved PNG visualizations
│   └── report/                          # Auto-generated insights.md
└── data/
    └── stock_data.csv                   # Cached OHLCV data
```

## Installation

### Option A — Local (virtualenv)

```bash
git clone https://github.com/<your-username>/Task-2-Stock-Price-Prediction.git
cd Task-2-Stock-Price-Prediction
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
python -m src.main --ticker AAPL --period 2y
```

Any ticker supported by Yahoo Finance can be used, e.g.:

```bash
python -m src.main --ticker TSLA --period 1y
```

This will:
1. Fetch (or synthesize) historical OHLCV data for the ticker.
2. Cache it to `data/stock_data.csv`.
3. Print shape, date range, summary statistics, and missing values.
4. Engineer features and perform a chronological 80/20 train/test split.
5. Train Linear Regression and Random Forest models.
6. Evaluate both (MAE, RMSE, R², MAPE) and pick the best (lowest RMSE).
7. Save 6 visualizations to `outputs/figures/`.
8. Generate a written insights report to `outputs/report/insights.md`.

### Run via Docker

```bash
docker compose run stock-prediction
```

### Run the notebook

```bash
jupyter notebook notebooks/Stock_Price_Prediction.ipynb
```

Or launch a containerized notebook server:

```bash
docker compose up stock-notebook
# then open http://localhost:8888
```

## Visualizations

All figures are saved as high-resolution PNGs in `outputs/figures/`:

| File | Description |
|---|---|
| `01_price_history.png` | Full historical closing price series |
| `02_volume.png` | Trading volume over time |
| `03_actual_vs_predicted.png` | Actual vs. predicted next-day close for both models |
| `04_residuals.png` | Prediction residuals over time, per model |
| `05_feature_importance.png` | Random Forest feature importance ranking |
| `06_correlation_heatmap.png` | Correlation matrix of engineered features and target |

## Results

- **Models compared:** Linear Regression (with standardized features) and
  Random Forest Regressor (300 trees).
- **Evaluation metrics:** MAE, RMSE, R², and MAPE, computed on a strictly
  held-out, chronologically-latest 20% of the data.
- **Feature importance:** Price-level features (Open, High, Low, 5/10-day
  moving averages) dominate next-day prediction; Volume and volatility
  contribute comparatively little — expected, since short-term equity
  prices are strongly autocorrelated day-to-day.
- The best-performing model (lowest RMSE) is selected automatically and
  reported in `outputs/report/insights.md`, along with full metrics for
  both models, top feature importances, and a written discussion of
  results and limitations.

## Technologies

- **Python 3.12**
- **yfinance** — historical market data retrieval
- **pandas / NumPy** — data handling and feature engineering
- **scikit-learn** — Linear Regression, Random Forest, metrics, scaling
- **seaborn / matplotlib** — visualization
- **Jupyter Notebook** — interactive analysis and reporting
- **Docker / docker-compose** — reproducible execution environment

## Future Improvements

- Add a naive "no-change" (persistence) baseline for a fairer performance
  comparison.
- Add XGBoost / LightGBM / CatBoost to the model comparison, consistent
  with later AlgoHub internship tasks.
- Extend to multi-day-ahead forecasting with proper walk-forward
  validation instead of a single chronological split.
- Incorporate sentiment features (news/earnings) and macroeconomic
  indicators for a more realistic trading-relevant model.
- Add a Streamlit dashboard for interactive ticker selection and live
  prediction.
- Add automated tests with `pytest` and a GitHub Actions CI workflow.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE)
for details.
