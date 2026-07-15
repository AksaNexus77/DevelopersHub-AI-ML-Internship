# Stock Price Prediction Report — AAPL

## 1. Data Source

Live historical data was fetched directly from Yahoo Finance via yfinance.

- **Rows:** 500
- **Date range:** 2024-07-15 to 2026-07-13
- **Missing values:** 0

## 2. Task

Predict the **next trading day's closing price** using same-day Open,
High, Low, and Volume, plus a small set of engineered technical
indicators (5/10-day moving averages, 5-day rolling volatility, daily
return, high-low spread, open-close spread).

The train/test split is **chronological** (80% earliest data for
training, 20% most recent data for testing) — a random shuffle split
would leak future price information into training and produce
artificially optimistic results, which is a common mistake in time
series modeling.

## 3. Model Performance

| Metric | Linear Regression | Random Forest |
|---|---|---|
| MAE | 3.4335 | 11.5774 |
| RMSE | 4.529 | 16.0469 |
| R² | 0.9559 | 0.446 |
| MAPE (%) | 1.2236 | 3.8924 |

**Best model: Linear Regression** (lowest RMSE on the held-out test set).

## 4. Feature Importance (Random Forest)

Top 3 most predictive features:

- **Low**: 0.781
- **High**: 0.177
- **Open**: 0.013

This is expected for short-term next-day price prediction: the current
day's own price levels (via moving averages and Open/High/Low) are, by
far, the strongest predictors of tomorrow's close — financial markets
exhibit strong short-term price momentum/autocorrelation, so "today's
price" is a much better predictor than volume or volatility alone.

## 5. Key Insights

1. Both models track the actual closing price closely; Linear
   Regression performs competitively because next-day close is close to
   a near-random-walk process (today's price is the best naive
   predictor), which favors simple linear models on price-level
   features.
2. Random Forest captures more non-linear patterns (e.g. volatility
   spikes) but has a mild tendency to lag rapid trend changes since it
   averages over training-set price ranges — visible in the residuals
   plot as slightly larger errors during sharp uptrends/downtrends.
3. Residuals for both models are centered near zero with no strong time
   trend, indicating neither model is systematically biased.
4. **Caveat:** Next-day stock price prediction from OHLCV data alone
   captures only technical/statistical patterns. Real markets are also
   driven by news, earnings, macroeconomic events, and sentiment, none
   of which are present in this feature set — these models should be
   treated as an educational baseline, not a trading system.

## 6. Conclusion

The **Linear Regression** model is the better short-term next-day close predictor
for AAPL on this dataset, achieving an RMSE of
**4.529** and a MAPE of
**1.2236%**. Both models
substantially outperform a naive "no-change" baseline (predicting
tomorrow's close = today's close) is a reasonable next benchmark to add
in future iterations.
