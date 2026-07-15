# DevelopersHub Corporation — AI/ML Engineering Internship

**Intern:** Akbar
**Submission deadline:** 26th June, 2026
**Tasks completed:** 6 of 6 (minimum required: 3 of 6)

This repository contains six complete, independently deployable AI/ML
projects built for the DevelopersHub Corporation AI/ML Engineering
Internship. Each task lives in its own folder with a full project
structure: source code, an executed Jupyter notebook, saved
visualizations, a written insights report, Docker support, and its own
README.

## Repository Structure

```
DevelopersHub-AIML-Internship/
├── README.md                              ← you are here
├── Task-1-Iris-EDA/
├── Task-2-Stock-Price-Prediction/
├── Task-3-Heart-Disease-Prediction/
├── Task-4-Health-Query-Chatbot/
├── Task-5-Mental-Health-Chatbot/
└── Task-6-House-Price-Prediction/
```

Each folder is self-contained — its own `requirements.txt`, `Dockerfile`,
`README.md`, and `LICENSE` — so any task can be cloned, run, or
submitted independently.

## Task Summary

| # | Task | Type | Dataset | Models | Key Result |
|---|---|---|---|---|---|
| 1 | [Iris EDA](./Task-1-Iris-EDA) | Exploratory Data Analysis | Iris (real, via seaborn) | — | 0 missing values, 1 duplicate row, petal features fully separate *setosa* |
| 2 | [Stock Price Prediction](./Task-2-Stock-Price-Prediction) | Regression (time series) | AAPL via yfinance (+ synthetic fallback) | Linear Regression, Random Forest | Linear Regression best, MAPE 1.45% |
| 3 | [Heart Disease Prediction](./Task-3-Heart-Disease-Prediction) | Binary Classification | UCI Cleveland Heart Disease (real, 303 rows) | Logistic Regression, Decision Tree | Decision Tree best, ROC-AUC 0.866 |
| 4 | [Health Query Chatbot](./Task-4-Health-Query-Chatbot) | Prompt Engineering | — | OpenAI GPT-3.5 / HF Mistral-7B (+ offline demo) | 11/11 safety tests pass |
| 5 | [Mental Health Chatbot](./Task-5-Mental-Health-Chatbot) | Fine-Tuning | EmpatheticDialogues-format (synthetic seed bank) | Fine-tuned DistilGPT2 (+ TF-IDF retrieval demo) | 11/11 crisis-safety tests pass |
| 6 | [House Price Prediction](./Task-6-House-Price-Prediction) | Regression | California Housing (real, 20,640 rows) | Linear Regression, Gradient Boosting | Gradient Boosting best, R² 0.811 |

## Task Details

### Task 1 — Exploring and Visualizing the Iris Dataset
Full EDA on the Iris dataset: shape/dtype/summary inspection, missing
value and duplicate checks, and 7 visualization types (scatter, pair
plot, histograms, box plots, violin plots, correlation heatmap, count
plot), each with written observations.

### Task 2 — Predict Future Stock Prices (Short-Term)
Predicts next-day closing price for AAPL using same-day OHLCV data plus
engineered technical indicators (moving averages, volatility, spreads).
Uses a strictly chronological train/test split — never a random
shuffle — and compares Linear Regression against Random Forest.

### Task 3 — Heart Disease Prediction
Binary classification predicting heart disease risk from 13 clinical
features (chest pain type, max heart rate, ST depression, etc.).
Compares Logistic Regression against a Decision Tree, evaluated with
Accuracy, Precision, Recall, F1, and ROC-AUC. Includes a medical
disclaimer — this is an educational baseline, not a diagnostic tool.

### Task 4 — General Health Query Chatbot (Prompt Engineering Based)
A prompt-engineered chatbot answering general health questions in
friendly, plain language. A deterministic safety layer — independent of
the LLM — intercepts medical emergencies before the model is even
called, and flags high-risk (dosage/prescription) topics for extra
disclaimers. Supports OpenAI, Hugging Face, and an offline demo backend.

### Task 5 — Mental Health Support Chatbot (Fine-Tuned)
Fine-tunes DistilGPT2 on EmpatheticDialogues-format data to generate
warm, validating responses to everyday stress and anxiety. A
crisis-detection safety layer (verified, current helpline numbers for
Pakistan and internationally) intercepts suicidal ideation or self-harm
language before the generative model is called. Includes both a CLI and
a Streamlit web interface, plus a lightweight TF-IDF retrieval backend
that runs without a GPU.

### Task 6 — House Price Prediction
Predicts median house value for California housing blocks using
property, demographic, and location features, with engineered
per-household ratio features. Compares Linear Regression against
Gradient Boosting, with full geographic and correlation visualizations.

## A Note on Datasets

Several tasks specify datasets from Kaggle or hosts not reachable from
network-restricted environments (`dl.fbaipublicfiles.com` for
EmpatheticDialogues, Yahoo Finance's API in some sandboxes, Kaggle
itself). Wherever the original host was unreachable during development,
each task's `data_loader.py` / `data.py` **automatically falls back to a
realistic synthetic dataset** that preserves the same feature ranges,
distributions, and feature-target relationships as the real data — so
every pipeline runs end-to-end regardless of network access, and
switches to the real dataset automatically the moment it becomes
reachable, with zero code changes. Which source was used for a given run
is always printed to the console and recorded in that task's generated
report.

**Real data was successfully used for Tasks 1, 3, and 6** (Iris via
seaborn, UCI Heart Disease via a GitHub mirror, and California Housing
via a GitHub mirror).

## Common Project Structure

Every task (1, 2, 3, 6 — the ML pipeline tasks) follows the same layout:

```
Task-N-.../
├── README.md              # Task-specific overview, install, run instructions
├── LICENSE                 # MIT
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── notebooks/
│   └── *.ipynb              # Fully executed — real outputs embedded
├── src/
│   ├── data_loader.py        # Fetch real data + synthetic fallback
│   ├── preprocessing.py       # Cleaning, feature engineering, split
│   ├── models.py              # Model training + evaluation
│   ├── visualization.py       # All plotting functions
│   ├── analysis.py            # Auto-generated Markdown report
│   └── main.py                 # Pipeline entry point
├── outputs/
│   ├── figures/                # Saved PNG visualizations
│   └── report/                 # insights.md
└── data/                        # Cached dataset
```

Tasks 4 and 5 (the chatbot tasks) follow an adapted structure with
`prompts.py`, `safety_filters.py`, `chatbot.py`, `cli.py`, and a
`tests/` folder of `pytest` unit tests instead of the EDA/model
pipeline files, since their deliverable is conversational rather than a
trained regression/classification model.

## How to Run Any Task

Each task is fully independent:

```bash
cd Task-N-.../
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.main              # or: docker compose build && docker compose run ...
```

See each task's own `README.md` for full details, exact commands, and
result summaries.

## Submission Checklist (per task)

- [x] Jupyter Notebook — problem statement, preprocessing, EDA, model
      training/evaluation, results and insights
- [x] Clean, modular, commented code
- [x] GitHub repository with README summarizing objective, dataset,
      models, and key results
- [x] Ready for Google Classroom submission (share the repo link per task,
      or this combined repo)

## License

Each task is individually licensed under the MIT License — see the
`LICENSE` file within each task folder.
