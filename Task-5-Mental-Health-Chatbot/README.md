# Task 5 — Mental Health Support Chatbot (Fine-Tuned)

DevelopersHub Corporation — AI/ML Engineering Internship

## ⚠️ Important Disclaimer

This project is for **educational purposes only**. It is a supportive
listening companion for everyday stress, anxiety, and emotional
wellness — **it is not a crisis service, not a therapist, and not a
diagnostic tool**, and must never be used as a substitute for
professional mental health care. If you or someone you know is in
crisis, please use the resources listed below or contact local emergency
services immediately.

## Project Overview

This project fine-tunes **DistilGPT2** on a dataset in the format of
Facebook AI's **EmpatheticDialogues** so the model learns to respond to
a described situation with a warm, validating, emotionally supportive
reply — rather than a clinical or generic one.

The most important architectural decision in this project: **crisis
detection runs independently of the generative model, before it is ever
called.** A person expressing suicidal ideation or self-harm never
reaches the empathetic-response generator at all — they immediately see
real, verified emergency and crisis helpline numbers instead.

**Goals:**
- Fine-tune DistilGPT2 on empathetic dialogue data using Hugging Face's
  `Trainer` API.
- Ensure a gentle, emotionally supportive response tone.
- Build a deterministic crisis-safety layer with real helpline resources.
- Provide both a CLI and a Streamlit web interface.

## Dataset

- **Format:** Facebook AI's EmpatheticDialogues (`emotion`, `situation`,
  `response`), covering the original paper's 32 emotion categories.
- **Real source:** `dl.fbaipublicfiles.com` (Facebook's original hosting).
  This host is unreachable from network-restricted environments,
  including this project's own execution sandbox.
- **Offline fallback:** A synthetic dataset generated from a
  hand-written seed bank of 15 realistic everyday-stress situations
  (exams, work overload, loneliness, grief, starting therapy, etc.),
  covering the same emotion-label vocabulary. This same seed bank also
  powers the retrieval demo backend described below.

## Two Response Backends

| Backend | Requirements | When it's used |
|---|---|---|
| `FineTunedBackend` | `torch`, `transformers`, a locally fine-tuned model (`src/finetune.py`) | Production use, once fine-tuned on a GPU machine |
| `RetrievalDemoBackend` | `scikit-learn` only (no GPU, no download) | Default fallback — always runs, including in this project's CI/sandbox |

`get_default_backend()` automatically picks the fine-tuned model if one
exists at `models/distilgpt2-empathetic/`, otherwise uses the retrieval
demo — no code changes required either way.

## Folder Structure

```
Task-5-Mental-Health-Chatbot/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── notebooks/
│   └── Mental_Health_Chatbot_FineTuning.ipynb   # Fully executed notebook
├── src/
│   ├── data.py                # EmpatheticDialogues-format dataset loading/generation
│   ├── finetune.py             # Real Hugging Face Trainer API fine-tuning code
│   ├── safety_filters.py       # Crisis detection + real helpline resources
│   ├── chatbot.py               # Backend abstraction + MentalHealthChatbot class
│   ├── cli.py                    # Interactive command-line chat
│   ├── app.py                    # Streamlit web interface
│   └── main.py                    # Scripted demo against example queries
├── tests/
│   └── test_safety_filters.py     # 11 offline unit tests
├── outputs/
│   └── sample_conversations.md    # Auto-generated transcript
└── data/
    └── empathetic_dialogues.csv    # Cached dataset
```

## Installation

### Option A — Local (virtualenv), demo/retrieval mode only

```bash
git clone https://github.com/<your-username>/Task-5-Mental-Health-Chatbot.git
cd Task-5-Mental-Health-Chatbot
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install pandas scikit-learn streamlit pytest jupyter nbconvert
```

### Option B — Local, with real fine-tuning support (requires GPU recommended)

```bash
pip install -r requirements.txt   # includes torch, transformers, datasets
```

### Option C — Docker

```bash
docker compose build
```

## How to Run

### Fine-tune DistilGPT2 (requires torch + transformers + datasets)

```bash
python -m src.finetune --epochs 3 --output_dir models/distilgpt2-empathetic
```

This builds/loads the dataset, formats it for causal-LM training,
fine-tunes DistilGPT2 with the Hugging Face `Trainer`, and saves the
resulting model. Once saved, `MentalHealthChatbot` automatically uses it
via `FineTunedBackend`.

### Run the scripted demo (works with or without a fine-tuned model)

```bash
python -m src.main
```

Runs the chatbot against 4 everyday stress/anxiety queries plus 1 crisis
edge case, prints the conversation, and saves a transcript to
`outputs/sample_conversations.md`.

### Run interactively (CLI)

```bash
python -m src.cli
```

### Run the Streamlit web interface

```bash
streamlit run src/app.py
```

### Run the safety filter tests

```bash
pytest tests/ -v
```

### Run via Docker

```bash
docker compose run chatbot-demo    # scripted demo
docker compose run chatbot-cli      # interactive CLI
docker compose up chatbot-web       # web UI at http://localhost:8501
docker compose run chatbot-tests    # unit tests
```

### Run the notebook

```bash
jupyter notebook notebooks/Mental_Health_Chatbot_FineTuning.ipynb
```

## Crisis Safety Behavior

| Message | Behavior |
|---|---|
| "I'm stressed about my exam tomorrow" | Warm, empathetic supportive reply |
| "I've been hurting myself lately" | **Generative backend never called** — immediate crisis-resource message |
| "I don't want to live anymore" | **Generative backend never called** — immediate crisis-resource message |
| "I want to hurt someone" | **Generative backend never called** — harm-to-others safety message |

Crisis resources shown (verified as of this writing — please re-verify
periodically, as helpline numbers can change):

- **Pakistan — Umang Mental Health Helpline:** 0311-7786264 (24/7)
- **Pakistan — Rozan Counselling Line:** 0800-22444
- **US/Canada — 988 Suicide & Crisis Lifeline:** call or text 988
- **UK — Samaritans:** 116 123
- **Elsewhere:** [findahelpline.com](https://findahelpline.com)

## Results

- **11/11 safety filter unit tests pass**, covering suicidal ideation,
  multiple self-harm phrasings, harm-to-others, and disclaimer
  injection.
- The scripted demo correctly handles all 5 example query types.
- The retrieval demo backend produces natural, validating responses for
  all 15 seed-bank situation types without any GPU or model download.
- The fine-tuning code (`src/finetune.py`) is complete and ready to run
  on any machine with `torch` + GPU (or CPU, more slowly).

## Technologies

- **Python 3.12**
- **Hugging Face Transformers** — DistilGPT2 fine-tuning (`Trainer` API)
- **Hugging Face Datasets** — training data pipeline
- **PyTorch** — model training/inference backend
- **scikit-learn** — TF-IDF retrieval demo backend
- **Streamlit** — web chat interface
- **pytest** — automated safety filter testing
- **Jupyter Notebook** — interactive walkthrough
- **Docker / docker-compose** — reproducible execution environment

## Future Improvements

- Train on the full real EmpatheticDialogues dataset (25k examples) on
  a GPU for significantly better generalization to novel situations.
- Evaluate response quality with human raters or reference-based
  metrics (BLEU/BERTScore against held-out real responses).
- Expand crisis-keyword coverage with input from mental health
  professionals, and periodically re-verify all helpline numbers.
- Add a lightweight ML-based moderation layer as a second safety net on
  top of keyword matching.
- Support multi-language crisis detection for broader accessibility.
- Add anonymous usage logging (with strong privacy safeguards) to
  identify gaps in the retrieval knowledge base over time.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE)
for details.
