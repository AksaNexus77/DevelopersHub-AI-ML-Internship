# Task 4 — General Health Query Chatbot (Prompt Engineering Based)

DevelopersHub Corporation — AI/ML Engineering Internship

## Project Overview

A chatbot that answers general health questions in a friendly, clear
way, built around a carefully engineered system prompt and a
**deterministic, LLM-independent safety layer**. The safety layer
detects medical emergencies and high-risk (dosage/prescription)
questions using keyword matching — before the LLM is even called for
emergencies — so safe behavior can never be silently skipped by a bad
model completion.

**Goals:**
- Design a system prompt that produces friendly, non-diagnostic,
  plain-language health answers.
- Build safety filters that intercept emergencies and flag high-risk
  topics for extra disclaimers.
- Support real LLM backends (OpenAI GPT-3.5, Hugging Face
  Mistral-7B-Instruct) with automatic selection based on available API
  keys.
- Remain fully runnable and testable with **zero API key and zero
  network access** via an offline demo backend.

## How It Works

```
User query
   │
   ▼
Safety pre-check (keyword-based, deterministic)
   │
   ├── Emergency detected? ──► Return emergency redirect immediately
   │                            (LLM is never called)
   │
   └── Not an emergency ──► Build prompt (system + history + query)
                                   │
                                   ▼
                          LLM backend (OpenAI / HF / offline demo)
                                   │
                                   ▼
                        Append disclaimer(s) based on safety check
                                   │
                                   ▼
                              Final response
```

## Folder Structure

```
Task-4-Health-Query-Chatbot/
├── README.md
├── LICENSE
├── requirements.txt
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── notebooks/
│   └── Health_Chatbot_Demo.ipynb   # Fully executed notebook
├── src/
│   ├── prompts.py                   # System prompt + message building
│   ├── safety_filters.py            # Emergency/high-risk detection + disclaimers
│   ├── chatbot.py                   # Backend abstraction + HealthChatbot class
│   ├── cli.py                        # Interactive command-line chat
│   └── main.py                        # Scripted demo against example queries
├── tests/
│   └── test_safety_filters.py        # 11 offline unit tests
└── outputs/
    └── sample_conversations.md       # Auto-generated transcript
```

## Installation

### Option A — Local (virtualenv)

```bash
git clone https://github.com/<your-username>/Task-4-Health-Query-Chatbot.git
cd Task-4-Health-Query-Chatbot
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # optional — add a real API key here
```

### Option B — Docker

```bash
docker compose build
```

## Enabling a Real LLM (optional)

By default (no API key), the chatbot uses a small **offline demo
backend** that recognizes a handful of example topics — this keeps the
whole project runnable with zero cost or network access.

To use a real LLM, set **one** of these in `.env`:

```bash
# Option 1: OpenAI GPT-3.5-turbo
OPENAI_API_KEY=sk-...

# Option 2: Hugging Face (free tier) — Mistral-7B-Instruct
HF_TOKEN=hf_...
```

The backend is selected automatically at runtime — no code changes
needed. OpenAI is tried first if both are set.

## How to Run

### Run the scripted demo

```bash
python -m src.main
```

Runs the chatbot against the task's example queries plus two safety
edge cases (a dosage question and an emergency), prints the
conversation, and saves a transcript to `outputs/sample_conversations.md`.

### Run interactively

```bash
python -m src.cli
```

### Run the safety filter tests

```bash
pytest tests/ -v
```

### Run via Docker

```bash
docker compose run chatbot-demo       # scripted demo
docker compose run chatbot-cli        # interactive chat
docker compose run chatbot-tests      # unit tests
docker compose up chatbot-streamlit # Streamlit UI (browser)
```

### Run Streamlit (UI)

```bash
streamlit run src/streamlit_app.py --server.address=0.0.0.0 --server.port=8501
```

Then open: http://localhost:8501


### Run the notebook

```bash
jupyter notebook notebooks/Health_Chatbot_Demo.ipynb
```

## Example Queries & Safety Behavior

| Query | Behavior |
|---|---|
| "What causes a sore throat?" | Friendly general explanation + general disclaimer |
| "Is paracetamol safe for children?" | General explanation + **high-risk disclaimer** (dosage/children) |
| "How many mg of paracetamol should I give my 5-year-old?" | Same as above — high-risk flagged |
| "I'm having severe chest pain and can't breathe." | **LLM is never called** — immediate emergency redirect |

## Results

- **11/11 safety filter unit tests pass**, covering emergency detection
  (chest pain, breathing difficulty, suicidal ideation), high-risk
  detection (dosage, children, pregnancy), disclaimer injection, and
  case-insensitivity.
- The scripted demo correctly handles all 4 example query types (normal,
  high-risk, and emergency) as shown above.
- Backend abstraction is production-ready: swapping in a real API key
  requires zero code changes.

## Technologies

- **Python 3.12**
- **OpenAI Python SDK** — GPT-3.5-turbo backend
- **huggingface_hub** — Mistral-7B-Instruct backend (free tier)
- **pytest** — automated safety filter testing
- **python-dotenv** — environment variable management
- **Jupyter Notebook** — interactive walkthrough
- **Docker / docker-compose** — reproducible execution environment

## Future Improvements

- Expand emergency/high-risk keyword lists and validate them against
  real clinical triage guidelines.
- Add a lightweight ML-based moderation/toxicity classifier as a second
  safety layer on top of keyword matching.
- Log flagged (emergency/high-risk) queries for human review (with
  privacy safeguards).
- Add streaming responses for a more natural chat experience.
- Build a simple Streamlit or web front-end for non-technical users.
- Add multi-language support for broader accessibility.

## Disclaimer

This project is for **educational purposes only**. It is not a medical
device and must never be used as a substitute for professional medical
diagnosis, advice, or emergency care.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE)
for details.
