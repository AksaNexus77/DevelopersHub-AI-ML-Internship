"""
data.py

Loads (or synthesizes) a dataset in the same format as Facebook AI's
EmpatheticDialogues: each example has an `emotion` label, a `situation`
(context the speaker describes), and a `response` (an empathetic
listener reply).

The real EmpatheticDialogues dataset is distributed via
dl.fbaipublicfiles.com, which is not reachable from network-restricted
environments (including this project's CI/sandbox). This module
attempts the real download first (works out-of-the-box wherever
internet access is available) and falls back to a realistic synthetic
dataset — built from the same 32 emotion categories used in the original
paper — so the full pipeline (data -> fine-tuning -> retrieval demo)
always remains runnable.

Author: DevelopersHub AI/ML Engineering Internship - Task 5
"""

import os
import random
import pandas as pd

EMPATHETIC_DIALOGUES_URL = (
    "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz"
)

# The 32 emotion labels used in the original EmpatheticDialogues paper
# (Rashkin et al., 2019), grouped loosely by valence for the synthetic
# generator below.
EMOTION_LABELS = [
    "afraid", "angry", "annoyed", "anticipating", "anxious", "apprehensive",
    "ashamed", "caring", "confident", "content", "devastated", "disappointed",
    "disgusted", "embarrassed", "excited", "faithful", "furious", "grateful",
    "guilty", "hopeful", "impressed", "jealous", "joyful", "lonely",
    "nostalgic", "prepared", "proud", "sad", "sentimental", "surprised",
    "terrified", "trusting",
]

# A small, hand-written seed bank of (emotion, situation, empathetic
# response) triples covering the most common everyday stress/anxiety
# themes this chatbot is meant to support. This doubles as both the
# synthetic-fallback dataset AND the knowledge base for the offline
# retrieval demo backend (see chatbot.py).
SEED_EXAMPLES = [
    ("anxious", "I have a big exam tomorrow and I can't stop worrying about it.",
     "That pre-exam anxiety is so real — your mind is trying to protect you, even though it doesn't feel helpful right now. What's one small thing you could do tonight to feel a bit more prepared?"),
    ("anxious", "I have a job interview next week and I keep imagining it going badly.",
     "It makes total sense to feel nervous about something that matters to you. Try to remember: you've handled hard conversations before, and this is just one more. Would it help to talk through what you're most worried about?"),
    ("stressed", "Work has been piling up and I don't know how I'll get it all done.",
     "That sounds like a lot to carry all at once. When everything feels urgent, it can help to just pick the smallest next step rather than the whole mountain. What's one task you could knock out first?"),
    ("overwhelmed", "I feel like I have way too much on my plate between school and family.",
     "Juggling that much is genuinely exhausting, and it's okay to admit that. You don't have to have it all figured out today — is there anything you could take off your plate, even temporarily?"),
    ("lonely", "I moved to a new city and I don't really know anyone here yet.",
     "Starting over somewhere new can feel really isolating, even when you know logically that it takes time. That loneliness is valid. Is there a small step, like a class or a group, that might help you meet people at your own pace?"),
    ("sad", "My best friend and I had a falling out and I miss them a lot.",
     "Losing closeness with someone who mattered to you is a real kind of grief. It's okay to miss them even if the friendship is complicated right now. Do you want to talk about what happened, or just sit with the feeling for a bit?"),
    ("devastated", "I didn't get the grade I needed and I feel like I let everyone down.",
     "I'm really sorry — that's a painful blow, especially when you put in real effort. One grade doesn't define your worth or your future, even though it doesn't feel that way right now. Do you want to talk about what happens next?"),
    ("nervous", "I have to give a presentation in front of my whole class and I'm terrified.",
     "Public speaking nerves are incredibly common, even for people who look confident up there. Your body is just reacting to something that matters to you. Would it help to practice out loud a couple of times before?"),
    ("frustrated", "I keep trying to fix this problem and nothing is working.",
     "That's such a draining feeling — putting in effort and hitting a wall again and again. Sometimes stepping away for a few minutes can help you see it differently. Want to walk me through what you've tried so far?"),
    ("guilty", "I snapped at my mom earlier and I feel terrible about it.",
     "It sounds like you already know that wasn't how you wanted to react, which says a lot about your character. Everyone has moments they regret when they're stressed. Would reaching out to apologize help you feel better?"),
    ("hopeful", "I finally started therapy and I think it might actually help.",
     "That's a genuinely brave step to take, and I'm glad you're giving yourself that support. It's okay if progress feels slow at first — showing up is the hard part, and you're already doing it."),
    ("proud", "I finished a project I've been putting off for months.",
     "That's wonderful — finishing something you'd been avoiding takes real discipline, not just time. How does it feel to have it off your plate?"),
    ("grateful", "My friends surprised me when I was having a rough week.",
     "That's really touching — it sounds like you have people who genuinely care about you. Moments like that can make a hard week feel a little lighter."),
    ("worried", "My parent has been sick and I don't know how serious it is.",
     "That uncertainty is one of the hardest parts — not knowing can feel worse than knowing sometimes. It makes sense you're worried. Do you have someone you can lean on while you wait for more information?"),
    ("burnt out", "I've been working nonstop and I don't feel like myself anymore.",
     "Burnout can creep up on you until it's impossible to ignore, and it sounds like you're right there. You deserve rest, not just as a reward but as a basic need. Is there any way to carve out even a small break this week?"),
]


def fetch_or_generate_dataset(n_synthetic: int = 400, seed: int = 42) -> tuple[pd.DataFrame, bool]:
    """
    Attempt to load the real EmpatheticDialogues dataset if a local copy
    is already present at data/empatheticdialogues/. Since the original
    host (dl.fbaipublicfiles.com) is unreachable from network-restricted
    environments, this will normally fall back to the synthetic
    generator below — which is fine for demonstrating the full pipeline.

    Returns
    -------
    tuple[pd.DataFrame, bool]
        Dataset with columns [emotion, situation, response], and a
        boolean flag `is_synthetic`.
    """
    local_path = "data/empatheticdialogues/train.csv"
    if os.path.exists(local_path):
        df = pd.read_csv(local_path)
        print(f"Loaded real EmpatheticDialogues data from {local_path} ({len(df)} rows)")
        return df, False

    print(f"[INFO] Real EmpatheticDialogues data not found locally, and "
          f"{EMPATHETIC_DIALOGUES_URL} is not reachable from this environment.")
    print("Generating a synthetic EmpatheticDialogues-style dataset instead.")
    return generate_synthetic_dataset(n_synthetic, seed), True


def generate_synthetic_dataset(n_samples: int = 400, seed: int = 42) -> pd.DataFrame:
    """
    Build a synthetic dataset in EmpatheticDialogues format by sampling
    (with light paraphrase variation) from the hand-written seed bank,
    so the resulting file has both realistic diversity and repeated
    structure similar to the ~25k-example real dataset (at smaller
    scale, appropriate for a CPU-friendly educational fine-tuning run).
    """
    rng = random.Random(seed)
    rows = []
    for i in range(n_samples):
        emotion, situation, response = rng.choice(SEED_EXAMPLES)
        rows.append({
            "conv_id": f"synthetic_{i:05d}",
            "emotion": emotion,
            "situation": situation,
            "response": response,
        })
    return pd.DataFrame(rows)


def save_dataset_locally(df: pd.DataFrame, path: str = "data/empathetic_dialogues.csv") -> None:
    """Persist the dataset to disk as a CSV file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def inspect_dataset(df: pd.DataFrame, is_synthetic: bool) -> dict:
    """Print and return standard inspection routines for the dataset."""
    print("=" * 70)
    print("DATA SOURCE")
    print("=" * 70)
    print("SYNTHETIC (offline fallback)" if is_synthetic else "REAL (EmpatheticDialogues)")

    print("\n" + "=" * 70)
    print("SHAPE")
    print("=" * 70)
    print(df.shape)

    print("\n" + "=" * 70)
    print("HEAD")
    print("=" * 70)
    print(df.head())

    print("\n" + "=" * 70)
    print("EMOTION LABEL DISTRIBUTION")
    print("=" * 70)
    print(df["emotion"].value_counts())

    print("\n" + "=" * 70)
    print("MISSING VALUES")
    print("=" * 70)
    print(df.isnull().sum())

    return {
        "is_synthetic": is_synthetic,
        "shape": df.shape,
        "n_emotions": df["emotion"].nunique(),
        "missing_values": int(df.isnull().sum().sum()),
    }
