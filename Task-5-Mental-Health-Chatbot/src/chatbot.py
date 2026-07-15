"""
chatbot.py

Core chatbot logic: crisis safety check -> response generation ->
disclaimer injection. Two backends are provided:

1. FineTunedBackend — loads a locally fine-tuned DistilGPT2 checkpoint
   (produced by finetune.py) and generates a response via
   text-generation. Requires torch + transformers and a trained model
   directory.

2. RetrievalDemoBackend — a lightweight, dependency-light backend that
   requires no torch, no GPU, and no model download. It uses TF-IDF +
   cosine similarity (scikit-learn) to retrieve the closest matching
   situation from the seed empathetic-dialogue bank and returns its
   paired supportive response. This is what actually runs in
   network/compute-restricted environments (including this project's
   own CI sandbox) and is the default backend when no fine-tuned model
   is found, so the full pipeline is always testable end-to-end.

Author: DevelopersHub AI/ML Engineering Internship - Task 5
"""

import os
from abc import ABC, abstractmethod

from src.safety_filters import check_query_safety, apply_response_safety, CRISIS_RESOURCES_MESSAGE
from src.data import SEED_EXAMPLES


class ResponseBackend(ABC):
    """Abstract base class for a supportive-response generator."""

    name: str = "base"

    @abstractmethod
    def respond(self, user_message: str, history: list[dict] | None = None) -> str:
        raise NotImplementedError


class FineTunedBackend(ResponseBackend):
    """
    Backend that loads a DistilGPT2 model fine-tuned on empathetic
    dialogues (via finetune.py) and generates a response by continuing
    the "Situation: ... \\nSupportive response:" prompt format used
    during training.
    """

    name = "Fine-Tuned DistilGPT2 (local checkpoint)"

    def __init__(self, model_dir: str = "models/distilgpt2-empathetic", max_new_tokens: int = 80):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                f"No fine-tuned model found at '{model_dir}'. Run "
                f"`python -m src.finetune` first, or use RetrievalDemoBackend."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.torch = torch

    def respond(self, user_message: str, history: list[dict] | None = None) -> str:
        prompt = f"Situation: {user_message}\nSupportive response:"
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with self.torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                top_p=0.9,
                temperature=0.8,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        full_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        response = full_text.split("Supportive response:", 1)[-1].strip()
        return response


class RetrievalDemoBackend(ResponseBackend):
    """
    Dependency-light fallback backend: retrieves the most similar
    situation from the seed empathetic-dialogue bank using TF-IDF +
    cosine similarity, and returns its paired supportive response
    (lightly personalized by echoing back a fragment of the user's
    message). Requires only scikit-learn — no torch, no GPU, no model
    download — so it always runs, including in this project's own CI /
    sandbox environment.
    """

    name = "Retrieval Demo Backend (TF-IDF, no GPU/model download required)"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.situations = [ex[1] for ex in SEED_EXAMPLES]
        self.responses = [ex[2] for ex in SEED_EXAMPLES]
        self.emotions = [ex[0] for ex in SEED_EXAMPLES]

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.situation_vectors = self.vectorizer.fit_transform(self.situations)

    def respond(self, user_message: str, history: list[dict] | None = None) -> str:
        from sklearn.metrics.pairwise import cosine_similarity

        query_vector = self.vectorizer.transform([user_message])
        similarities = cosine_similarity(query_vector, self.situation_vectors)[0]
        best_idx = similarities.argmax()

        if similarities[best_idx] < 0.05:
            return (
                "Thank you for sharing that with me. It sounds like you're "
                "dealing with something difficult. I'm still learning, so I "
                "don't have a tailored response for this exact situation yet "
                "— but I'm listening, and it's okay to keep talking about "
                "what's on your mind."
            )
        return self.responses[best_idx]


def get_default_backend() -> ResponseBackend:
    """
    Select the best available backend: a fine-tuned local model if one
    exists at the default path, otherwise the offline retrieval demo.
    """
    default_model_dir = "models/distilgpt2-empathetic"
    if os.path.isdir(default_model_dir):
        try:
            return FineTunedBackend(default_model_dir)
        except Exception as exc:
            print(f"[WARNING] Failed to load fine-tuned model: {exc}")

    return RetrievalDemoBackend()


class MentalHealthChatbot:
    """
    High-level orchestrator: crisis safety check -> backend response ->
    disclaimer injection, with conversation history.
    """

    def __init__(self, backend: ResponseBackend | None = None, keep_history: bool = True):
        self.backend = backend or get_default_backend()
        self.keep_history = keep_history
        self.history: list[dict] = []
        print(f"MentalHealthChatbot initialized with backend: {self.backend.name}")

    def ask(self, user_message: str) -> str:
        """
        Process a single user message end-to-end and return the final,
        safety-checked response text.
        """
        safety = check_query_safety(user_message)

        if safety.is_crisis or safety.is_harm_to_others:
            # Crisis messages are intercepted BEFORE the generative
            # backend is called at all.
            response = apply_response_safety("", safety)
        else:
            raw_response = self.backend.respond(user_message, self.history if self.keep_history else None)
            response = apply_response_safety(raw_response, safety)

        if self.keep_history and not (safety.is_crisis or safety.is_harm_to_others):
            self.history.append({"role": "user", "content": user_message})
            self.history.append({"role": "assistant", "content": response})

        return response
