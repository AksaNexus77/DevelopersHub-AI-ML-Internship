"""
chatbot.py

Core chatbot logic: routes a user query through the safety filter, then
to an LLM backend (OpenAI GPT-4o-mini, Google Gemini, Hugging Face Mistral-7B-Instruct, or
an offline rule-based demo backend), then applies the appropriate
disclaimer to the response.

Backend selection is automatic based on available API credentials:
    1. OPENAI_API_KEY set        -> OpenAIBackend (GPT-4o-mini)
    2. GEMINI_API_KEY set        -> GeminiBackend (Gemini-1.5-Flash)
    3. HF_TOKEN set                -> HuggingFaceBackend (Mistral-7B-Instruct)
    4. Neither set                  -> OfflineDemoBackend (no network needed)

This keeps the project fully runnable and testable without any API key,
while being production-ready the moment a real key is supplied.

Author: DevelopersHub AI/ML Engineering Internship - Task 4
"""

import os
from abc import ABC, abstractmethod

from src.prompts import build_messages, SYSTEM_PROMPT
from src.safety_filters import check_query_safety, apply_response_safety, EMERGENCY_MESSAGE


def _extract_text_from_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


class LLMBackend(ABC):
    """Abstract base class for a chat-completion backend."""

    name: str = "base"

    @abstractmethod
    def complete(self, messages: list[dict]) -> str:
        """Send messages to the LLM and return the assistant's reply text."""
        raise NotImplementedError


class OpenAIBackend(LLMBackend):
    """Backend using OpenAI's GPT-4o-mini via the official SDK."""

    name = "OpenAI GPT-4o-mini"

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.4):
        from openai import OpenAI  # imported lazily so the package is optional
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model
        self.temperature = temperature

    def complete(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=400,
        )
        return response.choices[0].message.content.strip()


class GeminiBackend(LLMBackend):
    """Backend using Google Gemini via the google-generativeai SDK."""

    name = "Google Gemini (Gemini-1.5-Flash)"

    def __init__(self, model: str = "gemini-1.5-flash", temperature: float = 0.4):
        import google.generativeai as genai
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        self.model_name = model
        self.temperature = temperature
        self._genai = genai

    def complete(self, messages: list[dict]) -> str:
        genai = self._genai
        system_prompt = next(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]

        history = []
        for m in turns[:-1]:
            text = _extract_text_from_content(m["content"])
            if text:
                history.append({"role": m["role"], "parts": [text]})

        last_turn = turns[-1]
        last_text = _extract_text_from_content(last_turn["content"])

        model = genai.GenerativeModel(
            self.model_name,
            system_instruction=system_prompt,
            generation_config={"temperature": self.temperature, "max_output_tokens": 400},
        )
        chat = model.start_chat(history=history)
        response = chat.send_message(last_text)
        return response.text.strip()


class HuggingFaceBackend(LLMBackend):
    """Backend using a free open-source instruction-tuned model via the
    Hugging Face Inference API (default: Mistral-7B-Instruct)."""

    name = "Hugging Face Mistral-7B-Instruct"

    def __init__(self, model: str = "mistralai/Mistral-7B-Instruct-v0.2", temperature: float = 0.4):
        from huggingface_hub import InferenceClient  # imported lazily
        self.client = InferenceClient(model=model, token=os.environ["HF_TOKEN"])
        self.temperature = temperature

    def complete(self, messages: list[dict]) -> str:
        system = next(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        prompt = f"<s>[INST] {system}\n\n"
        for m in turns[:-1]:
            text = _extract_text_from_content(m["content"])
            prefix = "User" if m["role"] == "user" else "Assistant"
            prompt += f"{prefix}: {text}\n"
        last_text = _extract_text_from_content(turns[-1]["content"])
        prompt += f"User: {last_text} [/INST]"

        response = self.client.text_generation(
            prompt, max_new_tokens=400, temperature=self.temperature
        )
        return response.strip()


class OfflineDemoBackend(LLMBackend):
    """
    Deterministic, rule-based fallback backend used when no API key is
    configured (e.g. this sandboxed environment, or first-time local
    testing). It matches the user's query against a small library of
    common general-health topics and returns a pre-written, doctor-style
    friendly answer, so the full pipeline — prompt construction, safety
    filtering, disclaimer injection, conversation loop — can be
    demonstrated and unit-tested end-to-end without any network access
    or API cost.

    This is NOT a substitute for a real LLM in production: it only
    recognizes a fixed set of example topics. Swap in OpenAIBackend or
    HuggingFaceBackend by setting OPENAI_API_KEY or HF_TOKEN.
    """

    name = "Offline Demo Backend (rule-based, no API key required)"

    _TOPIC_RESPONSES = {
        "sore throat": (
            "A sore throat is most often caused by a viral infection like "
            "the common cold or flu, though it can also come from "
            "bacterial infections (like strep throat), allergies, dry air, "
            "or irritants such as smoke. Most viral sore throats improve "
            "within a few days with rest, warm fluids, throat lozenges, "
            "and staying hydrated. If it lasts more than a week, comes "
            "with a high fever, or makes it hard to swallow or breathe, "
            "it's a good idea to see a doctor."
        ),
        "paracetamol": (
            "Paracetamol (acetaminophen) is generally considered one of "
            "the safer over-the-counter pain and fever medicines for "
            "children when dosed correctly for their age and weight, and "
            "it's widely recommended by pediatricians. That said, the "
            "correct dose varies a lot by age and weight, and giving too "
            "much can be harmful, so it's important to follow the "
            "packaging instructions closely or check with a pharmacist "
            "or your child's doctor before giving it, especially for "
            "infants."
        ),
        "flu": (
            "Common flu symptoms include sudden fever, chills, body "
            "aches, fatigue, headache, dry cough, and sometimes a sore "
            "throat or congestion. It usually comes on more suddenly and "
            "feels more intense than a common cold. Most healthy adults "
            "recover with rest and fluids within a week or two, but "
            "young children, older adults, pregnant people, and those "
            "with chronic conditions should watch for worsening symptoms "
            "and consider seeing a doctor early."
        ),
        "headache": (
            "Most headaches are tension-type headaches, often linked to "
            "stress, poor posture, dehydration, or eye strain, and "
            "usually respond well to rest, hydration, and over-the-counter "
            "pain relief. Migraines are a different, more intense type "
            "often with nausea or light sensitivity. If a headache is "
            "sudden and severe ('the worst headache of your life'), or "
            "comes with confusion, vision changes, or a stiff neck, seek "
            "medical care promptly."
        ),
        "cold": (
            "The common cold is caused by any of over 200 different "
            "viruses and typically causes a runny or stuffy nose, "
            "sneezing, sore throat, and mild cough. It usually resolves "
            "on its own within 7-10 days. Rest, fluids, and "
            "over-the-counter symptom relief are generally enough; see a "
            "doctor if symptoms last more than 10 days or get "
            "significantly worse instead of better."
        ),
    }

    _FALLBACK_RESPONSE = (
        "That's a good general health question. In the full version of "
        "this assistant (connected to a real language model via OpenAI, "
        "Gemini, or Hugging Face), I would generate a detailed, tailored "
        "answer here. This offline demo only recognizes a small set of "
        "example topics (sore throat, paracetamol, flu, headache, common "
        "cold) so the pipeline can run without an API key — please "
        "configure OPENAI_API_KEY, GEMINI_API_KEY, or HF_TOKEN to get "
        "full LLM-generated answers to any health question."
    )

    def complete(self, messages: list[dict]) -> str:
        user_message = _extract_text_from_content(messages[-1]["content"]).lower()
        for topic, answer in self._TOPIC_RESPONSES.items():
            if topic in user_message:
                return answer
        return self._FALLBACK_RESPONSE


def get_default_backend() -> LLMBackend:
    """
    Select the best available backend based on environment variables.
    Order of preference: OpenAI -> Gemini -> Hugging Face -> Offline demo.
    """
    if os.environ.get("OPENAI_API_KEY"):
        try:
            return OpenAIBackend()
        except Exception as exc:
            print(f"[WARNING] Failed to initialize OpenAI backend: {exc}")

    if os.environ.get("GEMINI_API_KEY"):
        try:
            return GeminiBackend()
        except Exception as exc:
            print(f"[WARNING] Failed to initialize Gemini backend: {exc}")

    if os.environ.get("HF_TOKEN"):
        try:
            return HuggingFaceBackend()
        except Exception as exc:
            print(f"[WARNING] Failed to initialize Hugging Face backend: {exc}")

    return OfflineDemoBackend()


class HealthChatbot:
    """
    High-level chatbot orchestrator: safety check -> LLM completion ->
    disclaimer injection, with optional conversation history.
    """

    def __init__(self, backend: LLMBackend | None = None, keep_history: bool = True):
        self.backend = backend or get_default_backend()
        self.keep_history = keep_history
        self.history: list[dict] = []
        print(f"HealthChatbot initialized with backend: {self.backend.name}")

    def ask(self, user_query: str, image_data: str | None = None, image_mime: str = "image/png") -> str:
        """
        Process a single user query end-to-end and return the final,
        safety-checked response text.
        """
        safety = check_query_safety(user_query)

        if safety.is_emergency:
            response = EMERGENCY_MESSAGE
        else:
            messages = build_messages(
                user_query,
                self.history if self.keep_history else None,
                image_data,
                image_mime,
            )
            raw_response = self.backend.complete(messages)
            response = apply_response_safety(raw_response, safety)

        if self.keep_history and not safety.is_emergency:
            self.history.append({"role": "user", "content": user_query})
            self.history.append({"role": "assistant", "content": response})

        return response
