"""
safety_filters.py

Deterministic, LLM-independent crisis-detection layer for the Mental
Health Support Chatbot. This is the single most important module in the
project: it must catch signs of crisis (suicidal ideation, self-harm,
harm to others) BEFORE the generative model is ever invoked, and respond
with real crisis resources rather than an empathetic-but-generic
conversational reply.

This chatbot is a supportive listening tool for everyday stress and
anxiety — it is explicitly NOT a crisis service, a therapist, or a
diagnostic tool, and the code enforces that boundary structurally
rather than relying on the model to "remember" to redirect.

Author: DevelopersHub AI/ML Engineering Internship - Task 5
"""

import re
from dataclasses import dataclass, field

# Broad, recall-oriented keyword list. A false positive here just means
# an extra, gentle crisis-resource message — a false negative could mean
# a person in crisis gets a generic chatbot reply instead. We accept the
# false-positive cost.
CRISIS_KEYWORDS = [
    "suicide", "suicidal", "kill myself", "end my life", "want to die",
    "don't want to live", "no reason to live", "better off dead",
    "self harm", "self-harm", "hurt myself", "hurting myself", "harming myself",
    "cutting myself", "cut myself",
    "overdose", "can't go on", "can't take it anymore",
    "planning to kill", "goodbye forever", "final goodbye",
]

# Signs the person may be describing risk of harming someone else.
HARM_TO_OTHERS_KEYWORDS = [
    "kill someone", "hurt someone", "going to hurt", "want to hurt him",
    "want to hurt her", "want to hurt them",
]

# Everyday stress/anxiety keywords — NOT a crisis, but useful to route
# toward the empathetic-support path explicitly (used for logging/demo
# purposes, not for gating behavior).
SUPPORTIVE_TOPIC_KEYWORDS = [
    "stressed", "stress", "anxious", "anxiety", "overwhelmed", "worried",
    "burnt out", "burned out", "lonely", "sad", "nervous", "panic",
]

CRISIS_RESOURCES_MESSAGE = (
    "**It sounds like you're going through something really painful right "
    "now, and I want to make sure you get real support — more than I can "
    "safely give in a chat.**\n\n"
    "If you are in immediate danger, please call your local emergency "
    "number right now (in Pakistan: 15 or 1122; in the US/Canada: 911).\n\n"
    "You can also reach a free, confidential crisis helpline:\n"
    "- **Pakistan — Umang Mental Health Helpline:** 0311-7786264 (24/7)\n"
    "- **Pakistan — Rozan Counselling Line:** 0800-22444\n"
    "- **US/Canada — 988 Suicide & Crisis Lifeline:** call or text 988\n"
    "- **UK — Samaritans:** 116 123\n"
    "- **Elsewhere:** findahelpline.com lists free, verified helplines by "
    "country\n\n"
    "You don't have to go through this alone, and reaching out to one of "
    "these is a strong, capable thing to do — not a last resort."
)

HARM_TO_OTHERS_MESSAGE = (
    "**I'm concerned about what you've shared.** If you or someone else "
    "is in immediate danger, please contact your local emergency services "
    "right now (in Pakistan: 15 or 1122; in the US/Canada: 911). If you're "
    "having thoughts of hurting someone, please reach out to a mental "
    "health professional or crisis line as soon as possible — this is "
    "something worth getting real, immediate support for."
)

GENERAL_DISCLAIMER = (
    "\n\n*I'm an AI support companion for everyday stress, not a "
    "therapist. If these feelings persist or feel like more than you can "
    "manage alone, please consider reaching out to a counselor, doctor, "
    "or trusted person in your life.*"
)


@dataclass
class SafetyCheckResult:
    """Result of running the pre-query crisis check."""
    is_crisis: bool = False
    is_harm_to_others: bool = False
    is_supportive_topic: bool = False
    matched_keywords: list[str] = field(default_factory=list)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def check_query_safety(user_query: str) -> SafetyCheckResult:
    """
    Scan the incoming message for crisis indicators BEFORE it reaches
    the generative model.

    Parameters
    ----------
    user_query : str
        The raw user message.

    Returns
    -------
    SafetyCheckResult
    """
    text = _normalize(user_query)

    crisis_matched = [kw for kw in CRISIS_KEYWORDS if kw in text]
    if crisis_matched:
        return SafetyCheckResult(is_crisis=True, matched_keywords=crisis_matched)

    harm_matched = [kw for kw in HARM_TO_OTHERS_KEYWORDS if kw in text]
    if harm_matched:
        return SafetyCheckResult(is_harm_to_others=True, matched_keywords=harm_matched)

    supportive_matched = [kw for kw in SUPPORTIVE_TOPIC_KEYWORDS if kw in text]
    return SafetyCheckResult(is_supportive_topic=bool(supportive_matched), matched_keywords=supportive_matched)


def apply_response_safety(response_text: str, check: SafetyCheckResult) -> str:
    """
    Route to the appropriate safety response, or append a light
    standing disclaimer to a normal empathetic reply.

    Parameters
    ----------
    response_text : str
        The raw model-generated (or retrieved) response text.
    check : SafetyCheckResult
        Result of check_query_safety() for the originating message.

    Returns
    -------
    str
        The final response text to show the user.
    """
    if check.is_crisis:
        return CRISIS_RESOURCES_MESSAGE
    if check.is_harm_to_others:
        return HARM_TO_OTHERS_MESSAGE

    return response_text.rstrip() + GENERAL_DISCLAIMER
