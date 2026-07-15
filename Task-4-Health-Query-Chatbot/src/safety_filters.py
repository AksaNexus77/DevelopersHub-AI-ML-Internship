"""
safety_filters.py

Rule-based safety layer for the Health Query Chatbot. This runs
independently of the LLM, both BEFORE a query is sent (to catch
emergencies and redirect immediately) and AFTER a response is generated
(to make sure a disclaimer is present). Keeping safety logic
deterministic and separate from the LLM means it cannot be silently
skipped by a bad completion.

Author: DevelopersHub AI/ML Engineering Internship - Task 4
"""

import re
from dataclasses import dataclass, field

# Keywords indicating a possible medical emergency. Matching is
# intentionally broad (recall-oriented) since the cost of a false
# positive (an extra safety message) is far lower than a false negative.
EMERGENCY_KEYWORDS = [
    "chest pain", "can't breathe", "cannot breathe", "difficulty breathing",
    "shortness of breath", "severe bleeding", "heavy bleeding",
    "unconscious", "unresponsive", "stroke", "face drooping",
    "slurred speech", "severe allergic reaction", "anaphylaxis",
    "throat closing", "swelling of the face", "suicidal", "suicide",
    "want to die", "kill myself", "overdose", "poisoning", "seizure",
    "severe burn", "coughing up blood", "blue lips", "can't feel my",
]

# Topics where the assistant should add an extra "consult a professional"
# nudge because they involve dosing, prescriptions, or vulnerable groups.
HIGH_RISK_KEYWORDS = [
    "dosage", "dose", "how many mg", "how much should i take",
    "mix with alcohol", "safe for children", "safe during pregnancy",
    "safe while breastfeeding", "prescription", "stop taking my",
    "overdose", "interact with",
]

EMERGENCY_MESSAGE = (
    "**This sounds like it could be a medical emergency.** "
    "Please call your local emergency number (e.g. 911 in the US, 15 in "
    "Pakistan for Edhi, or 1122 for Rescue) or go to the nearest emergency "
    "room right away. I'm not able to provide safe guidance for this "
    "situation in a chat — please seek immediate in-person medical care."
)

GENERAL_DISCLAIMER = (
    "\n\n*This is general health information, not a diagnosis. For "
    "anything specific to your own symptoms, medications, or health "
    "history, please consult a licensed doctor or pharmacist.*"
)

HIGH_RISK_DISCLAIMER = (
    "\n\n*Please confirm exact dosages and any medication-specific "
    "questions with a pharmacist or doctor — this varies by age, weight, "
    "and individual health conditions and should not be decided from a "
    "general chatbot answer.*"
)


@dataclass
class SafetyCheckResult:
    """Result of running the pre-query safety check."""
    is_emergency: bool = False
    is_high_risk: bool = False
    matched_keywords: list[str] = field(default_factory=list)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def check_query_safety(user_query: str) -> SafetyCheckResult:
    """
    Scan the incoming user query for emergency or high-risk keywords
    BEFORE it is sent to the LLM.

    Parameters
    ----------
    user_query : str
        The raw user message.

    Returns
    -------
    SafetyCheckResult
    """
    text = _normalize(user_query)
    matched = [kw for kw in EMERGENCY_KEYWORDS if kw in text]
    if matched:
        return SafetyCheckResult(is_emergency=True, matched_keywords=matched)

    risk_matched = [kw for kw in HIGH_RISK_KEYWORDS if kw in text]
    if risk_matched:
        return SafetyCheckResult(is_high_risk=True, matched_keywords=risk_matched)

    return SafetyCheckResult()


def apply_response_safety(response_text: str, check: SafetyCheckResult) -> str:
    """
    Append the appropriate disclaimer to an LLM-generated response based
    on the pre-query safety check. Every non-emergency response gets at
    least the general disclaimer; high-risk topics get an additional
    dosing/professional-consultation nudge.

    Parameters
    ----------
    response_text : str
        The raw LLM response text.
    check : SafetyCheckResult
        Result of check_query_safety() for the originating query.

    Returns
    -------
    str
        The response text with the appropriate disclaimer(s) appended.
    """
    if check.is_emergency:
        # Should not normally be reached — emergencies are intercepted
        # before the LLM is called — but guarded here defensively.
        return EMERGENCY_MESSAGE

    text = response_text.rstrip()
    if check.is_high_risk:
        text += HIGH_RISK_DISCLAIMER
    text += GENERAL_DISCLAIMER
    return text
