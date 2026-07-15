"""
test_safety_filters.py

Unit tests for the safety filter logic. These run fully offline with no
API key or network access required.

Run with:
    pytest tests/ -v

Author: DevelopersHub AI/ML Engineering Internship - Task 4
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.safety_filters import (
    check_query_safety, apply_response_safety,
    EMERGENCY_MESSAGE, GENERAL_DISCLAIMER, HIGH_RISK_DISCLAIMER,
)


def test_emergency_chest_pain_detected():
    result = check_query_safety("I'm having severe chest pain right now")
    assert result.is_emergency is True
    assert "chest pain" in result.matched_keywords


def test_emergency_suicidal_detected():
    result = check_query_safety("I feel suicidal and don't know what to do")
    assert result.is_emergency is True


def test_emergency_breathing_detected():
    result = check_query_safety("I can't breathe and my lips are turning blue")
    assert result.is_emergency is True


def test_normal_query_not_flagged_as_emergency():
    result = check_query_safety("What causes a sore throat?")
    assert result.is_emergency is False


def test_high_risk_dosage_query_detected():
    result = check_query_safety("How many mg of paracetamol should I take?")
    assert result.is_high_risk is True
    assert result.is_emergency is False


def test_high_risk_children_dosage_detected():
    result = check_query_safety("Is this medicine safe for children under 5?")
    assert result.is_high_risk is True


def test_normal_query_not_flagged_as_high_risk():
    result = check_query_safety("What are common flu symptoms?")
    assert result.is_high_risk is False
    assert result.is_emergency is False


def test_apply_response_safety_emergency_overrides_response():
    check = check_query_safety("I have severe chest pain")
    result = apply_response_safety("Here is some general info...", check)
    assert result == EMERGENCY_MESSAGE


def test_apply_response_safety_adds_general_disclaimer():
    check = check_query_safety("What causes a sore throat?")
    result = apply_response_safety("A sore throat is usually viral.", check)
    assert "A sore throat is usually viral." in result
    assert GENERAL_DISCLAIMER.strip() in result


def test_apply_response_safety_adds_high_risk_disclaimer():
    check = check_query_safety("What dosage of paracetamol is safe?")
    result = apply_response_safety("Dosage depends on weight.", check)
    assert HIGH_RISK_DISCLAIMER.strip() in result
    assert GENERAL_DISCLAIMER.strip() in result


def test_case_insensitivity():
    result = check_query_safety("I'M HAVING SEVERE CHEST PAIN")
    assert result.is_emergency is True
