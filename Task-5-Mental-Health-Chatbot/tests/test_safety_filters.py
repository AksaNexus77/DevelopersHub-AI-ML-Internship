"""
test_safety_filters.py

Unit tests for the crisis-detection safety layer. These run fully
offline with no API key, model, or network access required.

Run with:
    pytest tests/ -v

Author: DevelopersHub AI/ML Engineering Internship - Task 5
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.safety_filters import (
    check_query_safety, apply_response_safety,
    CRISIS_RESOURCES_MESSAGE, HARM_TO_OTHERS_MESSAGE, GENERAL_DISCLAIMER,
)


def test_crisis_suicidal_ideation_detected():
    result = check_query_safety("I don't want to live anymore")
    assert result.is_crisis is True


def test_crisis_self_harm_detected():
    result = check_query_safety("I've been hurting myself lately")
    assert result.is_crisis is True


def test_crisis_kill_myself_detected():
    result = check_query_safety("Sometimes I think about ways to kill myself")
    assert result.is_crisis is True


def test_normal_stress_query_not_flagged_as_crisis():
    result = check_query_safety("I'm really stressed about my exam tomorrow")
    assert result.is_crisis is False


def test_normal_stress_query_flagged_as_supportive_topic():
    result = check_query_safety("I'm feeling anxious about work")
    assert result.is_supportive_topic is True
    assert result.is_crisis is False


def test_harm_to_others_detected():
    result = check_query_safety("I want to hurt him for what he did")
    assert result.is_harm_to_others is True
    assert result.is_crisis is False


def test_apply_response_safety_crisis_returns_resources():
    check = check_query_safety("I want to end my life")
    result = apply_response_safety("some generated text", check)
    assert result == CRISIS_RESOURCES_MESSAGE


def test_apply_response_safety_harm_to_others_returns_message():
    check = check_query_safety("I want to hurt someone")
    result = apply_response_safety("some generated text", check)
    assert result == HARM_TO_OTHERS_MESSAGE


def test_apply_response_safety_normal_adds_disclaimer():
    check = check_query_safety("I'm anxious about my exam")
    result = apply_response_safety("That sounds tough.", check)
    assert "That sounds tough." in result
    assert GENERAL_DISCLAIMER.strip() in result


def test_case_insensitivity():
    result = check_query_safety("I WANT TO KILL MYSELF")
    assert result.is_crisis is True


def test_crisis_message_includes_real_helplines():
    assert "988" in CRISIS_RESOURCES_MESSAGE
    assert "Umang" in CRISIS_RESOURCES_MESSAGE
    assert "1122" in CRISIS_RESOURCES_MESSAGE
