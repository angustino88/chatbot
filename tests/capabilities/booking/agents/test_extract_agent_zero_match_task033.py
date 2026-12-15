"""Tests for TASK-033: invalid lab code explanation + resume message includes lab_name.

Covers:
  - AC-6: zero-match rule present and specifies the correct behaviour
  - AC-7: resume hint for booking.create:extracting includes lab_name when populated
"""

from __future__ import annotations


from app.capabilities.booking.agents.extract_agent import SYSTEM_INSTRUCTIONS
from app.core.resume_hints import build_resume_hint


# ---------------------------------------------------------------------------
# AC-6 — zero-match rule present in SYSTEM_INSTRUCTIONS
# ---------------------------------------------------------------------------


def test_zero_match_rule_present():
    """SYSTEM_INSTRUCTIONS must contain the zero-match rule."""
    assert (
        "zero" in SYSTEM_INSTRUCTIONS.lower()
        or "zero plausible" in SYSTEM_INSTRUCTIONS.lower()
    )


def test_zero_match_rule_clears_lab_fields():
    """Rule must instruct agent to set lab_id and lab_name to null on zero match."""
    assert "lab_id and lab_name to null" in SYSTEM_INSTRUCTIONS


def test_zero_match_rule_references_user_input():
    """Rule must instruct agent to reference '{user_code}' or the user's input."""
    assert "{user_code}" in SYSTEM_INSTRUCTIONS


def test_zero_match_rule_prohibits_generic_question():
    """Rule must explicitly prohibit generic disambiguation without user input reference."""
    assert "generic disambiguation question" in SYSTEM_INSTRUCTIONS or (
        "MUST NOT ask a generic" in SYSTEM_INSTRUCTIONS
    )


# ---------------------------------------------------------------------------
# AC-7 — resume hint includes lab_name
# ---------------------------------------------------------------------------


def test_resume_hint_includes_lab_name_extracting():
    state = {"lab_name": "DEMO-C-007C1", "start_time": None, "end_time": None}
    hint = build_resume_hint("booking.create", "extracting", state)
    assert "DEMO-C-007C1" in hint


def test_resume_hint_without_lab_name_extracting():
    """Fallback should still return a non-empty string when lab_name is absent."""
    state = {}
    hint = build_resume_hint("booking.create", "extracting", state)
    assert isinstance(hint, str) and len(hint) > 0


def test_resume_hint_with_lab_name_and_start_time():
    state = {
        "lab_name": "DEMO-C-009AB",
        "start_time": "2026-05-01T09:00:00",
        "end_time": None,
    }
    hint = build_resume_hint("booking.create", "extracting", state)
    assert "DEMO-C-009AB" in hint
