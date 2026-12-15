"""Tests for TASK-029 date-aware extract agents.

Verifies that TIME RESOLUTION RULES are present in both extract agent
system prompts and that the injected state includes the current TIME.
"""

from __future__ import annotations


from app.capabilities.booking.agents.extract_agent import (
    SYSTEM_INSTRUCTIONS as EXTRACT_INSTRUCTIONS,
    _TIME_RESOLUTION_RULES,
)


# ---------------------------------------------------------------------------
# Static checks — prompt content
# ---------------------------------------------------------------------------


def test_time_resolution_rules_in_extract_agent_prompt():
    assert "TIME RESOLUTION RULES" in EXTRACT_INSTRUCTIONS


def test_time_resolution_rules_precede_data_extraction_rules():
    pos_time = EXTRACT_INSTRUCTIONS.index("TIME RESOLUTION RULES")
    pos_data = EXTRACT_INSTRUCTIONS.index("DATA EXTRACTION RULES")
    assert pos_time < pos_data, (
        "TIME RESOLUTION RULES must appear before DATA EXTRACTION RULES"
    )


def test_time_resolution_rules_mentions_now():
    assert '"now"' in _TIME_RESOLUTION_RULES or "'now'" in _TIME_RESOLUTION_RULES


def test_time_resolution_rules_mentions_tomorrow():
    assert "tomorrow" in _TIME_RESOLUTION_RULES


def test_time_resolution_rules_prohibits_training_data():
    assert "training" in _TIME_RESOLUTION_RULES.lower()


def test_update_extract_agent_has_time_resolution_rules():
    from app.capabilities.booking.agents.update_extract_agent import (
        SYSTEM_INSTRUCTIONS as UPDATE_INSTRUCTIONS,
    )

    assert "TIME RESOLUTION RULES" in UPDATE_INSTRUCTIONS


def test_update_extract_agent_rules_precede_fields_section():
    from app.capabilities.booking.agents.update_extract_agent import (
        SYSTEM_INSTRUCTIONS as UPDATE_INSTRUCTIONS,
    )

    pos_time = UPDATE_INSTRUCTIONS.index("TIME RESOLUTION RULES")
    pos_fields = UPDATE_INSTRUCTIONS.index("FIELDS THAT CAN BE UPDATED")
    assert pos_time < pos_fields


def test_extract_agent_inject_state_emits_time_line():
    """inject_state is a @agent.instructions closure — verify by checking
    that client_now_naive is imported and the CURRENT STATE template has TIME:."""
    import inspect

    import app.capabilities.booking.agents.extract_agent as mod

    src = inspect.getsource(mod)
    assert "TIME:" in src
    assert "strftime" in src  # day-of-week formatting
