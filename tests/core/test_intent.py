"""Tests for app/core/intent.py — CONTINUATION constant and related rules.

Covers: TASK-003 (Extend Intent Constants & IntentResult)
        TASK-014 (ABANDON constant — STORY-004)
        TASK-017 (BOOKING_LIST constant — STORY-005)
Design: .agents/sprints/SPRINT-1/design/STORY-001-design.md
        .agents/sprints/SPRINT-4/design/STORY-004-design.md
        .agents/sprints/SPRINT-5/design/STORY-005-design.md
"""

import pytest

from app.core.intent import (
    ALL_CAPABILITIES,
    BOOKING_CANCEL,
    BOOKING_CREATE,
    BOOKING_UPDATE,
    BUTTON_INTENTS,
    CONTINUATION,
    POLICY_QA,
    SMALLTALK,
    STATELESS_CAPABILITIES,
)


class TestIntentConstants:
    def test_continuation_constant_is_defined(self):
        assert CONTINUATION is not None

    def test_continuation_constant_value_is_correct_string(self):
        assert CONTINUATION == "continuation"

    def test_continuation_is_in_all_capabilities(self):
        assert CONTINUATION in ALL_CAPABILITIES

    def test_continuation_is_not_in_stateless_capabilities(self):
        # CONTINUATION is a routing signal, not a dispatchable capability.
        assert CONTINUATION not in STATELESS_CAPABILITIES

    def test_continuation_is_not_in_button_intents_values(self):
        assert CONTINUATION not in BUTTON_INTENTS.values()

    def test_all_capabilities_contains_booking_create(self):
        assert BOOKING_CREATE in ALL_CAPABILITIES

    def test_all_capabilities_contains_booking_update(self):
        assert BOOKING_UPDATE in ALL_CAPABILITIES

    def test_all_capabilities_contains_booking_cancel(self):
        assert BOOKING_CANCEL in ALL_CAPABILITIES

    def test_all_capabilities_contains_policy_qa(self):
        assert POLICY_QA in ALL_CAPABILITIES

    def test_all_capabilities_contains_smalltalk(self):
        assert SMALLTALK in ALL_CAPABILITIES

    def test_stateless_capabilities_contains_policy_qa_and_smalltalk(self):
        assert POLICY_QA in STATELESS_CAPABILITIES
        assert SMALLTALK in STATELESS_CAPABILITIES

    def test_button_intents_keys_do_not_include_intra_flow_labels(self):
        """'Yes', 'No', 'Yes, Cancel', 'Keep it', 'Confirm' MUST NOT be in BUTTON_INTENTS.
        These are intra-flow labels; putting them here would break active-flow handling.
        Relates to EC-1 from REQ-001.
        """
        intra_flow_labels = {"Yes", "No", "Yes, Cancel", "Keep it", "Confirm"}
        assert intra_flow_labels.isdisjoint(BUTTON_INTENTS.keys())


class TestAbandonConstant:
    """Covers TASK-014 — ABANDON constant and its placement in intent routing structures."""

    def test_abandon_constant_is_defined(self):
        from app.core.intent import ABANDON

        assert ABANDON is not None

    def test_abandon_constant_value_is_correct_string(self):
        from app.core.intent import ABANDON

        assert ABANDON == "abandon"

    def test_abandon_is_in_all_capabilities(self):
        from app.core.intent import ABANDON

        assert ABANDON in ALL_CAPABILITIES

    def test_abandon_is_not_in_stateless_capabilities(self):
        """ABANDON is a routing signal, not a dispatchable handler — must NOT be in STATELESS_CAPABILITIES."""
        from app.core.intent import ABANDON

        assert ABANDON not in STATELESS_CAPABILITIES

    def test_abandon_is_not_in_button_intents_values(self):
        """ABANDON must NOT be a BUTTON_INTENTS value — it is LLM-only detection."""
        from app.core.intent import ABANDON

        assert ABANDON not in BUTTON_INTENTS.values()

    def test_yes_cancel_it_is_not_in_button_intents(self):
        """'Yes, cancel it' confirmation label MUST NOT be in BUTTON_INTENTS (context-specific, not global)."""
        assert "Yes, cancel it" not in BUTTON_INTENTS

    def test_no_continue_is_not_in_button_intents(self):
        """'No, continue' confirmation label MUST NOT be in BUTTON_INTENTS (context-specific, not global)."""
        assert "No, continue" not in BUTTON_INTENTS


# ---------------------------------------------------------------------------
# TestBookingListConstant — TASK-017 (STORY-005)
# ---------------------------------------------------------------------------


try:
    from app.core.intent import BOOKING_LIST

    _TASK_017_READY = True
except ImportError:
    BOOKING_LIST = None  # type: ignore[assignment]
    _TASK_017_READY = False

_skip_017 = pytest.mark.skipif(
    not _TASK_017_READY,
    reason="TASK-017 not yet implemented — BOOKING_LIST not in intent.py",
)


@_skip_017
class TestBookingListConstant:
    """BOOKING_LIST is a capability identifier (not a routing signal)."""

    def test_booking_list_constant_is_defined(self):
        assert BOOKING_LIST is not None

    def test_booking_list_constant_value_is_correct(self):
        assert BOOKING_LIST == "booking.list"

    def test_booking_list_in_all_capabilities(self):
        assert BOOKING_LIST in ALL_CAPABILITIES

    def test_booking_list_not_in_stateless_capabilities(self):
        assert BOOKING_LIST not in STATELESS_CAPABILITIES

    def test_booking_list_not_in_button_intents_values(self):
        assert BOOKING_LIST not in BUTTON_INTENTS.values()

    def test_booking_list_not_equal_continuation(self):
        assert BOOKING_LIST != CONTINUATION

    def test_booking_list_not_equal_abandon(self):
        from app.core.intent import ABANDON

        assert BOOKING_LIST != ABANDON
