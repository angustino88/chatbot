"""Tests for TASK-030: post-error session recovery + targeted re-ask.

Covers:
  - Past-time error clears times, preserves other slots, asks for new time
  - Duration-too-long clears both times
  - Duration-too-short clears only end_time
  - _targeted_question returns specific question per missing field
  - No bare intent fallback template mid-flow
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_ai.models.test import TestModel

from app.capabilities.booking.create import (
    BookingCreateHandler,
    _SLOT_QUESTIONS,
    _targeted_question,
)
from app.capabilities.booking.state import BookingCreateState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NOW = datetime(2026, 4, 2, 10, 0)
_PAST = _NOW - timedelta(hours=2)
_FUTURE = _NOW + timedelta(hours=3)


def _make_ctx(settings_max=480, settings_min=30) -> MagicMock:
    ctx = MagicMock()
    ctx.utc_offset_minutes = 0
    ctx.settings = MagicMock()
    ctx.settings.MAX_BOOKING_DURATION_MINUTES = settings_max
    ctx.settings.MIN_BOOKING_DURATION_MINUTES = settings_min
    ctx.booking_service = MagicMock()
    ctx.booking_service.check_booking_availability = AsyncMock(return_value=True)
    ctx.lab_service = MagicMock()
    ctx.emitter = MagicMock()
    ctx.emitter.emit = AsyncMock()
    return ctx


def _mock_extract_run(state: BookingCreateState):
    """Create the mock result that _extract_agent.run should return."""

    mock_output = MagicMock()
    mock_output.current_booking = state
    mock_output.clarification_question = None
    mock_result = MagicMock()
    mock_result.output = mock_output
    mock_result.new_messages = MagicMock(return_value=[])
    return AsyncMock(return_value=mock_result)


def _state_with_past_time(lab_id=5, project_id=3) -> BookingCreateState:
    return BookingCreateState(
        lab_id=lab_id,
        lab_name="DEMO-C-00969",
        project_id=project_id,
        project_name="BETA",
        start_time=_PAST,
        end_time=_PAST + timedelta(hours=2),
        booking_reason="debugging",
    )


def _state_exceeds_max(max_mins=480) -> BookingCreateState:
    start = _FUTURE
    end = start + timedelta(hours=(max_mins // 60) + 2)
    return BookingCreateState(
        lab_id=5,
        lab_name="DEMO-C-00969",
        project_id=3,
        project_name="BETA",
        start_time=start,
        end_time=end,
        booking_reason="testing",
    )


def _state_too_short(min_mins=30) -> BookingCreateState:
    start = _FUTURE
    end = start + timedelta(minutes=min_mins - 5)
    return BookingCreateState(
        lab_id=5,
        lab_name="DEMO-C-00969",
        project_id=3,
        project_name="BETA",
        start_time=start,
        end_time=end,
        booking_reason="testing",
    )


# ---------------------------------------------------------------------------
# Unit tests — _targeted_question
# ---------------------------------------------------------------------------


def test_targeted_question_missing_project():
    state = BookingCreateState()  # all None → first missing is "project"
    assert _targeted_question(state) == _SLOT_QUESTIONS["project"]


def test_targeted_question_missing_start_time():
    state = BookingCreateState(lab_id=5, lab_name="X", project_id=1, project_name="Y")
    assert _targeted_question(state) == _SLOT_QUESTIONS["start time"]


def test_targeted_question_missing_end_time():
    state = BookingCreateState(
        lab_id=5,
        lab_name="X",
        project_id=1,
        project_name="Y",
        start_time=_FUTURE,
    )
    assert _targeted_question(state) == _SLOT_QUESTIONS["end time"]


def test_targeted_question_missing_reason():
    state = BookingCreateState(
        lab_id=5,
        lab_name="X",
        project_id=1,
        project_name="Y",
        start_time=_FUTURE,
        end_time=_FUTURE + timedelta(hours=1),
    )
    assert _targeted_question(state) == _SLOT_QUESTIONS["reason"]


def test_targeted_question_empty_missing_fields_fallback():
    # Fully filled state — missing_fields == [] — should still return string
    state = BookingCreateState(
        lab_id=5,
        lab_name="X",
        project_id=1,
        project_name="Y",
        start_time=_FUTURE,
        end_time=_FUTURE + timedelta(hours=1),
        booking_reason="test",
    )
    result = _targeted_question(state)
    assert isinstance(result, str) and len(result) > 0


# ---------------------------------------------------------------------------
# Functional — past-time error path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_past_time_clears_both_times():
    handler = BookingCreateHandler(TestModel())
    ctx = _make_ctx()
    state = _state_with_past_time()

    with (
        patch.object(handler._extract_agent, "run", new=_mock_extract_run(state)),
        patch("app.capabilities.booking.create.client_now_naive", return_value=_NOW),
    ):
        result = await handler.handle(
            "book at 8am",
            state.model_dump(mode="json"),
            [],
            ctx,
        )

    assert result.updated_state["start_time"] is None
    assert result.updated_state["end_time"] is None


@pytest.mark.asyncio
async def test_past_time_preserves_lab_and_project():
    handler = BookingCreateHandler(TestModel())
    ctx = _make_ctx()
    state = _state_with_past_time(lab_id=5, project_id=3)

    with (
        patch.object(handler._extract_agent, "run", new=_mock_extract_run(state)),
        patch("app.capabilities.booking.create.client_now_naive", return_value=_NOW),
    ):
        result = await handler.handle(
            "book at 8am",
            state.model_dump(mode="json"),
            [],
            ctx,
        )

    assert result.updated_state["lab_id"] == 5
    assert result.updated_state["project_id"] == 3


@pytest.mark.asyncio
async def test_past_time_asks_for_new_time():
    handler = BookingCreateHandler(TestModel())
    ctx = _make_ctx()
    state = _state_with_past_time()

    with (
        patch.object(handler._extract_agent, "run", new=_mock_extract_run(state)),
        patch("app.capabilities.booking.create.client_now_naive", return_value=_NOW),
    ):
        result = await handler.handle(
            "book at 8am",
            state.model_dump(mode="json"),
            [],
            ctx,
        )

    assert "when would you like" in result.messages[0].lower()


# ---------------------------------------------------------------------------
# Functional — duration too long
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_duration_too_long_clears_both_times():
    handler = BookingCreateHandler(TestModel())
    ctx = _make_ctx(settings_max=480)
    state = _state_exceeds_max(max_mins=480)

    with (
        patch.object(handler._extract_agent, "run", new=_mock_extract_run(state)),
        patch("app.capabilities.booking.create.client_now_naive", return_value=_NOW),
    ):
        result = await handler.handle(
            "book for 12 hours",
            state.model_dump(mode="json"),
            [],
            ctx,
        )

    assert result.updated_state["start_time"] is None
    assert result.updated_state["end_time"] is None


# ---------------------------------------------------------------------------
# Functional — duration too short
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_duration_too_short_clears_end_time_only():
    handler = BookingCreateHandler(TestModel())
    ctx = _make_ctx(settings_min=30)
    state = _state_too_short(min_mins=30)

    with (
        patch.object(handler._extract_agent, "run", new=_mock_extract_run(state)),
        patch("app.capabilities.booking.create.client_now_naive", return_value=_NOW),
    ):
        result = await handler.handle(
            "book for 10 minutes",
            state.model_dump(mode="json"),
            [],
            ctx,
        )

    assert result.updated_state["end_time"] is None
    assert result.updated_state["start_time"] is not None


# ---------------------------------------------------------------------------
# No bare intent fallback template mid-flow
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_bare_intent_fallback_template_mid_flow():
    """Mid-flow re-ask must NOT contain the old generic example template."""
    handler = BookingCreateHandler(TestModel())
    ctx = _make_ctx()
    # All fields None → missing_fields = ["project", "lab", ...]
    state = BookingCreateState()

    with (
        patch.object(handler._extract_agent, "run", new=_mock_extract_run(state)),
        patch("app.capabilities.booking.create.client_now_naive", return_value=_NOW),
    ):
        result = await handler.handle(
            "book",
            state.model_dump(mode="json"),
            [],
            ctx,
        )

    assert "DEMO-C-XXXXX" not in result.messages[0]
    assert "For example:" not in result.messages[0]
