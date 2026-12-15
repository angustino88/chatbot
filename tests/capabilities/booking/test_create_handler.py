"""Tests for BookingCreateHandler — TASK-025, TASK-026, TASK-028 (STORY-007).

Covers:
  TASK-025: REQ-007 FR-007-01a — contextual emit text in create flow
  TASK-026: REQ-007 FR-007-02 — follow_up on successful completion
  TASK-028: REQ-007 FR-007-05/06 — recommendation display fix

Design: .agents/sprints/SPRINT-7/design/TASK-025-design.md
        .agents/sprints/SPRINT-7/design/TASK-026-design.md
        .agents/sprints/SPRINT-7/design/TASK-028-design.md
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

try:
    from app.capabilities.booking.create import (
        BookingCreateHandler,
        _format_recommendation_choice,
    )
    from app.capabilities.booking.state import BookingCreateState

    _TASK_025_READY = True
except ImportError:
    try:
        from app.capabilities.booking.create import BookingCreateHandler
        from app.capabilities.booking.state import BookingCreateState

        _format_recommendation_choice = None  # type: ignore[assignment]
        _TASK_025_READY = True
    except ImportError:
        BookingCreateHandler = None  # type: ignore[assignment,misc]
        BookingCreateState = None  # type: ignore[assignment,misc]
        _format_recommendation_choice = None  # type: ignore[assignment]
        _TASK_025_READY = False

pytestmark = pytest.mark.skipif(
    not _TASK_025_READY,
    reason="BookingCreateHandler not yet implemented",
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_NOW = datetime(2026, 3, 27, 10, 0)
_FUTURE_START = _NOW + timedelta(days=1, hours=4)  # tomorrow 14:00
_FUTURE_END = _FUTURE_START + timedelta(hours=2)  # tomorrow 16:00


def _make_ctx(
    availability: bool = True,
    nearest_slots: list | None = None,
) -> MagicMock:
    ctx = MagicMock()
    ctx.utc_offset_minutes = 0
    ctx.settings = MagicMock()
    ctx.settings.MAX_BOOKING_DURATION_MINUTES = 480
    ctx.settings.MIN_BOOKING_DURATION_MINUTES = 30
    ctx.booking_service = MagicMock()
    ctx.booking_service.check_booking_availability = AsyncMock(
        return_value=availability
    )
    ctx.booking_service.find_nearest_slots = AsyncMock(return_value=nearest_slots or [])
    ctx.lab_service = MagicMock()
    ctx.emitter = MagicMock()
    ctx.emitter.emit = AsyncMock()
    return ctx


def _filled_state(lab_name: str | None = "RLAB_20") -> BookingCreateState:
    """Return a fully-filled BookingCreateState ready for availability check."""
    return BookingCreateState(
        project_id=1,
        project_name="BETA",
        lab_id=2,
        lab_name=lab_name,
        start_time=_FUTURE_START,
        end_time=_FUTURE_END,
        booking_reason="Testing",
        phase="extracting",
    )


def _make_slot(start: datetime, duration_hours: int = 2) -> MagicMock:
    slot = MagicMock()
    slot.start = start
    slot.end = start + timedelta(hours=duration_hours)
    return slot


# ---------------------------------------------------------------------------
# TASK-025: Contextual emit texts
# ---------------------------------------------------------------------------


class TestCheckAvailabilityEmission:
    """TASK-025 — _check_availability() emits lab-contextual text (AC-7)."""

    @pytest.mark.asyncio
    async def test_check_availability_emits_lab_name_when_set(self):
        """Emit status contains lab_name when state.lab_name is not None."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name="RLAB_20")
        ctx = _make_ctx(availability=True)

        await handler._check_availability(state, [], ctx)

        # Find the "checking" emit call
        emit_calls = [
            call.args[0]
            for call in ctx.emitter.emit.call_args_list
            if call.kwargs.get("node") == "checking"
            or (
                call.args
                and "checking" in call.args[0].lower()
                or "availability" in call.args[0].lower()
            )
        ]
        assert emit_calls, "No availability emit call found"
        assert "RLAB_20" in emit_calls[0], f"Lab name not in emit: {emit_calls[0]!r}"

    @pytest.mark.asyncio
    async def test_check_availability_emits_generic_when_lab_name_none(self):
        """Emit status is generic (no crash) when state.lab_name is None."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name=None)
        ctx = _make_ctx(availability=True)

        # Should not raise
        await handler._check_availability(state, [], ctx)

        ctx.emitter.emit.assert_called()
        # Verify the status text doesn't contain "None"
        status_arg = ctx.emitter.emit.call_args_list[0].args[0]
        assert "None" not in status_arg


class TestFindRecommendationsEmission:
    """TASK-025 — _find_recommendations() emits lab-contextual text (AC-7)."""

    @pytest.mark.asyncio
    async def test_find_recommendations_emits_lab_name_when_set(self):
        """Emit for recommend:fetch contains lab_name."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name="DEMO-C-01")
        slot = _make_slot(_FUTURE_START + timedelta(hours=3))
        ctx = _make_ctx(nearest_slots=[slot, slot, slot])

        await handler._find_recommendations(state, [], ctx)

        emit_calls = [c.args[0] for c in ctx.emitter.emit.call_args_list]
        recommend_emit = next(
            (s for s in emit_calls if "slot" in s.lower() or "searching" in s.lower()),
            None,
        )
        assert recommend_emit is not None, "No slot-search emit found"
        assert "DEMO-C-01" in recommend_emit, f"Lab name not in emit: {recommend_emit!r}"

    @pytest.mark.asyncio
    async def test_find_recommendations_emits_generic_when_lab_name_none(self):
        """Emit text is generic (no crash) when lab_name is None."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name=None)
        slot = _make_slot(_FUTURE_START + timedelta(hours=3))
        ctx = _make_ctx(nearest_slots=[slot])

        await handler._find_recommendations(state, [], ctx)

        ctx.emitter.emit.assert_called()
        status_arg = ctx.emitter.emit.call_args_list[0].args[0]
        assert "None" not in status_arg


# ---------------------------------------------------------------------------
# TASK-026: Follow-up on successful completion
# ---------------------------------------------------------------------------


class TestCreateFollowUp:
    """TASK-026 — Successful create sets follow_up on HandlerResult (AC-2)."""

    @pytest.mark.asyncio
    async def test_successful_create_has_follow_up(self):
        """Successful create HandlerResult.follow_up is not None."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name="RLAB_20")
        state.phase = "confirming"
        ctx = _make_ctx(availability=True)

        booking_result = MagicMock()
        booking_result.id = 999
        ctx.booking_service.create_booking = AsyncMock(return_value=booking_result)

        result = await handler._confirm("Yes", state, [], ctx)

        assert result.is_complete is True
        assert result.follow_up is not None
        assert len(result.follow_up) > 0

    @pytest.mark.asyncio
    async def test_create_http_error_no_follow_up(self):
        """HTTP error create HandlerResult.follow_up is None."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name="RLAB_20")
        state.phase = "confirming"
        ctx = _make_ctx()

        error_response = MagicMock()
        error_response.status_code = 409
        ctx.booking_service.create_booking = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "conflict", request=MagicMock(), response=error_response
            )
        )

        result = await handler._confirm("Yes", state, [], ctx)

        assert result.is_complete is False  # error path resets to extracting
        # follow_up should not be set on error
        assert not result.follow_up


# ---------------------------------------------------------------------------
# BUG-002: last_booking_id propagated from successful create
# ---------------------------------------------------------------------------


class TestCreateLastBookingId:
    """BUG-002 — successful create returns last_booking_id for session storage."""

    @pytest.mark.asyncio
    async def test_successful_create_sets_last_booking_id(self):
        """HandlerResult.last_booking_id equals the created booking's ID."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name="RLAB_20")
        state.phase = "confirming"
        ctx = _make_ctx(availability=True)

        booking_result = MagicMock()
        booking_result.id = 6307
        ctx.booking_service.create_booking = AsyncMock(return_value=booking_result)

        result = await handler._confirm("Yes", state, [], ctx)

        assert result.is_complete is True
        assert result.last_booking_id == 6307

    @pytest.mark.asyncio
    async def test_create_http_error_does_not_set_last_booking_id(self):
        """HTTP error path must NOT set last_booking_id."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name="RLAB_20")
        state.phase = "confirming"
        ctx = _make_ctx()

        error_response = MagicMock()
        error_response.status_code = 409
        ctx.booking_service.create_booking = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "conflict", request=MagicMock(), response=error_response
            )
        )

        result = await handler._confirm("Yes", state, [], ctx)

        assert result.last_booking_id is None


# ---------------------------------------------------------------------------
# TASK-028: Recommendation display fix
# ---------------------------------------------------------------------------


class TestRecommendationDisplay:
    """TASK-028 — Lab name in recommendation choices (AC-5, AC-6)."""

    @pytest.mark.asyncio
    async def test_recommendations_include_lab_name(self):
        """Choice labels include lab_name when state.lab_name is set."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name="RLAB_20")

        slots = [_make_slot(_FUTURE_START + timedelta(hours=i)) for i in range(3)]
        ctx = _make_ctx(availability=False, nearest_slots=slots)

        result = await handler._find_recommendations(state, [], ctx)

        assert result.choices is not None
        lab_choices = [c for c in result.choices if c != "Change manually"]
        for choice in lab_choices:
            assert "RLAB_20" in choice, f"Lab name missing from choice: {choice!r}"

    @pytest.mark.asyncio
    async def test_recommendations_no_lab_name_no_crash(self):
        """Choice labels show only time when lab_name=None — no crash."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name=None)
        slots = [_make_slot(_FUTURE_START + timedelta(hours=i)) for i in range(2)]
        ctx = _make_ctx(availability=False, nearest_slots=slots)

        result = await handler._find_recommendations(state, [], ctx)

        assert result.choices is not None
        lab_choices = [c for c in result.choices if c != "Change manually"]
        for choice in lab_choices:
            assert "None" not in choice, f"'None' string leaked into choice: {choice!r}"

    @pytest.mark.asyncio
    async def test_recommendations_three_slots_four_choices(self):
        """3 slots → 4 choices (3 labeled + 'Change manually')."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name="RLAB_20")
        slots = [_make_slot(_FUTURE_START + timedelta(hours=i)) for i in range(3)]
        ctx = _make_ctx(availability=False, nearest_slots=slots)

        result = await handler._find_recommendations(state, [], ctx)

        assert result.choices is not None
        assert len(result.choices) == 4
        assert result.choices[-1] == "Change manually"

    @pytest.mark.asyncio
    async def test_recommendations_zero_slots_no_choices(self):
        """0 slots returned → no choices list, descriptive message."""
        from pydantic_ai.models.test import TestModel

        handler = BookingCreateHandler(model=TestModel())
        state = _filled_state(lab_name="RLAB_20")
        ctx = _make_ctx(availability=False, nearest_slots=[])

        result = await handler._find_recommendations(state, [], ctx)

        # No choices when nothing available
        assert not result.choices
        assert result.messages


class TestFormatRecommendationChoiceHelper:
    """TASK-028 — unit tests for _format_recommendation_choice (if exported)."""

    def test_with_lab_name(self):
        """Choice label includes 'LAB — time' format."""
        if _format_recommendation_choice is None:
            pytest.skip("_format_recommendation_choice not exported at module level")

        now = datetime(2026, 3, 27, 10, 0)
        slot = {
            "from": "2026-03-28T14:00:00",
            "to": "2026-03-28T16:00:00",
        }
        result = _format_recommendation_choice(slot, "RLAB_20", now)
        assert result.startswith("RLAB_20 — ")
        assert "14:00" in result

    def test_without_lab_name(self):
        """Choice label is plain time when lab_name is None."""
        if _format_recommendation_choice is None:
            pytest.skip("_format_recommendation_choice not exported at module level")

        now = datetime(2026, 3, 27, 10, 0)
        slot = {
            "from": "2026-03-28T14:00:00",
            "to": "2026-03-28T16:00:00",
        }
        result = _format_recommendation_choice(slot, None, now)
        assert "None" not in result
        assert "14:00" in result
