"""Tests for BookingUpdateHandler — STORY-006 (TASK-021, TASK-023)

Covers: REQ-006 FR-2, FR-5
  - Status-filtered update selection list
  - Direct routing by booking code
Design: .agents/sprints/SPRINT-6/design/STORY-006-design.md
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

try:
    from app.capabilities.booking.update import BookingUpdateHandler
    from app.capabilities.booking.state import BookingUpdateState

    _TASK_021_READY = True
except ImportError:
    BookingUpdateHandler = None  # type: ignore[assignment,misc]
    BookingUpdateState = None  # type: ignore[assignment,misc]
    _TASK_021_READY = False

pytestmark = pytest.mark.skipif(
    not _TASK_021_READY,
    reason="TASK-021 not yet implemented",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_booking(
    booking_id: int = 1,
    lab_name: str = "RLAB_20",
    project_name: str = "BETA",
    status: str = "available",
    booking_code: str = "BOOKING-update01",
) -> MagicMock:
    now = datetime.now()
    b = MagicMock()
    b.id = booking_id
    b.lab_id = booking_id
    b.lab_name = lab_name
    b.project_name = project_name
    b.status = status
    b.booking_code = booking_code
    b.from_date_time = now + timedelta(days=1, hours=14)
    b.to_date_time = b.from_date_time + timedelta(hours=2)
    b.model_dump = MagicMock(
        return_value={
            "id": booking_id,
            "creator": {"id": 42},
            "lab_information": {"id": booking_id, "lab_name": lab_name},
            "lab_project": {"id": 10, "project_name": project_name},
            "from_date_time": b.from_date_time.isoformat(),
            "to_date_time": b.to_date_time.isoformat(),
            "status": status,
            "booking_reason": "Test",
            "booking_code": booking_code,
        }
    )
    return b


def _make_ctx(bookings: list | None = None, model=None) -> MagicMock:
    ctx = MagicMock()
    ctx.booking_service = MagicMock()
    ctx.booking_service.get_user_bookings = AsyncMock(return_value=bookings or [])
    ctx.lab_service = MagicMock()
    ctx.emitter = MagicMock()
    ctx.emitter.emit = AsyncMock()
    ctx.utc_offset_minutes = 0
    return ctx


def _make_handler() -> "BookingUpdateHandler":
    with patch("app.capabilities.booking.update.create_update_extract_agent"):
        return BookingUpdateHandler(MagicMock())


# ---------------------------------------------------------------------------
# TestBookingUpdateStatusFilter (TASK-021 — FR-2)
# ---------------------------------------------------------------------------


class TestBookingUpdateStatusFilter:
    """FR-2: Update selection shows 'available' and 'in-progress' bookings only."""

    async def test_should_show_available_bookings_in_update_list(self):
        b = _make_booking(1, status="available")
        ctx = _make_ctx(bookings=[b])
        h = _make_handler()
        result = await h.handle("update a booking", h.initial_state(), [], ctx)
        assert result.is_complete is False

    async def test_should_show_inprogress_bookings_in_update_list(self):
        b = _make_booking(1, status="in-progress")
        ctx = _make_ctx(bookings=[b])
        h = _make_handler()
        result = await h.handle("update a booking", h.initial_state(), [], ctx)
        # in-progress is valid for update
        assert result.is_complete is False

    async def test_should_show_inprogress_booking_alongside_available(self):
        avail = _make_booking(1, status="available", booking_code="BOOKING-av01")
        inp = _make_booking(2, status="in-progress", booking_code="BOOKING-ip01")
        ctx = _make_ctx(bookings=[avail, inp])
        h = _make_handler()
        result = await h.handle("update my booking", h.initial_state(), [], ctx)
        assert result.is_complete is False
        s = BookingUpdateState.model_validate(result.updated_state)
        assert s.user_future_bookings is not None
        assert len(s.user_future_bookings) == 2

    async def test_should_not_show_done_bookings_in_update_list(self):
        done = _make_booking(1, status="done")
        ctx = _make_ctx(bookings=[done])
        h = _make_handler()
        result = await h.handle("update a booking", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_should_not_show_expired_bookings_in_update_list(self):
        expired = _make_booking(1, status="expired")
        ctx = _make_ctx(bookings=[expired])
        h = _make_handler()
        result = await h.handle("update a booking", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_should_not_show_cancelled_bookings_in_update_list(self):
        cancelled = _make_booking(1, status="cancel")
        ctx = _make_ctx(bookings=[cancelled])
        h = _make_handler()
        result = await h.handle("update a booking", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_should_return_complete_when_no_updatable_bookings(self):
        bookings = [
            _make_booking(1, status="done"),
            _make_booking(2, status="expired"),
            _make_booking(3, status="cancel"),
        ]
        ctx = _make_ctx(bookings=bookings)
        h = _make_handler()
        result = await h.handle("update a booking", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_should_show_helpful_message_when_no_updatable_bookings(self):
        ctx = _make_ctx(bookings=[_make_booking(1, status="done")])
        h = _make_handler()
        result = await h.handle("update a booking", h.initial_state(), [], ctx)
        assert result.is_complete is True
        assert any("update" in m.lower() for m in result.messages)


# ---------------------------------------------------------------------------
# TestBookingUpdateCodeRouting (TASK-023 — FR-5)
# ---------------------------------------------------------------------------


class TestBookingUpdateCodeRouting:
    """FR-5: Direct routing when booking code appears in update message."""

    async def test_should_skip_list_when_valid_booking_code_in_message(self):
        b = _make_booking(1, status="available", booking_code="BOOKING-da585d4c685d20")
        ctx = _make_ctx(bookings=[b])
        h = _make_handler()
        result = await h.handle(
            "i want to update BOOKING-da585d4c685d20", h.initial_state(), [], ctx
        )
        s = BookingUpdateState.model_validate(result.updated_state)
        assert s.phase == "extracting"
        assert s.selected_booking_id == 1

    async def test_should_proceed_to_extracting_phase_for_code_match(self):
        b = _make_booking(1, status="available", booking_code="BOOKING-xyz")
        ctx = _make_ctx(bookings=[b])
        h = _make_handler()
        result = await h.handle("update BOOKING-xyz", h.initial_state(), [], ctx)
        s = BookingUpdateState.model_validate(result.updated_state)
        assert s.phase == "extracting"

    async def test_should_allow_inprogress_booking_direct_routing(self):
        b = _make_booking(1, status="in-progress", booking_code="BOOKING-ip111")
        ctx = _make_ctx(bookings=[b])
        h = _make_handler()
        result = await h.handle("update BOOKING-ip111", h.initial_state(), [], ctx)
        s = BookingUpdateState.model_validate(result.updated_state)
        assert s.phase == "extracting"

    async def test_should_show_error_when_code_has_done_status(self):
        b = _make_booking(1, status="done", booking_code="BOOKING-done01")
        ctx = _make_ctx(bookings=[b])
        h = _make_handler()
        result = await h.handle("update BOOKING-done01", h.initial_state(), [], ctx)
        assert any(
            "cannot be updated" in m.lower() or "done" in m.lower()
            for m in result.messages
        )

    async def test_should_show_error_and_list_when_code_not_found(self):
        b = _make_booking(1, status="available", booking_code="BOOKING-real01")
        ctx = _make_ctx(bookings=[b])
        h = _make_handler()
        result = await h.handle(
            "update BOOKING-doesnotexist", h.initial_state(), [], ctx
        )
        assert any(
            "couldn't find" in m.lower() or "not found" in m.lower()
            for m in result.messages
        )

    async def test_should_fall_through_to_list_when_no_code_in_message(self):
        b = _make_booking(1, status="available")
        ctx = _make_ctx(bookings=[b])
        h = _make_handler()
        result = await h.handle(
            "i want to update my booking", h.initial_state(), [], ctx
        )
        assert result.is_complete is False
        s = BookingUpdateState.model_validate(result.updated_state)
        assert s.phase == "selecting"
        assert s.user_future_bookings is not None


# ---------------------------------------------------------------------------
# TestUpdateFollowUp (TASK-026 — STORY-007)
# ---------------------------------------------------------------------------


class TestUpdateFollowUp:
    """TASK-026: follow_up is set on successful update, not on error paths."""

    async def test_successful_update_has_follow_up(self):
        """Confirmed update returns HandlerResult with follow_up set."""
        from datetime import datetime, timedelta

        ctx = _make_ctx()
        update_result = MagicMock()
        update_result.id = 1
        ctx.booking_service.update_booking = AsyncMock(return_value=update_result)
        h = _make_handler()
        now = datetime.now()
        new_start = (now + timedelta(days=2, hours=10)).replace(microsecond=0)
        new_end = (now + timedelta(days=2, hours=12)).replace(microsecond=0)
        # Build confirming state with update_draft populated
        state = {
            "phase": "confirming",
            "selected_booking_id": 1,
            "selected_booking_code": "BOOKING-update01",
            "selected_booking_label": "RLAB_20 — tomorrow 14:00–16:00",
            "original_start": (now + timedelta(days=1, hours=14)).isoformat(),
            "original_end": (now + timedelta(days=1, hours=16)).isoformat(),
            "original_lab_id": 1,
            "update_draft": {
                "from_date_time": new_start.isoformat(),
                "to_date_time": new_end.isoformat(),
            },
            "user_future_bookings": None,
            "lab_recommendations": None,
        }
        result = await h.handle("Confirm", state, [], ctx)
        assert result.is_complete is True
        assert result.follow_up is not None
        assert len(result.follow_up) > 0
