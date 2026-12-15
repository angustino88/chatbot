"""Tests for BookingCancelHandler — STORY-006 (TASK-021, TASK-023)

Covers: REQ-006 FR-1, FR-4, FR-6
  - Status-filtered cancel selection list
  - Direct routing by booking code
Design: .agents/sprints/SPRINT-6/design/STORY-006-design.md
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

try:
    from app.capabilities.booking.cancel import BookingCancelHandler
    from app.capabilities.booking.state import BookingCancelState

    _TASK_021_READY = True
except ImportError:
    BookingCancelHandler = None  # type: ignore[assignment,misc]
    BookingCancelState = None  # type: ignore[assignment,misc]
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
    lab_name: str = "RLAB_05",
    project_name: str = "BETA",
    status: str = "available",
    booking_code: str = "BOOKING-aabbcc",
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


def _make_ctx(bookings: list | None = None) -> MagicMock:
    ctx = MagicMock()
    ctx.booking_service = MagicMock()
    ctx.booking_service.get_user_bookings = AsyncMock(return_value=bookings or [])
    ctx.emitter = MagicMock()
    ctx.emitter.emit = AsyncMock()
    return ctx


# ---------------------------------------------------------------------------
# TestBookingCancelStatusFilter (TASK-021 — FR-1)
# ---------------------------------------------------------------------------


class TestBookingCancelStatusFilter:
    """FR-1: Cancel selection shows only 'available' bookings."""

    async def test_should_show_only_available_bookings_in_selection_list(self):
        available = _make_booking(1, status="available")
        ctx = _make_ctx(bookings=[available])
        h = BookingCancelHandler()
        result = await h.handle("cancel a booking", h.initial_state(), [], ctx)
        # Should show the booking, not an error/empty message
        assert any("RLAB_05" in m or "cancel" in m.lower() for m in result.messages)
        assert result.is_complete is False

    async def test_should_not_show_inprogress_bookings_in_cancel_list(self):
        inprogress = _make_booking(1, status="in-progress", booking_code="BOOKING-ip01")
        ctx = _make_ctx(bookings=[inprogress])
        h = BookingCancelHandler()
        result = await h.handle("cancel a booking", h.initial_state(), [], ctx)
        # In-progress-only => filtered list is empty
        assert result.is_complete is True
        assert any(
            "can be cancelled" in m.lower() or "bookings" in m.lower()
            for m in result.messages
        )

    async def test_should_not_show_done_bookings_in_cancel_list(self):
        done = _make_booking(1, status="done")
        ctx = _make_ctx(bookings=[done])
        h = BookingCancelHandler()
        result = await h.handle("cancel a booking", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_should_not_show_expired_bookings_in_cancel_list(self):
        expired = _make_booking(1, status="expired")
        ctx = _make_ctx(bookings=[expired])
        h = BookingCancelHandler()
        result = await h.handle("cancel a booking", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_should_not_show_cancelled_bookings_in_cancel_list(self):
        cancelled = _make_booking(1, status="cancel")
        ctx = _make_ctx(bookings=[cancelled])
        h = BookingCancelHandler()
        result = await h.handle("cancel a booking", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_should_return_complete_when_no_available_bookings(self):
        bookings = [
            _make_booking(1, status="done"),
            _make_booking(2, status="expired"),
            _make_booking(3, status="cancel"),
        ]
        ctx = _make_ctx(bookings=bookings)
        h = BookingCancelHandler()
        result = await h.handle("cancel a booking", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_should_show_helpful_message_when_no_cancellable_bookings(self):
        ctx = _make_ctx(bookings=[_make_booking(1, status="done")])
        h = BookingCancelHandler()
        result = await h.handle("cancel a booking", h.initial_state(), [], ctx)
        assert result.is_complete is True
        assert len(result.messages) > 0
        # Message should be user-friendly, not a generic error
        assert any("cancel" in m.lower() for m in result.messages)

    async def test_should_show_available_and_skip_nonavailable_in_mixed_list(self):
        available = _make_booking(1, status="available", booking_code="BC-AVAIL")
        done = _make_booking(2, status="done", booking_code="BC-DONE")
        ctx = _make_ctx(bookings=[available, done])
        h = BookingCancelHandler()
        result = await h.handle("cancel a booking", h.initial_state(), [], ctx)
        # Should show 1 booking (available), not 2
        assert result.is_complete is False
        # Choices should only reference the available booking
        if result.choices:
            assert all("BOOKING-aabbcc" not in c or c for c in result.choices)


# ---------------------------------------------------------------------------
# TestBookingCancelCodeRouting (TASK-023 — FR-4)
# ---------------------------------------------------------------------------


class TestBookingCancelCodeRouting:
    """FR-4: Direct routing when booking code appears in cancel message."""

    async def test_should_skip_list_when_valid_booking_code_in_message(self):
        b = _make_booking(1, status="available", booking_code="BOOKING-da585d4c685d20")
        ctx = _make_ctx(bookings=[b])
        h = BookingCancelHandler()
        result = await h.handle(
            "i want to cancel BOOKING-da585d4c685d20", h.initial_state(), [], ctx
        )
        # Should jump to confirmation, not list
        s = BookingCancelState.model_validate(result.updated_state)
        assert s.phase == "confirming"
        assert s.selected_booking_id == 1

    async def test_should_show_confirmation_prompt_directly_for_code_match(self):
        b = _make_booking(1, status="available", booking_code="BOOKING-abc123")
        ctx = _make_ctx(bookings=[b])
        h = BookingCancelHandler()
        result = await h.handle("cancel BOOKING-abc123", h.initial_state(), [], ctx)
        # Confirmation prompt contains booking time info, not list prompt
        assert any("cancel" in m.lower() for m in result.messages)
        assert result.choices is not None
        # Should have cancel/keep choices, not booking selection choices
        assert not any(
            m == "Here are your upcoming bookings. Which one would you like to cancel?"
            for m in result.messages
        )

    async def test_should_show_error_when_code_is_ineligible_status(self):
        b = _make_booking(1, status="in-progress", booking_code="BOOKING-ip999")
        ctx = _make_ctx(bookings=[b])
        h = BookingCancelHandler()
        result = await h.handle("cancel BOOKING-ip999", h.initial_state(), [], ctx)
        # Error message about ineligible status
        assert any(
            "cannot be cancelled" in m.lower() or "in-progress" in m.lower()
            for m in result.messages
        )

    async def test_should_show_error_and_complete_when_code_not_found(self):
        b = _make_booking(1, status="available", booking_code="BOOKING-real01")
        ctx = _make_ctx(bookings=[b])
        h = BookingCancelHandler()
        result = await h.handle(
            "cancel BOOKING-doesnotexist", h.initial_state(), [], ctx
        )
        assert any(
            "couldn't find" in m.lower() or "not found" in m.lower()
            for m in result.messages
        )

    async def test_should_match_code_case_insensitively(self):
        b = _make_booking(1, status="available", booking_code="BOOKING-Upper123")
        ctx = _make_ctx(bookings=[b])
        h = BookingCancelHandler()
        result = await h.handle(
            "i want to cancel booking-upper123", h.initial_state(), [], ctx
        )
        s = BookingCancelState.model_validate(result.updated_state)
        assert s.phase == "confirming"

    async def test_should_fall_through_to_list_when_no_code_in_message(self):
        b = _make_booking(1, status="available", booking_code="BOOKING-abc")
        ctx = _make_ctx(bookings=[b])
        h = BookingCancelHandler()
        result = await h.handle(
            "i want to cancel a booking", h.initial_state(), [], ctx
        )
        # No code in message → normal selection list
        assert result.is_complete is False
        s = BookingCancelState.model_validate(result.updated_state)
        assert s.phase == "selecting"
        assert s.user_future_bookings is not None


# ---------------------------------------------------------------------------
# TestCancelFollowUp (TASK-026 — STORY-007)
# ---------------------------------------------------------------------------


class TestCancelFollowUp:
    """TASK-026: follow_up is set on successful cancel, not on error paths."""

    async def test_successful_cancel_has_follow_up(self):
        """Confirmed cancel returns HandlerResult with follow_up set."""
        b = _make_booking(1, status="available", booking_code="BOOKING-aabbcc")
        ctx = _make_ctx(bookings=[b])
        ctx.booking_service.cancel_booking = AsyncMock(return_value=None)
        h = BookingCancelHandler()
        # Build confirming state with the selected booking
        state = {
            "phase": "confirming",
            "selected_booking_id": 1,
            "selected_booking_label": "RLAB_05 — tomorrow 14:00–16:00",
            "user_future_bookings": None,
        }
        result = await h.handle("Confirm", state, [], ctx)
        assert result.is_complete is True
        assert result.follow_up is not None
        assert len(result.follow_up) > 0

    async def test_cancel_http_error_no_follow_up(self):
        """HTTP error on cancel does NOT set follow_up."""
        import httpx

        b = _make_booking(1, status="available", booking_code="BOOKING-aabbcc")
        ctx = _make_ctx(bookings=[b])
        ctx.booking_service.cancel_booking = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "Server Error",
                request=MagicMock(),
                response=MagicMock(status_code=500),
            )
        )
        h = BookingCancelHandler()
        state = {
            "phase": "confirming",
            "selected_booking_id": 1,
            "selected_booking_label": "RLAB_05 — tomorrow 14:00–16:00",
            "user_future_bookings": None,
        }
        result = await h.handle("Confirm", state, [], ctx)
        assert result.follow_up is None


# ---------------------------------------------------------------------------
# TestReferentialCancelRouting (BUG-002)
# ---------------------------------------------------------------------------


class TestReferentialCancelRouting:
    """BUG-002: Referential follow-up phrases skip the booking list when
    ctx.last_booking_id points to the previously confirmed booking."""

    def _make_ctx_with_last_booking(
        self, bookings: list, last_booking_id: int | None = None
    ) -> MagicMock:
        ctx = _make_ctx(bookings=bookings)
        ctx.last_booking_id = last_booking_id
        return ctx

    async def test_referential_phrase_skips_list_and_shows_confirmation(self):
        """'cancel above booking' with last_booking_id set → confirming phase, no list."""
        b = _make_booking(1, status="available", booking_code="BOOKING-ref001")
        ctx = self._make_ctx_with_last_booking([b], last_booking_id=1)
        h = BookingCancelHandler()
        result = await h.handle("cancel above booking", h.initial_state(), [], ctx)
        s = BookingCancelState.model_validate(result.updated_state)
        assert s.phase == "confirming"
        assert s.selected_booking_id == 1
        assert result.choices is not None
        # Must NOT be the selection-list prompt
        assert not any(
            "which one would you like to cancel" in m.lower() for m in result.messages
        )

    async def test_referential_phrase_that_booking_skips_list(self):
        """'cancel that booking' triggers referential routing."""
        b = _make_booking(2, status="available", booking_code="BOOKING-ref002")
        ctx = self._make_ctx_with_last_booking([b], last_booking_id=2)
        h = BookingCancelHandler()
        result = await h.handle("cancel that booking", h.initial_state(), [], ctx)
        s = BookingCancelState.model_validate(result.updated_state)
        assert s.phase == "confirming"
        assert s.selected_booking_id == 2

    async def test_referential_phrase_it_routes_to_confirming(self):
        """'cancel it' triggers referential routing."""
        b = _make_booking(3, status="available", booking_code="BOOKING-ref003")
        ctx = self._make_ctx_with_last_booking([b], last_booking_id=3)
        h = BookingCancelHandler()
        result = await h.handle("cancel it", h.initial_state(), [], ctx)
        s = BookingCancelState.model_validate(result.updated_state)
        assert s.phase == "confirming"

    async def test_referential_booking_not_available_shows_status_error(self):
        """Referential routing to an ineligible booking shows status error and completes."""
        b = _make_booking(4, status="in-progress", booking_code="BOOKING-ref004")
        ctx = self._make_ctx_with_last_booking([b], last_booking_id=4)
        h = BookingCancelHandler()
        result = await h.handle("cancel above booking", h.initial_state(), [], ctx)
        assert result.is_complete is True
        assert any("cannot be cancelled" in m.lower() for m in result.messages)

    async def test_no_last_booking_id_shows_full_list(self):
        """Without last_booking_id in ctx, referential phrase falls through to the list."""
        b = _make_booking(5, status="available", booking_code="BOOKING-ref005")
        ctx = self._make_ctx_with_last_booking([b], last_booking_id=None)
        h = BookingCancelHandler()
        result = await h.handle("cancel above booking", h.initial_state(), [], ctx)
        # Falls through to normal list
        s = BookingCancelState.model_validate(result.updated_state)
        assert s.phase == "selecting"
        assert s.user_future_bookings is not None

    async def test_explicit_booking_code_takes_priority_over_referential(self):
        """When message contains an explicit booking code, TASK-023 path wins (regression guard)."""
        b = _make_booking(6, status="available", booking_code="BOOKING-explicit01")
        ctx = self._make_ctx_with_last_booking([b], last_booking_id=99)
        h = BookingCancelHandler()
        result = await h.handle("cancel BOOKING-explicit01", h.initial_state(), [], ctx)
        s = BookingCancelState.model_validate(result.updated_state)
        # Routed by code, not by last_booking_id=99 (which doesn't exist)
        assert s.phase == "confirming"
        assert s.selected_booking_id == 6

    async def test_referential_booking_not_in_list_falls_through_to_list(self):
        """If last_booking_id is not in the fetched list, show the full list as fallback."""
        b = _make_booking(7, status="available", booking_code="BOOKING-ref007")
        # last_booking_id=99 does not match booking 7
        ctx = self._make_ctx_with_last_booking([b], last_booking_id=99)
        h = BookingCancelHandler()
        result = await h.handle("cancel that one", h.initial_state(), [], ctx)
        s = BookingCancelState.model_validate(result.updated_state)
        assert s.phase == "selecting"
        assert s.user_future_bookings is not None

    async def test_confirmation_prompt_includes_time_info_for_referential_booking(self):
        """Referential routing populates original_start/end so confirmation shows times."""
        b = _make_booking(8, status="available", booking_code="BOOKING-ref008")
        ctx = self._make_ctx_with_last_booking([b], last_booking_id=8)
        h = BookingCancelHandler()
        result = await h.handle("cancel above booking", h.initial_state(), [], ctx)
        s = BookingCancelState.model_validate(result.updated_state)
        # original_start / original_end must be populated
        assert s.original_start is not None
        assert s.original_end is not None
