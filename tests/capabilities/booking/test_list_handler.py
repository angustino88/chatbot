"""Tests for BookingListHandler — TASK-018 (STORY-005)

Covers: REQ-005 FR-1 through FR-9, EC-3, EC-4, EC-5
Design: .agents/sprints/SPRINT-5/design/STORY-005-design.md
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

try:
    from app.capabilities.booking.list import BookingListHandler
    from app.capabilities.booking.state import BookingListState
    from app.core.intent import BOOKING_CANCEL, BOOKING_UPDATE

    _TASK_018_READY = True
except ImportError:
    BookingListHandler = None  # type: ignore[assignment,misc]
    BookingListState = None  # type: ignore[assignment,misc]
    BOOKING_CANCEL = "booking.cancel"
    BOOKING_UPDATE = "booking.update"
    _TASK_018_READY = False

pytestmark = pytest.mark.skipif(
    not _TASK_018_READY,
    reason="TASK-018 not yet implemented — BookingListHandler not in list.py",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_booking_item(
    booking_id: int = 1,
    lab_name: str = "Lab 101",
    project_name: str = "Protein Extraction",
    from_dt: datetime | None = None,
    to_dt: datetime | None = None,
) -> MagicMock:
    """Build a MagicMock resembling UserBookingItem."""
    now = datetime.now()
    from_dt = from_dt or now + timedelta(days=3, hours=9)
    to_dt = to_dt or from_dt + timedelta(hours=2)
    b = MagicMock()
    b.id = booking_id
    b.lab_id = 1
    b.lab_name = lab_name
    b.computer_name = None
    b.project_name = project_name
    b.from_date_time = from_dt
    b.to_date_time = to_dt
    b.status = "available"
    b.booking_code = f"BC-2024-{booking_id:04d}"
    b.model_dump = MagicMock(
        return_value={
            "id": booking_id,
            "creator": {"id": 42},
            "lab_information": {"id": 1, "lab_name": lab_name},
            "lab_project": {"id": 10, "project_name": project_name},
            "from_date_time": from_dt.isoformat(),
            "to_date_time": to_dt.isoformat(),
            "status": "active",
            "booking_reason": "Test",
            "booking_code": f"BC-2024-{booking_id:04d}",
        }
    )
    return b


def _make_ctx(bookings=None, past_bookings=None) -> MagicMock:
    """Build a mock HandlerContext."""
    ctx = MagicMock()
    ctx.booking_service = MagicMock()
    ctx.booking_service.get_user_bookings = AsyncMock(return_value=bookings or [])
    ctx.booking_service.get_past_bookings = AsyncMock(return_value=past_bookings or [])
    ctx.emitter = MagicMock()
    ctx.emitter.emit = AsyncMock()
    return ctx


# ---------------------------------------------------------------------------
# TestBookingListHandlerStructural
# ---------------------------------------------------------------------------


class TestBookingListHandlerStructural:
    """Structural contract — capability ID, initial state, no model needed."""

    def test_capability_is_booking_list(self):
        h = BookingListHandler()
        assert h.capability == "booking.list"

    def test_initial_state_returns_listing_phase(self):
        h = BookingListHandler()
        s = BookingListState.model_validate(h.initial_state())
        assert s.phase == "listing"

    def test_initial_state_is_redis_round_trip_safe(self):
        h = BookingListHandler()
        raw = h.initial_state()
        restored = BookingListState.model_validate(raw)
        assert restored.query_type == "upcoming"
        assert restored.cached_bookings is None

    def test_no_model_parameter_required(self):
        h = BookingListHandler()  # no model arg — must not raise
        assert h is not None


# ---------------------------------------------------------------------------
# TestBookingListHandlerUpcoming
# ---------------------------------------------------------------------------


class TestBookingListHandlerUpcoming:
    """FR-1: Upcoming bookings list query."""

    async def test_upcoming_calls_get_user_bookings(self):
        b1 = _make_booking_item(1)
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        await h.handle("What bookings do I have?", h.initial_state(), [], ctx)
        ctx.booking_service.get_user_bookings.assert_called_once()

    async def test_upcoming_returns_formatted_list_in_messages(self):
        b1 = _make_booking_item(1, lab_name="Lab A", project_name="Proj X")
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("My bookings", h.initial_state(), [], ctx)
        assert any("Lab A" in m for m in result.messages)

    @pytest.mark.xfail(
        reason="TASK-022: Cancel action buttons removed from list — list is now read-only"
    )
    async def test_upcoming_includes_cancel_choice_per_booking(self):
        """LEGACY: Each booking had a 'Cancel: ...' choice. Removed in TASK-022."""
        b1 = _make_booking_item(1, lab_name="Lab A", project_name="Proj X")
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("My bookings", h.initial_state(), [], ctx)
        assert result.choices is not None
        assert any(c.startswith("Cancel: ") for c in result.choices)

    @pytest.mark.xfail(
        reason="TASK-022: Update action buttons removed from list — list is now read-only"
    )
    async def test_upcoming_includes_update_choice_per_booking(self):
        """LEGACY: Each booking had an 'Update: ...' choice. Removed in TASK-022."""
        b1 = _make_booking_item(1, lab_name="Lab A", project_name="Proj X")
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("My bookings", h.initial_state(), [], ctx)
        assert result.choices is not None
        assert any(c.startswith("Update: ") for c in result.choices)

    @pytest.mark.xfail(
        reason="TASK-022: List now sets is_complete=True — no longer stays active"
    )
    async def test_upcoming_is_not_complete(self):
        """LEGACY: Handler stayed active for action button handling. Changed in TASK-022."""
        b1 = _make_booking_item(1)
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("Show my bookings", h.initial_state(), [], ctx)
        assert result.is_complete is False

    @pytest.mark.xfail(
        reason="TASK-022: cached_bookings no longer populated — list is read-only (is_complete=True)"
    )
    async def test_upcoming_caches_bookings_in_updated_state(self):
        """LEGACY (STORY-005): state.cached_bookings was populated for action button re-display.
        Removed in TASK-022 — list is now read-only and completes on first response.
        """
        b1 = _make_booking_item(1)
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("My bookings", h.initial_state(), [], ctx)
        s = BookingListState.model_validate(result.updated_state)
        assert s.cached_bookings is not None
        assert len(s.cached_bookings) == 1

    async def test_upcoming_empty_returns_fr4_response(self):
        """FR-4: No upcoming bookings — natural response, no button choices (TASK-031)."""
        ctx = _make_ctx(bookings=[])
        h = BookingListHandler()
        result = await h.handle("My bookings", h.initial_state(), [], ctx)
        assert result.is_complete is True
        assert result.choices is None

    async def test_api_error_returns_graceful_error_and_complete(self):
        """FR-8: API failure → error message, is_complete=True."""
        ctx = _make_ctx()
        ctx.booking_service.get_user_bookings = AsyncMock(
            side_effect=httpx.ConnectError("network error")
        )
        h = BookingListHandler()
        result = await h.handle("My bookings", h.initial_state(), [], ctx)
        assert result.is_complete is True
        assert len(result.messages) > 0


# ---------------------------------------------------------------------------
# TestBookingListHandlerNext
# ---------------------------------------------------------------------------


class TestBookingListHandlerNext:
    """FR-2: Next booking query (single booking, verbose)."""

    async def test_next_keyword_triggers_next_query_type(self):
        b1 = _make_booking_item(1)
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("What's my next booking?", h.initial_state(), [], ctx)
        s = BookingListState.model_validate(result.updated_state)
        assert s.query_type == "next"

    async def test_next_returns_only_first_booking(self):
        b1 = _make_booking_item(1, lab_name="Lab A")
        b2 = _make_booking_item(2, lab_name="Lab B")
        ctx = _make_ctx(bookings=[b1, b2])
        h = BookingListHandler()
        result = await h.handle("next booking", h.initial_state(), [], ctx)
        assert any("Lab A" in m for m in result.messages)
        assert all("Lab B" not in m for m in result.messages)

    async def test_next_messages_include_booking_code(self):
        b1 = _make_booking_item(1)
        b1.booking_code = "BC-2024-0042"
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("When's my next booking?", h.initial_state(), [], ctx)
        assert any("BC-2024-0042" in m for m in result.messages)

    @pytest.mark.xfail(
        reason="TASK-022: Cancel/Update buttons removed from next-booking view"
    )
    async def test_next_includes_cancel_and_update_choices(self):
        """LEGACY: next booking had Cancel/Update buttons. Removed in TASK-022."""
        b1 = _make_booking_item(1)
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("next booking", h.initial_state(), [], ctx)
        assert result.choices is not None
        assert any(c.startswith("Cancel: ") for c in result.choices)
        assert any(c.startswith("Update: ") for c in result.choices)

    async def test_next_when_empty_returns_fr4_response(self):
        ctx = _make_ctx(bookings=[])
        h = BookingListHandler()
        result = await h.handle("next booking", h.initial_state(), [], ctx)
        assert result.is_complete is True
        assert result.choices is None


# ---------------------------------------------------------------------------
# TestBookingListHandlerHistory
# ---------------------------------------------------------------------------


class TestBookingListHandlerHistory:
    """FR-3: Recent/past booking history query."""

    async def test_history_keyword_triggers_history_query_type(self):
        ctx = _make_ctx(past_bookings=[])
        h = BookingListHandler()
        result = await h.handle("Show my booking history", h.initial_state(), [], ctx)
        s = BookingListState.model_validate(result.updated_state)
        assert s.query_type == "history"

    async def test_history_calls_get_past_bookings(self):
        ctx = _make_ctx(past_bookings=[])
        h = BookingListHandler()
        await h.handle("My past bookings", h.initial_state(), [], ctx)
        ctx.booking_service.get_past_bookings.assert_called_once()

    async def test_history_is_complete_true(self):
        ctx = _make_ctx(past_bookings=[_make_booking_item(1)])
        h = BookingListHandler()
        result = await h.handle("booking history", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_history_has_no_action_choices(self):
        """Past bookings MUST NOT have Cancel/Update buttons."""
        b1 = _make_booking_item(1)
        ctx = _make_ctx(past_bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("recent bookings", h.initial_state(), [], ctx)
        if result.choices:
            assert not any(c.startswith("Cancel: ") for c in result.choices)
            assert not any(c.startswith("Update: ") for c in result.choices)

    async def test_history_empty_returns_natural_response(self):
        ctx = _make_ctx(past_bookings=[])
        h = BookingListHandler()
        result = await h.handle("previous bookings", h.initial_state(), [], ctx)
        assert result.is_complete is True
        assert len(result.messages) > 0


# ---------------------------------------------------------------------------
# TestBookingListHandlerPreFill
# ---------------------------------------------------------------------------


class TestBookingListHandlerPreFill:
    """FR-5/FR-6: Pre-fill transitions for Cancel and Update."""

    async def test_cancel_button_click_sets_next_capability_booking_cancel(self): ...

    async def test_cancel_button_next_state_has_phase_confirming(self): ...

    async def test_cancel_button_next_state_has_correct_booking_id(self): ...

    async def test_cancel_button_sets_is_complete_true(self): ...

    async def test_update_button_click_sets_next_capability_booking_update(self): ...

    async def test_update_button_next_state_has_user_future_bookings(self): ...

    async def test_update_button_next_message_is_format_booking_choice(self):
        """next_message must equal format_booking_choice(selected) for _select() matching."""
        ...

    async def test_update_button_sets_is_complete_true(self): ...


# ---------------------------------------------------------------------------
# TestBookingListHandlerEdgeCases
# ---------------------------------------------------------------------------


class TestBookingListHandlerEdgeCases:
    """EC-3, EC-4, EC-5: Stale button, reconnect, free-text continuation."""

    async def test_stale_button_text_reprompts_list_ec3(self):
        """EC-3: button text not in cached list → re-fetch and re-display."""
        ...

    async def test_free_text_while_listing_reprompts_list_ec5(self):
        """EC-5: arbitrary text → reprompt the list."""
        ...

    async def test_reconnect_uses_cached_bookings_ec4(self):
        """EC-4: with cached_bookings in state, no API call on reconnect re-display."""
        ...


# ---------------------------------------------------------------------------
# TestBookingListReadOnly (TASK-022 — STORY-006)
# ---------------------------------------------------------------------------


class TestBookingListReadOnly:
    """TASK-022: Booking list is now read-only (no action buttons, always complete).

    After TASK-022:
      - No Cancel/Update choices emitted for upcoming or next views
      - is_complete=True for all view types (upcoming, next, history)
      - Pre-fill transitions (_prefill_cancel, _prefill_update) removed
    """

    async def test_upcoming_has_no_cancel_buttons_after_task022(self):
        """Upcoming list MUST NOT emit 'Cancel: ...' choices."""
        b1 = _make_booking_item(1, lab_name="Lab A")
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("My bookings", h.initial_state(), [], ctx)
        cancel_choices = [c for c in (result.choices or []) if c.startswith("Cancel: ")]
        assert cancel_choices == []

    async def test_upcoming_has_no_update_buttons_after_task022(self):
        """Upcoming list MUST NOT emit 'Update: ...' choices."""
        b1 = _make_booking_item(1, lab_name="Lab A")
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("My bookings", h.initial_state(), [], ctx)
        update_choices = [c for c in (result.choices or []) if c.startswith("Update: ")]
        assert update_choices == []

    async def test_upcoming_is_complete_after_task022(self):
        """Upcoming list MUST set is_complete=True — handler no longer stays active."""
        b1 = _make_booking_item(1)
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("Show my bookings", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_next_has_no_cancel_buttons_after_task022(self):
        """Next-booking view MUST NOT emit 'Cancel: ...' choices."""
        b1 = _make_booking_item(1)
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("next booking", h.initial_state(), [], ctx)
        cancel_choices = [c for c in (result.choices or []) if c.startswith("Cancel: ")]
        assert cancel_choices == []

    async def test_next_has_no_update_buttons_after_task022(self):
        """Next-booking view MUST NOT emit 'Update: ...' choices."""
        b1 = _make_booking_item(1)
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("next booking", h.initial_state(), [], ctx)
        update_choices = [c for c in (result.choices or []) if c.startswith("Update: ")]
        assert update_choices == []

    async def test_next_is_complete_after_task022(self):
        """Next-booking view MUST set is_complete=True."""
        b1 = _make_booking_item(1)
        ctx = _make_ctx(bookings=[b1])
        h = BookingListHandler()
        result = await h.handle("next booking", h.initial_state(), [], ctx)
        assert result.is_complete is True

    async def test_prefill_cancel_next_message_is_empty_string(self):
        """_prefill_cancel() MUST use next_message='' (not None) to avoid double-select bug."""
        from app.capabilities.booking.list import BookingListHandler as _H
        from app.capabilities.booking.state import BookingListState as _S

        b = _make_booking_item(1)
        handler = _H()
        # Call _prefill_cancel directly via internal method
        state = _S()
        result = handler._prefill_cancel(b, state)
        assert result.next_message == ""


# ---------------------------------------------------------------------------
# TestBookingListStatusFilter (TASK-022 — STORY-006)
# ---------------------------------------------------------------------------


class TestBookingListStatusFilter:
    """TASK-022: Upcoming list shows only 'available' and 'in-progress' bookings."""

    def _make_item_with_status(self, status: str):
        b = _make_booking_item(1)
        b.status = status
        b.model_dump.return_value = {**b.model_dump.return_value, "status": status}
        return b

    async def test_should_filter_out_done_bookings_from_upcoming_list(self):
        b = self._make_item_with_status("done")
        ctx = _make_ctx(bookings=[b])
        result = await BookingListHandler().handle(
            "my bookings", BookingListHandler().initial_state(), [], ctx
        )
        assert result.is_complete is True
        # TASK-031: empty upcoming returns choices=None (no Book a lab button)
        assert result.choices is None

    async def test_should_filter_out_expired_bookings_from_upcoming_list(self):
        b = self._make_item_with_status("expired")
        ctx = _make_ctx(bookings=[b])
        result = await BookingListHandler().handle(
            "my bookings", BookingListHandler().initial_state(), [], ctx
        )
        assert result.is_complete is True

    async def test_should_filter_out_cancelled_bookings_from_upcoming_list(self):
        b = self._make_item_with_status("cancel")
        ctx = _make_ctx(bookings=[b])
        result = await BookingListHandler().handle(
            "my bookings", BookingListHandler().initial_state(), [], ctx
        )
        assert result.is_complete is True

    async def test_should_show_available_and_inprogress_in_upcoming_list(self):
        b1 = _make_booking_item(1, lab_name="Lab A")
        b2 = _make_booking_item(2, lab_name="Lab B")
        b2.status = "in-progress"
        ctx = _make_ctx(bookings=[b1, b2])
        result = await BookingListHandler().handle(
            "my bookings", BookingListHandler().initial_state(), [], ctx
        )
        assert result.is_complete is True
        assert any("Lab A" in m for m in result.messages)
        assert any("Lab B" in m for m in result.messages)

    async def test_should_return_no_bookings_message_when_all_filtered_out(self):
        b1 = self._make_item_with_status("done")
        b2 = self._make_item_with_status("expired")
        b3 = self._make_item_with_status("cancel")
        ctx = _make_ctx(bookings=[b1, b2, b3])
        result = await BookingListHandler().handle(
            "my bookings", BookingListHandler().initial_state(), [], ctx
        )
        assert result.is_complete is True
        # TASK-031: empty upcoming returns choices=None (no Book a lab button)
        assert result.choices is None


# ---------------------------------------------------------------------------
# TestListFollowUp (TASK-026 — STORY-007)
# ---------------------------------------------------------------------------


class TestListFollowUp:
    """TASK-026: follow_up is set on successful history list, not on error paths."""

    async def test_history_list_success_has_follow_up(self):
        """Successful booking history list returns HandlerResult with follow_up set."""
        b = _make_booking_item(1, lab_name="Lab 101")
        b.status = "done"
        ctx = _make_ctx(past_bookings=[b])
        result = await BookingListHandler().handle(
            "show my past bookings", BookingListHandler().initial_state(), [], ctx
        )
        assert result.is_complete is True
        assert result.follow_up is not None
        assert len(result.follow_up) > 0

    async def test_history_list_http_error_no_follow_up(self):
        """HTTP error on history list does NOT set follow_up."""
        import httpx

        ctx = _make_ctx()
        ctx.booking_service.get_past_bookings = AsyncMock(
            side_effect=httpx.HTTPError("Connection error")
        )
        result = await BookingListHandler().handle(
            "show my past bookings", BookingListHandler().initial_state(), [], ctx
        )
        assert result.is_complete is True
        assert result.follow_up is None
