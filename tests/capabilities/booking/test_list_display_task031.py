"""Tests for TASK-031 booking list display fixes.

Covers:
  - Empty upcoming: choices=None (no unsolicited "Book a lab")
  - History status labels: "cancel" → "Cancelled", "in-progress" → "In Progress"
  - computer_name preferred over lab_name in format_booking_choice
  - UserBookingItem.computer_name property
  - _label_status fallback for unknown values
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.capabilities.booking.list import BookingListHandler, _label_status
from app.capabilities.booking.state import BookingListState
from app.capabilities.booking.utils.format_booking import format_booking_choice
from app.schemas.booking import UserBookingItem


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ctx(upcoming=None, history_bookings=None):
    ctx = MagicMock()
    ctx.emitter = MagicMock()
    ctx.emitter.emit = AsyncMock()
    ctx.booking_service = MagicMock()
    ctx.booking_service.get_user_bookings = AsyncMock(return_value=upcoming or [])
    ctx.booking_service.get_past_bookings = AsyncMock(
        return_value=history_bookings or []
    )
    return ctx


def _bare_item(**kwargs) -> dict:
    now = datetime.now()
    base = {
        "id": 1,
        "creator": {"id": 1},
        "lab_information": {"id": 3, "lab_name": "RLAB_03"},
        "computer": {"computer_name": "DEMO-C-00969"},
        "lab_project": {"id": 2, "project_name": "Test Project"},
        "from_date_time": (now + timedelta(days=1)).isoformat(),
        "to_date_time": (now + timedelta(days=1, hours=2)).isoformat(),
        "status": "available",
        "booking_reason": "testing",
        "booking_code": "BOOKING-abc123",
    }
    base.update(kwargs)
    return base


# ---------------------------------------------------------------------------
# Unit tests — _label_status
# ---------------------------------------------------------------------------


def test_label_status_cancel_returns_cancelled():
    assert _label_status("cancel") == "Cancelled"


def test_label_status_in_progress_returns_in_progress():
    assert _label_status("in-progress") == "In Progress"


def test_label_status_done_returns_completed():
    assert _label_status("done") == "Completed"


def test_label_status_available_returns_upcoming():
    assert _label_status("available") == "Upcoming"


def test_label_status_unknown_falls_back_to_title_case():
    assert _label_status("some-future-status") == "Some Future Status"


# ---------------------------------------------------------------------------
# Unit tests — UserBookingItem.computer_name
# ---------------------------------------------------------------------------


def test_user_booking_item_computer_name_from_computer_dict():
    item = UserBookingItem(**_bare_item())
    assert item.computer_name == "DEMO-C-00969"


def test_user_booking_item_computer_name_none_when_no_computer():
    item = UserBookingItem(**_bare_item(computer=None))
    assert item.computer_name is None


def test_user_booking_item_lab_name_still_works():
    item = UserBookingItem(**_bare_item())
    assert item.lab_name == "RLAB_03"


# ---------------------------------------------------------------------------
# Unit tests — format_booking_choice
# ---------------------------------------------------------------------------


def test_format_booking_choice_prefers_computer_name():
    item = UserBookingItem(**_bare_item())
    result = format_booking_choice(item)
    assert "DEMO-C-00969" in result
    assert "RLAB_03" not in result


def test_format_booking_choice_falls_back_to_lab_name_when_no_computer():
    item = UserBookingItem(**_bare_item(computer=None))
    result = format_booking_choice(item)
    assert "RLAB_03" in result


def test_format_booking_choice_falls_back_to_lab_id_when_no_names():
    item = UserBookingItem(**_bare_item(lab_information=None, computer=None))
    result = format_booking_choice(item)
    assert "Lab " in result


# ---------------------------------------------------------------------------
# Functional tests — empty upcoming (no unsolicited choices)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_empty_upcoming_returns_no_choices():
    handler = BookingListHandler()
    ctx = _make_ctx(upcoming=[])
    state = BookingListState().model_dump(mode="json")
    result = await handler.handle("show my bookings", state, [], ctx)
    assert result.choices is None
    assert "upcoming bookings" in result.messages[0].lower()


@pytest.mark.asyncio
async def test_empty_upcoming_message_only_no_prompt_to_book():
    handler = BookingListHandler()
    ctx = _make_ctx(upcoming=[])
    state = BookingListState().model_dump(mode="json")
    result = await handler.handle("show my bookings", state, [], ctx)
    # Must NOT invite booking when list is empty
    for msg in result.messages:
        assert "book a lab" not in msg.lower()


# ---------------------------------------------------------------------------
# Functional tests — history status labels
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_history_cancel_status_renders_as_cancelled():
    item = UserBookingItem(**_bare_item(status="cancel"))
    handler = BookingListHandler()
    ctx = _make_ctx(history_bookings=[item])
    state = BookingListState().model_dump(mode="json")
    result = await handler.handle("my booking history", state, [], ctx)
    assert "Cancelled" in result.messages[0]


@pytest.mark.asyncio
async def test_history_in_progress_renders_as_in_progress():
    item = UserBookingItem(**_bare_item(status="in-progress"))
    handler = BookingListHandler()
    ctx = _make_ctx(history_bookings=[item])
    state = BookingListState().model_dump(mode="json")
    result = await handler.handle("my recent bookings", state, [], ctx)
    assert "In Progress" in result.messages[0]


@pytest.mark.asyncio
async def test_history_shows_computer_name_not_internal_code():
    item = UserBookingItem(**_bare_item())
    handler = BookingListHandler()
    ctx = _make_ctx(history_bookings=[item])
    state = BookingListState().model_dump(mode="json")
    result = await handler.handle("past bookings", state, [], ctx)
    assert "DEMO-C-00969" in result.messages[0]
    assert "RLAB_03" not in result.messages[0]
