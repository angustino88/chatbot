"""Tests for BookingService.get_past_bookings() — TASK-017 (STORY-005)

Covers: REQ-005 FR-3 (history query), data requirements
Design: .agents/sprints/SPRINT-5/design/STORY-005-design.md
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

try:
    from app.services.booking import BookingService

    # Verify the new method exists
    assert hasattr(BookingService, "get_past_bookings")
    _TASK_017_READY = True
except (ImportError, AssertionError):
    BookingService = None  # type: ignore[assignment,misc]
    _TASK_017_READY = False

pytestmark = pytest.mark.skipif(
    not _TASK_017_READY,
    reason="TASK-017 not yet implemented — get_past_bookings() not in BookingService",
)


def _make_raw_booking(
    booking_id: int,
    creator_id: int,
    from_dt: datetime,
    to_dt: datetime | None = None,
    lab_name: str = "Lab 101",
    project_name: str = "Project A",
) -> dict:
    """Build a raw API booking response dict."""
    to_dt = to_dt or from_dt + timedelta(hours=2)
    return {
        "id": booking_id,
        "creator": {"id": creator_id},
        "lab_information": {"id": 1, "lab_name": lab_name},
        "lab_project": {"id": 10, "project_name": project_name},
        "from_date_time": from_dt.isoformat(),
        "to_date_time": to_dt.isoformat(),
        "status": "active",
        "booking_reason": "Test reason",
        "booking_code": f"BC-2024-{booking_id:04d}",
    }


def _make_service(raw_bookings: list, current_user_id: int = 42) -> BookingService:
    """Build a BookingService with a mocked BookingApiClient."""
    client = MagicMock()
    client.get_current_user = AsyncMock(return_value={"id": current_user_id})
    client.get = AsyncMock(return_value={"data": raw_bookings})
    svc = BookingService(client=client)
    return svc


class TestGetPastBookings:
    """get_past_bookings() retrieves past bookings for the current user."""

    async def test_returns_only_past_bookings(self): ...

    async def test_filters_to_current_user_id_only(self): ...

    async def test_sorted_most_recent_first(self): ...

    async def test_capped_at_limit(self): ...

    async def test_empty_when_no_past_bookings(self): ...

    async def test_excludes_future_bookings(self): ...
