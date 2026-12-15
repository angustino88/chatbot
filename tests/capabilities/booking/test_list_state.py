"""Tests for BookingListState — TASK-017 (STORY-005)

Covers: REQ-005 Data Requirements (BookingListState Pydantic model)
Design: .agents/sprints/SPRINT-5/design/STORY-005-design.md
"""

from __future__ import annotations

import pytest

try:
    from app.capabilities.booking.state import BookingListState

    _TASK_017_READY = True
except ImportError:
    BookingListState = None  # type: ignore[assignment,misc]
    _TASK_017_READY = False

pytestmark = pytest.mark.skipif(
    not _TASK_017_READY,
    reason="TASK-017 not yet implemented — BookingListState not in state.py",
)


class TestBookingListState:
    """BookingListState is a Pydantic model persisted to Redis for reconnect safety."""

    def test_default_query_type_is_upcoming(self):
        s = BookingListState()
        assert s.query_type == "upcoming"

    def test_default_phase_is_listing(self):
        s = BookingListState()
        assert s.phase == "listing"

    def test_default_cached_bookings_is_none(self):
        s = BookingListState()
        assert s.cached_bookings is None

    def test_redis_round_trip_preserves_query_type(self):
        s = BookingListState(
            query_type="history", phase="done", cached_bookings=[{"id": 1}]
        )
        restored = BookingListState.model_validate(s.model_dump(mode="json"))
        assert restored.query_type == "history"
        assert restored.phase == "done"
        assert restored.cached_bookings == [{"id": 1}]

    def test_cached_bookings_can_be_set_to_list_of_dicts(self):
        s = BookingListState(cached_bookings=[{"id": 42}])
        assert s.cached_bookings == [{"id": 42}]

    def test_phase_can_be_set_to_done(self):
        s = BookingListState(phase="done")
        assert s.phase == "done"

    def test_query_type_accepts_next_literal(self):
        s = BookingListState(query_type="next")
        assert s.query_type == "next"

    def test_query_type_accepts_history_literal(self):
        s = BookingListState(query_type="history")
        assert s.query_type == "history"
