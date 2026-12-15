"""Tests for app/core/resume_hints.py — TASK-027 (STORY-007).

Covers: REQ-007 FR-007-03 — context-aware resume message builder.
Design: .agents/sprints/SPRINT-7/design/TASK-027-design.md
"""

from __future__ import annotations

import pytest

try:
    from app.core.resume_hints import (
        SUPPORTED_CAPABILITY_PHASES,
        build_resume_hint,
    )

    _TASK_027_READY = True
except ImportError:
    build_resume_hint = None  # type: ignore[assignment]
    SUPPORTED_CAPABILITY_PHASES = frozenset()  # type: ignore[assignment]
    _TASK_027_READY = False

pytestmark = pytest.mark.skipif(
    not _TASK_027_READY,
    reason="TASK-027 not yet implemented",
)


# ---------------------------------------------------------------------------
# Parametrized coverage: all 8 supported capability:phase combos × 2 states
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "capability,phase,state,expected_fragment",
    [
        # booking.create:extracting — with lab + start
        (
            "booking.create",
            "extracting",
            {"lab_name": "RLAB_20", "start_time": "2025-12-05T14:00:00"},
            "RLAB_20",
        ),
        # booking.create:extracting — empty state → fallback
        (
            "booking.create",
            "extracting",
            {},
            "what details",
        ),
        # booking.create:confirming — with lab + slot times
        (
            "booking.create",
            "confirming",
            {
                "lab_name": "RLAB_20",
                "start_time": "2025-12-05T14:00:00",
                "end_time": "2025-12-05T16:00:00",
            },
            "RLAB_20",
        ),
        # booking.create:confirming — empty state → fallback
        (
            "booking.create",
            "confirming",
            {},
            "ready to confirm",
        ),
        # booking.create:recommending — 3 slots → count shown
        (
            "booking.create",
            "recommending",
            {"recommended_slots": [{}, {}, {}]},
            "3",
        ),
        # booking.create:recommending — empty state → fallback
        (
            "booking.create",
            "recommending",
            {},
            "available time slots",
        ),
        # booking.update:selecting — no context needed
        (
            "booking.update",
            "selecting",
            {},
            "selecting",
        ),
        # booking.update:extracting — with booking_id
        (
            "booking.update",
            "extracting",
            {"selected_booking_id": "BOOKING-XYZ"},
            "BOOKING-XYZ",
        ),
        # booking.update:extracting — empty state → fallback
        (
            "booking.update",
            "extracting",
            {},
            "your booking details",
        ),
        # booking.update:confirming — with booking_id
        (
            "booking.update",
            "confirming",
            {"selected_booking_id": "BOOKING-XYZ"},
            "BOOKING-XYZ",
        ),
        # booking.update:confirming — empty state → fallback
        (
            "booking.update",
            "confirming",
            {},
            "ready to confirm",
        ),
        # booking.cancel:selecting — no context needed
        (
            "booking.cancel",
            "selecting",
            {},
            "selecting",
        ),
        # booking.cancel:confirming — with booking_id
        (
            "booking.cancel",
            "confirming",
            {"selected_booking_id": "BOOKING-XYZ"},
            "BOOKING-XYZ",
        ),
        # booking.cancel:confirming — empty state → fallback
        (
            "booking.cancel",
            "confirming",
            {},
            "cancel",
        ),
        # Unknown capability:phase → generic fallback
        (
            "unknown.cap",
            "unknown_phase",
            {},
            "pick up where we left off",
        ),
    ],
)
def test_build_resume_hint_parametrized(
    capability: str, phase: str, state: dict, expected_fragment: str
):
    """build_resume_hint returns a string containing the expected fragment."""
    result = build_resume_hint(capability, phase, state)
    assert isinstance(result, str)
    assert len(result) > 0
    assert expected_fragment.lower() in result.lower(), (
        f"Expected {expected_fragment!r} in {result!r} "
        f"(capability={capability!r}, phase={phase!r})"
    )


# ---------------------------------------------------------------------------
# Edge cases: never crash
# ---------------------------------------------------------------------------


def test_build_resume_hint_no_crash_on_bad_datetime_string():
    """Malformed datetime string in state → returns string, no exception."""
    state = {"start_time": "not-a-date", "end_time": "also-not-a-date"}
    result = build_resume_hint("booking.create", "confirming", state)
    assert isinstance(result, str)
    assert len(result) > 0


def test_build_resume_hint_empty_state_never_crashes():
    """Empty state dict for all 8 supported combos → no exception."""
    for key in SUPPORTED_CAPABILITY_PHASES:
        cap, phase = key.split(":")
        result = build_resume_hint(cap, phase, {})
        assert isinstance(result, str), f"Got non-string for {key}"
        assert len(result) > 0, f"Got empty string for {key}"


def test_build_resume_hint_none_values_in_state():
    """None values in state dict (from JSON null) → graceful fallback, no crash."""
    state = {
        "lab_name": None,
        "start_time": None,
        "end_time": None,
        "selected_booking_id": None,
        "recommended_slots": None,
    }
    for key in SUPPORTED_CAPABILITY_PHASES:
        cap, phase = key.split(":")
        result = build_resume_hint(cap, phase, state)
        assert isinstance(result, str)
        assert len(result) > 0


# ---------------------------------------------------------------------------
# SUPPORTED_CAPABILITY_PHASES contract
# ---------------------------------------------------------------------------


def test_supported_capability_phases_has_exactly_8_entries():
    assert len(SUPPORTED_CAPABILITY_PHASES) == 8


def test_supported_capability_phases_all_have_colon_separator():
    for entry in SUPPORTED_CAPABILITY_PHASES:
        assert ":" in entry, f"Entry {entry!r} missing ':' separator"


def test_supported_capability_phases_contains_all_expected():
    expected = {
        "booking.create:extracting",
        "booking.create:confirming",
        "booking.create:recommending",
        "booking.update:selecting",
        "booking.update:extracting",
        "booking.update:confirming",
        "booking.cancel:selecting",
        "booking.cancel:confirming",
    }
    assert expected == set(SUPPORTED_CAPABILITY_PHASES)


# ---------------------------------------------------------------------------
# TASK-027 contract: RESUME_HINTS removed from orchestrator
# ---------------------------------------------------------------------------


def test_resume_hints_not_in_orchestrator_module():
    """RESUME_HINTS constant must no longer exist in orchestrator.py (TASK-027)."""
    import app.core.orchestrator as orch_module

    assert not hasattr(orch_module, "RESUME_HINTS"), (
        "RESUME_HINTS was found in orchestrator.py — it should have been removed by TASK-027"
    )
