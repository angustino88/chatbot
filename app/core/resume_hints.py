"""Context-aware resume hint builder.

Replaces the static ``RESUME_HINTS`` dictionary that was in orchestrator.py.
Generates human-readable resume messages using the actual conversation state,
with graceful fallback to static strings when state fields are unpopulated.

Public API:
  build_resume_hint(capability, phase, state) -> str
  SUPPORTED_CAPABILITY_PHASES: frozenset[str]  — the 8 known combos
"""

from __future__ import annotations

import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Supported combinations — exported so tests can enumerate them
# ---------------------------------------------------------------------------

SUPPORTED_CAPABILITY_PHASES: frozenset[str] = frozenset(
    {
        "booking.create:extracting",
        "booking.create:confirming",
        "booking.create:recommending",
        "booking.update:selecting",
        "booking.update:extracting",
        "booking.update:confirming",
        "booking.cancel:selecting",
        "booking.cancel:confirming",
    }
)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _fmt_dt(iso_str: str) -> str:
    """Parse an ISO datetime string and return a short human label.

    Example: ``"2025-12-05T14:00:00"`` → ``"Dec 5 at 14:00"``
    Returns empty string on any parse error — never raises.
    """
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%-d %b at %H:%M") if hasattr(dt, "strftime") else ""
    except (ValueError, TypeError):
        return ""


def _fmt_slot(start_iso: str, end_iso: str) -> str:
    """Return ``"Dec 5 14:00–16:00"`` from two ISO strings.

    Returns empty string on any parse error — never raises.
    """
    try:
        start = datetime.fromisoformat(start_iso)
        end = datetime.fromisoformat(end_iso)
        start_label = (
            start.strftime("%-d %b %H:%M") if hasattr(start, "strftime") else ""
        )
        end_label = end.strftime("%H:%M")
        return f"{start_label}–{end_label}" if start_label else ""
    except (ValueError, TypeError):
        return ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_resume_hint(capability: str, phase: str, state: dict) -> str:
    """Build a context-enriched resume hint string.

    The returned string is the hint text only — the caller is responsible for
    any framing (e.g. "Got it! "). Falls back to a static string when the
    relevant state fields are absent.

    Args:
        capability: e.g. ``"booking.create"``
        phase:      e.g. ``"confirming"``
        state:      the raw JSON-deserialized state dict from ConversationContext

    Returns:
        A non-empty human-readable hint string.
    """
    key = f"{capability}:{phase}"

    match key:
        case "booking.create:extracting":
            lab = state.get("lab_name")
            start_raw = state.get("start_time")
            if lab and start_raw:
                start_label = _fmt_dt(str(start_raw))
                if start_label:
                    return (
                        f"let's get back to creating your booking for {lab} "
                        f"starting {start_label} — what details were you adding?"
                    )
            if lab:
                return (
                    f"let's get back to creating your booking for {lab} "
                    "— what details were you adding?"
                )
            return "let's get back to creating your booking — what details were you adding?"

        case "booking.create:confirming":
            lab = state.get("lab_name")
            start_raw = state.get("start_time")
            end_raw = state.get("end_time")
            if lab and start_raw and end_raw:
                slot_label = _fmt_slot(str(start_raw), str(end_raw))
                if slot_label:
                    return (
                        f"your booking for {lab} on {slot_label} "
                        "is ready to confirm — shall we go ahead?"
                    )
            if lab:
                return (
                    f"your booking for {lab} is ready to confirm — shall we go ahead?"
                )
            return "your booking is ready to confirm — shall we go ahead?"

        case "booking.create:recommending":
            slots = state.get("recommended_slots") or []
            count = len(slots)
            if count:
                plural = "s" if count != 1 else ""
                return (
                    f"you were choosing from {count} available time slot{plural} "
                    "— want to continue?"
                )
            return "you were choosing from available time slots — want to continue?"

        case "booking.update:selecting":
            return "you were selecting which booking to update."

        case "booking.update:extracting":
            booking_id = state.get("selected_label") or state.get("selected_booking_id")
            if booking_id:
                return f"you were updating booking {booking_id} — what would you like to change?"
            return "you were updating your booking details."

        case "booking.update:confirming":
            booking_id = state.get("selected_label") or state.get("selected_booking_id")
            if booking_id:
                return f"your update to booking {booking_id} is ready to confirm."
            return "your update is ready to confirm."

        case "booking.cancel:selecting":
            return "you were selecting which booking to cancel."

        case "booking.cancel:confirming":
            booking_id = state.get("selected_label") or state.get("selected_booking_id")
            if booking_id:
                return f"you were about to cancel booking {booking_id} — cancel it?"
            return "your cancellation is ready to confirm."

        case _:
            return "let's pick up where we left off."
