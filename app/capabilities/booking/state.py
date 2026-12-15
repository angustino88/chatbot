"""Focused per-capability state models for the booking domain.

Replaces BookingDraft — the 20-field mega-state that tangled create / update /
cancel concerns together.  Each model carries only the fields its capability
needs, and a `phase` Literal drives handler logic instead of scattered boolean
flags (needs_confirmation, needs_update_confirmation, needs_cancel_confirmation,
etc.).

Serialization contract:
  model_dump(mode="json") produces a plain dict that is stored in
  ConversationContext.state.  model_validate(data) restores it.
  All datetime fields serialise as ISO strings; field_validator strips tz.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Shared validator — strips UTC offset that the LLM sometimes emits
# ---------------------------------------------------------------------------


def _strip_tz(v: Optional[datetime]) -> Optional[datetime]:
    if v is not None and v.tzinfo is not None:
        return v.replace(tzinfo=None)
    return v


# ---------------------------------------------------------------------------
# BookingCreateState
# ---------------------------------------------------------------------------


class BookingCreateState(BaseModel):
    """State for the create-a-booking conversation.

    Phases:
      extracting  — slot-filling with the LLM extract agent (default)
      confirming  — slot is available; awaiting user Yes / No
      recommending — slot was taken; showing alternatives; awaiting selection
    """

    # ── Extracted slots ──────────────────────────────────────────────────────
    project_id: Optional[int] = None
    project_name: Optional[str] = None
    lab_id: Optional[int] = None
    lab_name: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    booking_reason: Optional[str] = None

    # ── Phase driver (replaces needs_confirmation / recommended_slots flags) ─
    phase: Literal["extracting", "confirming", "recommending"] = "extracting"

    # Only populated when phase == "recommending"
    # List of {"from": ISO-str, "to": ISO-str} dicts
    recommended_slots: Optional[list[dict[str, str]]] = None

    # Lab ids offered to the user as buttons in the previous turn
    # ("Did you mean lab X?" / "Which one do you mean?"). Lets a reply such as
    # "yes", "2" or "the second one" be resolved deterministically — the LLM
    # never sees those handler-generated questions in its history.
    pending_lab_ids: Optional[list[int]] = None

    # ── Validators ───────────────────────────────────────────────────────────

    @field_validator("start_time", "end_time", mode="after")
    @classmethod
    def strip_tzinfo(cls, v: Optional[datetime]) -> Optional[datetime]:
        """Strip timezone info — server backend expects naive datetimes."""
        return _strip_tz(v)

    # ── Computed helpers ─────────────────────────────────────────────────────

    @property
    def missing_fields(self) -> list[str]:
        """Names of required slots that have not yet been extracted."""
        missing = []
        if self.project_id is None:
            missing.append("project")
        if self.lab_id is None:
            missing.append("lab")
        if self.start_time is None:
            missing.append("start time")
        if self.end_time is None:
            missing.append("end time")
        if self.booking_reason is None:
            missing.append("reason")
        return missing

    @property
    def is_complete_for_check(self) -> bool:
        """True when all required slots are filled and times are valid."""
        return not self.missing_fields


# ---------------------------------------------------------------------------
# BookingUpdateState
# ---------------------------------------------------------------------------


class BookingUpdateState(BaseModel):
    """State for the update-an-existing-booking conversation.

    Phases:
      selecting   — listing user's bookings; awaiting selection (default)
      extracting  — multi-turn slot accumulation for update fields
      confirming  — diff shown; awaiting user Yes / No
    """

    # ── Selection ─────────────────────────────────────────────────────────
    # Populated after user picks a booking from the list
    selected_booking_id: Optional[int] = None
    original_start: Optional[datetime] = None  # server TZ naive
    original_end: Optional[datetime] = None  # server TZ naive
    original_lab_id: Optional[int] = None
    selected_label: Optional[str] = None  # human-readable label of the picked booking

    # Ephemeral cache — the fetched bookings list used for button matching.
    # Included in state so reconnect after the list is shown still works.
    # Each entry is a UserBookingItem.model_dump(mode="json").
    user_future_bookings: Optional[list[dict[str, Any]]] = None

    # ── Accumulated update fields ─────────────────────────────────────────
    # Keys mirror BookingUpdateRequest fields: lab_id, lab_project,
    # booking_reason, from_date_time (ISO str), to_date_time (ISO str)
    update_draft: dict[str, Any] = Field(default_factory=dict)

    # ── Phase driver ──────────────────────────────────────────────────────
    phase: Literal["selecting", "extracting", "confirming"] = "selecting"

    # ── Validators ───────────────────────────────────────────────────────

    @field_validator("original_start", "original_end", mode="after")
    @classmethod
    def strip_tzinfo(cls, v: Optional[datetime]) -> Optional[datetime]:
        return _strip_tz(v)


# ---------------------------------------------------------------------------
# BookingCancelState
# ---------------------------------------------------------------------------


class BookingCancelState(BaseModel):
    """State for the cancel-an-existing-booking conversation.

    Phases:
      selecting  — listing user's bookings; awaiting selection (default)
      confirming — summary shown; awaiting Yes, Cancel / Keep it
    """

    # ── Selection ─────────────────────────────────────────────────────────
    selected_booking_id: Optional[int] = None
    original_start: Optional[datetime] = None  # server TZ naive — for display
    original_end: Optional[datetime] = None  # server TZ naive — for display
    original_lab_id: Optional[int] = None
    selected_label: Optional[str] = None  # human-readable label of the picked booking

    # Ephemeral cache (same as update — supports reconnect-safe selection)
    user_future_bookings: Optional[list[dict[str, Any]]] = None

    # ── Phase driver ──────────────────────────────────────────────────────
    phase: Literal["selecting", "confirming"] = "selecting"

    # ── Validators ───────────────────────────────────────────────────────

    @field_validator("original_start", "original_end", mode="after")
    @classmethod
    def strip_tzinfo(cls, v: Optional[datetime]) -> Optional[datetime]:
        return _strip_tz(v)


# ---------------------------------------------------------------------------
# BookingListState
# ---------------------------------------------------------------------------


class BookingListState(BaseModel):
    """State for the booking-list capability.

    Phases:
      listing  — ready to show (or has shown) the booking list (default)
      done     — list displayed; capability complete after one successful show

    cached_bookings persists the fetched data so reconnect after the list
    was shown can replay it without a second API call.
    """

    query_type: Literal["upcoming", "next", "history"] = "upcoming"
    cached_bookings: list[dict[str, Any]] | None = None
    phase: Literal["listing", "done"] = "listing"
