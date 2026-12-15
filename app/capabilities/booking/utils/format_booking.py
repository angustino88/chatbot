"""Shared booking item display formatting.

Extracted from cancel.py and update.py (Rule of Three: list.py is the third consumer).
Format identity is required for pre-fill matching: BookingListHandler generates button
labels using this function, and BookingUpdateHandler._select() matches against it.
"""

from __future__ import annotations

from app.schemas import UserBookingItem


def format_booking_choice(b: UserBookingItem) -> str:
    """Format a booking for list display and button matching.

    Output: "<lab> — <dd/mm> <HH:MM> to <HH:MM> (<project>)"
    Example: "Lab 101 — 28/03 09:00 to 11:00 (Protein Extraction)"
    """
    lab = b.computer_name or b.lab_name or f"Lab {b.lab_id}"
    day = b.from_date_time.strftime("%d/%m")
    start = b.from_date_time.strftime("%H:%M")
    end = b.to_date_time.strftime("%H:%M")
    return f"{lab} — {day} {start} to {end} ({b.project_name})"
