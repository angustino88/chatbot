"""Human-friendly time slot formatting.

Migrated from app/workflows/booking/utils/format_slot_response.py (renamed).
No logic changes — purely a rename + path update.
"""

from datetime import datetime


def _day_label(dt: datetime, now: datetime) -> str:
    """Return a concise day label for *dt* relative to *now*."""
    delta_days = (dt.date() - now.date()).days

    if delta_days == 0:
        return "Today"
    if delta_days == 1:
        return "Tomorrow"
    if 2 <= delta_days <= 6:
        day_name = dt.strftime("%a")  # Mon, Tue, Wed, …
        if dt.isocalendar()[1] != now.isocalendar()[1]:
            return f"{day_name} next week"
        return day_name
    # 7+ days (or past — shouldn't happen, but handled gracefully)
    return f"{dt.day}/{dt.month}"


def format_slot(start: datetime, end: datetime, now: datetime) -> str:
    """Return a human-friendly representation of a time slot.

    Examples:
      Today 14:00 to 16:00
      Tomorrow 09:00 to 11:00
      Wed 14:00 to 16:00
      Today 23:00 to 01:00 next day
    """
    start_label = _day_label(start, now)
    start_hm = start.strftime("%H:%M")
    end_hm = end.strftime("%H:%M")
    days_apart = (end.date() - start.date()).days

    if days_apart == 0:
        return f"{start_label} {start_hm} to {end_hm}"
    if days_apart == 1:
        return f"{start_label} {start_hm} to {end_hm} next day"
    # Multi-day: both boundaries get their own label
    end_label = _day_label(end, now)
    return f"{start_label} {start_hm} to {end_label} {end_hm}"
