"""Deterministic booking selection from a free-text reply.

Used by the update / cancel "selecting" phase. Previously only an exact button
label or a bare number ("1") was accepted, so replies like "the first one",
"#2", "BOOKING-AB12", "the one on 15/11" or "DEMO-C-00968" just re-showed the
list — one of the main "the bot is dumb" moments.

Matching order (first unique hit wins):
  1. exact label (case-insensitive)
  2. booking code (BOOKING-XXXX)
  3. number / ordinal ("2", "#2", "no. 2", "second", "thứ 2", "cái 2", "last")
  4. label substring either way (button text slightly edited)
  5. unique match on lab / computer name, dd/mm date, or HH:MM start time
Returns None when nothing matches or the reply is ambiguous.
"""

from __future__ import annotations

import re
from typing import Sequence

from app.capabilities.booking.utils.format_booking import format_booking_choice
from app.schemas import UserBookingItem

_BOOKING_CODE_RE = re.compile(r"\bBOOKING-[A-Za-z0-9]+\b", re.IGNORECASE)

_ORDINALS: dict[str, int] = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7, "eighth": 8, "8th": 8, "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
    "đầu tiên": 1, "dau tien": 1, "thứ nhất": 1, "thu nhat": 1,
    "thứ hai": 2, "thu hai": 2, "thứ ba": 3, "thu ba": 3, "thứ tư": 4,
    "thu tu": 4, "thứ năm": 5, "thu nam": 5,
}
_NUMBER_RE = re.compile(
    r"^(?:#|no\.?\s*|number\s*|option\s*|booking\s*|số\s*|so\s*|thứ\s*|thu\s*|cái\s*|cai\s*)?(\d{1,2})$"
)
_DATE_RE = re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})\b")
_TIME_RE = re.compile(r"\b(\d{1,2})[:h](\d{2})\b")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _unique(hits: list[UserBookingItem]) -> UserBookingItem | None:
    uniq = {b.id: b for b in hits}
    return next(iter(uniq.values())) if len(uniq) == 1 else None


def match_booking_selection(
    message: str, bookings: Sequence[UserBookingItem]
) -> UserBookingItem | None:
    if not bookings:
        return None
    msg = _norm(message)
    if not msg:
        return None
    labels = [_norm(format_booking_choice(b)) for b in bookings]

    # 1. exact label
    for b, label in zip(bookings, labels):
        if msg == label:
            return b

    # 2. booking code
    code_match = _BOOKING_CODE_RE.search(message)
    if code_match:
        code = code_match.group(0).lower()
        return next((b for b in bookings if (b.booking_code or "").lower() == code), None)

    # 3. number / ordinal
    stripped = re.sub(r"^(the|cái|cai|booking|chọn|chon)\s+", "", msg)
    stripped = re.sub(r"\s+(one|cái|booking)$", "", stripped).strip(" .")
    m = _NUMBER_RE.match(stripped)
    if m:
        idx = int(m.group(1))
        return bookings[idx - 1] if 1 <= idx <= len(bookings) else None
    for word, idx in _ORDINALS.items():
        if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", msg):
            return bookings[idx - 1] if idx <= len(bookings) else None
    if re.search(r"\b(last|latest|cuối|cuoi)\b", msg) and len(msg) <= 20:
        return bookings[-1]
    if len(bookings) == 1 and re.search(
        r"\b(that|this|it|the one|that one|this one|cái đó|cái này)\b", msg
    ):
        return bookings[0]

    # 4. label substring (button text edited / truncated)
    if len(msg) >= 8:
        hit = _unique([b for b, label in zip(bookings, labels) if msg in label or label in msg])
        if hit:
            return hit

    # 5. attribute matches — keep only candidates matching ALL given attributes
    candidates = list(bookings)
    used_attr = False

    names_hit = [
        b
        for b in candidates
        if any(
            n and len(n) >= 3 and n.lower() in msg
            for n in (b.computer_name, b.lab_name, b.booking_code)
        )
    ]
    if names_hit:
        candidates, used_attr = names_hit, True

    d = _DATE_RE.search(msg)
    if d:
        day, month = int(d.group(1)), int(d.group(2))
        date_hit = [
            b for b in candidates
            if b.from_date_time.day == day and b.from_date_time.month == month
        ]
        if date_hit:
            candidates, used_attr = date_hit, True
        else:
            return None

    t = _TIME_RE.search(msg)
    if t:
        hh, mm = int(t.group(1)), int(t.group(2))
        time_hit = [
            b for b in candidates
            if b.from_date_time.hour == hh and b.from_date_time.minute == mm
        ]
        if time_hit:
            candidates, used_attr = time_hit, True

    if used_attr:
        return _unique(candidates)
    return None
