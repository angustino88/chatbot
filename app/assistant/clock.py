"""Time handling in the user's own time zone.

The LLM sees and writes local wall-clock times (``2026-12-16T14:00``); the API gets offset-aware
RFC 3339 times. This module is the only place the two meet.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def load_time_zone(name: str) -> ZoneInfo:
    """The IANA zone ``name``. Raises ``ValueError`` for an unknown or malformed name."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"unknown time zone {name!r}") from exc


def describe_time_zone(tz: ZoneInfo) -> str:
    offset = datetime.now(tz).strftime("%z")
    return f"{tz.key} (UTC{offset[:3]}:{offset[3:]})"


@dataclass(frozen=True)
class Clock:
    tz: ZoneInfo

    def now(self) -> datetime:
        return datetime.now(self.tz).replace(microsecond=0)

    def today(self) -> date:
        return self.now().date()

    def parse(self, text: str) -> datetime:
        """Parse an ISO 8601 datetime; a time without an offset is local to the user."""
        value = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
        if value.tzinfo is None:
            value = value.replace(tzinfo=self.tz)
        return value.replace(microsecond=0)

    def local(self, value: datetime) -> datetime:
        return value.astimezone(self.tz)

    def iso(self, value: datetime) -> str:
        """Local wall-clock time for the LLM, without seconds or offset."""
        return self.local(value).strftime("%Y-%m-%dT%H:%M")

    def day(self, value: datetime) -> str:
        local = self.local(value)
        today = self.today()
        if local.date() == today:
            return "Today"
        if local.date() == today + timedelta(days=1):
            return "Tomorrow"
        if local.date() == today - timedelta(days=1):
            return "Yesterday"
        label = f"{local:%a} {local.day} {local:%b}"
        if local.year != today.year:
            label += f" {local.year}"
        return label

    def moment(self, value: datetime) -> str:
        """``Today 14:05`` or ``Mon 15 Dec 22:00``."""
        return f"{self.day(value)} {self.local(value):%H:%M}"

    def span(self, starts_at: datetime, ends_at: datetime) -> str:
        """``Tomorrow 14:00–16:00`` or ``Mon 15 Dec 22:00 – Tue 16 Dec 02:00``."""
        start, end = self.local(starts_at), self.local(ends_at)
        if start.date() == end.date():
            return f"{self.day(start)} {start:%H:%M}–{end:%H:%M}"
        return f"{self.day(start)} {start:%H:%M} – {self.day(end)} {end:%H:%M}"


def humanize_minutes(minutes: int) -> str:
    hours, rest = divmod(int(minutes), 60)
    if hours and rest:
        return f"{hours} h {rest} min"
    if hours:
        return f"{hours} hour" + ("s" if hours != 1 else "")
    return f"{rest} min"
