from datetime import datetime, timezone, timedelta

# The backend (Django/DRF) treats every naive datetime it receives as GMT+7.
SERVER_OFFSET_MINUTES: int = 7 * 60  # 420
SERVER_TZ = timezone(timedelta(minutes=SERVER_OFFSET_MINUTES))

# Default offset used when the client does not send one — same as server,
# so the conversion becomes a no-op and nothing breaks for existing clients.
DEFAULT_UTC_OFFSET_MINUTES: int = 7 * 60  # GMT+7


def _client_tz(utc_offset_minutes: int) -> timezone:
    """Build a stdlib timezone from an integer UTC offset in minutes."""
    return timezone(timedelta(minutes=utc_offset_minutes))


def client_naive_to_server_naive(dt: datetime, utc_offset_minutes: int) -> datetime:
    """Convert a naive datetime (client local time) → naive datetime (server GMT+7).

    Example - client is UTC+9 (offset=540), user said "2 PM":
        dt = 2025-07-18T14:00:00 (naive, represents 14:00 in UTC+9)
        → attaches UTC+9 -> 14:00+09:00
        → converts to GMT+7 -> 12:00+07:00
        → strips tzinfo -> 12:00  (what the backend expects)
    """
    aware = dt.replace(tzinfo=_client_tz(utc_offset_minutes))
    server_aware = aware.astimezone(SERVER_TZ)
    return server_aware.replace(tzinfo=None)


def server_naive_to_client_naive(dt: datetime, utc_offset_minutes: int) -> datetime:
    """Convert a naive datetime (server GMT+7) → naive datetime (client local).

    Example - server returns a slot at 12:00 (naive GMT+7), client is UTC+9:
        → attaches GMT+7 -> 12:00+07:00
        → converts to UTC+9 -> 14:00+09:00
        → strips tzinfo -> 14:00  (what the user should see)
    """
    aware = dt.replace(tzinfo=SERVER_TZ)
    client_aware = aware.astimezone(_client_tz(utc_offset_minutes))
    return client_aware.replace(tzinfo=None)


def client_now_naive(utc_offset_minutes: int) -> datetime:
    """Return the current wall-clock time in the client's timezone as a naive datetime.

    Used to inject the correct "now" into the LLM prompt so it resolves
    relative dates ("tomorrow", "next Monday") in the user's local timezone,
    and to validate that extracted times are in the future.
    """
    return datetime.now(tz=_client_tz(utc_offset_minutes)).replace(tzinfo=None)


def server_now_naive() -> datetime:
    """Return the current wall-clock time in the SERVER timezone (GMT+7), naive.

    Never use bare ``datetime.now()`` to compare against backend datetimes: the
    bot host may run in UTC (Docker default), which would make "now" 7 hours
    behind the backend's naive GMT+7 values.
    """
    return datetime.now(tz=SERVER_TZ).replace(tzinfo=None)
