from datetime import datetime, timedelta

import pytest

from app.assistant.clock import Clock, humanize_minutes, load_time_zone
from tests.conftest import TZ


def test_load_time_zone_accepts_only_iana_names():
    assert load_time_zone("Asia/Ho_Chi_Minh").key == "Asia/Ho_Chi_Minh"
    for bad in ("Not/AZone", "+07:00", "../etc/passwd"):
        with pytest.raises(ValueError):
            load_time_zone(bad)


def test_parse_reads_naive_times_as_local():
    clock = Clock(TZ)
    assert clock.parse("2030-01-02T14:00").isoformat() == "2030-01-02T14:00:00+07:00"
    assert clock.parse("2030-01-02T07:00:00Z").astimezone(TZ).hour == 14


def test_span_same_day_and_overnight():
    clock = Clock(TZ)
    start = datetime(2030, 1, 2, 14, 0, tzinfo=TZ)
    assert clock.span(start, start + timedelta(hours=2)) == "Wed 2 Jan 2030 14:00–16:00"
    assert (
        clock.span(start, start + timedelta(hours=12))
        == "Wed 2 Jan 2030 14:00 – Thu 3 Jan 2030 02:00"
    )


def test_span_says_today_and_tomorrow():
    clock = Clock(TZ)
    now = clock.now().replace(hour=9, minute=0)
    assert clock.span(now, now + timedelta(hours=1)).startswith("Today 09:00")
    tomorrow = now + timedelta(days=1)
    assert clock.span(tomorrow, tomorrow + timedelta(hours=1)).startswith(
        "Tomorrow 09:00"
    )


def test_humanize_minutes():
    assert humanize_minutes(240) == "4 hours"
    assert humanize_minutes(90) == "1 h 30 min"
    assert humanize_minutes(30) == "30 min"
