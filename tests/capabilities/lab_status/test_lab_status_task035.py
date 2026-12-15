"""Tests for TASK-035: Filtered status count query.

Covers:
  TC-1: "how many labs are offline?" → correct count
  TC-2: All 5 status keywords map correctly
  TC-3: Synonym: "how many busy labs?" → active
  TC-4: Unknown keyword → falls through to summary
  TC-5: Count = 0 → "No labs are currently {label}."
  TC-6: "give me a lab overview" still returns full summary
  TC-7: Specific lab query not affected (regression)
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.capabilities.lab_status.handler import LabStatusHandler, _classify_query


def _make_ctx(summary: dict | None = None, raise_on_summary: bool = False) -> MagicMock:
    ctx = MagicMock()
    ctx.lab_service = MagicMock()
    if raise_on_summary:
        ctx.lab_service.get_lab_dashboard_summary = AsyncMock(
            side_effect=Exception("API down")
        )
    else:
        ctx.lab_service.get_lab_dashboard_summary = AsyncMock(
            return_value=summary
            or {
                "total": 20,
                "status": {
                    "free": 5,
                    "active": 3,
                    "offline": 4,
                    "maintaining": 1,
                    "inactive": 7,
                },
            }
        )
    return ctx


# ---------------------------------------------------------------------------
# TC-1: "how many labs are offline?" → correct count from mock
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_filtered_count_offline():
    handler = LabStatusHandler()
    ctx = _make_ctx()
    result = await handler.handle("how many labs are offline?", {}, [], ctx)
    assert "4" in result.messages[0]


# ---------------------------------------------------------------------------
# TC-2: All 5 status keywords
# ---------------------------------------------------------------------------


def test_classify_filtered_count_offline():
    assert _classify_query("how many labs are offline?") == (
        "filtered_count",
        "offline",
    )


def test_classify_filtered_count_free():
    assert _classify_query("how many free labs are there?") == (
        "filtered_count",
        "free",
    )


def test_classify_filtered_count_active():
    assert _classify_query("how many active labs?") == ("filtered_count", "active")


def test_classify_filtered_count_maintaining():
    assert _classify_query("how many labs are maintaining?") == (
        "filtered_count",
        "maintaining",
    )


def test_classify_filtered_count_inactive():
    assert _classify_query("how many inactive labs?") == ("filtered_count", "inactive")


# ---------------------------------------------------------------------------
# TC-3: Synonym "busy" → active
# ---------------------------------------------------------------------------


def test_classify_filtered_count_busy_synonym():
    assert _classify_query("how many busy labs?") == ("filtered_count", "active")


# ---------------------------------------------------------------------------
# TC-4: Unknown keyword → falls through to summary
# ---------------------------------------------------------------------------


def test_classify_unknown_status_keyword_falls_to_summary():
    kind, _ = _classify_query("how many broken labs?")
    assert kind == "summary"


# ---------------------------------------------------------------------------
# TC-5: Count = 0 → "No labs are currently..."
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_filtered_count_zero():
    handler = LabStatusHandler()
    ctx = _make_ctx(
        summary={
            "total": 10,
            "status": {
                "free": 0,
                "active": 3,
                "offline": 0,
                "maintaining": 0,
                "inactive": 7,
            },
        }
    )
    result = await handler.handle("how many free labs?", {}, [], ctx)
    assert "No labs are currently" in result.messages[0]


# ---------------------------------------------------------------------------
# TC-6: Overview → full summary (regression)
# ---------------------------------------------------------------------------


def test_overview_routes_to_summary():
    assert _classify_query("give me a lab overview") == ("summary", None)


# ---------------------------------------------------------------------------
# TC-7: Specific lab query not affected (regression)
# ---------------------------------------------------------------------------


def test_specific_lab_query_not_affected():
    assert _classify_query("is DEMO-C-00969 free?") == ("specific", "DEMO-C-00969")
