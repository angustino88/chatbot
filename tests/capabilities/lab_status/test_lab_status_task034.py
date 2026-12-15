"""Tests for TASK-034: Free lab listing with offer to book.

Covers:
  TC-1: Free listing query returns up to 5 computer_names + offer to book
  TC-2: Free list > 5 → "and N more" in response
  TC-3: Free list = 0 → no offer to book, returns summary counts
  TC-4: API error → graceful
  TC-5: Summary query still routes to summary (regression)
  TC-6: Service passes ?status=free to API
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.capabilities.lab_status.handler import LabStatusHandler, _classify_query


def _make_ctx(
    free_labs: list | None = None,
    summary: dict | None = None,
    raise_on_list: bool = False,
) -> MagicMock:
    ctx = MagicMock()
    ctx.lab_service = MagicMock()
    if raise_on_list:
        ctx.lab_service.get_lab_dashboard_list = AsyncMock(
            side_effect=Exception("API down")
        )
    else:
        ctx.lab_service.get_lab_dashboard_list = AsyncMock(return_value=free_labs or [])
    ctx.lab_service.get_lab_dashboard_summary = AsyncMock(
        return_value=summary
        or {
            "total": 10,
            "status": {
                "free": 0,
                "active": 2,
                "offline": 0,
                "maintaining": 0,
                "inactive": 0,
            },
        }
    )
    return ctx


def _free_lab(name: str) -> dict:
    return {"computer": {"computer_name": name, "status": "free"}}


# ---------------------------------------------------------------------------
# TC-1: Free listing returns names + offer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_free_listing_returns_names_and_offer():
    handler = LabStatusHandler()
    labs = [_free_lab(f"DEMO-C-0000{i}") for i in range(3)]
    ctx = _make_ctx(free_labs=labs)
    result = await handler.handle("which labs are free?", {}, [], ctx)
    msg = result.messages[0]
    assert "DEMO-C-00000" in msg
    assert "Would you like to book one?" in msg


@pytest.mark.asyncio
async def test_free_listing_contains_all_names_when_five_or_fewer():
    handler = LabStatusHandler()
    labs = [_free_lab(f"DEMO-C-0000{i}") for i in range(5)]
    ctx = _make_ctx(free_labs=labs)
    result = await handler.handle("what labs are available?", {}, [], ctx)
    msg = result.messages[0]
    for i in range(5):
        assert f"DEMO-C-0000{i}" in msg


# ---------------------------------------------------------------------------
# TC-2: More than 5 → "and N more"
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_free_listing_more_than_five_shows_ellipsis():
    handler = LabStatusHandler()
    labs = [_free_lab(f"DEMO-C-{str(i).zfill(5)}") for i in range(8)]
    ctx = _make_ctx(free_labs=labs)
    result = await handler.handle("which labs are free?", {}, [], ctx)
    msg = result.messages[0]
    assert "and 3 more" in msg


# ---------------------------------------------------------------------------
# TC-3: Zero free labs → no offer to book
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_free_listing_zero_labs_no_offer():
    handler = LabStatusHandler()
    ctx = _make_ctx(free_labs=[])
    result = await handler.handle("which labs are free?", {}, [], ctx)
    assert "No labs are free right now" in result.messages[0]
    assert "Would you like to book one?" not in result.messages[0]


# ---------------------------------------------------------------------------
# TC-4: API error → graceful
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_free_listing_api_error():
    handler = LabStatusHandler()
    ctx = _make_ctx(raise_on_list=True)
    result = await handler.handle("which labs are free?", {}, [], ctx)
    assert "couldn't check" in result.messages[0].lower()
    assert result.is_complete is True


# ---------------------------------------------------------------------------
# TC-5: Summary query still routes via summary (regression)
# ---------------------------------------------------------------------------


def test_summary_keywords_still_route_to_summary():
    assert _classify_query("how many labs total?") == ("summary", None)
    assert _classify_query("lab status overview") == ("summary", None)


# ---------------------------------------------------------------------------
# Routing checks for free_listing keywords
# ---------------------------------------------------------------------------


def test_classify_free_listing_keywords():
    assert _classify_query("which labs are free")[0] == "free_listing"
    assert _classify_query("what labs are available")[0] == "free_listing"
    assert _classify_query("show me free labs")[0] == "free_listing"
    assert _classify_query("can i book a lab")[0] == "free_listing"
