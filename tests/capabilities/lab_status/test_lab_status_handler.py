"""Tests for TASK-032: LabStatusHandler — stateless lab availability queries.

Covers:
  TC-1: Summary query returns live counts from mocked API
  TC-2: Summary uses API data, not hardcoded values
  TC-3: Specific free lab query returns "free"
  TC-4: Specific active lab — not mistakenly "free"
  TC-5: Dashboard API error → graceful message
  TC-6: Specific lab not found → clear message references user input
  TC-7: is_complete always True across all paths
  TC-8: _classify_query: summary keywords → "summary"
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.capabilities.lab_status.handler import (
    LabStatusHandler,
    _classify_query,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ctx(
    summary: dict | None = None,
    lab_list: list | None = None,
    raise_on_summary: bool = False,
    raise_on_list: bool = False,
) -> MagicMock:
    ctx = MagicMock()
    ctx.lab_service = MagicMock()
    if raise_on_summary:
        ctx.lab_service.get_lab_dashboard_summary = AsyncMock(
            side_effect=Exception("API down")
        )
    else:
        ctx.lab_service.get_lab_dashboard_summary = AsyncMock(
            return_value=summary or {}
        )
    if raise_on_list:
        ctx.lab_service.get_lab_dashboard_list = AsyncMock(
            side_effect=Exception("API down")
        )
    else:
        ctx.lab_service.get_lab_dashboard_list = AsyncMock(return_value=lab_list or [])
    return ctx


def _lab_item(computer_name: str, status: str) -> dict:
    return {"computer": {"computer_name": computer_name, "status": status}, "id": 1}


# ---------------------------------------------------------------------------
# TC-1 / TC-2: Summary path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_summary_returns_counts():
    """TC-1: Free count and total appear in the summary message."""
    handler = LabStatusHandler()
    ctx = _make_ctx(
        summary={
            "total": 10,
            "status": {
                "free": 3,
                "active": 2,
                "offline": 4,
                "maintaining": 0,
                "inactive": 1,
            },
        }
    )
    result = await handler.handle("any labs free?", {}, [], ctx)
    assert "3" in result.messages[0]
    assert "10" in result.messages[0]


@pytest.mark.asyncio
async def test_summary_uses_api_data_not_hardcoded():
    """TC-2: Message reflects the mocked total, not a hardcoded number."""
    handler = LabStatusHandler()
    ctx = _make_ctx(
        summary={
            "total": 7,
            "status": {
                "free": 7,
                "active": 0,
                "offline": 0,
                "maintaining": 0,
                "inactive": 0,
            },
        }
    )
    result = await handler.handle("how many labs are available?", {}, [], ctx)
    assert "7" in result.messages[0]


# ---------------------------------------------------------------------------
# TC-3 / TC-4: Specific lab path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_specific_lab_free():
    """TC-3: computer status 'free' → says 'free'."""
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[_lab_item("DEMO-C-00969", "free")])
    result = await handler.handle("is DEMO-C-00969 free?", {}, [], ctx)
    assert "free" in result.messages[0].lower()


@pytest.mark.asyncio
async def test_specific_lab_active_not_free():
    """TC-4: computer status 'active' → says 'active', NOT 'free'."""
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[_lab_item("DEMO-C-00969", "active")])
    result = await handler.handle("is DEMO-C-00969 free?", {}, [], ctx)
    msg = result.messages[0].lower()
    assert "active" in msg or "in use" in msg
    # "free" must NOT appear (it should say active/in-use)
    assert "free" not in msg


@pytest.mark.asyncio
async def test_specific_lab_case_insensitive():
    """Computer name lookup is case-insensitive (user types lowercase)."""
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[_lab_item("DEMO-C-00969", "free")])
    result = await handler.handle("is demo-c-00969 free?", {}, [], ctx)
    assert "free" in result.messages[0].lower()


# ---------------------------------------------------------------------------
# TC-5: API error path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_summary_api_error_returns_polite_message():
    """TC-5a: /summary API error → graceful message, no crash."""
    handler = LabStatusHandler()
    ctx = _make_ctx(raise_on_summary=True)
    result = await handler.handle("any labs free?", {}, [], ctx)
    assert "couldn't check" in result.messages[0].lower()
    assert result.is_complete is True


@pytest.mark.asyncio
async def test_specific_api_error_returns_polite_message():
    """TC-5b: /lab-dashboard/ API error → graceful message."""
    handler = LabStatusHandler()
    ctx = _make_ctx(raise_on_list=True)
    result = await handler.handle("is DEMO-C-00969 free?", {}, [], ctx)
    assert "couldn't check" in result.messages[0].lower()
    assert result.is_complete is True


# ---------------------------------------------------------------------------
# TC-6: Specific lab not found
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_specific_lab_not_found():
    """TC-6: lab not in list → includes user input in response."""
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[_lab_item("DEMO-C-OTHER99", "free")])
    result = await handler.handle("is DEMO-C-99999 free?", {}, [], ctx)
    msg = result.messages[0].lower()
    assert "couldn't find" in msg or "not find" in msg
    # References the user's input
    assert "demo-c-99999" in msg


# ---------------------------------------------------------------------------
# TC-7: is_complete always True
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_is_complete_summary():
    handler = LabStatusHandler()
    ctx = _make_ctx(summary={"total": 5, "status": {"free": 5}})
    result = await handler.handle("any labs free?", {}, [], ctx)
    assert result.is_complete is True


@pytest.mark.asyncio
async def test_is_complete_specific_found():
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[_lab_item("DEMO-C-00969", "free")])
    result = await handler.handle("is DEMO-C-00969 free?", {}, [], ctx)
    assert result.is_complete is True


@pytest.mark.asyncio
async def test_is_complete_specific_not_found():
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[])
    result = await handler.handle("is DEMO-C-XYZ free?", {}, [], ctx)
    assert result.is_complete is True


@pytest.mark.asyncio
async def test_is_complete_on_error():
    handler = LabStatusHandler()
    ctx = _make_ctx(raise_on_summary=True)
    result = await handler.handle("any labs free?", {}, [], ctx)
    assert result.is_complete is True


# ---------------------------------------------------------------------------
# TC-8: _classify_query routing
# ---------------------------------------------------------------------------


def test_classify_query_summary_keywords():
    assert _classify_query("any labs free?") == ("summary", None)
    # "how many labs are available" → filtered_count (TASK-035: count phrase + status keyword)
    assert _classify_query("how many labs are available")[0] in (
        "summary",
        "filtered_count",
    )
    assert _classify_query("lab status") == ("summary", None)
    assert _classify_query("any free labs right now") == ("summary", None)


def test_classify_query_specific_with_computer_name():
    kind, name = _classify_query("is DEMO-C-00969 free?")
    assert kind == "specific"
    assert name == "DEMO-C-00969"


def test_classify_query_specific_uppercase_normalised():
    kind, name = _classify_query("is demo-c-00969 free?")
    assert kind == "specific"
    assert name == "DEMO-C-00969"


def test_classify_query_defaults_to_summary():
    """Unknown message defaults to summary."""
    kind, name = _classify_query("what about the labs?")
    assert kind == "summary"
    assert name is None
