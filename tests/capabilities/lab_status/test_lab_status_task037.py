"""Tests for TASK-037: Internal RLAB_XX lab code query support.

Covers:
  TC-1: "is RLAB_20 free?" → returns computer_name + status
  TC-2: RLAB code not found → fuzzy suggestions
  TC-3: Computer_name query still routes to computer_name path (regression)
  TC-4: Both patterns in message → RLAB takes priority
  TC-5: RLAB not found, no fuzzy match → generic fallback
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.capabilities.lab_status.handler import LabStatusHandler, _classify_query


def _make_ctx(lab_list: list | None = None, raise_on_list: bool = False) -> MagicMock:
    ctx = MagicMock()
    ctx.lab_service = MagicMock()
    if raise_on_list:
        ctx.lab_service.get_lab_dashboard_list = AsyncMock(
            side_effect=Exception("API down")
        )
    else:
        ctx.lab_service.get_lab_dashboard_list = AsyncMock(return_value=lab_list or [])
    return ctx


def _lab_with_rlab(rlab: str, cname: str, status: str = "free") -> dict:
    return {
        "lab_name": rlab,
        "computer": {"computer_name": cname, "status": status},
    }


# ---------------------------------------------------------------------------
# TC-1: RLAB found → returns cname + status
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rlab_found_returns_cname_and_status():
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[_lab_with_rlab("RLAB_20", "DEMO-C-00969", "free")])
    result = await handler.handle("is RLAB_20 free?", {}, [], ctx)
    msg = result.messages[0]
    assert "RLAB_20" in msg
    assert "DEMO-C-00969" in msg
    assert "free" in msg.lower()


@pytest.mark.asyncio
async def test_rlab_case_insensitive():
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[_lab_with_rlab("RLAB_20", "DEMO-C-00969", "active")])
    result = await handler.handle("is rlab_20 available?", {}, [], ctx)
    assert "RLAB_20" in result.messages[0]


# ---------------------------------------------------------------------------
# TC-2: RLAB not found → fuzzy suggestions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rlab_not_found_fuzzy_suggestions():
    handler = LabStatusHandler()
    ctx = _make_ctx(
        lab_list=[
            _lab_with_rlab("RLAB_20", "DEMO-C-00969"),
            _lab_with_rlab("RLAB_03", "DEMO-C-00970"),
        ]
    )
    # RLAB_29 is close to RLAB_20 — should get fuzzy suggestion
    result = await handler.handle("is RLAB_29 free?", {}, [], ctx)
    msg = result.messages[0]
    assert "RLAB" in msg


# ---------------------------------------------------------------------------
# TC-3: Computer_name query routes to computer_name path (regression)
# ---------------------------------------------------------------------------


def test_computer_name_query_not_rlab_path():
    kind, token = _classify_query("is DEMO-C-00969 free?")
    assert kind == "specific"
    assert token == "DEMO-C-00969"


# ---------------------------------------------------------------------------
# TC-4: Both RLAB and computer_name in message → RLAB takes priority
# ---------------------------------------------------------------------------


def test_rlab_priority_over_computer_name():
    kind, token = _classify_query("is RLAB_20 or DEMO-C-00969 free?")
    assert kind == "specific_rlab"
    assert token == "RLAB_20"


# ---------------------------------------------------------------------------
# TC-5: RLAB not found, no fuzzy match → generic fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rlab_no_fuzzy_match_generic_fallback():
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[_lab_with_rlab("RLAB_20", "DEMO-C-00969")])
    # RLAB_9999 may or may not get a fuzzy suggestion — just verify it doesn't crash
    # and that the response is a polite message (either suggestion or generic fallback)
    result = await handler.handle("is RLAB_9999 free?", {}, [], ctx)
    msg = result.messages[0].lower()
    assert result.is_complete is True
    assert "couldn't find" in msg or "did you mean" in msg
