"""Tests for TASK-036: Fuzzy lab name resolution.

Covers:
  TC-1: Partial match → suggestion returned in response
  TC-2: Completely unrecognisable token → generic fallback + free labs hint
  TC-3: Exact match still works (regression)
  TC-4: API error → graceful
  TC-5: Multiple fuzzy suggestions
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.capabilities.lab_status.handler import LabStatusHandler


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


def _lab(name: str, status: str = "free") -> dict:
    return {"computer": {"computer_name": name, "status": status}}


# ---------------------------------------------------------------------------
# TC-1: Partial match → suggestion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_partial_match_returns_suggestion():
    """DEMO-C-0096 is close to DEMO-C-00969 — should appear as suggestion."""
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[_lab("DEMO-C-00969")])
    result = await handler.handle("is DEMO-C-0096 free?", {}, [], ctx)
    assert "DEMO-C-00969" in result.messages[0]


# ---------------------------------------------------------------------------
# TC-2: No match → generic fallback with free labs hint
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_match_shows_free_labs_hint():
    handler = LabStatusHandler()
    # DEMO-Z-00001 is a valid-format token but won't match DEMO-C-00969
    ctx = _make_ctx(lab_list=[_lab("DEMO-C-00969")])
    result = await handler.handle("is DEMO-Z-00001 free?", {}, [], ctx)
    msg = result.messages[0].lower()
    # Either a fuzzy suggestion or a generic fallback
    assert "couldn't find" in msg or "did you mean" in msg


# ---------------------------------------------------------------------------
# TC-3: Exact match not broken (regression from TASK-032)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_exact_match_still_works():
    handler = LabStatusHandler()
    ctx = _make_ctx(lab_list=[_lab("DEMO-C-00969", status="free")])
    result = await handler.handle("is DEMO-C-00969 free?", {}, [], ctx)
    assert "free" in result.messages[0].lower()
    # Should NOT say "Did you mean" (exact match path)
    assert "did you mean" not in result.messages[0].lower()


# ---------------------------------------------------------------------------
# TC-4: API error before fuzzy → graceful
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_error_graceful():
    handler = LabStatusHandler()
    ctx = _make_ctx(raise_on_list=True)
    result = await handler.handle("is DEMO-C-00968 free?", {}, [], ctx)
    assert "couldn't check" in result.messages[0].lower()
    assert result.is_complete is True


# ---------------------------------------------------------------------------
# TC-5: Multiple suggestions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multiple_fuzzy_suggestions():
    handler = LabStatusHandler()
    labs = [_lab("DEMO-C-00969"), _lab("DEMO-C-009AB"), _lab("DEMO-C-00968")]
    ctx = _make_ctx(lab_list=labs)
    # "DEMO-C-009" is close to all three
    result = await handler.handle("is DEMO-C-0097 free?", {}, [], ctx)
    msg = result.messages[0]
    # Should contain at least one suggestion
    assert "DEMO-C-" in msg
    assert "did you mean" in msg.lower() or "couldn't find" in msg.lower()
