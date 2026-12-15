"""Tests for LabService.get_lab_dashboard_summary and get_lab_dashboard_list.

Covers TC-10 and TC-11 from TASK-032 test plan.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.lab import LabService


def _make_service(get_response: dict) -> LabService:
    client = MagicMock()
    client.get = AsyncMock(return_value=get_response)
    redis = MagicMock()
    redis.get = AsyncMock(return_value=None)
    redis.set = AsyncMock()
    settings = MagicMock()
    return LabService(client=client, redis_manager=redis, settings=settings)


# ---------------------------------------------------------------------------
# TC-10: get_lab_dashboard_summary
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_lab_dashboard_summary_returns_data():
    """TC-10: get_lab_dashboard_summary returns the 'data' key from API response."""
    payload = {
        "total": 23,
        "status": {
            "free": 15,
            "active": 2,
            "offline": 4,
            "maintaining": 0,
            "inactive": 2,
        },
    }
    svc = _make_service({"data": payload})
    result = await svc.get_lab_dashboard_summary()
    assert result == payload


@pytest.mark.asyncio
async def test_get_lab_dashboard_summary_calls_correct_endpoint():
    """TC-10: confirms /labs/lab-dashboard/summary endpoint is called."""
    svc = _make_service({"data": {}})
    await svc.get_lab_dashboard_summary()
    svc._client.get.assert_called_once_with("/labs/lab-dashboard/summary")


# ---------------------------------------------------------------------------
# TC-11: get_lab_dashboard_list
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_lab_dashboard_list_calls_dashboard_endpoint():
    """TC-11: confirms /labs/lab-dashboard/ (not lab-informations) is called."""
    svc = _make_service({"data": []})
    await svc.get_lab_dashboard_list()
    svc._client.get.assert_called_once_with("/labs/lab-dashboard/")


@pytest.mark.asyncio
async def test_get_lab_dashboard_list_with_status_filter():
    """TASK-034: passing status='free' adds ?status=free to the URL."""
    svc = _make_service({"data": []})
    await svc.get_lab_dashboard_list(status="free")
    svc._client.get.assert_called_once_with("/labs/lab-dashboard/?status=free")


@pytest.mark.asyncio
async def test_get_lab_dashboard_list_returns_plain_list():
    """TC-11: plain list response is returned directly."""
    items = [{"id": 1, "computer": {"computer_name": "DEMO-C-00969", "status": "free"}}]
    svc = _make_service({"data": items})
    result = await svc.get_lab_dashboard_list()
    assert result == items


@pytest.mark.asyncio
async def test_get_lab_dashboard_list_handles_paginated_response():
    """TC-11: paginated {items: [...], total: N} shape returns the items list."""
    items = [{"id": 1, "computer": {"computer_name": "DEMO-C-00969", "status": "free"}}]
    svc = _make_service({"data": {"items": items, "total": 1}})
    result = await svc.get_lab_dashboard_list()
    assert result == items


@pytest.mark.asyncio
async def test_get_lab_dashboard_list_empty_data_returns_empty_list():
    svc = _make_service({"data": []})
    result = await svc.get_lab_dashboard_list()
    assert result == []
