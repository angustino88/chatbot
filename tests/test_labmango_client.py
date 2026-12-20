import json

import httpx
import pytest

from app.labmango.client import ApiError, BackendUnavailable
from tests.conftest import ME, at, booking_json


async def test_me_unwraps_envelope_and_sends_bearer(api, client):
    route = api.get("/users/me").respond(json={"data": ME})
    user = await client.me()
    assert user.id == 5 and user.name == "Alice"
    assert route.calls.last.request.headers["Authorization"] == "Bearer aaa.bbb.ccc"


async def test_error_envelope_becomes_api_error(api, client):
    api.post("/labs/bench-bookings").respond(
        409,
        json={
            "error": {
                "code": "bench_not_free",
                "message": "The bench is already booked then.",
                "details": [
                    {
                        "field": "starts_at",
                        "code": "overlap",
                        "message": "Overlaps BK-0007.",
                    }
                ],
                "request_id": "f" * 32,
            }
        },
    )
    with pytest.raises(ApiError) as caught:
        await client.create_booking(
            bench_id=7,
            starts_at=at("2030-01-02T14:00"),
            ends_at=at("2030-01-02T16:00"),
            project_id=3,
            reason="x",
            idempotency_key="k",
        )
    err = caught.value
    assert (err.status, err.code, err.request_id) == (409, "bench_not_free", "f" * 32)
    assert err.describe() == "The bench is already booked then. Overlaps BK-0007."


async def test_unauthorized_flag(api, client):
    api.get("/users/me").respond(
        401,
        json={"error": {"code": "not_authenticated", "message": "No.", "details": []}},
    )
    with pytest.raises(ApiError) as caught:
        await client.me()
    assert caught.value.is_unauthorized


async def test_network_failure_is_backend_unavailable(api, client):
    api.get("/users/me").mock(side_effect=httpx.ConnectError("boom"))
    with pytest.raises(BackendUnavailable):
        await client.me()


async def test_create_sends_offset_times_and_idempotency_key(api, client):
    route = api.post("/labs/bench-bookings").respond(201, json={"data": booking_json()})
    booking = await client.create_booking(
        bench_id=7,
        starts_at=at("2030-01-02T14:00"),
        ends_at=at("2030-01-02T16:00"),
        project_id=3,
        reason="Antenna test",
        idempotency_key="11111111-1111-1111-1111-111111111111",
    )
    request = route.calls.last.request
    assert request.headers["Idempotency-Key"] == "11111111-1111-1111-1111-111111111111"
    assert json.loads(request.content) == {
        "bench_id": 7,
        "starts_at": "2030-01-02T14:00:00+07:00",
        "ends_at": "2030-01-02T16:00:00+07:00",
        "project_id": 3,
        "reason": "Antenna test",
    }
    assert booking.booking_code == "BK-0041"


async def test_list_my_bookings_params(api, client):
    route = api.get("/labs/bench-bookings").respond(
        json={
            "data": [booking_json()],
            "meta": {
                "pagination": {
                    "count": 1,
                    "page": 1,
                    "page_size": 20,
                    "next": None,
                    "previous": None,
                }
            },
        }
    )
    page = await client.list_my_bookings(ends_at_gte=at("2030-01-01T08:00"), q="RF")
    params = route.calls.last.request.url.params
    assert params["view_side"] == "my_booking"
    assert params["ends_at_gte"] == "2030-01-01T08:00:00+07:00"
    assert "starts_at_lt" not in params
    assert params["q"] == "RF" and params["ordering"] == "starts_at"
    assert page.count == 1 and page.items[0].bench.name == "RF Bench 7"


async def test_availability_omits_unused_params(api, client):
    route = api.get("/labs/benches/availability").respond(
        json={
            "data": {
                "window_starts_at": "2030-01-02T07:00:00Z",
                "window_ends_at": "2030-01-02T09:00:00Z",
                "is_truncated": False,
                "benches": [],
            }
        }
    )
    await client.bench_availability(
        starts_at=at("2030-01-02T14:00"),
        ends_at=at("2030-01-02T16:00"),
        has_computing=True,
    )
    params = dict(route.calls.last.request.url.params)
    assert params == {
        "starts_at": "2030-01-02T14:00:00+07:00",
        "ends_at": "2030-01-02T16:00:00+07:00",
        "has_computing": "true",
        "mode": "fully_free",
        "limit": "10",
    }


async def test_availability_sends_free_minutes_min_with_any_free(api, client):
    route = api.get("/labs/benches/availability").respond(
        json={
            "data": {
                "window_starts_at": "2030-01-02T07:00:00Z",
                "window_ends_at": "2030-01-02T09:00:00Z",
                "is_truncated": False,
                "benches": [],
            }
        }
    )
    await client.bench_availability(
        starts_at=at("2030-01-02T14:00"),
        ends_at=at("2030-01-02T16:00"),
        mode="any_free",
        free_minutes_min=15,
    )
    params = dict(route.calls.last.request.url.params)
    assert params["mode"] == "any_free"
    assert params["free_minutes_min"] == "15"
    assert "min_free_minutes" not in params


async def test_booking_code_is_path_escaped(api, client):
    route = api.get("/labs/bench-bookings/code/A%2FB").respond(
        json={"data": booking_json(code="A/B")}
    )
    await client.get_booking_by_code("A/B")
    assert route.called


def test_naive_datetime_is_rejected():
    from datetime import datetime

    from app.labmango.client import _iso

    with pytest.raises(ValueError):
        _iso(datetime(2030, 1, 2, 14, 0))
