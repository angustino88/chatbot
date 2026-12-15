"""Resource status tools, with a scripted model and a mocked LabMango dashboard."""

from __future__ import annotations

from typing import Any

import httpx

from tests.conftest import Script, choice, no_status, utc


def dashboard_bench(
    *,
    id: int = 7,
    name: str = "RF Bench 7",
    lifecycle: str = "in_service",
    condition: str = "operational",
    booking: dict[str, Any] | None = None,
    computer: dict[str, Any] | None = None,
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": id,
        "sku": f"BN-{id:04d}",
        "name": name,
        "lifecycle_status": choice(lifecycle),
        "condition": choice(condition),
        "bench_group": None,
        "bench_type": {"id": 1, "name": "RF"},
        "location": {
            "station": {"id": 2, "name": "Station A"},
            "room": {"id": 1, "name": "Room 101"},
            "building": None,
            "slot_label": None,
        },
        "is_favorite": False,
        "current_booking": booking,
        "computing": computer,
        "samples": samples or [],
        "licenses": [],
        "assigned_equipment_count": 1,
        "image_url": None,
        "updated_at": utc("2030-01-02T08:00"),
    }


def computer(status: str = "free", **extra: Any) -> dict[str, Any]:
    return {
        "id": 70,
        "sku": "PC-0070",
        "name": "DEMO-C-00969",
        "ip_address": "10.0.0.7",
        "os_name": "Windows",
        "rdp_file_url": None,
        "activity_status": status,
        "remote_user": "bob",
        "remote_user_display_name": "Bob",
        "remote_computer": "BOB-LAPTOP",
        "remote_ip": "10.0.0.99",
        "status_started_at": extra.get("since"),
        **{k: v for k, v in extra.items() if k != "since"},
    }


def current_booking(user_id: int, code: str = "BK-0099") -> dict[str, Any]:
    return {
        "id": 99,
        "booking_code": code,
        "starts_at": utc("2030-01-02T08:00"),
        "ends_at": utc("2030-01-02T12:00"),
        "status": "in_progress",
        "user": {"id": user_id, "username": "u", "display_name": "Bob Builder"},
    }


def page(*benches: dict[str, Any], count: int | None = None) -> dict[str, Any]:
    return {
        "data": list(benches),
        "meta": {
            "pagination": {
                "count": len(benches) if count is None else count,
                "page": 1,
                "page_size": 20,
                "next": None,
                "previous": None,
            }
        },
    }


async def test_status_of_a_bench_booked_by_someone_else_hides_who(
    make_conversation, api
):
    route = api.get("/labs/dashboard").respond(
        json=page(
            dashboard_bench(booking=current_booking(6), computer=computer("active"))
        )
    )
    script = Script(
        ("tool", ("check_resource_status", {"name": "RF Bench 7"})),
        ("text", "RF Bench 7 is booked and in use."),
    )
    [reply] = await make_conversation(script).handle("Is RF Bench 7 free?", no_status)

    assert reply["text"] == "RF Bench 7 is booked and in use."
    params = route.calls.last.request.url.params
    assert params["q"] == "RF Bench 7"
    [result] = script.tool_returns()
    [match] = result["matches"]
    assert match["free_right_now"] is False
    assert match["current_booking"]["yours"] is False
    assert "code" not in match["current_booking"]
    assert "Booked by someone else until" in match["summary"]
    assert "in use (a session is open)" in match["summary"]
    # No identity of other people reaches the model.
    text = str(result)
    for secret in ("Bob", "bob", "BK-0099", "10.0.0"):
        assert secret not in text


async def test_own_booking_shows_code(make_conversation, api):
    api.get("/labs/dashboard").respond(
        json=page(dashboard_bench(booking=current_booking(5, "BK-0005")))
    )
    script = Script(
        ("tool", ("check_resource_status", {"name": "RF Bench 7"})),
        ("text", "It is booked by you."),
    )
    await make_conversation(script).handle("status of RF Bench 7", no_status)
    [match] = script.tool_returns()[0]["matches"]
    assert match["current_booking"]["yours"] is True
    assert match["current_booking"]["code"] == "BK-0005"
    assert "Booked by you until" in match["summary"]


async def test_free_bench_and_maintenance_are_separate_states(make_conversation, api):
    api.get("/labs/dashboard").respond(
        json=page(
            dashboard_bench(id=7, computer=computer("free")),
            dashboard_bench(id=8, name="RF Bench 8", condition="in_maintenance"),
            dashboard_bench(id=9, name="RF Bench 9", lifecycle="retired"),
        )
    )
    script = Script(
        ("tool", ("check_resource_status", {"name": "RF Bench"})),
        ("text", "Here they are."),
    )
    await make_conversation(script).handle("status of the RF benches", no_status)
    free, maint, retired = script.tool_returns()[0]["matches"]
    assert free["free_right_now"] is True
    assert "Not booked right now." in free["summary"]
    assert maint["free_right_now"] is False
    assert "Under maintenance." in maint["summary"]
    assert maint["condition"] == "In maintenance"
    assert retired["free_right_now"] is False
    assert "Not in service (retired)." in retired["summary"]


async def test_computer_name_falls_back_to_equipment_scan(make_conversation, api):
    def respond(request):
        if "q" in request.url.params:
            return httpx.Response(200, json=page())
        assert request.url.params["has_computing"] == "true"
        return httpx.Response(
            200,
            json=page(
                dashboard_bench(
                    id=3,
                    name="Other",
                    computer={**computer(), "name": "X-1", "sku": "PC-1"},
                ),
                dashboard_bench(
                    computer=computer(
                        "offline", since=utc("2030-01-02T07:30"), is_stale=True
                    )
                ),
            ),
        )

    api.get("/labs/dashboard").mock(side_effect=respond)
    script = Script(
        ("tool", ("check_resource_status", {"name": "demo-c-00969"})),
        ("text", "The computer is offline."),
    )
    await make_conversation(script).handle("is DEMO-C-00969 up?", no_status)
    [match] = script.tool_returns()[0]["matches"]
    assert match["bench"] == "RF Bench 7"
    assert match["computer"]["status"] == "offline"
    assert match["computer"]["report_is_stale"] is True
    assert "offline (not reporting) since" in match["summary"]
    # An offline computer does not stop someone using the bench.
    assert match["free_right_now"] is True


async def test_unknown_name(make_conversation, api):
    api.get("/labs/dashboard").respond(json=page())
    script = Script(
        ("tool", ("check_resource_status", {"name": "Nope"})),
        ("text", "I could not find it."),
    )
    await make_conversation(script).handle("status of Nope", no_status)
    result = script.tool_returns()[0]
    assert result["matches"] == []
    assert "Nothing named" in result["note"]


async def test_resource_details(make_conversation, api):
    detail = dashboard_bench(computer=computer("active"))
    detail["current_booking"] = {
        k: v for k, v in current_booking(6).items() if k != "user"
    }
    detail.update(
        {
            "description": "Shielded RF bench",
            "documentation_url": "https://docs.example/rf7",
            "criticality": "high",
            "equipment_by_category": [
                {
                    "id": 1,
                    "name": "Computers",
                    "equipment": [
                        {
                            "id": 70,
                            "sku": "PC-0070",
                            "name": "DEMO-C-00969",
                            "category": {"id": 1, "name": "Computers"},
                            "role": "primary",
                            "position": 1,
                            "assigned_at": utc("2029-01-01T00:00"),
                            "computing_activity": {
                                "status": "active",
                                "last_agent_report_at": utc("2030-01-02T08:59"),
                                "is_stale": False,
                            },
                            "licenses": [{"id": 4, "sku": "LIC-4", "name": "MATLAB"}],
                        }
                    ],
                }
            ],
            "upcoming_bookings": [
                {
                    "id": 100,
                    "booking_code": "BK-0100",
                    "starts_at": utc("2030-01-03T09:00"),
                    "ends_at": utc("2030-01-03T11:00"),
                    "status": "reserved",
                }
            ],
        }
    )
    api.get("/labs/dashboard/benches/7").respond(json={"data": detail})
    script = Script(
        ("tool", ("resource_details", {"bench_id": 7})),
        ("text", "Details shown."),
    )
    await make_conversation(script).handle("what is on bench 7?", no_status)
    result = script.tool_returns()[0]
    assert result["description"] == "Shielded RF bench"
    assert result["documentation_url"] == "https://docs.example/rf7"
    [item] = result["equipment"]
    assert item["name"] == "DEMO-C-00969 (PC-0070)"
    assert item["activity"] == "in use (a session is open)"
    assert item["licenses"] == ["MATLAB (LIC-4)"]
    assert result["upcoming_bookings"] == ["Thu 3 Jan 2030 09:00–11:00"]
    # Detail bookings carry no owner: the summary does not guess.
    assert result["current_booking"]["yours"] is None
    assert "Booked until" in result["summary"]
    assert "BK-0099" not in str(result) and "BK-0100" not in str(result)


async def test_find_by_status_resolves_room_and_filters(make_conversation, api):
    api.get("/labs/dashboard/rooms").respond(
        json={
            "data": [{"id": 1, "name": "Room 101"}, {"id": 2, "name": "Room 202"}],
            "meta": {
                "pagination": {
                    "count": 2,
                    "page": 1,
                    "page_size": 100,
                    "next": None,
                    "previous": None,
                }
            },
        }
    )
    route = api.get("/labs/dashboard").respond(
        json=page(dashboard_bench(computer=computer("offline")), count=25)
    )
    script = Script(
        (
            "tool",
            (
                "find_resources_by_status",
                {"computer_status": "offline", "room": "room 101", "booked_now": False},
            ),
        ),
        ("text", "One offline computer."),
    )
    await make_conversation(script).handle("offline computers in room 101?", no_status)
    params = route.calls.last.request.url.params
    assert params["activity_status"] == "offline"
    assert params["location"] == "1"
    assert params["is_booked"] == "false"
    assert params["lifecycle_status"] == "in_service"
    assert "condition" not in params
    result = script.tool_returns()[0]
    assert result["total"] == 25
    assert set(result["benches"][0]) == {
        "bench_id",
        "bench",
        "location",
        "free_right_now",
        "summary",
    }
    assert "first 1 of 25" in result["note"]


async def test_find_by_status_ambiguous_room(make_conversation, api):
    api.get("/labs/dashboard/rooms").respond(
        json={
            "data": [{"id": 1, "name": "Room 101"}, {"id": 2, "name": "Room 102"}],
            "meta": {},
        }
    )
    route = api.get("/labs/dashboard").respond(json=page())
    script = Script(
        ("tool", ("find_resources_by_status", {"room": "Room 10"})),
        ("text", "Which room?"),
    )
    await make_conversation(script).handle("benches in room 10", no_status)
    result = script.tool_returns()[0]
    assert result["rooms"] == ["Room 101", "Room 102"]
    assert not route.called


async def test_dashboard_forbidden_becomes_explained_error(make_conversation, api):
    api.get("/labs/dashboard").respond(
        403,
        json={
            "error": {
                "code": "permission_denied",
                "message": "Not allowed.",
                "details": [],
                "request_id": "r",
            }
        },
    )
    script = Script(
        ("tool", ("check_resource_status", {"name": "RF Bench 7"})),
        ("text", "You cannot see the dashboard."),
    )
    [reply] = await make_conversation(script).handle("status of RF Bench 7", no_status)
    assert reply["text"] == "You cannot see the dashboard."
    assert script.tool_returns()[0]["error_code"] == "permission_denied"
