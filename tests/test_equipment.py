"""Equipment inventory tools for lab coordinators, with a scripted model and a mocked LabMango API."""

from __future__ import annotations

from typing import Any

import httpx

from tests.conftest import Script, choice, no_status, utc


def unit(
    *,
    id: int = 301,
    name: str = "Spectrum analyzer 1",
    status: str = "available",
    placement: dict[str, Any] | None = None,
    loan: dict[str, Any] | None = None,
    calibration: bool = False,
) -> dict[str, Any]:
    return {
        "id": id,
        "uid": "00000000-0000-0000-0000-000000000301",
        "category": {"id": 2, "name": "Instruments"},
        "kind": {"id": 5, "name": "Spectrum analyzer"},
        "type": None,
        "sku": f"EQ-{id}",
        "name": name,
        "image_url": None,
        "manufacturer": {"id": 9, "name": "Keysight"},
        "product_model": {"id": 11, "name": "N9020B"},
        "serial_number": "MY12345",
        "log_label": "",
        "owner": None,
        "department": {"id": 1, "name": "RF"},
        "group": None,
        "placement": placement,
        "loan": loan,
        "reservations": [],
        "firmware_version": "",
        "power_draw_w": None,
        "weight_kg": None,
        "warranty_end_date": "2031-06-30",
        "is_calibration_required": calibration,
        "last_calibrated_at": utc("2029-01-02T09:00") if calibration else None,
        "next_calibration_due_at": utc("2030-01-01T09:00") if calibration else None,
        "is_calibration_overdue": calibration,
        "metadata": {},
        "replacement_date": None,
        "display_status": choice(status),
        "lifecycle_state": choice("in_service"),
        "condition": choice("operational"),
        "acquisition_price": None,
        "created_at": utc("2029-01-01T00:00"),
        "updated_at": utc("2029-01-01T00:00"),
        "computing": None,
    }


def page(*items: dict[str, Any], count: int | None = None) -> dict[str, Any]:
    return {
        "data": list(items),
        "meta": {"pagination": {"count": len(items) if count is None else count}},
    }


PLACED_ON_BENCH = {
    "id": 1,
    "target_type": choice("bench"),
    "bench": {
        "id": 7,
        "uid": "00000000-0000-0000-0000-000000000007",
        "name": "RF Bench 7",
    },
    "station": None,
    "room": None,
    "location_note": "",
    "role": "",
    "position": 1,
    "storage_compartment": "",
    "rack_unit": None,
    "rack_face": "",
    "placed_at": utc("2029-05-01T10:00"),
}


async def test_find_equipment_shows_properties_and_location(make_conversation, api):
    route = api.get("/labs/equipment").respond(
        json=page(
            unit(placement=PLACED_ON_BENCH),
            unit(
                id=302,
                name="Spectrum analyzer 2",
                status="borrowed",
                calibration=True,
                placement={
                    **PLACED_ON_BENCH,
                    "bench": None,
                    "station": {"id": 3, "name": "Storage S1"},
                    "storage_compartment": "Drawer 4",
                },
                loan={
                    "id": 1,
                    "batch_id": 1,
                    "borrower": {"id": 8, "username": "carol", "display_name": "Carol"},
                    "borrower_name": "",
                    "purpose": "Field test",
                    "handed_over_at": utc("2030-01-01T09:00"),
                    "due_at": utc("2030-01-05T17:00"),
                    "is_overdue": False,
                    "returned_at": None,
                },
            ),
            count=40,
        )
    )
    script = Script(
        ("tool", ("find_equipment", {"search": "N9020B"})),
        ("text", "Found them."),
    )
    await make_conversation(script).handle("where are the N9020B analyzers?", no_status)

    params = route.calls.last.request.url.params
    assert params["q"] == "N9020B"
    assert params["page_size"] == "15"
    result = script.tool_returns()[0]
    assert result["total"] == 40
    assert "first 2 of 40" in result["note"]
    first, second = result["equipment"]
    assert first["location"] == "on bench RF Bench 7"
    assert first["product_model"] == "N9020B"
    assert first["manufacturer"] == "Keysight"
    assert first["status"] == "Available"
    assert first["serial_number"] == "MY12345"
    assert "loan" not in first and "calibration" not in first
    assert second["location"] == "at station Storage S1, compartment Drawer 4"
    assert second["loan"]["borrower"] == "Carol"
    assert second["loan"]["due"] == "Sat 5 Jan 2030 17:00"
    assert second["calibration"]["overdue"] is True


async def test_find_equipment_filters_and_category_name(make_conversation, api):
    api.get("/labs/equipment/facets").respond(
        json=page(
            {"value": {"id": 2, "name": "Instruments"}, "equipment_count": 40},
            {"value": {"id": 3, "name": "Computing"}, "equipment_count": 12},
        )
    )
    route = api.get("/labs/equipment").respond(json=page())
    script = Script(
        (
            "tool",
            (
                "find_equipment",
                {
                    "category": "instruments",
                    "status": ["broken", "maintenance"],
                    "loan_overdue": True,
                },
            ),
        ),
        ("text", "None."),
    )
    await make_conversation(script).handle("broken instruments?", no_status)
    params = route.calls.last.request.url.params
    assert params["category_id"] == "2" and "category" not in params
    assert params["status"] == "broken,maintenance"
    assert params["loan_overdue"] == "true"
    assert "q" not in params and "condition" not in params
    assert "No equipment matches" in script.tool_returns()[0]["note"]


async def test_unknown_category_lists_choices(make_conversation, api):
    api.get("/labs/equipment/facets").respond(
        json=page({"value": {"id": 2, "name": "Instruments"}, "equipment_count": 4})
    )
    route = api.get("/labs/equipment").respond(json=page())
    script = Script(
        ("tool", ("count_equipment", {"category": "Furniture"})),
        ("text", "Which category?"),
    )
    await make_conversation(script).handle("how many chairs", no_status)
    result = script.tool_returns()[0]
    assert result["categories"] == ["Instruments"]
    assert not route.called


async def test_count_by_product_model(make_conversation, api):
    api.get("/labs/equipment").respond(json=page(count=52))
    facets = api.get("/labs/equipment/facets").respond(
        json=page(
            {"value": {"id": 11, "name": "N9020B"}, "equipment_count": 30},
            {"value": None, "equipment_count": 2},
            {"value": {"id": 12, "name": "N9010A"}, "equipment_count": 20},
            {"value": {"id": 13, "name": "Old"}, "equipment_count": 0},
        )
    )
    script = Script(
        (
            "tool",
            ("count_equipment", {"group_by": "product_model", "search": "Keysight"}),
        ),
        ("text", "52 in total."),
    )
    await make_conversation(script).handle(
        "how many Keysight units per model?", no_status
    )
    params = facets.calls.last.request.url.params
    assert params["dimension"] == "product_model_id"
    assert params["q"] == "Keysight"
    result = script.tool_returns()[0]
    assert result["total"] == 52
    assert result["breakdown"] == [
        {"product_model": "N9020B", "count": 30},
        {"product_model": "N9010A", "count": 20},
        {"product_model": "(not set)", "count": 2},
    ]


async def test_count_by_status_counts_each_status(make_conversation, api):
    counts = {"available": 10, "in_use": 3, "broken": 1}

    def respond(request: httpx.Request) -> httpx.Response:
        status = request.url.params.get("status")
        assert request.url.params["q"] == "oscilloscope"
        if status is None:
            return httpx.Response(200, json=page(count=14))
        return httpx.Response(200, json=page(count=counts.get(status, 0)))

    api.get("/labs/equipment").mock(side_effect=respond)
    script = Script(
        ("tool", ("count_equipment", {"group_by": "status", "search": "oscilloscope"})),
        ("text", "14 oscilloscopes."),
    )
    await make_conversation(script).handle("oscilloscopes by status?", no_status)
    result = script.tool_returns()[0]
    assert result["total"] == 14
    assert result["breakdown"] == [
        {"status": "available", "count": 10},
        {"status": "in use", "count": 3},
        {"status": "broken", "count": 1},
    ]


async def test_not_an_operator(make_conversation, api):
    api.get("/labs/equipment").respond(
        403,
        json={
            "error": {
                "code": "permission_denied",
                "message": "You do not have permission to perform this action.",
                "details": [],
                "request_id": "r1",
            }
        },
    )
    script = Script(
        ("tool", ("count_equipment", {})),
        ("text", "Your role cannot read the inventory."),
    )
    [reply] = await make_conversation(script).handle("how many units?", no_status)
    assert reply["text"] == "Your role cannot read the inventory."
    assert script.tool_returns()[0]["error_code"] == "permission_denied"


def candidate(
    *,
    id: int = 401,
    name: str = "Scope 1",
    proximity: str = "same_station",
    place: dict[str, Any] | None = None,
    warnings: list[dict[str, str]] | None = None,
    reserved: str | None = None,
) -> dict[str, Any]:
    return {
        "id": id,
        "uid": "00000000-0000-0000-0000-000000000401",
        "sku": f"EQ-{id}",
        "name": name,
        "category": {"id": 2, "name": "Instruments"},
        "kind": {"id": 6, "name": "Oscilloscope"},
        "type": None,
        "manufacturer": {"id": 9, "name": "Keysight"},
        "product_model": {"id": 12, "name": "DSOX1204G"},
        "serial_number": "CN0001",
        "display_status": choice("available"),
        "proximity": choice(proximity),
        "resting_place": place,
        "reservation_starts_at": reserved,
        "warnings": warnings or [],
    }


def dashboard_page(*names: str) -> dict[str, Any]:
    return {
        "data": [
            {
                "id": 7 + index,
                "sku": f"BN-{index}",
                "name": name,
                "lifecycle_status": choice("in_service"),
                "condition": choice("operational"),
                "location": {
                    "station": {"id": 2, "name": "Station A"},
                    "room": {"id": 1, "name": "Room 101"},
                    "building": None,
                    "slot_label": None,
                },
                "current_booking": None,
                "computing": None,
            }
            for index, name in enumerate(names)
        ],
        "meta": {"pagination": {"count": len(names)}},
    }


async def test_bench_setup_uses_backend_rules_and_relays_rows(make_conversation, api):
    api.get("/labs/dashboard").respond(json=dashboard_page("RF Bench 7"))
    route = api.get("/labs/benches/7/equipment-candidates").respond(
        json=page(
            candidate(
                place={
                    "station": {"id": 2, "name": "Station A"},
                    "room": {"id": 1, "name": "Room 101"},
                    "location_note": "",
                }
            ),
            candidate(id=402, name="Scope 2", proximity="unknown"),
            count=9,
        )
    )
    script = Script(
        (
            "tool",
            (
                "equipment_for_bench_setup",
                {"bench": "RF Bench 7", "search": "oscilloscope", "near": "room"},
            ),
        ),
        ("text", "Two scopes nearby."),
    )
    await make_conversation(script).handle(
        "which scopes can I set up on RF Bench 7?", no_status
    )

    params = route.calls.last.request.url.params
    assert params["readiness"] == "ready"
    assert params["near"] == "room"
    assert params["q"] == "oscilloscope"
    assert params["page_size"] == "15"
    result = script.tool_returns()[0]
    assert result["bench"] == "RF Bench 7"
    assert result["bench_location"] == "Room 101 / Station A"
    assert result["total"] == 9
    assert "2 closest of 9" in result["note"]
    first, second = result["equipment"]
    assert first["nearness"] == "at this bench's station"
    assert first["now_at"] == "station Station A, room Room 101"
    assert first["product_model"] == "DSOX1204G"
    assert "warnings" not in first
    assert second["nearness"] == "no recorded place" and "now_at" not in second


async def test_bench_setup_with_problems_shows_warnings(make_conversation, api):
    api.get("/labs/dashboard").respond(json=dashboard_page("RF Bench 7"))
    route = api.get("/labs/benches/7/equipment-candidates").respond(
        json=page(
            candidate(
                warnings=[
                    {
                        "code": "reserved",
                        "message": "The unit is reserved from 2030-01-05T09:00.",
                    }
                ],
                reserved=utc("2030-01-05T09:00"),
            )
        )
    )
    script = Script(
        (
            "tool",
            (
                "equipment_for_bench_setup",
                {"bench": "rf bench 7", "include_with_problems": True},
            ),
        ),
        ("text", "One, but it is reserved."),
    )
    await make_conversation(script).handle("anything at all for RF Bench 7?", no_status)
    assert route.calls.last.request.url.params["readiness"] == "all"
    [row] = script.tool_returns()[0]["equipment"]
    assert row["warnings"] == ["The unit is reserved from 2030-01-05T09:00."]
    assert row["reserved_from"] == "Sat 5 Jan 2030 09:00"


async def test_bench_setup_asks_when_bench_is_ambiguous(make_conversation, api):
    api.get("/labs/dashboard").respond(json=dashboard_page("RF Bench 7", "RF Bench 70"))
    route = api.get("/labs/benches/7/equipment-candidates").respond(json=page())
    script = Script(
        ("tool", ("equipment_for_bench_setup", {"bench": "RF Bench"})),
        ("text", "Which bench?"),
    )
    await make_conversation(script).handle("set up RF Bench", no_status)
    assert script.tool_returns()[0]["benches"] == ["RF Bench 7", "RF Bench 70"]
    assert not route.called


async def test_bench_setup_exact_name_wins_over_partial(make_conversation, api):
    api.get("/labs/dashboard").respond(json=dashboard_page("RF Bench 70", "RF Bench 7"))
    route = api.get("/labs/benches/8/equipment-candidates").respond(json=page())
    script = Script(
        ("tool", ("equipment_for_bench_setup", {"bench": "RF Bench 7"})),
        ("text", "Nothing."),
    )
    await make_conversation(script).handle("set up RF Bench 7", no_status)
    assert route.called
    assert "include_with_problems" in script.tool_returns()[0]["note"]


def template_json(id: int = 5, name: str = "RF conducted test") -> dict[str, Any]:
    return {
        "id": id,
        "name": name,
        "description": "Scope and supplies",
        "bench_type": {"id": 1, "name": "RF"},
        "is_active": True,
        "items": [
            {
                "id": 51,
                "position": 0,
                "label": "",
                "quantity": 1,
                "is_optional": False,
                "criteria": "DSOX1204G",
            },
            {
                "id": 52,
                "position": 1,
                "label": "",
                "quantity": 2,
                "is_optional": False,
                "criteria": "Power supply",
            },
            {
                "id": 53,
                "position": 2,
                "label": "Probe kit",
                "quantity": 1,
                "is_optional": True,
                "criteria": "Probe",
            },
        ],
    }


def line(
    item: dict[str, Any], status: str, missing: int, **extra: Any
) -> dict[str, Any]:
    return {
        "item": item,
        "status": status,
        "missing": missing,
        "on_bench": extra.get("on_bench", []),
        "ready": extra.get("ready", []),
        "ready_count": extra.get("ready_count", 0),
        "with_problems": extra.get("with_problems", []),
        "with_problems_count": extra.get("with_problems_count", 0),
    }


async def test_list_setup_templates(make_conversation, api):
    route = api.get("/labs/bench-setup-templates").respond(json=page(template_json()))
    script = Script(
        ("tool", ("list_setup_templates", {"search": "RF"})), ("text", "One template.")
    )
    await make_conversation(script).handle(
        "which setup templates are there?", no_status
    )
    assert route.calls.last.request.url.params["is_active"] == "true"
    [tpl] = script.tool_returns()[0]["templates"]
    assert tpl["needs"] == [
        "1 × DSOX1204G",
        "2 × Power supply",
        "1 × Probe kit (optional)",
    ]


async def test_check_setup_template_against_bench(make_conversation, api):
    api.get("/labs/bench-setup-templates").respond(
        json=page(template_json(), template_json(id=6, name="RF conducted test v2"))
    )
    api.get("/labs/dashboard").respond(json=dashboard_page("RF Bench 7"))
    items = template_json()["items"]
    check = api.get("/labs/bench-setup-templates/5/check").respond(
        json={
            "data": {
                "template": {"id": 5, "name": "RF conducted test"},
                "bench": {"id": 7, "name": "RF Bench 7"},
                "is_ready": False,
                "lines": [
                    line(
                        items[0],
                        "available",
                        0,
                        ready=[candidate(proximity="same_room")],
                        ready_count=1,
                    ),
                    line(
                        items[1],
                        "short",
                        1,
                        on_bench=[
                            {
                                "id": 9,
                                "sku": "PSU-9",
                                "name": "PSU on bench",
                                "kind": {"id": 1, "name": "PSU"},
                            }
                        ],
                        with_problems=[
                            candidate(
                                id=403,
                                name="PSU broken",
                                warnings=[
                                    {"code": "broken", "message": "The unit is broken."}
                                ],
                            )
                        ],
                        with_problems_count=1,
                    ),
                    line(items[2], "short", 1),
                ],
            }
        }
    )
    script = Script(
        (
            "tool",
            (
                "check_setup_template",
                {"template": "rf conducted test", "bench": "RF Bench 7"},
            ),
        ),
        ("text", "One power supply is missing."),
    )
    await make_conversation(script).handle(
        "can we set up RF conducted test on RF Bench 7?", no_status
    )

    assert check.calls.last.request.url.params["bench_id"] == "7"
    result = script.tool_returns()[0]
    assert result["can_be_set_up"] is False
    scope, psu, probe = result["lines"]
    assert scope["status"] == "available"
    assert scope["take"][0]["nearness"] == "in this bench's room"
    assert psu["need"] == "2 × Power supply"
    assert psu["status"] == "short" and psu["missing"] == 1
    assert psu["already_on_bench"] == ["PSU on bench"]
    assert psu["with_problems"] == {
        "count": 1,
        "examples": [{"name": "PSU broken", "problems": ["The unit is broken."]}],
    }
    assert probe["optional"] is True and probe["need"] == "1 × Probe kit"


async def test_check_setup_template_ambiguous_and_unknown(make_conversation, api):
    api.get("/labs/bench-setup-templates").respond(
        json=page(template_json(id=5, name="RF A"), template_json(id=6, name="RF B"))
    )
    script = Script(
        ("tool", ("check_setup_template", {"template": "RF"})), ("text", "Which one?")
    )
    await make_conversation(script).handle("check the RF template", no_status)
    assert script.tool_returns()[0]["templates"] == ["RF A", "RF B"]
