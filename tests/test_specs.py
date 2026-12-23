"""find_equipment_by_specs: from the user's words to the backend's match request and back."""

import json

import httpx
import pytest
from pydantic_ai import ModelRetry

from app.assistant.specs import SpecNeed, pick, to_requirements
from app.labmango.models import SpecDefinition
from tests.conftest import Script, choice, no_status

MATCH = "/labs/equipment/actions/match"
DEFINITIONS = [
    {"id": 31, "name": "Bandwidth", "unit": "MHz", "value_type": choice("number")},
    {"id": 32, "name": "Analog channels", "unit": "", "value_type": choice("number")},
    {"id": 33, "name": "Max voltage", "unit": "V", "value_type": choice("number")},
    {"id": 34, "name": "Min voltage", "unit": "V", "value_type": choice("number")},
    {"id": 35, "name": "Interface", "unit": "", "value_type": choice("text")},
    {"id": 36, "name": "USB power", "unit": "", "value_type": choice("boolean")},
]
SPECS = [SpecDefinition.model_validate({**d, "category_id": None}) for d in DEFINITIONS]
FRIDAY = {"free_from": "2030-01-04T00:00", "free_until": "2030-01-05T00:00"}
FAST = {"spec": "bandwidth", "condition": "at_least", "values": ["1"], "unit": "GHz"}
FOUR = {"spec": "channels", "condition": "at_least", "values": [4]}


def need(spec="bandwidth", condition="at_least", values=("1",), **extra) -> SpecNeed:
    return SpecNeed(spec=spec, condition=condition, values=list(values), **extra)


def match(name: str, *, id: int = 1, full: bool = True, score: str = "1.00", **extra):
    return {
        "equipment": {"id": id, "uid": f"u{id}", "name": name},
        "product_model": {"id": 9, "name": "DSOX4104A"},
        "score": score,
        "is_full_match": full,
        "requirements": [
            {
                "spec_definition_id": 31,
                "name": "Bandwidth",
                "status": choice("matched"),
                "actual": "1000 MHz",
            },
            {
                "spec_definition_id": 32,
                "name": "Analog channels",
                "status": choice("matched" if full else "unknown"),
                "actual": "4" if full else None,
            },
        ],
        "location": "RF Bench 7",
        "condition": choice("operational"),
        "is_on_loan": False,
        **extra,
    }


def answer(*matches, truncated: bool = False) -> dict:
    return {"data": {"is_truncated": truncated, "matches": list(matches)}}


@pytest.fixture
def inventory(api):
    """The catalog reads, and the match route to fill in."""

    def facets(request):
        rows = {
            "kind_id": ["Digital oscilloscope", "Analog oscilloscope", "Power supply"],
            "category_id": ["Instruments", "Computing"],
        }[request.url.params["dimension"]]
        data = [
            {"value": {"id": 50 + i, "name": n}, "equipment_count": 2}
            for i, n in enumerate(rows)
        ]
        return httpx.Response(
            200, json={"data": data, "meta": {"pagination": {"count": len(data)}}}
        )

    api.get("/labs/equipment/facets").mock(side_effect=facets)
    api.get("/labs/equipment/reference-data/specification-definitions").respond(
        json={"data": DEFINITIONS, "meta": {"pagination": {"count": len(DEFINITIONS)}}}
    )
    return api.post(MATCH)


async def run(make_conversation, **args):
    script = Script(("tool", ("find_equipment_by_specs", args)), ("text", "Done."))
    await make_conversation(script).handle("find me a scope by its specs", no_status)
    return script.tool_returns()[-1]


def sent(route) -> list[dict]:
    return [json.loads(c.request.content) for c in route.calls]


async def test_a_scope_by_specs_free_on_friday(make_conversation, inventory):
    inventory.respond(
        json=answer(match("SC-07"), match("SC-09", id=2, full=False, score="0.50"))
    )
    result = await run(
        make_conversation,
        equipment="digital oscilloscope",
        needs=[FAST, FOUR],
        **FRIDAY,
    )

    assert sent(inventory) == [
        {
            "requirements": [
                {
                    "spec_definition_id": 31,
                    "op": "gte",
                    "value": "1",
                    "unit": "GHz",
                    "required": True,
                },
                {"spec_definition_id": 32, "op": "gte", "value": "4", "required": True},
            ],
            "kind_id": 50,
            "available_from": "2030-01-04T00:00:00+07:00",
            "available_until": "2030-01-05T00:00:00+07:00",
            "include_near_matches": True,
            "limit": 15,
        }
    ]
    [full], [near] = result["matches"], result["near_matches"]
    assert full["name"] == "SC-07" and "not_met" not in full
    assert full["specs"] == {"Bandwidth": "1000 MHz", "Analog channels": "4"}
    # A near match says what it misses, so it cannot pass for a match.
    assert near["not_met"] == ["Analog channels"]
    assert near["specs"]["Analog channels"] == "not recorded"
    assert "availability" not in result and "Jan 2030" in result["free_during"]


async def test_near_matches_are_not_asked_for_a_single_need(
    make_conversation, inventory
):
    """With one required specification the backend's "near matches" are all equipment."""
    inventory.respond(json=answer())
    result = await run(make_conversation, needs=[FAST, {**FOUR, "nice_to_have": True}])
    [body] = sent(inventory)
    assert body["include_near_matches"] is False
    assert [r["required"] for r in body["requirements"]] == [True, False]
    assert result["matches"] == [] and "not recorded" in result["note"]
    assert result["availability"].startswith("Not checked")


async def test_several_kinds_are_searched_and_merged_best_first(
    make_conversation, inventory
):
    def by_kind(request):
        if json.loads(request.content)["kind_id"] == 50:
            return httpx.Response(
                200, json=answer(match("B", id=2, full=False, score="0.50"))
            )
        return httpx.Response(200, json=answer(match("A"), truncated=True))

    inventory.mock(side_effect=by_kind)
    result = await run(make_conversation, equipment="oscilloscopes", needs=[FAST, FOUR])
    assert {b["kind_id"] for b in sent(inventory)} == {50, 51}
    assert [m["name"] for m in result["matches"]] == ["A"]
    assert [m["name"] for m in result["near_matches"]] == ["B"]
    assert result["searched_kinds"] == ["Digital oscilloscope", "Analog oscilloscope"]
    assert "More units match" in result["note"]


async def test_free_equipment_without_specs(make_conversation, inventory):
    inventory.respond(
        json=answer(match("PS-1", condition=choice("in_maintenance"), is_on_loan=True))
    )
    result = await run(make_conversation, equipment="power supply", **FRIDAY)
    assert sent(inventory)[0]["requirements"] == []
    assert result["matches"][0]["condition"] == "In maintenance"
    assert result["matches"][0]["on_loan_now"] is True


async def test_unknown_names_come_back_with_the_choices(make_conversation, inventory):
    spec = await run(make_conversation, needs=[{**FAST, "spec": "bandwith"}])
    assert "No specification is called" in spec["error"]
    assert spec["specifications"][0] == "Bandwidth (MHz)"
    kind = await run(make_conversation, equipment="centrifuge", needs=[FAST])
    assert "Power supply" in kind["kinds"]
    assert not inventory.called


async def test_a_kind_beyond_the_first_page_is_found(make_conversation, inventory, api):
    def facets(request):
        params = request.url.params
        first = params["page"] == "1"
        rows = (
            [(i, f"Kind {i:03}") for i in range(100)] if first else [(900, "Wattmeter")]
        )
        data = [{"value": {"id": i, "name": n}, "equipment_count": 1} for i, n in rows]
        return httpx.Response(
            200, json={"data": data, "meta": {"pagination": {"count": 101}}}
        )

    api.get("/labs/equipment/facets").mock(side_effect=facets)
    inventory.respond(json=answer(match("WM-1")))
    await run(make_conversation, equipment="wattmeter", needs=[FAST])
    assert sent(inventory)[0]["kind_id"] == 900


async def test_a_member_gets_the_refusal(make_conversation, inventory):
    inventory.respond(
        403, json={"error": {"code": "permission_denied", "message": "Not allowed."}}
    )
    result = await run(make_conversation, needs=[FAST])
    assert result["error_code"] == "permission_denied"


async def test_a_search_for_anything_is_sent_back(make_conversation, inventory):
    script = Script(
        (
            "tool",
            ("find_equipment_by_specs", {"needs": [{**FAST, "nice_to_have": True}]}),
        ),
        ("text", "What kind of equipment?"),
    )
    await make_conversation(script).handle("a scope with nice specs", no_status)
    retries = [p for m in script.seen for p in m.parts if p.part_kind == "retry-prompt"]
    assert "kind of equipment or a specification" in retries[0].content
    assert not inventory.called


# Names and values -------------------------------------------------------------------------


def test_a_name_means_one_specification_or_is_returned_as_a_choice():
    assert [d.id for d in pick("channels", SPECS)] == [32]
    assert [d.id for d in pick("USB-power", SPECS)] == [36]
    assert [d.id for d in pick("voltage", SPECS)] == [33, 34]
    ambiguous = to_requirements([need("voltage")], SPECS)
    assert ambiguous["specifications"] == ["Max voltage (V)", "Min voltage (V)"]


def test_values_and_units():
    [joined] = to_requirements([need(values=["1.5GHz"])], SPECS)
    assert (joined["value"], joined["unit"]) == ("1.5", "GHz")
    [between] = to_requirements(
        [need(condition="between", values=[100, 300], unit="MHz")], SPECS
    )
    assert between["value"] == ["100", "300"] and between["op"] == "between"
    [boolean] = to_requirements([need("usb power", "equals", [True])], SPECS)
    assert boolean["value"] == "True" and "unit" not in boolean
    [text] = to_requirements([need("interface", "one_of", ["USB, LAN", "GPIB"])], SPECS)
    assert text["value"] == ["USB, LAN", "GPIB"]


@pytest.mark.parametrize(
    "bad",
    [
        need(values=["1,000"]),  # the backend would read 1
        need(values=["1GHz"], unit="MHz"),
        need(condition="between", values=["1"]),
        need(values=["1", "2"]),
    ],
)
def test_unclear_values_go_back_to_the_model(bad):
    with pytest.raises(ModelRetry):
        to_requirements([bad], SPECS)
