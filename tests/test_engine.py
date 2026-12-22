"""Turn engine and tools, with a scripted model instead of an LLM."""

import json
import re

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from app.assistant.actions import CONFIRM, CONFIRMATION_CHOICES, DISCARD, EDIT
from app.assistant.deps import SessionExpired
from app.conversation.history import fit
from tests.conftest import (
    Script,
    availability_json,
    booking_json,
    check_json,
    no_status,
)

NEW_BOOKING = {
    "bench_id": 7,
    "starts_at": "2030-01-02T14:00",
    "ends_at": "2030-01-02T16:00",
    "project_id": 3,
    "reason": "Antenna test",
}


def propose_script(*extra):
    return Script(
        ("tool", ("propose_new_booking", NEW_BOOKING)),
        ("text", "Please check the details and confirm."),
        *extra,
    )


@pytest.fixture
def bookable(api):
    check = api.post("/labs/bench-bookings/actions/check").respond(json=check_json())
    api.get("/labs/benches/availability").respond(json=availability_json())
    api.get("/labs/lab-projects/3").respond(
        json={
            "data": {
                "id": 3,
                "name": "Radar X",
                "code": "RX-1",
                "is_active": True,
                "start_date": None,
                "end_date": None,
            }
        }
    )
    create = api.post("/labs/bench-bookings").respond(
        201, json={"data": booking_json()}
    )
    return check, create


async def test_proposal_shows_summary_and_confirm_buttons_without_writing(
    make_conversation, bookable
):
    check, create = bookable
    conv = make_conversation(propose_script())
    [reply] = await conv.handle(
        "Book RF Bench 7 on 2 Jan 2030 14-16 for Radar X, antenna test", no_status
    )

    assert reply["choices"] == CONFIRMATION_CHOICES
    assert "Please confirm this booking:" in reply["text"]
    assert "• Bench: RF Bench 7 (Room 101 / Station A)" in reply["text"]
    assert "• When: Wed 2 Jan 2030 14:00–16:00" in reply["text"]
    assert "• Project: Radar X (RX-1)" in reply["text"]
    assert not create.called
    sent = json.loads(check.calls.last.request.content)
    assert sent == {
        "suggest_alternatives": True,
        "bench_id": 7,
        "starts_at": "2030-01-02T14:00:00+07:00",
        "ends_at": "2030-01-02T16:00:00+07:00",
        "project_id": 3,
    }


async def test_confirm_creates_once_with_the_proposal_key(
    make_conversation, bookable, store
):
    _, create = bookable
    script = propose_script()
    conv = make_conversation(script)
    await conv.handle("book it", no_status)
    key = (await store.load(conv.key)).pending.idempotency_key

    [done] = await conv.handle(CONFIRM, no_status)

    assert create.call_count == 1
    assert create.calls.last.request.headers["Idempotency-Key"] == key
    assert done["is_complete"] is True and done["choices"] is None
    assert "Booking code: BK-0041" in done["text"]
    assert (await store.load(conv.key)).pending is None

    # A second Confirm (e.g. double click) has nothing to run and goes to the model instead.
    script.steps.append(("text", "Anything else?"))
    await conv.handle(CONFIRM, no_status)
    assert create.call_count == 1


async def test_any_other_message_drops_the_proposal(make_conversation, bookable, store):
    _, create = bookable
    conv = make_conversation(propose_script(("text", "Okay."), ("text", "Okay.")))
    await conv.handle("book it", no_status)
    await conv.handle("actually wait", no_status)
    assert (await store.load(conv.key)).pending is None
    await conv.handle(CONFIRM, no_status)
    assert not create.called


@pytest.mark.parametrize("button", [DISCARD, EDIT])
async def test_discard_and_edit_never_write(make_conversation, bookable, store, button):
    _, create = bookable
    conv = make_conversation(propose_script())
    await conv.handle("book it", no_status)
    [reply] = await conv.handle(button, no_status)
    assert not create.called
    assert reply["choices"] is None
    assert (await store.load(conv.key)).pending is None


async def test_refused_at_confirm_explains_backend_error(
    make_conversation, bookable, api
):
    api.post("/labs/bench-bookings").respond(
        409,
        json={
            "error": {
                "code": "bench_not_free",
                "message": "Someone booked it first.",
                "details": [],
                "request_id": "a" * 32,
            }
        },
    )
    conv = make_conversation(propose_script())
    await conv.handle("book it", no_status)
    [reply] = await conv.handle(CONFIRM, no_status)
    assert reply["text"].startswith("That didn't go through: Someone booked it first.")
    assert reply["is_complete"] is False


async def test_unbookable_proposal_returns_problems_and_alternatives(
    make_conversation, api, store
):
    api.post("/labs/bench-bookings/actions/check").respond(
        json=check_json(
            bookable=False,
            problems=[
                {
                    "code": "bench_not_free",
                    "field": None,
                    "message": "The bench is busy then.",
                }
            ],
            alternatives=[
                {
                    "bench": {
                        "id": 8,
                        "uid": "00000000-0000-0000-0000-000000000008",
                        "name": "RF Bench 8",
                    },
                    "starts_at": "2030-01-02T07:00:00Z",
                    "ends_at": "2030-01-02T09:00:00Z",
                }
            ],
        )
    )
    script = propose_script()
    conv = make_conversation(script)
    [reply] = await conv.handle("book it", no_status)

    assert reply["choices"] is None
    assert (await store.load(conv.key)).pending is None
    [tool_result] = script.tool_returns()
    assert tool_result["problems"] == ["The bench is busy then."]
    assert tool_result["alternatives"][0] == {
        "bench_id": 8,
        "bench": "RF Bench 8",
        "when": "Wed 2 Jan 2030 14:00–16:00",
        "starts_at": "2030-01-02T14:00",
        "ends_at": "2030-01-02T16:00",
    }


async def test_long_booking_mentions_approval(make_conversation, bookable, api):
    api.post("/labs/bench-bookings/actions/check").respond(
        json=check_json(approval="pending")
    )
    conv = make_conversation(propose_script())
    [reply] = await conv.handle("book it", no_status)
    assert "Approval: needed (longer than 4 hours)" in reply["text"]


async def test_change_proposal_shows_old_and_new(make_conversation, api):
    api.get("/labs/bench-bookings/41").respond(json={"data": booking_json()})
    check = api.post("/labs/bench-bookings/actions/check").respond(
        json=check_json(starts="2030-01-02T15:00", ends="2030-01-02T17:00")
    )
    update = api.patch("/labs/bench-bookings/41").respond(
        json={"data": booking_json(starts="2030-01-02T15:00", ends="2030-01-02T17:00")}
    )
    script = Script(
        (
            "tool",
            (
                "propose_booking_change",
                {
                    "booking_id": 41,
                    "new_starts_at": "2030-01-02T15:00",
                    "new_ends_at": "2030-01-02T17:00",
                },
            ),
        ),
        ("text", "Please confirm."),
    )
    conv = make_conversation(script)
    [reply] = await conv.handle("move BK-0041 one hour later", no_status)
    assert (
        "• When: Wed 2 Jan 2030 14:00–16:00 → Wed 2 Jan 2030 15:00–17:00"
        in reply["text"]
    )
    assert json.loads(check.calls.last.request.content)["booking_id"] == 41

    [done] = await conv.handle(CONFIRM, no_status)
    assert json.loads(update.calls.last.request.content) == {
        "starts_at": "2030-01-02T15:00:00+07:00",
        "ends_at": "2030-01-02T17:00:00+07:00",
    }
    assert done["text"].startswith("Updated: RF Bench 7, Wed 2 Jan 2030 15:00–17:00.")


async def test_cancellation_of_finished_booking_is_refused_by_tool(
    make_conversation, api, store
):
    api.get("/labs/bench-bookings/41").respond(
        json={"data": booking_json(status="completed")}
    )
    script = Script(
        ("tool", ("propose_cancellation", {"booking_id": 41})),
        ("text", "It's already finished."),
    )
    conv = make_conversation(script)
    await conv.handle("cancel BK-0041", no_status)
    assert (await store.load(conv.key)).pending is None
    assert "cannot be cancelled" in script.tool_returns()[0]["error"]


async def test_cancel_confirmed(make_conversation, api):
    api.get("/labs/bench-bookings/41").respond(json={"data": booking_json()})
    cancel = api.post("/labs/bench-bookings/41/actions/cancel").respond(
        json={"data": booking_json(status="cancelled")}
    )
    script = Script(
        (
            "tool",
            ("propose_cancellation", {"booking_id": 41, "reason": "Plans changed"}),
        ),
        ("text", "Confirm?"),
    )
    conv = make_conversation(script)
    await conv.handle("cancel my booking", no_status)
    [done] = await conv.handle(CONFIRM, no_status)
    assert json.loads(cancel.calls.last.request.content) == {"reason": "Plans changed"}
    assert (
        done["text"]
        == "Booking BK-0041 (RF Bench 7, Wed 2 Jan 2030 14:00–16:00) is cancelled."
    )


async def test_expired_token_inside_a_tool_ends_the_turn(make_conversation, api):
    api.get("/labs/bench-bookings").respond(
        401,
        json={
            "error": {"code": "not_authenticated", "message": "Expired.", "details": []}
        },
    )
    conv = make_conversation(
        Script(("tool", ("list_my_bookings", {})), ("text", "unused"))
    )
    with pytest.raises(SessionExpired):
        await conv.handle("my bookings", no_status)


async def test_other_backend_errors_reach_the_model(make_conversation, api):
    api.get("/labs/dashboard/summary").respond(
        503,
        json={
            "error": {
                "code": "unavailable",
                "message": "Dashboard is down.",
                "details": [],
            }
        },
    )
    script = Script(("tool", ("lab_overview", {})), ("text", "The dashboard is down."))
    conv = make_conversation(script)
    [reply] = await conv.handle("how busy is the lab?", no_status)
    assert script.tool_returns()[0] == {
        "error": "Dashboard is down.",
        "error_code": "unavailable",
    }
    assert reply["text"] == "The dashboard is down."


async def test_upcoming_bookings_hide_cancelled_ones(make_conversation, api):
    api.get("/labs/bench-bookings").respond(
        json={
            "data": [
                booking_json(),
                booking_json(id=42, code="BK-0042", status="cancelled"),
            ],
            "meta": {
                "pagination": {
                    "count": 2,
                    "page": 1,
                    "page_size": 50,
                    "next": None,
                    "previous": None,
                }
            },
        }
    )
    script = Script(
        ("tool", ("list_my_bookings", {"period": "upcoming"})),
        ("text", "You have one booking."),
    )
    conv = make_conversation(script)
    await conv.handle("my bookings", no_status)
    result = script.tool_returns()[0]
    assert [b["code"] for b in result["bookings"]] == ["BK-0041"]
    assert result["bookings"][0]["when"] == "Wed 2 Jan 2030 14:00–16:00"


async def test_present_choices_become_buttons(make_conversation):
    script = Script(
        (
            "tool",
            (
                "present_choices",
                {
                    "options": [
                        "RF Bench 7",
                        "RF Bench 8",
                        "RF Bench 7",
                        "Something else",
                    ]
                },
            ),
        ),
        ("text", "Which bench?"),
    )
    conv = make_conversation(script)
    [reply] = await conv.handle("book a bench tomorrow 9-11", no_status)
    assert reply == {
        "type": "bot_message",
        "text": "Which bench?",
        "is_complete": False,
        "choices": ["RF Bench 7", "RF Bench 8", "Something else"],
    }


async def test_menu_resets_history_and_reconnect_replays_last_answer(
    make_conversation, store
):
    conv = make_conversation(Script(("text", "Hello there.")))
    await conv.handle("hi", no_status)
    assert await conv.opening() == [
        {
            "type": "bot_message",
            "text": "Hello there.",
            "is_complete": False,
            "choices": None,
        }
    ]
    [greet] = await conv.handle("/menu", no_status)
    assert greet["text"].startswith("Hi Alice!")
    assert (await store.load(conv.key)).history == "[]"


async def test_model_failure_is_a_polite_reply(make_conversation):
    def broken(messages, info):
        raise RuntimeError("provider down")

    script = Script()
    script.model.function = broken
    conv = make_conversation(script)
    [reply] = await conv.handle("hi", no_status)
    assert reply["text"].startswith("Sorry, I ran into a problem")


async def test_history_persists_between_turns(make_conversation):
    script = Script(("text", "First."), ("text", "Second."))
    conv = make_conversation(script)
    await conv.handle("one", no_status)
    await conv.handle("two", no_status)
    prompts = [
        p.content
        for m in script.seen
        for p in getattr(m, "parts", [])
        if p.part_kind == "user-prompt"
    ]
    # Each question carries the local time it was asked.
    assert [p.split("\n", 1)[1] for p in prompts] == ["one", "two"]
    assert all(re.match(r"\[\w+ \d{4}-\d\d-\d\d \d\d:\d\d\]\n", p) for p in prompts)


def test_history_is_cut_only_at_user_turns():
    msgs = []
    for i in range(5):
        msgs += [
            ModelRequest(parts=[UserPromptPart(content=f"u{i}")]),
            ModelResponse(parts=[TextPart(content=f"a{i}")]),
        ]
    # Cut below the limit, so the next turns leave the history (and the prompt cache) alone.
    kept = fit(msgs, max_turns=3, max_tokens=0)
    assert [m.parts[0].content for m in kept] == ["u3", "a3", "u4", "a4"]
    assert fit(msgs, max_turns=5, max_tokens=0) == msgs
