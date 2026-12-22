"""What reaches the model: offered tools, guideline sections, name suggestions and history."""

import json

import httpx
import pytest
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel

from app.assistant import knowledge_base as kb
from app.assistant.agent import agent
from app.assistant.skills import (
    ALL_SKILLS,
    EQUIPMENT,
    SKILL_TOOLS,
    STATUS,
    allowed_skills,
    next_skills,
    topics,
)
from app.assistant.text import bm25, closest
from app.conversation.history import (
    SHORTENED,
    estimate_tokens,
    fit,
    shorten,
    split_turns,
)
from app.labmango.models import CurrentUser
from tests.conftest import ME, Script, no_status
from tests.test_equipment import dashboard_page

# Routing ----------------------------------------------------------------------------

# Questions with the skill whose tools answer them. "" is a question the always-offered tools answer.
QUESTIONS = [
    ("Book RF Bench 7 tomorrow from 9 to 12", ""),
    ("cancel BK-0041", ""),
    ("which benches are available on Friday?", ""),
    ("can I extend my booking by 2 hours?", ""),
    ("what are the approval rules?", ""),
    ("Đặt bàn RF 7 ngày mai 9h đến 12h", ""),
    ("hủy lịch của tôi", ""),
    ("which computers are offline in Room 101?", STATUS),
    ("what is on RF Bench 7?", STATUS),
    ("how busy is the lab?", STATUS),
    ("benches under maintenance", STATUS),
    ("show my favourite benches", STATUS),
    ("list the rooms", STATUS),
    ("máy tính nào đang ngoại tuyến ở phòng 101?", STATUS),
    ("bàn nào đang bảo trì?", STATUS),
    ("where is SN MY12345?", EQUIPMENT),
    ("how many N9020B analyzers are broken?", EQUIPMENT),
    ("which units are overdue for calibration?", EQUIPMENT),
    ("who borrowed the DSOX1204G", EQUIPMENT),
    ("count oscilloscopes by product model", EQUIPMENT),
    ("có bao nhiêu máy hiện sóng?", EQUIPMENT),
    ("thiết bị nào quá hạn hiệu chuẩn?", EQUIPMENT),
    ("can we set up RF conducted test on RF Bench 7?", EQUIPMENT),
    ("what can I put on bench 3?", EQUIPMENT),
    ("what is missing for the EMC template?", EQUIPMENT),
    ("lắp đặt bàn RF 7 cần gì?", EQUIPMENT),
    ("which benches are booked right now?", STATUS),
    ("upcoming bookings on bench 7", STATUS),
    ("bàn nào đang trống ngay bây giờ", STATUS),
    ("location of PC-0070", EQUIPMENT),
    ("I need 4 channels and at least 1GHz on Friday", EQUIPMENT),
    ("cần băng thông trên 500 MHz", EQUIPMENT),
    ("which scopes can go on bench 2?", EQUIPMENT),
    ("cần những thiết bị gì để làm bài test RF", EQUIPMENT),
]


@pytest.mark.parametrize("question, skill", QUESTIONS)
def test_a_question_turns_on_the_skill_that_answers_it(question, skill):
    found = topics(question)
    assert found is not None, "should be recognised"
    assert not skill or skill in found


def test_plain_booking_questions_leave_the_other_tools_out():
    assert all(topics(q) == frozenset() for q, skill in QUESTIONS if not skill)


@pytest.mark.parametrize(
    "text", ["hi", "yes please", "the second one", "予約したい", "14h30"]
)
def test_unclear_messages_change_nothing(text):
    assert topics(text) is None
    assert next_skills(None, text) is None
    assert next_skills(frozenset({STATUS}), text) == {STATUS}


def test_skills_only_grow():
    skills = next_skills(None, "book a bench")
    skills = next_skills(skills, "where is SN MY12345?")
    assert EQUIPMENT in next_skills(skills, "book it for tomorrow")


def test_every_skill_tool_exists():
    registered = set(agent._function_toolset.tools)
    assert set().union(*SKILL_TOOLS.values()) <= registered


def user(*permissions: str | None) -> CurrentUser:
    codes = [{"value": p, "label": p} for p in permissions]
    return CurrentUser.model_validate({**ME, "effective_permissions": {"labs": codes}})


def test_permissions_decide_the_allowed_skills():
    member, coordinator = user("dashboard.read"), user("lab_operations.manage")
    assert allowed_skills(member.lab_permissions) == {STATUS}
    assert allowed_skills(coordinator.lab_permissions) == ALL_SKILLS
    # A backend that does not report permissions: hide nothing, it still refuses what is not allowed.
    assert allowed_skills(CurrentUser.model_validate(ME).lab_permissions) == ALL_SKILLS


class Recorder(Script):
    """A script that also keeps the tools and instructions of every model call."""

    def __init__(self, *steps):
        super().__init__(*steps)
        self.tools: list[set[str]] = []
        self.instructions: list[str] = []
        self.model = FunctionModel(self._record)

    def _record(self, messages, info):
        self.tools.append({t.name for t in info.function_tools})
        self.instructions.append(info.instructions)
        return self._respond(messages, info)


async def test_a_booking_question_gets_the_booking_tools(make_conversation, store):
    script = Recorder(("text", "Which bench?"), ("text", "Room 101."))
    conv = make_conversation(script)
    await conv.handle("book a bench for tomorrow", no_status)
    offered = script.tools[0]
    assert {
        "propose_new_booking",
        "find_available_benches",
        "load_more_tools",
    } <= offered
    assert not offered & set().union(*SKILL_TOOLS.values())
    assert "count_equipment" not in script.instructions[0]

    await conv.handle("where is SN MY12345?", no_status)
    assert "find_equipment" in script.tools[1]
    assert EQUIPMENT in (await store.load(conv.key)).skills


async def test_members_never_see_operator_tools(make_conversation):
    script = Recorder(("text", "Only coordinators can."))
    conv = make_conversation(script)
    conv.user = user("dashboard.read", "bench_booking.manage_own")
    await conv.handle("how many oscilloscopes are there?", no_status)
    assert not script.tools[0] & (SKILL_TOOLS[EQUIPMENT])
    assert "only for lab coordinators" in script.instructions[0]


async def test_the_model_can_ask_for_the_tools_it_misses(make_conversation, store):
    script = Recorder(
        ("tool", ("load_more_tools", {})), ("text", "The lab has three rooms.")
    )
    conv = make_conversation(script)
    [reply] = await conv.handle("book something nice", no_status)

    assert reply["text"] == "The lab has three rooms."
    assert "list_rooms" not in script.tools[0]
    assert "list_rooms" in script.tools[1] and "load_more_tools" not in script.tools[1]
    # The turn started again: the model never sees the abandoned attempt.
    assert "load_more_tools" not in str(script.seen)
    assert set((await store.load(conv.key)).skills) == ALL_SKILLS
    assert (await conv.meter.user_today(conv.user.id))["requests"] == 2


async def test_routing_can_be_turned_off(make_conversation):
    script = Recorder(("text", "Which bench?"))
    conv = make_conversation(script)
    conv.tool_routing = False
    await conv.handle("book a bench", no_status)
    assert set().union(*SKILL_TOOLS.values()) <= script.tools[0]


async def test_the_prompt_only_grows_from_turn_to_turn(make_conversation):
    """Same instructions and an unchanged start of the conversation: the provider's cache keeps working."""
    script = Recorder(("text", "One."), ("text", "Two."), ("text", "Three."))
    conv = make_conversation(script)
    seen = []
    for text in ("book a bench", "tomorrow", "for two hours"):
        await conv.handle(text, no_status)
        seen.append([p.content for m in script.seen for p in m.parts])
    assert len(set(script.instructions)) == 1
    assert seen[1][: len(seen[0])] == seen[0] and seen[2][: len(seen[1])] == seen[1]


# Guidelines ----------------------------------------------------------------------------


def test_short_guidelines_are_returned_whole():
    sections = kb.load_sections()
    text = kb.search("anything", sections)
    assert all(s.body in text for s in sections)


def test_long_guidelines_are_narrowed_to_the_matching_sections():
    filler = "Keep the area tidy and label every cable that you leave behind.\n" * 12
    topics_ = ["Cleaning", "Visitors", "Parking", "Fire drills", "Waste", "Tools"]
    pages = "\n".join(f"## {t}\n{filler}" for t in topics_)
    pages += "\n## Weekends\n### Approval\nWeekend bookings need approval by Thursday."
    sections = tuple(kb.split_sections("# Lab rules\n" + pages, "rules"))
    text = kb.search("weekend booking approval", sections)
    assert text.startswith("Lab rules > Weekends > Approval")
    assert "Parking" not in text

    nothing = kb.search("zeppelin", sections)
    assert "No section matches" in nothing and "Lab rules > Parking" in nothing


def test_bm25_prefers_the_rarer_word_and_ignores_accents():
    docs = ["booking a bench", "booking a bench in the chamber", "Đặt lịch phòng"]
    scores = bm25("chamber bookings", docs)
    assert scores[1] > scores[0] > scores[2] == 0
    assert bm25("dat lich", docs)[2] > 0


# Names -----------------------------------------------------------------------------------


def test_closest_forgives_typing_but_never_numbers():
    names = ["RF Bench 7", "RF Bench 17", "EMC Bench 1", "Audio Bench 7"]
    assert closest("rfbench7", names)[0] == "RF Bench 7"
    assert closest("RF Bnech 7", names) == ["RF Bench 7"]
    assert "RF Bench 17" not in closest("RF Bench 7", names)
    assert closest("oscilloscope", names) == []


# History ---------------------------------------------------------------------------------


def turn(i: int, rows: int = 15):
    row = {
        "bench_id": 1,
        "bench": "RF Bench",
        "summary": "Not booked.",
        "note": "x" * 200,
    }
    return [
        ModelRequest(
            parts=[UserPromptPart(content=f"question {i}")], instructions="long text"
        ),
        ModelResponse(
            parts=[
                ThinkingPart(content="secret plan", signature="sig"),
                ToolCallPart(tool_name="find", args="{}", tool_call_id=f"c{i}"),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="find",
                    content={
                        "total": rows,
                        "benches": [dict(row) for _ in range(rows)],
                    },
                    tool_call_id=f"c{i}",
                )
            ]
        ),
        ModelResponse(parts=[TextPart(content=f"answer {i}")]),
    ]


def test_reasoning_and_instructions_are_not_kept():
    kept = fit(turn(0), max_turns=5, max_tokens=0)
    dumped = ModelMessagesTypeAdapter.dump_json(kept).decode()
    assert "secret plan" not in dumped and "long text" not in dumped


def test_old_results_are_shortened_before_turns_are_dropped():
    messages = [m for i in range(4) for m in turn(i)]
    size = estimate_tokens(messages)
    kept = split_turns(fit(messages, max_turns=10, max_tokens=size - 100))
    assert len(kept) == 4
    first, last = kept[0][2].parts[0].content, kept[-1][2].parts[0].content
    assert first["total"] == 15 and first["benches"][-1] == SHORTENED
    assert first["benches"][0] == {
        "bench_id": 1,
        "bench": "RF Bench",
        "summary": "Not booked.",
    }
    assert len(last["benches"]) == 15 and "note" in last["benches"][0]


def test_a_tight_budget_drops_old_turns_and_keeps_calls_paired():
    messages = [m for i in range(12) for m in turn(i)]
    kept = fit(messages, max_turns=50, max_tokens=3000)
    assert estimate_tokens(kept) <= 3000
    assert kept[-1].parts[0].content == "answer 11"
    calls = {
        p.tool_call_id for m in kept for p in m.parts if p.part_kind == "tool-call"
    }
    results = {
        p.tool_call_id for m in kept for p in m.parts if p.part_kind == "tool-return"
    }
    assert calls == results
    # Room is left, so the next turns do not touch the history again.
    assert fit(kept, max_turns=50, max_tokens=3000) == kept


def test_shortening_twice_changes_nothing():
    value = {
        "rows": [{"name": f"n{i}", "extra": 1} for i in range(9)],
        "text": "y" * 900,
    }
    once = shorten(value)
    assert shorten(once) == once and len(once["rows"]) == 6
    json.dumps(once)


# Suggestions in the tools ------------------------------------------------------------------


async def test_a_mistyped_bench_gets_suggestions(make_conversation, api):
    def benches(request):
        q = request.url.params.get("q")
        has = request.url.params.get("has_computing")
        names = () if q or has else ("RF Bench 7", "RF Bench 17")
        return httpx.Response(200, json=dashboard_page(*names))

    api.get("/labs/dashboard").mock(side_effect=benches)
    script = Script(
        ("tool", ("check_resource_status", {"name": "RF Bnech 7"})),
        ("text", "Did you mean RF Bench 7?"),
    )
    await make_conversation(script).handle("status of RF Bnech 7", no_status)
    [result] = script.tool_returns()
    assert result["matches"] == [] and result["did_you_mean"] == ["RF Bench 7"]
