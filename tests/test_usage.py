"""Token measurement, the usage summary, and the budget limits."""

from datetime import date

import pytest
from pydantic import SecretStr
from pydantic_ai.usage import RunUsage

from app.assistant.llm import build_chat_model
from app.conversation.engine import BUDGET_REACHED, TOO_MUCH_WORK
from app.conversation.usage import (
    Budget,
    MemoryCounters,
    Pricing,
    Totals,
    TurnRecord,
    UsageMeter,
    percentile,
)
from app.settings import get_settings
from tests.conftest import Script, no_status

HAIKU = Pricing(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125)


class Day:
    def __init__(self, value: date) -> None:
        self.value = value

    def __call__(self) -> date:
        return self.value


@pytest.fixture
def day() -> Day:
    return Day(date(2030, 1, 2))


@pytest.fixture
def meter(day) -> UsageMeter:
    return UsageMeter(MemoryCounters(), today=day)


def test_record_splits_cached_input_and_prices_it():
    usage = RunUsage(
        requests=2,
        tool_calls=1,
        input_tokens=10_000,  # pydantic-ai counts cached input here too
        cache_read_tokens=6_000,
        cache_write_tokens=3_000,
        output_tokens=400,
    )
    record = TurnRecord.from_run(5, usage, latency_ms=900, outcome="ok", pricing=HAIKU)
    assert record.input_tokens == 1_000
    assert record.total_tokens == 10_400
    # 1000*0.10 + 400*0.50 + 6000*0.01 + 3000*0.125, per million
    assert record.cost_usd == pytest.approx(0.000735)


def test_turn_limits_never_exceed_what_is_left_of_the_day():
    budget = Budget(
        turn_requests=6,
        turn_tokens=100_000,
        user_daily_tokens=150_000,
        daily_cost_usd=0,
    )
    assert budget.usage_limits(Totals()).total_tokens_limit == 100_000
    nearly_spent = Totals({"input_tokens": 120_000})
    assert budget.usage_limits(nearly_spent).total_tokens_limit == 30_000
    assert budget.usage_limits(nearly_spent).request_limit == 6
    unlimited = Budget(
        turn_requests=6, turn_tokens=0, user_daily_tokens=0, daily_cost_usd=0
    )
    assert unlimited.usage_limits(nearly_spent).total_tokens_limit is None


def test_daily_refusals():
    budget = Budget(6, 100_000, user_daily_tokens=1000, daily_cost_usd=1.0)
    assert budget.refusal(Totals(), Totals()) is None
    assert budget.refusal(Totals({"output_tokens": 1000}), Totals()) == "user"
    assert budget.refusal(Totals(), Totals({"cost_micro_usd": 1_000_000})) == "everyone"


async def test_summary_per_day_totals_and_top_users(meter, day):
    def record(user_id: int, tokens: int, latency: int) -> TurnRecord:
        return TurnRecord(
            user_id=user_id,
            requests=2,
            tool_calls=1,
            input_tokens=tokens,
            output_tokens=100,
            latency_ms=latency,
            cost_usd=0.001,
        )

    await meter.record(record(5, 1000, 800))
    await meter.record(record(6, 3000, 1200))
    day.value = date(2030, 1, 3)
    await meter.record(record(5, 2000, 2000))
    await meter.record_blocked(5)

    summary = await meter.summary(days=3)
    assert [d["date"] for d in summary["per_day"]] == [
        "2030-01-03",
        "2030-01-02",
        "2030-01-01",
    ]
    newest, older, empty = summary["per_day"]
    assert newest["turns"] == 1 and newest["budget_blocked"] == 1
    assert older["turns"] == 2 and older["total_tokens"] == 4200
    assert older["p50_latency_ms"] == 800 and older["p95_latency_ms"] == 1200
    assert empty["turns"] == 0 and empty["avg_tokens_per_turn"] == 0
    totals = summary["totals"]
    assert totals["turns"] == 3 and totals["model_requests"] == 6
    assert totals["cost_usd"] == pytest.approx(0.003)
    assert totals["avg_tokens_per_turn"] == 2100
    # user 5: 1,100 + 2,100 over two days; user 6: 3,100 on one day
    assert summary["top_users"] == [
        {"user_id": 5, "tokens": 3200},
        {"user_id": 6, "tokens": 3100},
    ]


def test_percentile():
    assert percentile([], 0.5) == 0
    assert percentile([30, 10, 20], 0.5) == 20
    assert percentile(list(range(1, 101)), 0.95) == 95


async def test_each_turn_is_measured(make_conversation, meter):
    conv = make_conversation(
        Script(
            ("tool", ("get_booking_rules", {})),
            ("text", "Bookings are 30 min or more."),
        )
    )
    conv.meter = meter
    [reply] = await conv.handle("what are the rules?", no_status)
    assert reply["text"] == "Bookings are 30 min or more."
    today = await meter.user_today(5)
    assert today["turns"] == 1 and today["requests"] == 2 and today["tool_calls"] == 1
    assert today.tokens > 0 and today["cost_micro_usd"] > 0
    assert (await meter.everyone_today())["turns"] == 1


async def test_too_many_model_calls_stop_the_turn(make_conversation, meter):
    rules = ("tool", ("get_booking_rules", {}))
    conv = make_conversation(Script(rules, rules, rules, ("text", "never reached")))
    conv.meter = meter
    conv.budget = Budget(
        turn_requests=2, turn_tokens=0, user_daily_tokens=0, daily_cost_usd=0
    )
    [reply] = await conv.handle("loop", no_status)
    assert reply["text"] == TOO_MUCH_WORK
    today = await meter.user_today(5)
    assert today["turn_limited"] == 1 and today["requests"] == 2


async def test_a_spent_user_is_answered_without_the_model(make_conversation, meter):
    script = Script()  # any model call would fail: no steps
    conv = make_conversation(script)
    conv.meter = meter
    conv.budget = Budget(6, 100_000, user_daily_tokens=500, daily_cost_usd=0)
    await meter.record(TurnRecord(user_id=5, input_tokens=600))
    [reply] = await conv.handle("hello", no_status)
    assert reply["text"] == BUDGET_REACHED["user"]
    assert (await meter.user_today(5))["budget_blocked"] == 1
    assert script.seen == []


async def test_the_lab_wide_cost_limit_applies_to_everyone(make_conversation, meter):
    conv = make_conversation(Script())
    conv.meter = meter
    conv.budget = Budget(6, 100_000, user_daily_tokens=0, daily_cost_usd=0.5)
    await meter.record(TurnRecord(user_id=99, cost_usd=0.5))
    [reply] = await conv.handle("hello", no_status)
    assert reply["text"] == BUDGET_REACHED["everyone"]


async def test_usage_command(make_conversation, meter):
    conv = make_conversation(Script())
    conv.meter = meter
    conv.budget = Budget(6, 100_000, user_daily_tokens=10_000, daily_cost_usd=0)
    await meter.record(TurnRecord(user_id=5, input_tokens=2500, output_tokens=500))
    [reply] = await conv.handle("/usage", no_status)
    assert reply["text"] == (
        "Today (UTC) you have used 3,000 tokens in 1 messages, 7,000 of your daily 10,000 are left."
    )


def test_anthropic_model_settings():
    settings = get_settings().model_copy(
        update={
            "LLM_PROVIDER": "anthropic",
            "LLM_BASE_URL": None,
            "LLM_API_KEY": SecretStr("test-key"),
            "MODEL_NAME": "claude-haiku-5-5",
        }
    )
    chat = build_chat_model(settings)
    assert chat.model.model_name == "claude-haiku-5-5"
    assert chat.model.system == "anthropic"
    assert chat.settings == {
        "max_tokens": 4096,
        "anthropic_effort": "low",
        "anthropic_cache_tool_definitions": True,
        "anthropic_cache_instructions": True,
        "anthropic_cache_messages": True,
    }
    no_cache = build_chat_model(settings.model_copy(update={"LLM_PROMPT_CACHE": False}))
    assert "anthropic_cache_messages" not in no_cache.settings


def test_openai_model_settings():
    chat = build_chat_model(get_settings())
    assert chat.model.system == "openai"
    assert chat.settings == {"max_tokens": 4096}
