"""Token usage: per-turn measurement, daily totals, and the budget that keeps spend bounded.

Every agent turn is recorded as one :class:`TurnRecord` into daily counters (all users, and per user), kept for
``retention_days``. Three limits keep spend bounded:

- per turn: at most ``turn_requests`` model calls and ``turn_tokens`` tokens (pydantic-ai stops the run);
- per user and UTC day: ``user_daily_tokens``;
- per UTC day for everyone: ``daily_cost_usd`` (estimated from the configured prices).

The daily limits are checked before a turn starts, and a turn may never use more than what is left of the
user's day, so a user overshoots by at most one model response. The global cost limit is checked before the
turn, so concurrent turns can pass it by at most one turn each.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Literal, Protocol

from pydantic_ai.usage import RunUsage, UsageLimits

logger = logging.getLogger(__name__)

Outcome = Literal["ok", "error", "timeout", "turn_limit"]

# Counter fields of a day (all users, or one user).
FIELDS = (
    "turns",
    "requests",
    "tool_calls",
    "input_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "output_tokens",
    "cost_micro_usd",
    "latency_ms",
    "errors",
    "turn_limited",
    "budget_blocked",
)
LATENCY_SAMPLES = 2000  # per day, newest first: enough for p50/p95


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float

    def cost(self, record: TurnRecord) -> float:
        return (
            record.input_tokens * self.input
            + record.output_tokens * self.output
            + record.cache_read_tokens * self.cache_read
            + record.cache_write_tokens * self.cache_write
        ) / 1_000_000


@dataclass
class TurnRecord:
    """One user message answered by the model. ``input_tokens`` excludes cached input."""

    user_id: int
    outcome: Outcome = "ok"
    requests: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0

    @classmethod
    def from_run(
        cls,
        user_id: int,
        usage: RunUsage,
        *,
        latency_ms: int,
        outcome: Outcome,
        pricing: Pricing,
    ) -> TurnRecord:
        # pydantic-ai's input_tokens include the cached part.
        cached = usage.cache_read_tokens + usage.cache_write_tokens
        record = cls(
            user_id=user_id,
            outcome=outcome,
            requests=usage.requests,
            tool_calls=usage.tool_calls,
            input_tokens=max(usage.input_tokens - cached, 0),
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            output_tokens=usage.output_tokens,
            latency_ms=latency_ms,
        )
        record.cost_usd = pricing.cost(record)
        return record

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
            + self.output_tokens
        )

    def counters(self) -> dict[str, int]:
        return {
            "turns": 1,
            "requests": self.requests,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "cost_micro_usd": round(self.cost_usd * 1_000_000),
            "latency_ms": self.latency_ms,
            "errors": int(self.outcome in ("error", "timeout")),
            "turn_limited": int(self.outcome == "turn_limit"),
        }


@dataclass
class Totals:
    """Counters of one day (or several added up)."""

    values: dict[str, int] = field(default_factory=dict)

    def __getitem__(self, name: str) -> int:
        return self.values.get(name, 0)

    def add(self, other: Totals) -> None:
        for name in FIELDS:
            self.values[name] = self[name] + other[name]

    @property
    def tokens(self) -> int:
        return (
            self["input_tokens"]
            + self["cache_read_tokens"]
            + self["cache_write_tokens"]
            + self["output_tokens"]
        )

    @property
    def cost_usd(self) -> float:
        return self["cost_micro_usd"] / 1_000_000

    def report(self) -> dict[str, Any]:
        turns = self["turns"]
        input_all = (
            self["input_tokens"]
            + self["cache_read_tokens"]
            + self["cache_write_tokens"]
        )
        return {
            "turns": turns,
            "model_requests": self["requests"],
            "tool_calls": self["tool_calls"],
            "input_tokens": self["input_tokens"],
            "cache_read_tokens": self["cache_read_tokens"],
            "cache_write_tokens": self["cache_write_tokens"],
            "output_tokens": self["output_tokens"],
            "total_tokens": self.tokens,
            "cost_usd": round(self.cost_usd, 4),
            "avg_tokens_per_turn": round(self.tokens / turns) if turns else 0,
            "avg_cost_usd_per_turn": round(self.cost_usd / turns, 6) if turns else 0,
            "avg_requests_per_turn": round(self["requests"] / turns, 2) if turns else 0,
            "avg_latency_ms": round(self["latency_ms"] / turns) if turns else 0,
            "cache_hit_ratio": round(self["cache_read_tokens"] / input_all, 3)
            if input_all
            else 0,
            "errors": self["errors"],
            "turn_limited": self["turn_limited"],
            "budget_blocked": self["budget_blocked"],
        }


@dataclass(frozen=True)
class Budget:
    turn_requests: int
    turn_tokens: int  # 0: no limit
    user_daily_tokens: int  # 0: no limit
    daily_cost_usd: float  # 0: no limit

    def usage_limits(self, user_today: Totals) -> UsageLimits:
        """Limits for one turn: the per-turn cap, never more than what is left of the user's day."""
        caps = [cap for cap in (self.turn_tokens,) if cap]
        if self.user_daily_tokens:
            caps.append(max(self.user_daily_tokens - user_today.tokens, 1))
        return UsageLimits(
            request_limit=self.turn_requests,
            total_tokens_limit=min(caps) if caps else None,
        )

    def refusal(self, user_today: Totals, everyone_today: Totals) -> str | None:
        """Why a new turn may not start, or None."""
        if self.daily_cost_usd and everyone_today.cost_usd >= self.daily_cost_usd:
            return "everyone"
        if self.user_daily_tokens and user_today.tokens >= self.user_daily_tokens:
            return "user"
        return None


class Counters(Protocol):
    """The few storage operations the meter needs (Redis in production, memory in tests)."""

    async def add(
        self,
        increments: dict[str, dict[str, int]],
        ranking: tuple[str, str, int] | None,
        samples: tuple[str, int] | None,
        ttl_seconds: int,
    ) -> None: ...
    async def read(self, key: str) -> dict[str, int]: ...
    async def top(self, key: str, count: int) -> list[tuple[str, int]]: ...
    async def samples(self, key: str) -> list[int]: ...


def _utc_today() -> date:
    return datetime.now(timezone.utc).date()


def percentile(values: list[int], p: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1)]


class UsageMeter:
    def __init__(
        self,
        counters: Counters,
        *,
        retention_days: int = 40,
        prefix: str = "chatbot:usage",
        today=_utc_today,
    ) -> None:
        self.counters = counters
        self.ttl_seconds = retention_days * 86400
        self.prefix = prefix
        self.today = today

    def _day(self, day: date) -> str:
        return f"{self.prefix}:{day.isoformat()}"

    async def record(self, record: TurnRecord) -> None:
        day = self._day(self.today())
        counters = record.counters()
        await self.counters.add(
            {day: counters, f"{day}:user:{record.user_id}": counters},
            ranking=(f"{day}:users", str(record.user_id), record.total_tokens),
            samples=(f"{day}:latency", record.latency_ms),
            ttl_seconds=self.ttl_seconds,
        )
        logger.info("turn_usage %s", json.dumps(asdict(record)))

    async def record_blocked(self, user_id: int) -> None:
        day = self._day(self.today())
        one = {"budget_blocked": 1}
        await self.counters.add(
            {day: one, f"{day}:user:{user_id}": one},
            ranking=None,
            samples=None,
            ttl_seconds=self.ttl_seconds,
        )

    async def user_today(self, user_id: int) -> Totals:
        return Totals(
            await self.counters.read(f"{self._day(self.today())}:user:{user_id}")
        )

    async def everyone_today(self) -> Totals:
        return Totals(await self.counters.read(self._day(self.today())))

    async def summary(self, days: int = 7, top_users: int = 10) -> dict[str, Any]:
        """Per-day and overall totals for the last ``days`` UTC days, newest first, with the top users."""
        first = self.today()
        per_day, overall = [], Totals()
        user_tokens: dict[str, int] = defaultdict(int)
        latencies: list[int] = []
        for offset in range(days):
            day = first - timedelta(days=offset)
            key = self._day(day)
            totals = Totals(await self.counters.read(key))
            samples = await self.counters.samples(f"{key}:latency")
            overall.add(totals)
            latencies += samples
            for user, tokens in await self.counters.top(f"{key}:users", top_users):
                user_tokens[user] += tokens
            per_day.append(
                {
                    "date": day.isoformat(),
                    **totals.report(),
                    "p50_latency_ms": percentile(samples, 0.5),
                    "p95_latency_ms": percentile(samples, 0.95),
                }
            )
        top = sorted(user_tokens.items(), key=lambda item: -item[1])[:top_users]
        return {
            "days": days,
            "totals": {
                **overall.report(),
                "p50_latency_ms": percentile(latencies, 0.5),
                "p95_latency_ms": percentile(latencies, 0.95),
            },
            "per_day": per_day,
            "top_users": [
                {"user_id": int(user), "tokens": tokens} for user, tokens in top
            ],
        }


class RedisCounters:
    def __init__(self, redis: Any) -> None:
        self.redis = redis

    async def add(self, increments, ranking, samples, ttl_seconds) -> None:
        pipe = self.redis.pipeline(transaction=False)
        for key, values in increments.items():
            for name, amount in values.items():
                if amount:
                    pipe.hincrby(key, name, amount)
            pipe.expire(key, ttl_seconds)
        if ranking:
            key, member, amount = ranking
            pipe.zincrby(key, amount, member)
            pipe.expire(key, ttl_seconds)
        if samples:
            key, value = samples
            pipe.lpush(key, value)
            pipe.ltrim(key, 0, LATENCY_SAMPLES - 1)
            pipe.expire(key, ttl_seconds)
        await pipe.execute()

    async def read(self, key: str) -> dict[str, int]:
        return {
            name: int(value) for name, value in (await self.redis.hgetall(key)).items()
        }

    async def top(self, key: str, count: int) -> list[tuple[str, int]]:
        rows = await self.redis.zrevrange(key, 0, count - 1, withscores=True)
        return [(member, int(score)) for member, score in rows]

    async def samples(self, key: str) -> list[int]:
        return [int(value) for value in await self.redis.lrange(key, 0, -1)]


class MemoryCounters:
    """For tests and local runs without Redis."""

    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.rankings: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.lists: dict[str, list[int]] = defaultdict(list)

    async def add(self, increments, ranking, samples, ttl_seconds) -> None:
        for key, values in increments.items():
            for name, amount in values.items():
                self.hashes[key][name] += amount
        if ranking:
            key, member, amount = ranking
            self.rankings[key][member] += amount
        if samples:
            key, value = samples
            self.lists[key] = [value, *self.lists[key]][:LATENCY_SAMPLES]

    async def read(self, key: str) -> dict[str, int]:
        return dict(self.hashes.get(key, {}))

    async def top(self, key: str, count: int) -> list[tuple[str, int]]:
        rows = sorted(self.rankings.get(key, {}).items(), key=lambda item: -item[1])
        return rows[:count]

    async def samples(self, key: str) -> list[int]:
        return list(self.lists.get(key, []))
