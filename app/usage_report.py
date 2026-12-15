"""Print the token usage summary from Redis: ``python -m app.usage_report [--days 7] [--json]``."""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from redis.asyncio import Redis

from app.conversation.usage import RedisCounters, UsageMeter
from app.settings import get_settings

COLUMNS = (
    ("date", "Date", "{}"),
    ("turns", "Turns", "{:,}"),
    ("avg_requests_per_turn", "Calls/turn", "{:.2f}"),
    ("total_tokens", "Tokens", "{:,}"),
    ("avg_tokens_per_turn", "Tokens/turn", "{:,}"),
    ("cache_hit_ratio", "Cached", "{:.0%}"),
    ("output_tokens", "Output", "{:,}"),
    ("cost_usd", "Cost $", "{:.4f}"),
    ("p50_latency_ms", "p50 ms", "{:,}"),
    ("p95_latency_ms", "p95 ms", "{:,}"),
    ("errors", "Errors", "{}"),
    ("turn_limited", "Limited", "{}"),
    ("budget_blocked", "Blocked", "{}"),
)


def render(summary: dict[str, Any]) -> str:
    rows = [{**day} for day in summary["per_day"]] + [
        {**summary["totals"], "date": "total"}
    ]
    cells = [[fmt.format(row[key]) for key, _, fmt in COLUMNS] for row in rows]
    widths = [
        max(len(title), *(len(r[i]) for r in cells))
        for i, (_, title, _) in enumerate(COLUMNS)
    ]
    line = lambda values: "  ".join(v.rjust(w) for v, w in zip(values, widths))
    out = [line([title for _, title, _ in COLUMNS])]
    out += [line(r) for r in cells]
    if summary["top_users"]:
        out.append(
            "\nTop users by tokens: "
            + ", ".join(
                f"#{u['user_id']} {u['tokens']:,}" for u in summary["top_users"]
            )
        )
    return "\n".join(out)


async def main(days: int, as_json: bool) -> None:
    settings = get_settings()
    password = (
        settings.REDIS_PASSWORD.get_secret_value() if settings.REDIS_PASSWORD else ""
    )
    redis = Redis(
        host=settings.REDIS_HOST,
        port=settings.REDIS_PORT,
        username=(settings.REDIS_USERNAME or None) if password else None,
        password=password or None,
        decode_responses=True,
    )
    try:
        summary = await UsageMeter(RedisCounters(redis)).summary(days)
    finally:
        await redis.aclose()
    print(json.dumps(summary, indent=2) if as_json else render(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.days, args.json))
