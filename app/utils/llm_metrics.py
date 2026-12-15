"""Measure every LLM call: latency, tokens, retries and prompt composition.

Use ``run_measured(agent, "name", prompt, **run_kwargs)`` instead of
``agent.run(prompt, **run_kwargs)``. Each call logs one line:

    llm usage | agent=booking.extract | 4.82s | in=6123 out=187 | requests=1 |
    history_msgs=6 | instructions_chars=18450 | prompt_chars=63

How to read it:
  * in            — input tokens of the whole call (all requests summed).
                    This is "how heavy the prompt is".
  * requests > 1  — the model was asked again (output-validation retry, e.g.
                    Gemini's "tool_code ..." answer) → latency multiplies.
  * instructions_chars — size of the system instructions (lab list, project
                    list, policy docs, state…). Large & constant → trim the
                    injected data. Growing with history_msgs → history issue.
  * history_msgs  — number of messages of past turns sent along.

Aggregates per agent are kept in memory (since process start) and logged every
``_SUMMARY_EVERY`` calls; ``get_llm_stats()`` returns them (exposed at
GET /llm-stats).
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger("app.llm_metrics")

_SUMMARY_EVERY = 20
_stats: dict[str, dict[str, Any]] = {}
_total_calls = 0


def _usage_numbers(result: Any) -> tuple[int | None, int | None, int | None]:
    """(input_tokens, output_tokens, requests) across pydantic-ai versions."""
    usage_fn = getattr(result, "usage", None)
    if usage_fn is None:
        return None, None, None
    try:
        usage = usage_fn() if callable(usage_fn) else usage_fn
    except Exception:
        return None, None, None
    in_tok = getattr(usage, "input_tokens", None)
    if in_tok is None:
        in_tok = getattr(usage, "request_tokens", None)
    out_tok = getattr(usage, "output_tokens", None)
    if out_tok is None:
        out_tok = getattr(usage, "response_tokens", None)
    return in_tok, out_tok, getattr(usage, "requests", None)


def _instructions_chars(result: Any) -> int | None:
    """Length of the instructions sent with the last request of this run."""
    try:
        messages = result.new_messages()
    except Exception:
        return None
    for msg in reversed(messages):
        instructions = getattr(msg, "instructions", None)
        if getattr(msg, "kind", None) == "request" and instructions:
            return len(instructions)
    return None


def _record(
    name: str,
    elapsed: float,
    in_tok: int | None,
    out_tok: int | None,
    requests: int | None,
    instr_chars: int | None,
    error: str | None,
) -> None:
    global _total_calls
    s = _stats.setdefault(
        name,
        {
            "calls": 0,
            "errors": 0,
            "retried_calls": 0,
            "total_seconds": 0.0,
            "max_seconds": 0.0,
            "total_input_tokens": 0,
            "max_input_tokens": 0,
            "total_output_tokens": 0,
            "max_instructions_chars": 0,
            "last_error": None,
        },
    )
    s["calls"] += 1
    s["total_seconds"] += elapsed
    s["max_seconds"] = max(s["max_seconds"], elapsed)
    if error:
        s["errors"] += 1
        s["last_error"] = error
    if in_tok:
        s["total_input_tokens"] += in_tok
        s["max_input_tokens"] = max(s["max_input_tokens"], in_tok)
    if out_tok:
        s["total_output_tokens"] += out_tok
    if requests and requests > 1:
        s["retried_calls"] += 1
    if instr_chars:
        s["max_instructions_chars"] = max(s["max_instructions_chars"], instr_chars)

    _total_calls += 1
    if _total_calls % _SUMMARY_EVERY == 0:
        for agent, row in sorted(get_llm_stats().items()):
            logger.info(
                "llm summary | agent=%s | calls=%d errors=%d retried=%d | "
                "avg %.2fs max %.2fs | avg_in=%d max_in=%d | max_instructions_chars=%d",
                agent, row["calls"], row["errors"], row["retried_calls"],
                row["avg_seconds"], row["max_seconds"], row["avg_input_tokens"],
                row["max_input_tokens"], row["max_instructions_chars"],
            )


def get_llm_stats() -> dict[str, dict[str, Any]]:
    """Per-agent aggregates since process start, with averages."""
    out: dict[str, dict[str, Any]] = {}
    for name, s in _stats.items():
        ok_calls = max(s["calls"] - s["errors"], 1)
        out[name] = {
            **s,
            "avg_seconds": round(s["total_seconds"] / max(s["calls"], 1), 2),
            "max_seconds": round(s["max_seconds"], 2),
            "total_seconds": round(s["total_seconds"], 2),
            "avg_input_tokens": s["total_input_tokens"] // ok_calls,
        }
    return out


def reset_llm_stats() -> None:
    global _total_calls
    _stats.clear()
    _total_calls = 0


async def run_measured(agent: Any, name: str, prompt: Any, **kwargs: Any) -> Any:
    """``await agent.run(prompt, **kwargs)`` with timing / token logging."""
    history = kwargs.get("message_history") or []
    prompt_chars = len(prompt) if isinstance(prompt, str) else None
    started = time.perf_counter()
    try:
        result = await agent.run(prompt, **kwargs)
    except BaseException as exc:  # includes CancelledError from asyncio.wait_for
        elapsed = time.perf_counter() - started
        _record(name, elapsed, None, None, None, None, type(exc).__name__)
        logger.warning(
            "llm usage | agent=%s | FAILED after %.2fs | %s | history_msgs=%d | prompt_chars=%s",
            name, elapsed, type(exc).__name__, len(history), prompt_chars,
        )
        raise

    elapsed = time.perf_counter() - started
    in_tok, out_tok, requests = _usage_numbers(result)
    instr_chars = _instructions_chars(result)
    _record(name, elapsed, in_tok, out_tok, requests, instr_chars, None)
    logger.info(
        "llm usage | agent=%s | %.2fs | in=%s out=%s | requests=%s | "
        "history_msgs=%d | instructions_chars=%s | prompt_chars=%s",
        name, elapsed, in_tok, out_tok, requests, len(history), instr_chars, prompt_chars,
    )
    return result