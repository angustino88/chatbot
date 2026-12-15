"""LLM message-history trimming.

The extract agents receive the full history of the current flow on every
turn. In a long conversation that history keeps growing (each turn adds the
user prompt + the structured-output tool call + its tool return), so every
request gets bigger and slower until the LLM provider request times out.

The slot values already live in the handler STATE (injected into the prompt
every turn), so only the last few exchanges are useful. We cut only at the
start of a run (a request that carries a user prompt) so a tool call is never
separated from its tool return — a dangling tool return is rejected by the API.
"""

from __future__ import annotations

from typing import Any

DEFAULT_MAX_RUNS = 3


def _is_run_start(msg: Any) -> bool:
    if getattr(msg, "kind", None) != "request":
        return False
    return any(
        getattr(p, "part_kind", None) == "user-prompt" for p in getattr(msg, "parts", [])
    )


def trim_history(messages: list[Any], max_runs: int = DEFAULT_MAX_RUNS) -> list[Any]:
    """Keep only the last ``max_runs`` agent runs of a pydantic-ai history."""
    if not messages or max_runs <= 0:
        return [] if max_runs <= 0 else list(messages or [])
    starts = [i for i, m in enumerate(messages) if _is_run_start(m)]
    if len(starts) <= max_runs:
        return list(messages)
    return list(messages[starts[-max_runs]:])