"""The model history kept between turns, held to a number of turns and of tokens.

Old tool results are the bulk of a long chat and the least useful part of it: the answer the user read is
already there as text. When the history passes its budget, results of older turns are shortened to the fields
that identify things (names, codes, ids, times), and only if that is not enough are whole turns dropped. Each pass aims
well below the budget, so the history stays unchanged for the next few turns and the provider's prompt cache keeps working.

The model's private reasoning is never kept. Claude ties it to the exact prompt that produced it and may reject a
request that replays it after a change (tools, instructions or a shortened turn); other endpoints would get
it back as plain text.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ThinkingPart,
    ToolReturnPart,
    UserPromptPart,
)

OLD_ROWS = 5  # rows of a list kept in an older turn's result
RECENT_ROWS = 20  # and in the last two turns, when those alone are over the budget
MAX_TEXT = 300
SHORTENED = "… shortened; call the tool again for the rest"
# What later turns can still need from a row: which thing it was, and its state.
ROW_KEYS = frozenset(
    "name bench bench_id project_id equipment_id booking_id code sku serial_number when starts_at ends_at "
    "status location room total count summary now_at need missing can_change document section".split()
)


def _starts_turn(message: ModelMessage) -> bool:
    return isinstance(message, ModelRequest) and any(
        isinstance(p, UserPromptPart) for p in message.parts
    )


def split_turns(messages: list[ModelMessage]) -> list[list[ModelMessage]]:
    """One list per user message. Cutting only here keeps tool calls paired with their results."""
    turns: list[list[ModelMessage]] = []
    for message in messages:
        if _starts_turn(message) or not turns:
            turns.append([])
        turns[-1].append(message)
    return turns


def estimate_tokens(messages: list[ModelMessage]) -> int:
    """About 4 bytes per token. Close enough to decide when to shorten; never used for billing."""
    size = 0
    for message in messages:
        for part in message.parts:
            content = getattr(part, "content", None) or getattr(part, "args", None)
            if content is not None and not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, default=str)
            size += len((content or "").encode()) + 24
    return size // 4


def shorten(value: Any, rows: int = OLD_ROWS, *, in_row: bool = False) -> Any:
    """A tool result reduced to what identifies its content. Shortening twice changes nothing."""
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else value[: MAX_TEXT - 1] + "…"
    if isinstance(value, list):
        items = [v for v in value if v != SHORTENED]
        kept = [shorten(v, rows, in_row=True) for v in items[:rows]]
        return kept if len(value) <= rows else [*kept, SHORTENED]
    if isinstance(value, dict):
        return {
            key: shorten(item, rows, in_row=in_row)
            for key, item in value.items()
            if not in_row or key in ROW_KEYS or key.endswith(("name", "error"))
        }
    return value


def _shorten_turn(turn: list[ModelMessage], rows: int) -> list[ModelMessage]:
    return [
        replace(
            message,
            parts=[
                replace(p, content=shorten(p.content, rows))
                if isinstance(p, ToolReturnPart)
                else p
                for p in message.parts
            ],
        )
        if isinstance(message, ModelRequest)
        else message
        for message in turn
    ]


def clean(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Without private reasoning, and without the instructions, which every request adds afresh."""
    cleaned: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            parts = [p for p in message.parts if not isinstance(p, ThinkingPart)]
            if parts:
                cleaned.append(replace(message, parts=parts))
        else:
            cleaned.append(replace(message, instructions=None))
    return cleaned


def fit(
    messages: list[ModelMessage], *, max_turns: int, max_tokens: int
) -> list[ModelMessage]:
    """``messages`` within both limits. The last turn always stays (0 tokens turns that limit off)."""
    turns = split_turns(clean(messages))
    if len(turns) > max_turns:
        turns = turns[-max(1, max_turns * 2 // 3) :]

    def size() -> int:
        return sum(estimate_tokens(t) for t in turns)

    if max_tokens and size() > max_tokens:
        target = max_tokens // 2
        for i in range(len(turns) - 2):
            if size() <= target:
                break
            turns[i] = _shorten_turn(turns[i], OLD_ROWS)
        if size() > max_tokens:
            while len(turns) > 2 and size() > target:
                turns.pop(0)
        if size() > max_tokens:
            turns = [_shorten_turn(t, RECENT_ROWS) for t in turns]
    return [message for turn in turns for message in turn]
