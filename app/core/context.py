"""ConversationContext and ConversationStack — the new session state model.

Replaces:
  - SessionData.current_workflow (str)
  - SessionData.workflow_state_json (opaque JSON string)
  - BookingDraft (20+ field mega-state spanning all sub-workflows)

Design principles:
  - Always JSON-serializable: model_dump(mode="json") / model_validate(data)
  - message_history stored as plain dicts (serialized form of pydantic-ai
    ModelMessage objects) so Redis round-trips never need special adapters
    at the storage layer. Capability handlers convert at the agent boundary.
  - Phase-driven per-capability state instead of boolean flags.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field


class ConversationContext(BaseModel):
    """One in-progress capability conversation with its serialized state.

    capability   : dotted identifier — e.g. "booking.create", "policy.qa"
    state        : serialized capability-specific state dict
                   (e.g. BookingCreateState.model_dump(mode="json"))
    message_history: LLM conversation history stored as plain JSON-serializable
                   dicts. Handlers call:
                     ModelMessagesTypeAdapter.validate_python(ctx.message_history)
                   to get live ModelMessage objects, and:
                     ModelMessagesTypeAdapter.dump_python(msgs, mode="json")
                   to serialize them back.
    created_at   : Unix timestamp of when this context was first pushed.
    """

    capability: str
    state: dict[str, Any] = Field(default_factory=dict)
    message_history: list[dict[str, Any]] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)


class ConversationStack(BaseModel):
    """Manages the active and paused capability conversations.

    At most one context is active at any time.
    Paused contexts are a LIFO stack — the most recently paused is resumed
    first when the active context completes.

    Maximum paused depth: MAX_PAUSED_DEPTH (2). If a third interruption
    arrives, the oldest paused context is silently discarded to prevent
    unbounded growth.

    Serialization: model_dump(mode="json") produces a plain dict that is
    stored verbatim in Redis. model_validate(data) restores it exactly.
    """

    active: ConversationContext | None = None
    paused: list[ConversationContext] = Field(default_factory=list)
    awaiting_abandon_confirm: bool = False

    MAX_PAUSED_DEPTH: int = Field(default=2, exclude=True)

    # ------------------------------------------------------------------
    # Stack operations
    # ------------------------------------------------------------------

    def push(self, new_context: ConversationContext) -> None:
        """Pause the current active context and make new_context active.

        If paused depth is already at MAX_PAUSED_DEPTH, the oldest entry
        is evicted to cap memory usage.
        """
        if self.active is not None:
            if len(self.paused) >= self.MAX_PAUSED_DEPTH:
                self.paused.pop(0)  # evict oldest
            self.paused.append(self.active)
        self.active = new_context

    def pop(self) -> ConversationContext | None:
        """Mark the active context complete and resume the last paused one.

        Returns the completed context (caller can log/inspect it).
        If there is nothing paused, active becomes None — the stack is empty.
        """
        completed = self.active
        self.active = self.paused.pop() if self.paused else None
        return completed

    def clear(self) -> None:
        """Abandon all contexts — used for /exit or 'start over' commands."""
        self.active = None
        self.paused.clear()

    def replace_active_state(self, new_state: dict[str, Any]) -> None:
        """In-place update of the active context's state dict.

        Convenience so callers don't have to check for None themselves
        in the hot path after a handler returns.
        """
        if self.active is not None:
            self.active.state = new_state

    def replace_active_history(self, new_history: list[dict[str, Any]]) -> None:
        """In-place update of the active context's message_history."""
        if self.active is not None:
            self.active.message_history = new_history

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def is_empty(self) -> bool:
        """True when there is no active or paused context."""
        return self.active is None and not self.paused

    @property
    def has_paused(self) -> bool:
        """True when at least one context is paused."""
        return len(self.paused) > 0

    @property
    def active_capability(self) -> str | None:
        """Shorthand for stack.active.capability (or None)."""
        return self.active.capability if self.active is not None else None
