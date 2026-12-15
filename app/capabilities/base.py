"""Base contracts for the capability system.

Defines:
  HandlerResult   — the standardized return value of every capability handler
  HandlerContext  — runtime services injected into every handler call
  CapabilityHandler — the Protocol every handler class must satisfy

Design notes:
  HandlerResult.updated_state / updated_history use plain JSON-serializable
  types (dict / list[dict]) so they drop directly into ConversationContext
  without any conversion.  Capability handlers are responsible for calling
  ModelMessagesTypeAdapter at their own agent boundary.

  HandlerContext is a dataclass (not a Pydantic model) because it carries
  live service objects that are not serializable and must never be persisted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from app.config.settings import Settings
from app.handlers.status_emitter import NullStatusEmitter, StatusEmitter
from app.services.booking import BookingService
from app.services.lab import LabService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HandlerResult — what every capability handler returns
# ---------------------------------------------------------------------------


class HandlerResult(BaseModel):
    """Standardized response from a single handler turn.

    messages        : One or more bot messages to send to the client.
                      The transport layer sends them in order, attaching
                      choices only to the last one.
    choices         : Optional button suggestions for the last message.
                      These are accelerators — the transport MUST also
                      accept free-text for any choices shown.
    is_complete     : True when this capability is done (e.g. booking created).
                      The Orchestrator will pop the ConversationContext.
    updated_state   : Serialized capability state to persist back into
                      ConversationContext.state. Always return the full state
                      even if unchanged.
    updated_history : Serialized LLM history (list of plain dicts produced by
                      ModelMessagesTypeAdapter.dump_python(..., mode="json")).
                      Always return the current history even if no agent call
                      was made this turn.
    """

    messages: list[str]
    choices: list[str] | None = None
    is_complete: bool = False
    updated_state: dict[str, Any]
    updated_history: list[dict[str, Any]]
    next_capability: str | None = None
    next_state: dict[str, Any] | None = None
    next_message: str | None = None
    follow_up: str | None = None
    last_booking_id: int | None = None


# ---------------------------------------------------------------------------
# HandlerContext — runtime services, never persisted
# ---------------------------------------------------------------------------


@dataclass
class HandlerContext:
    """Runtime services injected into every capability handler call.

    Reconstructed fresh on every WebSocket message from the DI layer.
    Never stored to Redis.

    booking_service     : Domain service for booking CRUD operations.
    lab_service         : Domain service for lab/project lookups (cached).
    settings            : Application settings (duration bounds, search days…).
    emitter             : WebSocket status emitter for in-progress indicators.
    utc_offset_minutes  : Client timezone offset (e.g. 420 = GMT+7).
    """

    booking_service: BookingService
    lab_service: LabService
    settings: Settings
    emitter: StatusEmitter = field(default_factory=NullStatusEmitter)
    utc_offset_minutes: int = 420
    last_booking_id: int | None = None
    # Text of the bot's previous message — lets extract agents understand short
    # replies to handler-generated questions that are not in their LLM history.
    last_bot_message: str | None = None


# ---------------------------------------------------------------------------
# CapabilityHandler — the protocol every handler must satisfy
# ---------------------------------------------------------------------------


@runtime_checkable
class CapabilityHandler(Protocol):
    """Interface for all capability handlers.

    Each handler is a self-contained vertical slice that owns:
      - Its capability identifier (class-level constant)
      - Its initial serialized state
      - Its conversation logic (the handle() method)
      - An optional greeting sent when the capability is first activated

    Implementing classes should NOT inherit from this — use duck-typing /
    Protocol satisfaction instead. Add @runtime_checkable so the Orchestrator
    can assert isinstance(handler, CapabilityHandler) during startup.

    Thread safety: handle() is async; each call receives fresh state/history
    dicts so handlers themselves need no instance-level mutable state beyond
    the injected services (which are shared but themselves stateless).
    """

    capability: str  # e.g. "booking.create"

    async def handle(
        self,
        message: str,
        state: dict[str, Any],
        history: list[dict[str, Any]],
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Process one user turn and return a result.

        Args:
            message : The raw user text for this turn.
            state   : Deserialized state dict for this context
                      (the handler validates it against its own state model).
            history : Serialized LLM history dicts. Convert via
                      ModelMessagesTypeAdapter.validate_python(history).
            ctx     : Runtime services (services, emitter, settings, tz).

        Returns:
            HandlerResult with updated_state and updated_history that the
            Orchestrator will write back into ConversationContext.
        """
        ...

    def initial_state(self) -> dict[str, Any]:
        """Return the default serialized state for a brand-new conversation.

        Called by the Orchestrator when routing to this handler for the first
        time (i.e. when the intent is new, not a continuation).
        """
        ...

    def welcome_messages(self) -> list[str] | None:
        """Optional greeting sent when this capability is first activated.

        Return None if no greeting is needed — e.g. when the handler will
        be invoked with a message that already contains actionable content
        (the LLM will respond directly without a preamble).
        """
        ...
