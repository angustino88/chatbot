"""Orchestrator — routes each WebSocket message to the correct capability handler.

Routing logic (in order):

  1. Button fast-path (ALWAYS first, even mid-flow): if message matches a
     BUTTON_INTENTS label, classify it immediately without an LLM call.
  2. Active context + no button match → _classify_with_context() (context-aware
     LLM; may return "continuation" meaning "respond to the active handler").
  3. No active context + no button match → _llm_classify() (context-free LLM).
  4. Dispatch based on capability + stack state:
       - "continuation" or same-capability guard  → _continue_active()
       - Stateless capability (policy.qa, …)       → _handle_stateless_interrupt()
       - Stateful interrupt (different capability)  → _handle_stateful_interrupt()
       - Fresh start (no active context)            → _start_new_capability()

The ConversationStack is mutated in-place.  The caller (MessageLoop) is
responsible for persisting the updated stack to Redis after each call.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from pydantic_ai import Agent

from app.utils.llm_metrics import run_measured
from app.capabilities.base import HandlerContext, HandlerResult
from app.capabilities.booking.confirm_utils import (
    CANCEL_CONFIRM_CHOICES,
    CONFIRM_CHOICES,
    parse_confirmation,
)
from app.core.agents.intent_agent import IntentClassificationDeps, create_intent_agent
from app.core.context import ConversationContext, ConversationStack
from app.core.resume_hints import build_resume_hint
from app.core.intent import (
    ABANDON,
    ALL_CAPABILITIES,
    BOOKING_CANCEL,
    BOOKING_CREATE,
    BOOKING_UPDATE,
    BUTTON_INTENTS,
    CONTINUATION,
    SMALLTALK,
    STATELESS_CAPABILITIES,
)

logger = logging.getLogger(__name__)

# Human-readable labels for each stateful capability — used in the abandon confirmation prompt.
FLOW_NAMES: dict[str, str] = {
    BOOKING_CREATE: "lab booking",
    BOOKING_UPDATE: "booking update",
    BOOKING_CANCEL: "booking cancellation",
}

# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class Orchestrator:
    """Central message coordinator for the capability-handler architecture.

    Constructor args:
      handlers    : mapping of capability-id → handler instance.  All handlers
                    must satisfy the CapabilityHandler protocol.
      model       : LLM model used exclusively for intent classification.
    """

    def __init__(self, handlers: dict[str, Any], model) -> None:
        self._handlers = handlers
        self._intent_agent: Agent = create_intent_agent(model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def process_message(
        self,
        message: str,
        stack: ConversationStack,
        ctx: HandlerContext,
        last_bot_message: str | None = None,
    ) -> HandlerResult:
        """Process one user message and return the bot response.

        Routing order: abandon-confirm fast-path → button fast-path → classify → abandon intercept → dispatch.
        Mutates ``stack`` in-place.
        """
        ctx.last_bot_message = last_bot_message

        # ── Step 0: abandon-confirm fast-path (HIGHEST PRIORITY) ────────────
        if stack.awaiting_abandon_confirm:
            return await self._handle_abandon_confirmation(message, stack, ctx)

        # ── Step 1: button fast-path (before active-context check) ──────────
        capability = self._rule_classify(message)

        # ── Step 1.5: in-flow fast-path — obvious answers never need the LLM ─
        # ("yes"/"no" at a confirm step, "2"/"the second one" at a pick step).
        # Saves a round-trip and stops "No" being misread as "abandon".
        if capability is None and stack.active and self._is_obvious_answer(
            message, stack
        ):
            capability = CONTINUATION

        # ── Step 2 & 3: classify if no button match ──────────────────────────
        if capability is None:
            if stack.active:
                capability = await self._classify_with_context(
                    message, stack, last_bot_message
                )
            else:
                capability = await self._llm_classify(message, last_bot_message)

        # ── Step 3.5: abandon intercept ──────────────────────────────────────
        if capability == ABANDON:
            if stack.active:
                return self._trigger_abandon_confirm(stack)
            # No active context: natural acknowledgment (FR-6)
            return HandlerResult(
                messages=["No problem! Let me know what you need."],
                choices=None,
                is_complete=False,
                updated_state={},
                updated_history=[],
            )

        # ── Step 4: dispatch ─────────────────────────────────────────────────
        # If the LLM provider times out or fails inside a handler, roll the
        # stack back to how it was before this message so nothing is half
        # applied (e.g. an empty booking.create context left active), and tell
        # the user to resend instead of a generic error.
        snapshot = stack.model_copy(deep=True)
        started = time.perf_counter()
        try:
            result = await self._dispatch(message, capability, stack, ctx)
        except Exception as e:
            elapsed = time.perf_counter() - started
            stack.active = snapshot.active
            stack.paused = snapshot.paused
            stack.awaiting_abandon_confirm = snapshot.awaiting_abandon_confirm
            if self._is_llm_failure(e):
                logger.error(
                    "LLM failure after %.1fs (capability=%s): %s: %s",
                    elapsed, capability, type(e).__name__, e,
                )
                return HandlerResult(
                    messages=[
                        "Sorry, the AI service is slow or busy right now and I couldn't "
                        "process that. Please send your last message again."
                    ],
                    choices=self._resume_choices(stack.active),
                    is_complete=False,
                    updated_state=stack.active.state if stack.active else {},
                    updated_history=stack.active.message_history if stack.active else [],
                )
            raise
        logger.info(
            "turn done in %.1fs | capability=%s | active=%s",
            time.perf_counter() - started,
            capability,
            stack.active.capability if stack.active else None,
        )

        # ── Step 5: post-process follow_up (FR-007-02) ───────────────────────
        # Only applies to clean completions (no active context remaining).
        # Paused-context completions have is_complete=False after resume rebuild.
        if result.is_complete and result.follow_up:
            result.messages = result.messages + [result.follow_up]

        return result

    # ------------------------------------------------------------------
    # Abandon confirmation flow
    # ------------------------------------------------------------------

    def _trigger_abandon_confirm(self, stack: ConversationStack) -> HandlerResult:
        """Set the abandon-confirm flag and return the confirmation prompt.

        Called when ABANDON is classified and stack.active is not None.
        Does NOT modify the active context — user's progress is preserved.
        """
        flow_name = FLOW_NAMES.get(stack.active.capability, "current flow")
        stack.awaiting_abandon_confirm = True
        return HandlerResult(
            messages=[
                f"Do you want to stop the current {flow_name}? "
                "Your progress in this conversation will be discarded "
                "(no existing booking will be changed)."
            ],
            choices=["Yes, cancel it", "No, continue"],
            is_complete=False,
            updated_state=stack.active.state,
            updated_history=stack.active.message_history,
        )

    async def _handle_abandon_confirmation(
        self,
        message: str,
        stack: ConversationStack,
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Handle any message while stack.awaiting_abandon_confirm is True.

        Priority order:
          1. EC-10 guard: stale flag with no active context → reset + natural response
          2. Exact "Yes, cancel it" → confirm abandon
          3. Exact "No, continue" → deny abandon
          4. Free-text → context-free LLM classify
             - Stateful booking capability → auto-resolve + start new flow (FR-5)
             - All others (continuation, smalltalk, policy.qa) → deny abort (FR-4)
        """
        # EC-10 guard: stale flag
        if stack.active is None:
            stack.awaiting_abandon_confirm = False
            return HandlerResult(
                messages=["No problem! Let me know what you need."],
                choices=None,
                is_complete=False,
                updated_state={},
                updated_history=[],
            )

        # Fast-path: exact confirmation button
        if message.strip() == "Yes, cancel it":
            stack.awaiting_abandon_confirm = False
            stack.clear()
            return HandlerResult(
                messages=[
                    "No problem! Let me know if there's anything else I can help with."
                ],
                choices=None,
                is_complete=False,
                updated_state={},
                updated_history=[],
            )

        # Fast-path: exact denial button
        if message.strip() == "No, continue":
            stack.awaiting_abandon_confirm = False
            resume_msg = self._build_resume_notification(stack.active)
            return HandlerResult(
                messages=[resume_msg],
                choices=self._resume_choices(stack.active),
                is_complete=False,
                updated_state=stack.active.state,
                updated_history=stack.active.message_history,
            )

        # Typed yes / no ("yes", "ok", "có" / "no", "keep going", "không")
        has_yes, has_no = parse_confirmation(message)
        short = len(message.split()) <= 3  # longer replies may carry a new intent
        has_yes, has_no = has_yes and short, has_no and short
        low = message.strip().lower()
        if has_yes or low in ("cancel it", "discard", "discard it", "stop", "hủy đi", "huỷ đi"):
            stack.awaiting_abandon_confirm = False
            stack.clear()
            return HandlerResult(
                messages=[
                    "No problem! Let me know if there's anything else I can help with."
                ],
                choices=None,
                is_complete=False,
                updated_state={},
                updated_history=[],
            )
        if has_no or low in ("continue", "keep going", "tiếp tục", "tiep tuc"):
            stack.awaiting_abandon_confirm = False
            resume_msg = self._build_resume_notification(stack.active)
            return HandlerResult(
                messages=[resume_msg],
                choices=self._resume_choices(stack.active),
                is_complete=False,
                updated_state=stack.active.state,
                updated_history=stack.active.message_history,
            )

        # Free-text: context-free LLM classify (EC-9: failure → deny)
        try:
            capability = await self._llm_classify(message)
        except Exception as e:
            logger.warning("LLM classify failed in abandon-confirm handler: %s", e)
            capability = CONTINUATION

        # Stateful booking intent → auto-resolve and start new flow (FR-5)
        _stateful_booking = {BOOKING_CREATE, BOOKING_UPDATE, BOOKING_CANCEL}
        if capability in _stateful_booking:
            stack.awaiting_abandon_confirm = False
            stack.clear()
            return await self._dispatch(message, capability, stack, ctx)

        # All other classifications (continuation, smalltalk, policy.qa, abandon) → deny
        stack.awaiting_abandon_confirm = False
        resume_msg = self._build_resume_notification(stack.active)
        return HandlerResult(
            messages=[resume_msg],
            choices=self._resume_choices(stack.active),
            is_complete=False,
            updated_state=stack.active.state,
            updated_history=stack.active.message_history,
        )

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    async def _dispatch(
        self,
        message: str,
        capability: str,
        stack: ConversationStack,
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Route to the correct handler based on capability and stack state."""
        # Guard: unknown capability
        if capability not in self._handlers and capability not in (
            CONTINUATION,
            ABANDON,
        ):
            logger.warning(
                "Unknown capability '%s' — defaulting to smalltalk", capability
            )
            capability = SMALLTALK

        # Continuation signal → forward to active handler
        if capability == CONTINUATION:
            return await self._continue_active(message, stack, ctx)

        # Same capability as active → treat as continuation (EC-5 guard)
        if stack.active and capability == stack.active.capability:
            return await self._continue_active(message, stack, ctx)

        # Stateless: answer inline, active context preserved
        if capability in STATELESS_CAPABILITIES:
            return await self._handle_stateless_interrupt(
                message, capability, stack, ctx
            )

        # Stateful with active context → interrupt: pause current, start new
        if stack.active:
            return await self._handle_stateful_interrupt(
                message, capability, stack, ctx
            )

        # No active context → fresh start
        return await self._start_new_capability(message, capability, stack, ctx)

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_capability(raw: Any) -> str:
        """Extract a capability id from the classifier's text output.

        Accepts clean answers ("booking.create"), cosmetic variants
        ('Booking.Create', '"policy.qa"') and noisy ones such as Gemini's
        "tool_code\nprint(default_api.final_result(capability='booking.create'))".
        """
        text = getattr(raw, "capability", raw)  # tolerate an IntentResult too
        low = str(text or "").strip().lower()
        cap = low.strip("'\"` .\n")
        aliases = {
            "lab_status": "lab_status.query",
            "lab.status": "lab_status.query",
            "policy": "policy.qa",
            "small_talk": "smalltalk",
            "small talk": "smalltalk",
        }
        if cap in ALL_CAPABILITIES:
            return cap
        if cap in aliases:
            return aliases[cap]
        # Noisy text: first known identifier mentioned (longest ids first so
        # "lab_status.query" wins over shorter overlaps).
        hits = [
            (low.find(c), c)
            for c in sorted(ALL_CAPABILITIES, key=len, reverse=True)
            if c in low
        ]
        if hits:
            return min(hits)[1]
        logger.warning("Could not parse capability from classifier output: %r", low[:200])
        return cap

    @staticmethod
    def _is_llm_failure(exc: BaseException) -> bool:
        """True for timeouts / API errors / invalid output coming from the LLM."""
        names = {
            "ModelAPIError", "ModelHTTPError", "UnexpectedModelBehavior",
            "APITimeoutError", "APIConnectionError", "RateLimitError",
            "InternalServerError", "ReadTimeout", "ConnectTimeout", "TimeoutError",
        }
        e: BaseException | None = exc
        while e is not None:
            if type(e).__name__ in names:
                return True
            e = e.__cause__ or e.__context__
        return False

    _PICK_RE = re.compile(
        r"^(?:#|no\.?\s*|option\s*|number\s*|the\s+)?(?:\d{1,2}|first|second|third|"
        r"fourth|1st|2nd|3rd|4th)(?:\s+one)?\.?$",
        re.IGNORECASE,
    )

    def _is_obvious_answer(self, message: str, stack: ConversationStack) -> bool:
        """True for replies that can only be an answer to the active flow."""
        phase = stack.active.state.get("phase", "")
        capability = stack.active.capability
        if phase == "confirming":
            mode = "cancel" if capability == BOOKING_CANCEL else "default"
            has_yes, has_no = parse_confirmation(message, mode=mode)
            if (has_yes or has_no) and len(message.split()) <= 3:
                return True
        if phase in ("selecting", "recommending") or stack.active.state.get(
            "pending_lab_ids"
        ):
            if self._PICK_RE.match(message.strip()):
                return True
        if capability == BOOKING_CREATE and stack.active.state.get("pending_lab_ids"):
            has_yes, _ = parse_confirmation(message)
            if has_yes and len(message.split()) <= 3:
                return True
        return False

    @staticmethod
    def _resume_choices(restored_ctx: ConversationContext | None) -> list[str] | None:
        """Re-offer the buttons of the step we are returning to.

        Previously every resume message had choices=None, so after an
        interruption the user lost the Yes/No (or booking list) buttons.
        """
        if restored_ctx is None:
            return None
        state = restored_ctx.state or {}
        phase = state.get("phase", "")
        cap = restored_ctx.capability
        if phase == "confirming":
            return CANCEL_CONFIRM_CHOICES if cap == BOOKING_CANCEL else CONFIRM_CHOICES
        if phase == "selecting" and state.get("user_future_bookings"):
            try:
                from app.capabilities.booking.utils.format_booking import (
                    format_booking_choice,
                )
                from app.schemas import UserBookingItem

                return [
                    format_booking_choice(UserBookingItem.model_validate(b))
                    for b in state["user_future_bookings"]
                ]
            except Exception:
                return None
        return None

    def _rule_classify(self, message: str) -> str | None:
        """Fast-path: match exact button labels without calling the LLM."""
        return BUTTON_INTENTS.get(message.strip())

    async def _llm_classify(
        self, message: str, last_bot_message: str | None = None
    ) -> str:
        """Classify intent via LLM agent (no active flow). Falls back to smalltalk on error.

        last_bot_message (optional) lets short follow-ups like "yes" after
        "Would you like to book one?" be routed correctly.
        """
        try:
            result = await run_measured(
                self._intent_agent,
                "intent.no_context",
                message,
                deps=IntentClassificationDeps(last_bot_message=last_bot_message),
            )
            capability = self._normalize_capability(result.output)
        except Exception as e:
            logger.error("Intent classification failed: %s", e, exc_info=True)
            return SMALLTALK

        if capability not in self._handlers and capability not in (ABANDON,):
            logger.warning(
                "LLM returned unknown capability '%s' — defaulting to smalltalk",
                capability,
            )
            return SMALLTALK

        return capability

    async def _classify_with_context(
        self,
        message: str,
        stack: ConversationStack,
        last_bot_message: str | None,
    ) -> str:
        """Classify intent via LLM agent (context-aware). Falls back to continuation on error."""
        try:
            deps = IntentClassificationDeps(
                active_capability=stack.active.capability,
                active_phase=stack.active.state.get("phase", ""),
                last_bot_message=last_bot_message,
            )
            result = await run_measured(
                self._intent_agent, "intent.in_flow", message, deps=deps
            )
            capability = self._normalize_capability(result.output)
        except Exception as e:
            logger.warning("Context-aware intent classification failed: %s", e)
            return CONTINUATION

        if capability not in self._handlers and capability not in (
            CONTINUATION,
            ABANDON,
        ):
            logger.warning(
                "Context-aware classifier returned unknown capability '%s' — defaulting to continuation",
                capability,
            )
            return CONTINUATION

        return capability

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    async def _handle_stateless_interrupt(
        self,
        message: str,
        capability: str,
        stack: ConversationStack,
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Call a stateless handler inline. Preserves and resumes active context if present."""
        handler = self._handlers[capability]
        try:
            result = await handler.handle(message, handler.initial_state(), [], ctx)
        except Exception as e:
            logger.error(
                "Stateless handler '%s' failed: %s", capability, e, exc_info=True
            )
            result = HandlerResult(
                messages=["Sorry, I couldn't process that right now."],
                choices=None,
                is_complete=True,
                updated_state={},
                updated_history=[],
            )

        if stack.active is None:
            return result

        # Active context present: append resume notification, return active state
        resume_msg = self._build_resume_notification(stack.active)
        return HandlerResult(
            messages=result.messages + [resume_msg],
            choices=self._resume_choices(stack.active),
            is_complete=False,
            updated_state=stack.active.state,
            updated_history=stack.active.message_history,
        )

    async def _handle_stateful_interrupt(
        self,
        message: str,
        capability: str,
        stack: ConversationStack,
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Pause the active context, run the interrupt, and resume on completion."""
        handler = self._handlers.get(capability)
        if handler is None:
            logger.error(
                "No handler for interrupt capability '%s' — treating as continuation",
                capability,
            )
            return await self._continue_active(message, stack, ctx)

        new_ctx = ConversationContext(
            capability=capability,
            state=handler.initial_state(),
            message_history=[],
        )
        stack.push(new_ctx)  # pauses old context, activates new

        result = await handler.handle(
            message, stack.active.state, stack.active.message_history, ctx
        )
        stack.active.state = result.updated_state
        stack.active.message_history = result.updated_history

        if result.is_complete:
            has_paused = stack.has_paused  # check BEFORE pop
            stack.pop()
            if has_paused and stack.active:
                resume_msg = self._build_resume_notification(stack.active)
                return HandlerResult(
                    messages=result.messages + [resume_msg],
                    choices=self._resume_choices(stack.active),
                    is_complete=False,
                    updated_state=stack.active.state,
                    updated_history=stack.active.message_history,
                )

        return result

    async def _start_new_capability(
        self,
        message: str,
        capability: str,
        stack: ConversationStack,
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Start a capability from scratch (no active context)."""
        handler = self._handlers.get(capability)
        if handler is None:
            capability = SMALLTALK
            handler = self._handlers[SMALLTALK]

        if capability in STATELESS_CAPABILITIES:
            return await handler.handle(message, handler.initial_state(), [], ctx)

        new_ctx = ConversationContext(
            capability=capability,
            state=handler.initial_state(),
            message_history=[],
        )
        stack.push(new_ctx)
        result = await handler.handle(
            message, stack.active.state, stack.active.message_history, ctx
        )
        stack.active.state = result.updated_state
        stack.active.message_history = result.updated_history
        if result.is_complete:
            stack.pop()
        return result

    async def _continue_active(
        self,
        message: str,
        stack: ConversationStack,
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Route a message to the currently active capability handler."""
        capability = stack.active.capability
        handler = self._handlers.get(capability)

        if handler is None:
            logger.error(
                "No handler registered for active capability '%s' — clearing context",
                capability,
            )
            stack.pop()
            return HandlerResult(
                messages=[
                    "Something went wrong. Let's start over — what would you like to do?"
                ],
                choices=[
                    "Book a lab",
                    "Update a booking",
                    "Cancel a booking",
                    "Lab policies",
                ],
                updated_state={},
                updated_history=[],
            )

        result = await handler.handle(
            message, stack.active.state, stack.active.message_history, ctx
        )
        stack.active.state = result.updated_state
        stack.active.message_history = result.updated_history

        if result.is_complete:
            has_paused = stack.has_paused  # check BEFORE pop
            stack.pop()

            # ── Pre-fill transition ──────────────────────────────────────────
            if result.next_capability:
                return await self._start_capability_with_prefill(
                    result.next_message if result.next_message is not None else message,
                    result.next_capability,
                    result.next_state or {},
                    stack,
                    ctx,
                )

            if has_paused and stack.active:
                resume_msg = self._build_resume_notification(stack.active)
                return HandlerResult(
                    messages=result.messages + [resume_msg],
                    choices=self._resume_choices(stack.active),
                    is_complete=False,
                    updated_state=stack.active.state,
                    updated_history=stack.active.message_history,
                )

        return result

    async def _start_capability_with_prefill(
        self,
        message: str,
        capability: str,
        prefill_state: dict[str, Any],
        stack: ConversationStack,
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Start a capability with a pre-built initial state (bypasses initial_state()).

        Used by the pre-fill transition mechanism (HandlerResult.next_capability).
        Identical to _start_new_capability() but takes prefill_state directly instead
        of calling handler.initial_state().
        """
        handler = self._handlers.get(capability)
        if handler is None:
            logger.error(
                "Pre-fill target '%s' not registered — falling back to smalltalk",
                capability,
            )
            return await self._start_new_capability(message, SMALLTALK, stack, ctx)

        new_ctx = ConversationContext(
            capability=capability,
            state=prefill_state,
            message_history=[],
        )
        stack.push(new_ctx)
        result = await handler.handle(
            message, stack.active.state, stack.active.message_history, ctx
        )
        stack.active.state = result.updated_state
        stack.active.message_history = result.updated_history
        if result.is_complete:
            stack.pop()
        return result

    def _build_resume_notification(self, restored_ctx: ConversationContext) -> str:
        """Build a contextual resume message for the restored conversation flow."""
        hint = build_resume_hint(
            restored_ctx.capability,
            restored_ctx.state.get("phase", ""),
            restored_ctx.state,
        )
        return f"Got it! {hint[0].upper()}{hint[1:]}"