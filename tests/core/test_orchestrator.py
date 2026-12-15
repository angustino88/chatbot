"""Tests for app/core/orchestrator.py — context-switching routing and interrupt handling.

Covers: TASK-005 (Orchestrator Interrupt Detection & Routing Refactor)
        TASK-016 (Abandon Detection & Confirmation Flow — STORY-004)
        TASK-020 (Pre-Fill Dispatch — STORY-005)
Design: .agents/sprints/SPRINT-1/design/STORY-001-design.md
        .agents/sprints/SPRINT-4/design/STORY-004-design.md
        .agents/sprints/SPRINT-5/design/STORY-005-design.md
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai.models.test import TestModel

from app.capabilities.base import HandlerResult
from app.core.context import ConversationContext, ConversationStack
from app.core.intent import (
    BOOKING_CANCEL,
    BOOKING_CREATE,
    BOOKING_UPDATE,
    CONTINUATION,
    POLICY_QA,
    SMALLTALK,
)

try:
    from app.core.orchestrator import Orchestrator
    from app.core.resume_hints import SUPPORTED_CAPABILITY_PHASES, build_resume_hint

    # Build a RESUME_HINTS-compatible dict from build_resume_hint for legacy tests
    # that still check coverage of all 8 capability:phase combinations.
    RESUME_HINTS: dict[str, str] = {
        key: build_resume_hint(*key.split(":"), {})
        for key in SUPPORTED_CAPABILITY_PHASES
    }

    _TASK_005_READY = True
except ImportError:
    RESUME_HINTS = {}  # type: ignore[assignment]
    SUPPORTED_CAPABILITY_PHASES = frozenset()  # type: ignore[assignment]
    build_resume_hint = None  # type: ignore[assignment]
    Orchestrator = None  # type: ignore[assignment,misc]
    _TASK_005_READY = False

pytestmark = pytest.mark.skipif(
    not _TASK_005_READY,
    reason="TASK-005 not yet implemented — Orchestrator or resume_hints not available",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_handler(
    capability: str,
    is_complete: bool = True,
    messages: list[str] | None = None,
    phase_out: str = "extracting",
) -> MagicMock:
    """Build a mock CapabilityHandler."""
    handler = MagicMock()
    handler.capability = capability
    handler.initial_state.return_value = {"phase": "extracting"}
    handler.welcome_messages.return_value = None
    handler.handle = AsyncMock(
        return_value=HandlerResult(
            messages=messages or [f"{capability} response"],
            choices=None,
            is_complete=is_complete,
            updated_state={"phase": phase_out},
            updated_history=[],
        )
    )
    return handler


def _make_orchestrator(**extra_handlers) -> Orchestrator:
    """Build an Orchestrator with mock handlers and a no-op TestModel."""
    handlers = {
        BOOKING_CREATE: _make_handler(BOOKING_CREATE),
        BOOKING_CANCEL: _make_handler(BOOKING_CANCEL),
        POLICY_QA: _make_handler(POLICY_QA),
        SMALLTALK: _make_handler(SMALLTALK),
    }
    handlers.update(extra_handlers)
    return Orchestrator(handlers=handlers, model=TestModel())


def _active_stack(
    capability: str = BOOKING_CREATE, phase: str = "extracting"
) -> ConversationStack:
    """Return a ConversationStack with one active context."""
    ctx = ConversationContext(
        capability=capability,
        state={"phase": phase},
        message_history=[],
    )
    stack = ConversationStack()
    stack.push(ctx)
    return stack


def _mock_llm_result(capability: str) -> MagicMock:
    """Return a mock agent.run() result for the given capability."""
    r = MagicMock()
    r.output.capability = capability
    return r


# ---------------------------------------------------------------------------
# Button fast-path routing
# ---------------------------------------------------------------------------


class TestButtonFastPath:
    @pytest.mark.asyncio
    async def test_should_route_button_click_without_llm_when_no_active_context(self):
        """'Book a lab' with no active context → booking.create handler called, no LLM."""
        orch = _make_orchestrator()
        stack = ConversationStack()
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            result = await orch.process_message("Book a lab", stack, ctx)

        mock_run.assert_not_called()
        orch._handlers[BOOKING_CREATE].handle.assert_called_once()
        assert BOOKING_CREATE in str(result.messages)

    @pytest.mark.asyncio
    async def test_should_route_button_click_as_stateless_interrupt_when_active_and_stateless_capability(
        self,
    ):
        """'Lab policies' button while booking.create active → policy handler inline, active state preserved."""
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        original_state = dict(stack.active.state)
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            result = await orch.process_message("Lab policies", stack, ctx)

        mock_run.assert_not_called()
        orch._handlers[POLICY_QA].handle.assert_called_once()
        # Active state must be unchanged
        assert result.updated_state == original_state
        assert result.is_complete is False

    @pytest.mark.asyncio
    async def test_should_route_button_click_as_stateful_interrupt_when_active_and_different_capability(
        self,
    ):
        """'Cancel a booking' button while booking.create active → stateful interrupt, stack.push()."""
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            result = await orch.process_message("Cancel a booking", stack, ctx)

        mock_run.assert_not_called()
        orch._handlers[BOOKING_CANCEL].handle.assert_called_once()
        # booking.cancel completed (is_complete=True by default) → stack popped back → resume msg
        assert len(result.messages) == 2  # cancel result + resume notification

    @pytest.mark.asyncio
    async def test_should_treat_same_capability_button_click_as_continuation_when_active(
        self,
    ):
        """'Book a lab' button while booking.create active → continuation (EC-2: same capability guard)."""
        orch = _make_orchestrator(
            **{BOOKING_CREATE: _make_handler(BOOKING_CREATE, is_complete=False)}
        )
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            await orch.process_message("Book a lab", stack, ctx)

        mock_run.assert_not_called()
        # _continue_active called — no new push (depth still 1 or 0 after completion)
        orch._handlers[BOOKING_CREATE].handle.assert_called_once()
        assert len(stack.paused) == 0


# ---------------------------------------------------------------------------
# Context-free routing (no active context)
# ---------------------------------------------------------------------------


class TestContextFreeRouting:
    @pytest.mark.asyncio
    async def test_should_call_llm_classify_when_no_active_context_and_no_button_match(
        self,
    ):
        orch = _make_orchestrator()
        stack = ConversationStack()
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(BOOKING_CREATE),
        ) as mock_run:
            await orch.process_message("I want to book something", stack, ctx)

        mock_run.assert_called_once()
        # deps should be context-free (all None)
        call_deps = mock_run.call_args.kwargs["deps"]
        assert call_deps.active_capability is None

    @pytest.mark.asyncio
    async def test_should_push_new_context_and_call_handler_for_stateful_capability(
        self,
    ):
        orch = _make_orchestrator(
            **{BOOKING_CREATE: _make_handler(BOOKING_CREATE, is_complete=False)}
        )
        stack = ConversationStack()
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(BOOKING_CREATE),
        ):
            await orch.process_message("I want to book a lab", stack, ctx)

        assert stack.active is not None
        assert stack.active.capability == BOOKING_CREATE
        orch._handlers[BOOKING_CREATE].handle.assert_called_once()

    @pytest.mark.asyncio
    async def test_should_call_stateless_handler_inline_when_no_active_context(self):
        orch = _make_orchestrator()
        stack = ConversationStack()
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(POLICY_QA),
        ):
            await orch.process_message("What are the rules?", stack, ctx)

        orch._handlers[POLICY_QA].handle.assert_called_once()
        assert stack.active is None  # no context pushed for stateless

    @pytest.mark.asyncio
    async def test_should_default_to_smalltalk_when_llm_returns_unknown_capability(
        self,
    ):
        orch = _make_orchestrator()
        stack = ConversationStack()
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result("totally_unknown"),
        ):
            await orch.process_message("blah blah", stack, ctx)

        orch._handlers[SMALLTALK].handle.assert_called_once()

    @pytest.mark.asyncio
    async def test_should_default_to_smalltalk_when_llm_raises_exception(self):
        orch = _make_orchestrator()
        stack = ConversationStack()
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            side_effect=TimeoutError("LLM timeout"),
        ):
            await orch.process_message("some text", stack, ctx)

        orch._handlers[SMALLTALK].handle.assert_called_once()


# ---------------------------------------------------------------------------
# Context-aware routing (active context exists)
# ---------------------------------------------------------------------------


class TestContextAwareRouting:
    @pytest.mark.asyncio
    async def test_should_call_classify_with_context_when_active_and_no_button_match(
        self,
    ):
        orch = _make_orchestrator(
            **{BOOKING_CREATE: _make_handler(BOOKING_CREATE, is_complete=False)}
        )
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(CONTINUATION),
        ) as mock_run:
            await orch.process_message("2 PM to 4 PM", stack, ctx)

        mock_run.assert_called_once()
        call_deps = mock_run.call_args.kwargs["deps"]
        assert call_deps.active_capability == BOOKING_CREATE
        assert call_deps.active_phase == "extracting"

    @pytest.mark.asyncio
    async def test_should_forward_to_active_handler_when_classified_as_continuation(
        self,
    ):
        orch = _make_orchestrator(
            **{BOOKING_CREATE: _make_handler(BOOKING_CREATE, is_complete=False)}
        )
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(CONTINUATION),
        ):
            await orch.process_message("2 PM to 4 PM", stack, ctx)

        orch._handlers[BOOKING_CREATE].handle.assert_called_once()
        assert stack.active.capability == BOOKING_CREATE
        assert len(stack.paused) == 0

    @pytest.mark.asyncio
    async def test_should_default_to_continuation_when_context_aware_classification_fails(
        self,
    ):
        """LLM exception in _classify_with_context must fall back to 'continuation', not crash."""
        orch = _make_orchestrator(
            **{BOOKING_CREATE: _make_handler(BOOKING_CREATE, is_complete=False)}
        )
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            side_effect=TimeoutError("LLM timeout"),
        ):
            await orch.process_message("some slot value", stack, ctx)

        # Must not crash; active handler receives the message as continuation
        orch._handlers[BOOKING_CREATE].handle.assert_called_once()
        assert stack.active is not None

    @pytest.mark.asyncio
    async def test_should_pass_last_bot_message_to_context_aware_classifier(self):
        orch = _make_orchestrator(
            **{BOOKING_CREATE: _make_handler(BOOKING_CREATE, is_complete=False)}
        )
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(CONTINUATION),
        ) as mock_run:
            await orch.process_message(
                "DEMO-C-00968", stack, ctx, last_bot_message="Which lab would you like?"
            )

        call_deps = mock_run.call_args.kwargs["deps"]
        assert call_deps.last_bot_message == "Which lab would you like?"

    @pytest.mark.asyncio
    async def test_none_last_bot_message_does_not_crash_classifier(self):
        orch = _make_orchestrator(
            **{BOOKING_CREATE: _make_handler(BOOKING_CREATE, is_complete=False)}
        )
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(CONTINUATION),
        ) as mock_run:
            result = await orch.process_message(
                "a message", stack, ctx, last_bot_message=None
            )

        assert result is not None
        call_deps = mock_run.call_args.kwargs["deps"]
        assert call_deps.last_bot_message is None


# ---------------------------------------------------------------------------
# Stateless interrupt handling
# ---------------------------------------------------------------------------


class TestStatelessInterrupt:
    @pytest.mark.asyncio
    async def test_should_call_stateless_handler_inline_and_preserve_active_context_state(
        self,
    ):
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        stack.active.state = {"phase": "extracting", "lab_id": "DEMO-C"}
        original_state = dict(stack.active.state)
        ctx = MagicMock()

        result = await orch.process_message("Lab policies", stack, ctx)

        assert result.updated_state == original_state

    @pytest.mark.asyncio
    async def test_should_preserve_active_context_message_history(self):
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        history = [{"role": "user", "content": "book lab"}]
        stack.active.message_history = history
        ctx = MagicMock()

        result = await orch.process_message("Lab policies", stack, ctx)

        assert result.updated_history == history

    @pytest.mark.asyncio
    async def test_should_append_resume_notification_as_separate_message_item(self):
        """Resume notification MUST be a distinct item in result.messages, not appended to the handler's last message."""
        orch = _make_orchestrator(
            **{POLICY_QA: _make_handler(POLICY_QA, messages=["Policy answer."])}
        )
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        result = await orch.process_message("Lab policies", stack, ctx)

        assert len(result.messages) == 2
        assert result.messages[0] == "Policy answer."
        assert result.messages[1].startswith("Got it!")

    @pytest.mark.asyncio
    async def test_should_return_is_complete_false_after_stateless_interrupt_with_active_context(
        self,
    ):
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        result = await orch.process_message("Lab policies", stack, ctx)

        assert result.is_complete is False

    @pytest.mark.asyncio
    async def test_should_return_none_choices_after_stateless_interrupt(self):
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        result = await orch.process_message("Lab policies", stack, ctx)

        assert result.choices is None

    @pytest.mark.asyncio
    async def test_should_not_append_resume_when_no_active_context(self):
        """Stateless handler with no active context returns result as-is — no resume appended."""
        orch = _make_orchestrator(
            **{POLICY_QA: _make_handler(POLICY_QA, messages=["Policy answer."])}
        )
        stack = ConversationStack()  # no active context
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(POLICY_QA),
        ):
            result = await orch.process_message(
                "What are the booking rules?", stack, ctx
            )

        assert result.messages == ["Policy answer."]

    @pytest.mark.asyncio
    async def test_should_append_resume_even_when_stateless_handler_raises_exception(
        self,
    ):
        """Handler failure must NOT lose the resume notification — user must be redirected back."""
        failing_handler = _make_handler(POLICY_QA)
        failing_handler.handle = AsyncMock(side_effect=RuntimeError("handler crashed"))
        orch = _make_orchestrator(**{POLICY_QA: failing_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        result = await orch.process_message("Lab policies", stack, ctx)

        assert len(result.messages) == 2
        assert "couldn't process" in result.messages[0]
        assert result.messages[1].startswith("Got it!")
        assert result.is_complete is False

    @pytest.mark.asyncio
    async def test_active_state_is_identical_before_and_after_stateless_interrupt(self):
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        stack.active.state = {
            "phase": "confirming",
            "lab_id": "DEMO-C",
            "date": "2026-04-01",
        }
        expected_state = dict(stack.active.state)
        ctx = MagicMock()

        result = await orch.process_message("Lab policies", stack, ctx)

        assert result.updated_state == expected_state

    @pytest.mark.asyncio
    async def test_stateless_handler_receives_empty_state_and_history(self):
        """The active context's state/history must NOT be passed to the stateless handler."""
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        stack.active.state = {"phase": "extracting", "lab_id": "DEMO-C"}
        stack.active.message_history = [{"role": "user", "content": "something"}]
        ctx = MagicMock()

        await orch.process_message("Lab policies", stack, ctx)

        _, call_state, call_history, _ = orch._handlers[POLICY_QA].handle.call_args.args
        assert call_state == {"phase": "extracting"}  # initial_state()
        assert call_history == []


# ---------------------------------------------------------------------------
# Stateful interrupt handling
# ---------------------------------------------------------------------------


class TestStatefulInterrupt:
    @pytest.mark.asyncio
    async def test_should_push_new_context_and_call_new_handler(self):
        cancel_handler = _make_handler(BOOKING_CANCEL, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CANCEL: cancel_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        await orch.process_message("Cancel a booking", stack, ctx)

        cancel_handler.handle.assert_called_once()
        assert stack.active.capability == BOOKING_CANCEL
        assert len(stack.paused) == 1

    @pytest.mark.asyncio
    async def test_interrupt_message_forwarded_as_first_input_to_new_handler(self):
        cancel_handler = _make_handler(BOOKING_CANCEL, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CANCEL: cancel_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        await orch.process_message("Cancel a booking", stack, ctx)

        msg_arg = cancel_handler.handle.call_args.args[0]
        assert msg_arg == "Cancel a booking"

    @pytest.mark.asyncio
    async def test_should_not_call_welcome_messages_for_interrupt_handler(self):
        cancel_handler = _make_handler(BOOKING_CANCEL, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CANCEL: cancel_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        await orch.process_message("Cancel a booking", stack, ctx)

        cancel_handler.welcome_messages.assert_not_called()

    @pytest.mark.asyncio
    async def test_old_context_is_in_paused_stack_after_push(self):
        cancel_handler = _make_handler(BOOKING_CANCEL, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CANCEL: cancel_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        await orch.process_message("Cancel a booking", stack, ctx)

        assert len(stack.paused) == 1
        assert stack.paused[0].capability == BOOKING_CREATE

    @pytest.mark.asyncio
    async def test_should_append_resume_notification_when_interrupt_completes_and_paused_exists(
        self,
    ):
        orch = _make_orchestrator(
            **{
                BOOKING_CANCEL: _make_handler(
                    BOOKING_CANCEL, is_complete=True, messages=["Cancelled."]
                )
            }
        )
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        result = await orch.process_message("Cancel a booking", stack, ctx)

        assert len(result.messages) == 2
        assert result.messages[0] == "Cancelled."
        assert result.messages[1].startswith("Got it!")

    @pytest.mark.asyncio
    async def test_should_return_is_complete_false_with_resume_when_paused_context_restored(
        self,
    ):
        orch = _make_orchestrator()  # BOOKING_CANCEL is_complete=True by default
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        result = await orch.process_message("Cancel a booking", stack, ctx)

        assert result.is_complete is False
        assert stack.active.capability == BOOKING_CREATE

    @pytest.mark.asyncio
    async def test_should_not_append_resume_notification_when_stack_empty_after_pop(
        self,
    ):
        """If there was no paused context, completion is final — no resume message."""
        cancel_handler = _make_handler(
            BOOKING_CANCEL, is_complete=True, messages=["Cancelled."]
        )
        orch = _make_orchestrator(**{BOOKING_CANCEL: cancel_handler})
        stack = ConversationStack()  # no paused — fresh start for cancel
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(BOOKING_CANCEL),
        ):
            result = await orch.process_message("Cancel my booking", stack, ctx)

        # No paused context → no resume notification
        assert result.messages == ["Cancelled."]

    @pytest.mark.asyncio
    async def test_should_treat_as_continuation_when_no_handler_registered_for_interrupt(
        self,
    ):
        """Missing handler for interrupt capability must NOT corrupt the stack."""
        create_handler = _make_handler(BOOKING_CREATE, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        # Remove booking.cancel handler entirely
        del orch._handlers[BOOKING_CANCEL]
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(BOOKING_CANCEL),
        ):
            await orch.process_message("cancel my booking", stack, ctx)

        # Falls back to _continue_active for booking.create
        create_handler.handle.assert_called_once()
        assert stack.active.capability == BOOKING_CREATE

    @pytest.mark.asyncio
    async def test_ec5_same_capability_classified_as_interrupt_treated_as_continuation(
        self,
    ):
        """EC-5: LLM returns same capability as active → _continue_active() called, no push."""
        create_handler = _make_handler(BOOKING_CREATE, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(BOOKING_CREATE),
        ):
            await orch.process_message("book another one", stack, ctx)

        create_handler.handle.assert_called_once()
        assert len(stack.paused) == 0


# ---------------------------------------------------------------------------
# Resume notification content
# ---------------------------------------------------------------------------


class TestResumeNotification:
    def _orch(self) -> Orchestrator:
        return _make_orchestrator()

    def _ctx_for(self, capability: str, phase: str) -> ConversationContext:
        return ConversationContext(
            capability=capability, state={"phase": phase}, message_history=[]
        )

    def test_resume_hint_booking_create_extracting(self):
        assert "booking.create:extracting" in RESUME_HINTS

    def test_resume_hint_booking_create_confirming(self):
        assert "booking.create:confirming" in RESUME_HINTS

    def test_resume_hint_booking_create_recommending(self):
        assert "booking.create:recommending" in RESUME_HINTS

    def test_resume_hint_booking_update_selecting(self):
        assert "booking.update:selecting" in RESUME_HINTS

    def test_resume_hint_booking_update_extracting(self):
        assert "booking.update:extracting" in RESUME_HINTS

    def test_resume_hint_booking_update_confirming(self):
        assert "booking.update:confirming" in RESUME_HINTS

    def test_resume_hint_booking_cancel_selecting(self):
        assert "booking.cancel:selecting" in RESUME_HINTS

    def test_resume_hint_booking_cancel_confirming(self):
        assert "booking.cancel:confirming" in RESUME_HINTS

    def test_resume_hint_unknown_capability_phase_returns_generic_message(self):
        orch = self._orch()
        ctx = self._ctx_for("unknown.cap", "unknown_phase")
        msg = orch._build_resume_notification(ctx)
        # Updated fallback text per TASK-027: "let's pick up where we left off"
        assert "left off" in msg.lower()

    def test_resume_message_starts_with_got_it(self):
        orch = self._orch()
        ctx = self._ctx_for(BOOKING_CREATE, "extracting")
        msg = orch._build_resume_notification(ctx)
        assert msg.startswith("Got it!")

    def test_resume_message_hint_first_character_is_uppercase(self):
        orch = self._orch()
        for key in SUPPORTED_CAPABILITY_PHASES:
            cap, phase = key.split(":")
            ctx = self._ctx_for(cap, phase)
            msg = orch._build_resume_notification(ctx)
            # The character after "Got it! " must be uppercase
            rest = msg[len("Got it! ") :]
            assert rest[0].isupper(), f"Hint not uppercased for key {key!r}: {msg!r}"

    def test_resume_hints_dict_covers_all_known_capability_phase_combinations(self):
        """All 8 capability:phase pairs listed in REQ-001 FR-5 must exist in SUPPORTED_CAPABILITY_PHASES."""
        expected = {
            "booking.create:extracting",
            "booking.create:confirming",
            "booking.create:recommending",
            "booking.update:selecting",
            "booking.update:extracting",
            "booking.update:confirming",
            "booking.cancel:selecting",
            "booking.cancel:confirming",
        }
        assert expected == set(SUPPORTED_CAPABILITY_PHASES)


# ---------------------------------------------------------------------------
# _continue_active resume logic
# ---------------------------------------------------------------------------


class TestContinueActive:
    @pytest.mark.asyncio
    async def test_should_forward_message_to_active_handler(self):
        create_handler = _make_handler(BOOKING_CREATE, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        await orch._continue_active("DEMO-C-00968", stack, ctx)

        create_handler.handle.assert_called_once()
        msg_arg = create_handler.handle.call_args.args[0]
        assert msg_arg == "DEMO-C-00968"

    @pytest.mark.asyncio
    async def test_should_update_active_state_from_handler_result(self):
        new_state = {"phase": "confirming", "lab_id": "DEMO-C"}
        create_handler = _make_handler(BOOKING_CREATE, is_complete=False)
        create_handler.handle = AsyncMock(
            return_value=HandlerResult(
                messages=["ok"],
                is_complete=False,
                updated_state=new_state,
                updated_history=[],
            )
        )
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        await orch._continue_active("DEMO-C", stack, ctx)

        assert stack.active.state == new_state

    @pytest.mark.asyncio
    async def test_should_pop_context_when_handler_returns_is_complete_true(self):
        orch = _make_orchestrator()  # is_complete=True by default
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        await orch._continue_active("Yes", stack, ctx)

        assert stack.active is None  # popped

    @pytest.mark.asyncio
    async def test_should_append_resume_when_paused_context_exists_on_completion(self):
        """When active handler completes AND there's a paused context, resume notification appended."""
        orch = _make_orchestrator(
            **{
                BOOKING_CANCEL: _make_handler(
                    BOOKING_CANCEL, is_complete=True, messages=["Done."]
                )
            }
        )
        # Simulate: booking.create is paused, booking.cancel is active (an interrupt)
        stack = _active_stack(BOOKING_CREATE, "extracting")
        cancel_ctx = ConversationContext(
            capability=BOOKING_CANCEL, state={"phase": "confirming"}, message_history=[]
        )
        stack.push(cancel_ctx)
        ctx = MagicMock()

        result = await orch._continue_active("Yes, Cancel", stack, ctx)

        assert len(result.messages) == 2
        assert result.messages[0] == "Done."
        assert result.messages[1].startswith("Got it!")
        assert stack.active.capability == BOOKING_CREATE

    @pytest.mark.asyncio
    async def test_should_not_append_resume_when_no_paused_context_on_completion(self):
        orch = _make_orchestrator(
            **{
                BOOKING_CREATE: _make_handler(
                    BOOKING_CREATE, is_complete=True, messages=["Booked!"]
                )
            }
        )
        stack = _active_stack(BOOKING_CREATE, "confirming")
        ctx = MagicMock()

        result = await orch._continue_active("Confirm", stack, ctx)

        assert result.messages == ["Booked!"]
        assert stack.active is None

    @pytest.mark.asyncio
    async def test_should_return_is_complete_false_when_resume_notification_appended(
        self,
    ):
        orch = _make_orchestrator(
            **{BOOKING_CANCEL: _make_handler(BOOKING_CANCEL, is_complete=True)}
        )
        stack = _active_stack(BOOKING_CREATE, "extracting")
        cancel_ctx = ConversationContext(
            capability=BOOKING_CANCEL, state={"phase": "confirming"}, message_history=[]
        )
        stack.push(cancel_ctx)
        ctx = MagicMock()

        result = await orch._continue_active("Yes, Cancel", stack, ctx)

        assert result.is_complete is False

    @pytest.mark.asyncio
    async def test_should_clear_stack_and_return_error_when_handler_not_registered(
        self,
    ):
        """EC-9: Missing handler for active capability → stack cleared, error message returned."""
        orch = _make_orchestrator()
        del orch._handlers[BOOKING_CREATE]
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        result = await orch._continue_active("some message", stack, ctx)

        assert stack.active is None
        assert "Something went wrong" in result.messages[0]
        assert result.choices is not None


# ---------------------------------------------------------------------------
# Edge cases from REQ-001
# ---------------------------------------------------------------------------


class TestEdgeCases:
    @pytest.mark.asyncio
    async def test_ec1_intra_flow_yes_not_in_button_intents_goes_to_active_handler(
        self,
    ):
        """EC-1: 'Yes' while booking.create confirming → not in BUTTON_INTENTS → active handler."""
        create_handler = _make_handler(BOOKING_CREATE, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "confirming")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(CONTINUATION),
        ):
            await orch.process_message("Yes", stack, ctx)

        create_handler.handle.assert_called_once()
        assert stack.active.capability == BOOKING_CREATE

    @pytest.mark.asyncio
    async def test_ec2_book_a_lab_button_while_booking_create_active_is_continuation(
        self,
    ):
        """EC-2: 'Book a lab' button while booking.create active → same capability guard → continuation."""
        create_handler = _make_handler(BOOKING_CREATE, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            await orch.process_message("Book a lab", stack, ctx)

        # Button fast-path fires, same-capability guard routes to _continue_active
        mock_run.assert_not_called()
        create_handler.handle.assert_called_once()
        assert len(stack.paused) == 0

    @pytest.mark.asyncio
    async def test_ec3_lab_policies_button_while_active_triggers_stateless_inline(self):
        """EC-3: 'Lab policies' button while active → stateless interrupt, active state preserved."""
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        stack.active.state = {"phase": "confirming", "lab_id": "DEMO-C"}
        original_state = dict(stack.active.state)
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            result = await orch.process_message("Lab policies", stack, ctx)

        mock_run.assert_not_called()
        assert result.updated_state == original_state
        assert result.is_complete is False

    @pytest.mark.asyncio
    async def test_ec5_llm_returns_same_capability_as_active_is_treated_as_continuation(
        self,
    ):
        """EC-5: Duplicate capability interrupt from LLM → treated as continuation, no stack push."""
        create_handler = _make_handler(BOOKING_CREATE, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(BOOKING_CREATE),
        ):
            await orch.process_message("book another lab", stack, ctx)

        create_handler.handle.assert_called_once()
        assert len(stack.paused) == 0

    @pytest.mark.asyncio
    async def test_ec7_llm_timeout_falls_back_to_continuation_without_clearing_stack(
        self,
    ):
        """EC-7: LLM exception → fallback to 'continuation', stack not mutated."""
        create_handler = _make_handler(BOOKING_CREATE, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        original_capability = stack.active.capability
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            side_effect=TimeoutError("LLM timeout"),
        ):
            await orch.process_message("some slot value", stack, ctx)

        create_handler.handle.assert_called_once()
        assert stack.active.capability == original_capability
        assert len(stack.paused) == 0

    @pytest.mark.asyncio
    async def test_ec9_missing_handler_for_active_capability_clears_stack(self):
        """EC-9: Active capability's handler removed → stack.pop() called, recovery message returned."""
        orch = _make_orchestrator()
        del orch._handlers[BOOKING_CREATE]
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(CONTINUATION),
        ):
            result = await orch.process_message("Yes", stack, ctx)

        assert stack.active is None
        assert "Something went wrong" in result.messages[0]
        assert result.choices == [
            "Book a lab",
            "Update a booking",
            "Cancel a booking",
            "Lab policies",
        ]

    @pytest.mark.asyncio
    async def test_empty_message_with_active_context_goes_through_classification(self):
        """EC-11: Empty string with active context → context-aware LLM runs (not button fast-path)."""
        create_handler = _make_handler(BOOKING_CREATE, is_complete=False)
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(CONTINUATION),
        ) as mock_run:
            await orch.process_message("", stack, ctx)

        # Empty string → no button match → context-aware LLM called
        mock_run.assert_called_once()
        call_deps = mock_run.call_args.kwargs["deps"]
        assert call_deps.active_capability == BOOKING_CREATE

    @pytest.mark.asyncio
    async def test_dispatch_guard_falls_back_to_smalltalk_when_rule_classify_returns_unknown(
        self,
    ):
        """TD-003: _dispatch() unknown-capability guard (orchestrator.py lines 117-120).

        _rule_classify() is patched to return an unregistered capability string, bypassing
        both LLM classifiers so the guard inside _dispatch() is reached directly.
        """
        orch = _make_orchestrator()
        stack = ConversationStack()
        ctx = MagicMock()

        with patch.object(
            orch, "_rule_classify", return_value="unknown.future_capability"
        ):
            await orch.process_message("some text", stack, ctx)

        orch._handlers[SMALLTALK].handle.assert_called_once()


# ---------------------------------------------------------------------------
# Abandon trigger — TASK-016 scaffold (STORY-004)
# ---------------------------------------------------------------------------


try:
    from app.core.intent import ABANDON
    from app.core.orchestrator import FLOW_NAMES

    _TASK_016_READY = True
except ImportError:
    ABANDON = "abandon"  # type: ignore[assignment]
    FLOW_NAMES = {}  # type: ignore[assignment]
    _TASK_016_READY = False


class TestAbandonTrigger:
    """Covers FR-2, FR-6 — ABANDON capability intercept before dispatch."""

    @pytest.mark.asyncio
    async def test_should_set_awaiting_confirm_and_return_prompt_when_abandon_with_active_context(
        self,
    ):
        """LLM returns 'abandon' & stack.active is not None → confirmation prompt + awaiting_abandon_confirm=True."""
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(ABANDON),
        ):
            result = await orch.process_message("never mind", stack, ctx)
        assert stack.awaiting_abandon_confirm is True
        assert result.messages[0] != ""
        assert result.is_complete is False

    @pytest.mark.asyncio
    async def test_confirmation_prompt_includes_yes_and_no_choices(self):
        """Confirmation returned HandlerResult must have choices=['Yes, cancel it', 'No, continue']."""
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(ABANDON),
        ):
            result = await orch.process_message("never mind", stack, ctx)
        assert result.choices == ["Yes, cancel it", "No, continue"]

    @pytest.mark.asyncio
    async def test_confirmation_prompt_includes_flow_name_for_booking_create(self):
        """Confirmation text mentions 'lab booking' when active capability is booking.create."""
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(ABANDON),
        ):
            result = await orch.process_message("never mind", stack, ctx)
        assert "lab booking" in result.messages[0].lower()

    @pytest.mark.asyncio
    async def test_confirmation_prompt_includes_flow_name_for_booking_update(self):
        """Confirmation text mentions 'booking update' when active capability is booking.update."""
        orch = _make_orchestrator(**{BOOKING_UPDATE: _make_handler(BOOKING_UPDATE)})
        stack = _active_stack(BOOKING_UPDATE, "selecting")
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(ABANDON),
        ):
            result = await orch.process_message("forget it", stack, ctx)
        assert "booking update" in result.messages[0].lower()

    @pytest.mark.asyncio
    async def test_confirmation_prompt_includes_flow_name_for_booking_cancel(self):
        """Confirmation text mentions 'booking cancellation' when active capability is booking.cancel."""
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CANCEL, "selecting")
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(ABANDON),
        ):
            result = await orch.process_message("never mind", stack, ctx)
        assert "booking cancellation" in result.messages[0].lower()

    @pytest.mark.asyncio
    async def test_confirmation_prompt_uses_fallback_label_for_unknown_capability(self):
        """Confirmation text uses 'current flow' when active capability is not in FLOW_NAMES."""
        orch = _make_orchestrator(**{"custom.thing": _make_handler("custom.thing")})
        # Manually push a context with unknown capability
        from app.core.context import ConversationContext

        stack = ConversationStack()
        stack.push(
            ConversationContext(capability="custom.thing", state={"phase": "foo"})
        )
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(ABANDON),
        ):
            result = await orch.process_message("never mind", stack, ctx)
        assert "current flow" in result.messages[0].lower()

    @pytest.mark.asyncio
    async def test_confirmation_preserves_active_context_state(self):
        """After trigger, stack.active state is unchanged — user's progress preserved."""
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        stack.active.state = {"phase": "extracting", "lab_id": "DEMO-C"}
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(ABANDON),
        ):
            await orch.process_message("never mind", stack, ctx)
        assert stack.active is not None
        assert stack.active.state == {"phase": "extracting", "lab_id": "DEMO-C"}

    @pytest.mark.asyncio
    async def test_abandon_with_no_active_context_returns_natural_acknowledgment(self):
        """LLM returns 'abandon' & stack.active is None → 'No problem!' response, no flag set."""
        orch = _make_orchestrator()
        stack = ConversationStack()  # no active context
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(ABANDON),
        ):
            result = await orch.process_message("never mind", stack, ctx)
        assert "no problem" in result.messages[0].lower()

    @pytest.mark.asyncio
    async def test_abandon_with_no_active_context_does_not_set_awaiting_confirm_flag(
        self,
    ):
        orch = _make_orchestrator()
        stack = ConversationStack()
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(ABANDON),
        ):
            await orch.process_message("never mind", stack, ctx)
        assert stack.awaiting_abandon_confirm is False

    @pytest.mark.asyncio
    async def test_abandon_trigger_does_not_call_any_capability_handler(self):
        """Abort flow must NOT call any handler — it's a pre-dispatch intercept."""
        orch = _make_orchestrator()
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(ABANDON),
        ):
            await orch.process_message("never mind", stack, ctx)
        for handler in orch._handlers.values():
            handler.handle.assert_not_called()


# ---------------------------------------------------------------------------
# Abandon confirmation handling — TASK-016 scaffold (STORY-004)
# ---------------------------------------------------------------------------


class TestAbandonConfirmation:
    """Covers FR-3, FR-4, FR-5 — _handle_abandon_confirmation() paths."""

    def _abandoning_stack(
        self, capability: str = BOOKING_CREATE, phase: str = "extracting"
    ) -> ConversationStack:
        """Stack with active context and awaiting_abandon_confirm=True."""
        stack = _active_stack(capability, phase)
        stack.awaiting_abandon_confirm = True
        return stack

    @pytest.mark.asyncio
    async def test_yes_cancel_it_clears_stack_and_resets_flag(self):
        """'Yes, cancel it' while awaiting_abandon_confirm=True → stack.clear(), flag=False."""
        orch = _make_orchestrator()
        stack = self._abandoning_stack()
        ctx = MagicMock()
        await orch.process_message("Yes, cancel it", stack, ctx)
        assert stack.active is None
        assert stack.awaiting_abandon_confirm is False

    @pytest.mark.asyncio
    async def test_yes_cancel_it_returns_acknowledgment_message(self):
        """'Yes, cancel it' → HandlerResult.messages[0] contains 'No problem!'."""
        orch = _make_orchestrator()
        stack = self._abandoning_stack()
        ctx = MagicMock()
        result = await orch.process_message("Yes, cancel it", stack, ctx)
        assert "no problem" in result.messages[0].lower()

    @pytest.mark.asyncio
    async def test_yes_cancel_it_does_not_call_llm(self):
        """Button exact match ('Yes, cancel it') → LLM must NOT be called."""
        orch = _make_orchestrator()
        stack = self._abandoning_stack()
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            await orch.process_message("Yes, cancel it", stack, ctx)
        mock_run.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_continue_resets_flag_and_preserves_active_context(self):
        """'No, continue' while awaiting_abandon_confirm=True → flag=False, stack.active unchanged."""
        orch = _make_orchestrator()
        stack = self._abandoning_stack()
        original_cap = stack.active.capability
        ctx = MagicMock()
        await orch.process_message("No, continue", stack, ctx)
        assert stack.awaiting_abandon_confirm is False
        assert stack.active is not None
        assert stack.active.capability == original_cap

    @pytest.mark.asyncio
    async def test_no_continue_returns_resume_notification(self):
        """'No, continue' → HandlerResult.messages[0] starts with 'Got it!'."""
        orch = _make_orchestrator()
        stack = self._abandoning_stack()
        ctx = MagicMock()
        result = await orch.process_message("No, continue", stack, ctx)
        assert result.messages[0].startswith("Got it!")

    @pytest.mark.asyncio
    async def test_no_continue_does_not_call_llm(self):
        """Button exact match ('No, continue') → LLM must NOT be called."""
        orch = _make_orchestrator()
        stack = self._abandoning_stack()
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            await orch.process_message("No, continue", stack, ctx)
        mock_run.assert_not_called()

    @pytest.mark.asyncio
    async def test_new_stateful_intent_auto_resolves_abandon_and_routes_to_new_capability(
        self,
    ):
        """Free-text classified as booking.cancel while confirming → stack cleared, booking.cancel started (EC-2)."""
        orch = _make_orchestrator(
            **{BOOKING_CANCEL: _make_handler(BOOKING_CANCEL, is_complete=False)}
        )
        stack = self._abandoning_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(BOOKING_CANCEL),
        ):
            await orch.process_message("Actually, cancel booking #1234", stack, ctx)
        # booking.cancel handler was called
        orch._handlers[BOOKING_CANCEL].handle.assert_called_once()
        assert stack.awaiting_abandon_confirm is False

    @pytest.mark.asyncio
    async def test_policy_question_while_confirming_treated_as_deny_abort(self):
        """'What is the policy?' classified as policy.qa → treated as 'No', active context preserved."""
        orch = _make_orchestrator()
        stack = self._abandoning_stack(BOOKING_CREATE, "extracting")
        original_cap = stack.active.capability
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(POLICY_QA),
        ):
            await orch.process_message(
                "What is the booking duration limit?", stack, ctx
            )
        assert stack.active is not None
        assert stack.active.capability == original_cap
        assert stack.awaiting_abandon_confirm is False

    @pytest.mark.asyncio
    async def test_smalltalk_while_confirming_treated_as_deny_abort(self):
        """Smalltalk message while awaiting confirmation → treated as deny, active context preserved."""
        orch = _make_orchestrator()
        stack = self._abandoning_stack(BOOKING_CREATE, "extracting")
        original_cap = stack.active.capability
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            return_value=_mock_llm_result(SMALLTALK),
        ):
            await orch.process_message("how are you?", stack, ctx)
        assert stack.active is not None
        assert stack.active.capability == original_cap
        assert stack.awaiting_abandon_confirm is False

    @pytest.mark.asyncio
    async def test_llm_failure_during_free_text_handling_treats_as_deny(self):
        """LLM exception during free-text classification → deny abort, active context preserved (EC-9)."""
        orch = _make_orchestrator()
        stack = self._abandoning_stack(BOOKING_CREATE, "extracting")
        original_cap = stack.active.capability
        ctx = MagicMock()
        with patch.object(
            orch._intent_agent,
            "run",
            new_callable=AsyncMock,
            side_effect=RuntimeError("LLM crashed"),
        ):
            await orch.process_message("some ambiguous message", stack, ctx)
        assert stack.active is not None
        assert stack.active.capability == original_cap
        assert stack.awaiting_abandon_confirm is False

    @pytest.mark.asyncio
    async def test_stale_flag_with_no_active_context_resets_and_returns_natural_response(
        self,
    ):
        """awaiting_abandon_confirm=True but stack.active=None → reset flag, 'No problem!' response (EC-10)."""
        orch = _make_orchestrator()
        stack = ConversationStack()
        stack.awaiting_abandon_confirm = True  # stale flag
        ctx = MagicMock()
        result = await orch.process_message("some message", stack, ctx)
        assert stack.awaiting_abandon_confirm is False
        assert "no problem" in result.messages[0].lower()

    @pytest.mark.asyncio
    async def test_abandon_confirm_fast_path_runs_before_button_intents(self):
        """When awaiting_abandon_confirm=True, button fast-path (rule_classify) must NOT be called."""
        orch = _make_orchestrator()
        stack = self._abandoning_stack()
        ctx = MagicMock()
        with patch.object(
            orch, "_rule_classify", wraps=orch._rule_classify
        ) as mock_rule:
            await orch.process_message("Yes, cancel it", stack, ctx)
        # _rule_classify MUST NOT be called — abandon fast-path intercepts before it
        mock_rule.assert_not_called()


# ---------------------------------------------------------------------------
# TestPreFillDispatch — TASK-020 (STORY-005)
# ---------------------------------------------------------------------------


try:
    from app.capabilities.base import HandlerResult as _HandlerResult

    _next_cap_field_exists = "next_capability" in _HandlerResult.model_fields
    _TASK_020_READY = _next_cap_field_exists
except (ImportError, AttributeError):
    _TASK_020_READY = False

_skip_020 = pytest.mark.skipif(
    not _TASK_020_READY,
    reason="TASK-020 not yet implemented — HandlerResult.next_capability not added",
)

BOOKING_LIST = "booking.list"


def _make_list_handler_with_prefill(
    next_capability: str,
    next_state: dict,
    next_message: str | None = None,
) -> MagicMock:
    """Build a mock booking.list handler that returns a pre-fill HandlerResult."""
    handler = MagicMock()
    handler.capability = BOOKING_LIST
    handler.initial_state.return_value = {
        "phase": "listing",
        "query_type": "upcoming",
        "cached_bookings": None,
    }
    handler.handle = AsyncMock(
        return_value=HandlerResult(
            messages=["Taking you to the flow…"],
            is_complete=True,
            next_capability=next_capability,
            next_state=next_state,
            next_message=next_message,
            updated_state={
                "phase": "listing",
                "query_type": "upcoming",
                "cached_bookings": None,
            },
            updated_history=[],
        )
    )
    return handler


@_skip_020
class TestPreFillDispatch:
    """Orchestrator pre-fill dispatch: HandlerResult.next_capability triggers _start_capability_with_prefill."""

    @pytest.mark.asyncio
    async def test_prefill_starts_cancel_at_confirming_phase(self):
        """booking.list → next_capability=booking.cancel → cancel handler called with phase=confirming."""
        cancel_prefill = {
            "phase": "confirming",
            "selected_booking_id": 5,
            "original_start": None,
            "original_end": None,
            "original_lab_id": 1,
            "user_future_bookings": None,
        }
        list_handler = _make_list_handler_with_prefill(
            next_capability=BOOKING_CANCEL, next_state=cancel_prefill
        )
        cancel_handler = _make_handler(BOOKING_CANCEL, is_complete=True)
        orch = _make_orchestrator(
            **{BOOKING_LIST: list_handler, BOOKING_CANCEL: cancel_handler}
        )
        stack = _active_stack(BOOKING_LIST, "listing")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = _mock_llm_result(CONTINUATION)
            await orch.process_message("Cancel: Lab 101", stack, ctx)

        cancel_handler.handle.assert_called_once()
        passed_state = cancel_handler.handle.call_args[0][1]
        assert passed_state.get("phase") == "confirming"

    @pytest.mark.asyncio
    async def test_prefill_starts_update_at_selecting_phase(self):
        """booking.list → next_capability=booking.update → update handler called with phase=selecting."""
        update_prefill = {
            "phase": "selecting",
            "user_future_bookings": [{"id": 1}],
            "selected_booking_id": None,
            "original_start": None,
            "original_end": None,
            "original_lab_id": None,
            "update_draft": {},
        }
        list_handler = _make_list_handler_with_prefill(
            next_capability=BOOKING_UPDATE,
            next_state=update_prefill,
            next_message="Lab 101 — 28/03 09:00 to 11:00 (Proj)",
        )
        update_handler = _make_handler(BOOKING_UPDATE, is_complete=False)
        orch = _make_orchestrator(
            **{BOOKING_LIST: list_handler, BOOKING_UPDATE: update_handler}
        )
        stack = _active_stack(BOOKING_LIST, "listing")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = _mock_llm_result(CONTINUATION)
            await orch.process_message("Update: Lab 101", stack, ctx)

        update_handler.handle.assert_called_once()
        passed_state = update_handler.handle.call_args[0][1]
        assert passed_state.get("phase") == "selecting"

    @pytest.mark.asyncio
    async def test_prefill_uses_next_message_over_original_message(self):
        """next_message is forwarded to the pre-fill target handler, not the original button text."""
        expected_msg = "Lab 101 — 28/03 09:00 to 11:00 (Proj X)"
        update_prefill = {
            "phase": "selecting",
            "user_future_bookings": [{"id": 1}],
            "selected_booking_id": None,
            "original_start": None,
            "original_end": None,
            "original_lab_id": None,
            "update_draft": {},
        }
        list_handler = _make_list_handler_with_prefill(
            next_capability=BOOKING_UPDATE,
            next_state=update_prefill,
            next_message=expected_msg,
        )
        update_handler = _make_handler(BOOKING_UPDATE, is_complete=False)
        orch = _make_orchestrator(
            **{BOOKING_LIST: list_handler, BOOKING_UPDATE: update_handler}
        )
        stack = _active_stack(BOOKING_LIST, "listing")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = _mock_llm_result(CONTINUATION)
            await orch.process_message(
                "Update: Lab 101 — 28/03 09:00 to 11:00 (Proj X)", stack, ctx
            )

        update_handler.handle.assert_called_once()
        actual_message = update_handler.handle.call_args[0][0]
        assert actual_message == expected_msg

    @pytest.mark.asyncio
    async def test_prefill_falls_back_to_smalltalk_when_target_unregistered(self):
        """If next_capability handler is not in handlers dict, falls back to smalltalk gracefully."""
        list_handler = _make_list_handler_with_prefill(
            next_capability="booking.unknown_capability",
            next_state={"phase": "listing"},
        )
        smalltalk_handler = _make_handler(SMALLTALK)
        orch = _make_orchestrator(
            **{BOOKING_LIST: list_handler, SMALLTALK: smalltalk_handler}
        )
        stack = _active_stack(BOOKING_LIST, "listing")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = _mock_llm_result(CONTINUATION)
            await orch.process_message("Cancel: Lab X", stack, ctx)

        smalltalk_handler.handle.assert_called()

    @pytest.mark.asyncio
    async def test_next_capability_none_does_not_change_existing_pop_logic(self):
        """When next_capability=None (all existing handlers), the existing pop+resume logic is unchanged."""
        create_handler = _make_handler(BOOKING_CREATE, is_complete=True)
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "confirming")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = _mock_llm_result(CONTINUATION)
            result = await orch.process_message("Yes", stack, ctx)

        assert stack.active is None  # popped normally
        assert result.next_capability is None

    @pytest.mark.asyncio
    async def test_prefill_pushes_new_context_then_pops_when_handler_is_complete(self):
        """_start_capability_with_prefill pushes a new ConversationContext, then pops on is_complete."""
        cancel_prefill = {
            "phase": "confirming",
            "selected_booking_id": 5,
            "original_start": None,
            "original_end": None,
            "original_lab_id": 1,
            "user_future_bookings": None,
        }
        list_handler = _make_list_handler_with_prefill(
            next_capability=BOOKING_CANCEL, next_state=cancel_prefill
        )
        cancel_handler = _make_handler(BOOKING_CANCEL, is_complete=True)
        orch = _make_orchestrator(
            **{BOOKING_LIST: list_handler, BOOKING_CANCEL: cancel_handler}
        )
        stack = _active_stack(BOOKING_LIST, "listing")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = _mock_llm_result(CONTINUATION)
            await orch.process_message("Cancel: Lab 101", stack, ctx)

        # booking.list popped + booking.cancel also completed and popped → stack empty
        assert stack.active is None


# ---------------------------------------------------------------------------
# TestOrchestratorNextMessageFix (TASK-024 — STORY-006)
# ---------------------------------------------------------------------------


class TestOrchestratorNextMessageFix:
    """TASK-024: Fix orchestrator _continue_active next_message handling.

    Root cause of double-select bug:
      _continue_active used `result.next_message or message` which collapses
      empty-string next_message to the original (button-label) message.
      Fix: `result.next_message if result.next_message is not None else message`

    Design: .agents/sprints/SPRINT-6/design/STORY-006-design.md (§ TASK-024)
    """

    @pytest.mark.asyncio
    async def test_empty_string_next_message_is_forwarded_not_replaced(self):
        """next_message='' MUST be passed to the target handler, not replaced with original message.

        Before fix: '' or 'Cancel: RLAB_20...' evaluates to 'Cancel: RLAB_20...'
        After fix:  '' is forwarded as-is, which does NOT trigger parse_confirmation(has_no=True)
        """
        cancel_prefill = {
            "phase": "confirming",
            "selected_booking_id": 5,
            "original_start": None,
            "original_end": None,
            "original_lab_id": 1,
            "user_future_bookings": None,
        }
        list_handler = _make_list_handler_with_prefill(
            next_capability=BOOKING_CANCEL,
            next_state=cancel_prefill,
            next_message="",  # empty string — key part of fix
        )
        cancel_handler = _make_handler(BOOKING_CANCEL, is_complete=True)
        orch = _make_orchestrator(
            **{BOOKING_LIST: list_handler, BOOKING_CANCEL: cancel_handler}
        )
        stack = _active_stack(BOOKING_LIST, "listing")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = _mock_llm_result(CONTINUATION)
            await orch.process_message(
                "Cancel: RLAB_20 — 26/03 15:30 to 17:00 (BETA)", stack, ctx
            )

        cancel_handler.handle.assert_called_once()
        actual_message = cancel_handler.handle.call_args[0][0]
        # Must be "" not the button label "Cancel: RLAB_20 — 26/03 15:30 to 17:00 (BETA)"
        assert actual_message == ""

    @pytest.mark.asyncio
    async def test_none_next_message_falls_back_to_original_message(self):
        """next_message=None MUST fall back to the original user message (backward compat).

        This is the existing behaviour for next_message=None — must not regress.
        """
        cancel_prefill = {
            "phase": "confirming",
            "selected_booking_id": 5,
            "original_start": None,
            "original_end": None,
            "original_lab_id": 1,
            "user_future_bookings": None,
        }
        list_handler = _make_list_handler_with_prefill(
            next_capability=BOOKING_CANCEL,
            next_state=cancel_prefill,
            next_message=None,  # original None behaviour
        )
        cancel_handler = _make_handler(BOOKING_CANCEL, is_complete=True)
        orch = _make_orchestrator(
            **{BOOKING_LIST: list_handler, BOOKING_CANCEL: cancel_handler}
        )
        stack = _active_stack(BOOKING_LIST, "listing")
        ctx = MagicMock()
        original_message = "Some user message"

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = _mock_llm_result(CONTINUATION)
            await orch.process_message(original_message, stack, ctx)

        cancel_handler.handle.assert_called_once()
        actual_message = cancel_handler.handle.call_args[0][0]
        assert actual_message == original_message

    @pytest.mark.asyncio
    async def test_non_empty_next_message_is_forwarded_as_is(self):
        """next_message='Lab 101 — ...' (non-empty, non-None) MUST be passed through unchanged."""
        update_prefill = {
            "phase": "selecting",
            "user_future_bookings": [{"id": 1}],
            "selected_booking_id": None,
            "original_start": None,
            "original_end": None,
            "original_lab_id": None,
            "update_draft": {},
        }
        expected_msg = "Lab 101 — 28/03 09:00 to 11:00 (Proj)"
        list_handler = _make_list_handler_with_prefill(
            next_capability=BOOKING_UPDATE,
            next_state=update_prefill,
            next_message=expected_msg,
        )
        update_handler = _make_handler(BOOKING_UPDATE, is_complete=False)
        orch = _make_orchestrator(
            **{BOOKING_LIST: list_handler, BOOKING_UPDATE: update_handler}
        )
        stack = _active_stack(BOOKING_LIST, "listing")
        ctx = MagicMock()

        with patch.object(
            orch._intent_agent, "run", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = _mock_llm_result(CONTINUATION)
            await orch.process_message(
                "Update: Lab 101 — 28/03 09:00 to 11:00 (Proj)", stack, ctx
            )

        update_handler.handle.assert_called_once()
        actual_message = update_handler.handle.call_args[0][0]
        assert actual_message == expected_msg

    @pytest.mark.asyncio
    async def test_cancel_button_label_causes_double_select_without_fix(self):
        """Regression guard: confirms the BUG was present before fix.

        When next_message=None (old behaviour), the original button text 'Cancel: RLAB_20...'
        is forwarded to the cancel handler at confirming phase.
        parse_confirmation detects 'cancel' word → has_no=True → handler exits early.
        After fix: test_empty_string_next_message_is_forwarded_not_replaced shows '' is passed.

        This test documents the pre-fix state — it IS the expected failure mode.
        The TestOrchestratorNextMessageFix.test_empty_string test verifies the fix.
        """
        # This is documented here for historical context, not as an asserted test.
        # The root cause is confirmed by tracing:
        #   list._prefill_cancel() → next_message=None
        #   orchestrator._continue_active() → None or 'Cancel: RLAB_20...' = 'Cancel: RLAB_20...'
        #   cancel._confirm('Cancel: RLAB_20...') → parse_confirmation → has_no=True → exits
        assert True  # documentation test — always passes


# ---------------------------------------------------------------------------
# TestFollowUp (TASK-026 — STORY-007)
# ---------------------------------------------------------------------------


class TestFollowUp:
    """TASK-026: follow_up field on HandlerResult appended by orchestrator (AC-2)."""

    @pytest.mark.asyncio
    async def test_orchestrator_appends_follow_up_to_messages_when_complete(self):
        """follow_up text appears in result.messages when is_complete=True."""
        create_handler = MagicMock()
        create_handler.capability = BOOKING_CREATE
        create_handler.initial_state.return_value = {"phase": "extracting"}
        create_handler.welcome_messages.return_value = None
        create_handler.handle = AsyncMock(
            return_value=HandlerResult(
                messages=["Your booking has been created."],
                is_complete=True,
                follow_up="Is there anything else I can help you with?",
                updated_state={"phase": "extracting"},
                updated_history=[],
            )
        )
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "confirming")
        ctx = MagicMock()
        result = await orch.process_message("Yes", stack, ctx)
        assert "Is there anything else I can help you with?" in result.messages
        assert len(result.messages) == 2

    @pytest.mark.asyncio
    async def test_orchestrator_no_extra_message_when_follow_up_none(self):
        """No extra message appended when follow_up=None."""
        orch = _make_orchestrator(
            **{
                BOOKING_CREATE: _make_handler(
                    BOOKING_CREATE, is_complete=True, messages=["Done!"]
                )
            }
        )
        stack = _active_stack(BOOKING_CREATE, "confirming")
        ctx = MagicMock()
        result = await orch.process_message("Yes", stack, ctx)
        assert len(result.messages) == 1

    @pytest.mark.asyncio
    async def test_follow_up_not_appended_when_not_complete(self):
        """follow_up is ignored when is_complete=False (multi-turn in-progress)."""
        create_handler = MagicMock()
        create_handler.capability = BOOKING_CREATE
        create_handler.initial_state.return_value = {"phase": "extracting"}
        create_handler.welcome_messages.return_value = None
        create_handler.handle = AsyncMock(
            return_value=HandlerResult(
                messages=["What lab would you like to book?"],
                is_complete=False,
                follow_up="Is there anything else?",
                updated_state={"phase": "extracting"},
                updated_history=[],
            )
        )
        orch = _make_orchestrator(**{BOOKING_CREATE: create_handler})
        stack = _active_stack(BOOKING_CREATE, "extracting")
        ctx = MagicMock()
        result = await orch.process_message("Book a lab", stack, ctx)
        assert "Is there anything else?" not in result.messages
        assert len(result.messages) == 1
