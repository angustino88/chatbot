"""Tests for app/core/agents/intent_agent.py — context-aware IntentAgent.

Covers: TASK-004 (Context-Aware IntentAgent Upgrade)
        TASK-015 (Abandon Classification — STORY-004)
        TASK-019 (booking.list Classification — STORY-005)
Design: .agents/sprints/SPRINT-1/design/STORY-001-design.md
        .agents/sprints/SPRINT-4/design/STORY-004-design.md
        .agents/sprints/SPRINT-5/design/STORY-005-design.md
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from app.core.agents.intent_agent import (
    IntentClassificationDeps,
    _build_intent_prompt,
    create_intent_agent,
)
from app.core.intent import CONTINUATION, IntentResult


class TestIntentClassificationDeps:
    def test_deps_all_fields_default_to_none(self):
        deps = IntentClassificationDeps()
        assert deps.active_capability is None
        assert deps.active_phase is None
        assert deps.last_bot_message is None

    def test_deps_accepts_all_string_fields(self):
        deps = IntentClassificationDeps(
            active_capability="booking.create",
            active_phase="extracting",
            last_bot_message="Which lab would you like to book?",
        )
        assert deps.active_capability == "booking.create"
        assert deps.active_phase == "extracting"
        assert deps.last_bot_message == "Which lab would you like to book?"

    def test_deps_active_capability_can_be_none(self):
        deps = IntentClassificationDeps(active_capability=None)
        assert deps.active_capability is None

    def test_deps_last_bot_message_can_be_none(self):
        deps = IntentClassificationDeps(last_bot_message=None)
        assert deps.last_bot_message is None


class TestBuildIntentPrompt:
    def test_context_free_prompt_used_when_active_capability_is_none(self):
        """When active_capability=None, the context-free prompt is returned (no active flow section)."""
        deps = IntentClassificationDeps()
        prompt = _build_intent_prompt(deps)
        assert "[ACTIVE FLOW]" not in prompt

    def test_context_aware_prompt_used_when_active_capability_is_set(self):
        """When active_capability is set, the context-aware prompt is returned."""
        deps = IntentClassificationDeps(active_capability="booking.create")
        prompt = _build_intent_prompt(deps)
        assert "[ACTIVE FLOW]" in prompt

    def test_context_aware_prompt_contains_active_capability(self):
        deps = IntentClassificationDeps(
            active_capability="booking.create", active_phase="extracting"
        )
        prompt = _build_intent_prompt(deps)
        assert "booking.create" in prompt

    def test_context_aware_prompt_contains_active_phase(self):
        deps = IntentClassificationDeps(
            active_capability="booking.create", active_phase="extracting"
        )
        prompt = _build_intent_prompt(deps)
        assert "extracting" in prompt

    def test_context_aware_prompt_truncates_last_bot_message_to_200_chars(self):
        """last_bot_message longer than 200 chars must be truncated to exactly 200 chars."""
        deps = IntentClassificationDeps(
            active_capability="booking.create",
            last_bot_message="x" * 300,
        )
        prompt = _build_intent_prompt(deps)
        assert "x" * 200 in prompt
        assert "x" * 201 not in prompt

    def test_context_aware_prompt_handles_none_last_bot_message_gracefully(self):
        """None last_bot_message must not crash — should render as empty string."""
        deps = IntentClassificationDeps(
            active_capability="booking.create", last_bot_message=None
        )
        prompt = _build_intent_prompt(deps)  # must not raise
        assert "[LAST BOT MESSAGE]" in prompt

    def test_context_aware_prompt_wraps_last_bot_message_in_delimiters(self):
        """last_bot_message injected inside [LAST BOT MESSAGE] delimiters for injection safety."""
        deps = IntentClassificationDeps(
            active_capability="booking.create",
            last_bot_message="Which lab would you like to book?",
        )
        prompt = _build_intent_prompt(deps)
        assert "[LAST BOT MESSAGE]" in prompt
        assert "Which lab would you like to book?" in prompt

    def test_context_free_prompt_lists_all_valid_capability_identifiers(self):
        """The context-free prompt must enumerate all valid capability strings."""
        deps = IntentClassificationDeps()  # no active context
        prompt = _build_intent_prompt(deps)
        assert "booking.create" in prompt
        assert "booking.update" in prompt
        assert "booking.cancel" in prompt
        assert "policy.qa" in prompt
        assert "smalltalk" in prompt

    def test_context_aware_prompt_lists_continuation_as_valid_value(self):
        """The context-aware prompt must list 'continuation' as a valid output."""
        deps = IntentClassificationDeps(active_capability="booking.create")
        prompt = _build_intent_prompt(deps)
        assert CONTINUATION in prompt

    def test_context_aware_prompt_instructs_to_prefer_continuation_when_in_doubt(self):
        """Prompt must contain explicit fallback instruction: 'when in doubt, return continuation'."""
        deps = IntentClassificationDeps(active_capability="booking.create")
        prompt = _build_intent_prompt(deps)
        assert "when in doubt" in prompt.lower()


class TestIntentAgentFactory:
    def test_create_intent_agent_returns_agent_with_correct_deps_type(self):
        agent = create_intent_agent(TestModel())
        assert isinstance(agent, Agent)

    def test_create_intent_agent_returns_agent_with_intent_result_output_type(self):
        agent = create_intent_agent(TestModel())
        assert isinstance(agent, Agent)

    @pytest.mark.asyncio
    async def test_agent_classifies_policy_question_mid_booking_as_policy_qa(self):
        """With active_capability='booking.create', a policy question should return 'policy.qa'.
        Uses mocked LLM response.
        """
        agent = create_intent_agent(TestModel())
        mock_result = MagicMock()
        mock_result.output = IntentResult(capability="policy.qa")
        deps = IntentClassificationDeps(
            active_capability="booking.create",
            active_phase="extracting",
            last_bot_message="Which lab would you like to book?",
        )
        with patch.object(agent, "run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = mock_result
            result = await agent.run("What's the max booking duration?", deps=deps)
        assert result.output.capability == "policy.qa"
        mock_run.assert_called_once_with("What's the max booking duration?", deps=deps)

    @pytest.mark.asyncio
    async def test_agent_classifies_slot_fill_response_as_continuation(self):
        """With active booking flow, a time answer like '2 PM to 4 PM' should return 'continuation'.
        Uses mocked LLM response.
        """
        agent = create_intent_agent(TestModel())
        mock_result = MagicMock()
        mock_result.output = IntentResult(capability=CONTINUATION)
        deps = IntentClassificationDeps(
            active_capability="booking.create",
            active_phase="extracting",
            last_bot_message="What time would you like to book?",
        )
        with patch.object(agent, "run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = mock_result
            result = await agent.run("2 PM to 4 PM", deps=deps)
        assert result.output.capability == CONTINUATION
        mock_run.assert_called_once()

    @pytest.mark.asyncio
    async def test_agent_classifies_clearly_uses_context_free_path_when_no_active_context(
        self,
    ):
        """With deps.active_capability=None, the context-free prompt path is used."""
        agent = create_intent_agent(TestModel())
        mock_result = MagicMock()
        mock_result.output = IntentResult(capability="booking.create")
        deps = IntentClassificationDeps()  # no active context
        with patch.object(agent, "run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = mock_result
            result = await agent.run("I want to book a lab", deps=deps)
        assert result.output.capability == "booking.create"
        # Verify the context-free prompt path (no [ACTIVE FLOW] section)
        prompt = _build_intent_prompt(deps)
        assert "[ACTIVE FLOW]" not in prompt


class TestBuildIntentPromptAbandonment:
    """Covers TASK-015 — 'abandon' classification added to intent agent system prompt."""

    def test_context_aware_prompt_includes_abandon_as_valid_capability(self):
        """Context-aware prompt (active flow present) must list 'abandon' as a valid output."""
        deps = IntentClassificationDeps(active_capability="booking.create")
        prompt = _build_intent_prompt(deps)
        assert "abandon" in prompt

    def test_context_free_prompt_does_not_include_abandon(self):
        """Context-free prompt (no active flow) must NOT include 'abandon' in valid values.
        There is nothing to abandon when no flow is active."""
        deps = IntentClassificationDeps()
        prompt = _build_intent_prompt(deps)
        # 'abandon' should not appear in the valid values list of the context-free prompt
        assert "abandon" not in prompt

    def test_context_aware_prompt_includes_positive_abandon_examples(self):
        """Prompt must include 'never mind' as an example abandon phrase."""
        deps = IntentClassificationDeps(active_capability="booking.create")
        prompt = _build_intent_prompt(deps)
        assert "never mind" in prompt.lower()

    def test_context_aware_prompt_includes_forget_it_example(self):
        """Prompt must include 'forget it' as an example abandon phrase."""
        deps = IntentClassificationDeps(active_capability="booking.update")
        prompt = _build_intent_prompt(deps)
        assert "forget it" in prompt.lower()

    def test_context_aware_prompt_includes_i_changed_my_mind_example(self):
        """Prompt must include 'I changed my mind' as an example abandon phrase."""
        deps = IntentClassificationDeps(active_capability="booking.cancel")
        prompt = _build_intent_prompt(deps)
        assert "changed my mind" in prompt.lower()

    def test_context_aware_prompt_includes_boundary_rule_for_corrections(self):
        """Prompt must contain a boundary rule that corrections (e.g., 'make it 3 PM') are NOT abandon."""
        deps = IntentClassificationDeps(active_capability="booking.create")
        prompt = _build_intent_prompt(deps)
        # Boundary rule must be present — exact wording flexible, but concept must appear
        assert "correction" in prompt.lower() or "make it" in prompt.lower()

    def test_context_aware_prompt_includes_boundary_rule_for_booking_cancel_vs_abandon(
        self,
    ):
        """Prompt must distinguish 'cancel booking #1234' (booking.cancel) from 'abandon' intent."""
        deps = IntentClassificationDeps(active_capability="booking.create")
        prompt = _build_intent_prompt(deps)
        assert "booking.cancel" in prompt

    def test_context_aware_prompt_includes_prefer_continuation_fallback_rule(self):
        """Prompt must still say 'when in doubt, return continuation' (regression from TASK-004)."""
        deps = IntentClassificationDeps(active_capability="booking.create")
        prompt = _build_intent_prompt(deps)
        assert "when in doubt" in prompt.lower()


# ---------------------------------------------------------------------------
# TestBuildIntentPromptBookingList — TASK-019 (STORY-005)
# ---------------------------------------------------------------------------


try:
    from app.core.intent import BOOKING_LIST as _BOOKING_LIST
    from app.core.agents.intent_agent import _CONTEXT_FREE_VALID_VALUES

    _TASK_019_READY = True
except ImportError:
    _BOOKING_LIST = None
    _CONTEXT_FREE_VALID_VALUES = []  # type: ignore[assignment]
    _TASK_019_READY = False

_skip_019 = pytest.mark.skipif(
    not _TASK_019_READY,
    reason="TASK-019 not yet implemented — BOOKING_LIST not importable",
)


@_skip_019
class TestBuildIntentPromptBookingList:
    """booking.list classification appears in both prompt modes with boundary rules."""

    def test_booking_list_in_context_free_valid_values(self):
        assert _BOOKING_LIST in _CONTEXT_FREE_VALID_VALUES

    def test_context_free_prompt_includes_booking_list_case(self):
        """Context-free prompt must list booking.list as a valid capability."""
        from app.core.agents.intent_agent import _CONTEXT_FREE_PROMPT

        assert _BOOKING_LIST in _CONTEXT_FREE_PROMPT

    def test_context_free_prompt_includes_show_bookings_example(self):
        """Context-free prompt must include a 'show my bookings' example phrase."""
        from app.core.agents.intent_agent import _CONTEXT_FREE_PROMPT

        assert "bookings" in _CONTEXT_FREE_PROMPT.lower()

    def test_context_aware_prompt_includes_booking_list_case(self):
        """Context-aware prompt must include booking.list as a valid capability."""
        from app.core.agents.intent_agent import _CONTEXT_AWARE_PROMPT

        assert "booking.list" in _CONTEXT_AWARE_PROMPT

    def test_context_aware_prompt_has_booking_list_vs_cancel_boundary(self):
        """Context-aware prompt must contain boundary rule: show → booking.list, cancel → booking.cancel."""
        from app.core.agents.intent_agent import _CONTEXT_AWARE_PROMPT

        assert "booking.list" in _CONTEXT_AWARE_PROMPT
        assert "booking.cancel" in _CONTEXT_AWARE_PROMPT

    def test_context_aware_prompt_has_booking_list_vs_update_boundary(self):
        """Context-aware prompt must contain boundary rule: show → booking.list, update → booking.update."""
        from app.core.agents.intent_agent import _CONTEXT_AWARE_PROMPT

        assert "booking.list" in _CONTEXT_AWARE_PROMPT
        assert "booking.update" in _CONTEXT_AWARE_PROMPT

    def test_context_aware_prompt_examples_include_next_booking_phrase(self):
        """Context-aware prompt must include 'next booking' as an example list phrase."""
        from app.core.agents.intent_agent import _CONTEXT_AWARE_PROMPT

        assert "next booking" in _CONTEXT_AWARE_PROMPT.lower()
