"""Tests for SmallTalkHandler — TASK-013 (STORY-003)

Replaces the SPRINT-2 test file which tested static bulletin text that
STORY-003 intentionally removes.  Tests now mock the Pydantic AI agent
and verify LLM-integration behaviour, timeout/fallback paths, and
structural contracts.

Design: .agents/sprints/SPRINT-3/design/STORY-003-design.md
Requirements: REQ-003 FR-1, FR-3, FR-4, FR-5, FR-6
"""

from __future__ import annotations

import asyncio
import pytest
from pydantic_ai.models.test import TestModel
from unittest.mock import AsyncMock, MagicMock, patch

from app.capabilities.smalltalk.agents.smalltalk_agent import SmallTalkOutput
from app.capabilities.smalltalk.handler import FALLBACK_MESSAGE, SmallTalkHandler


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_model() -> TestModel:
    """Pydantic AI TestModel — allows agent construction without real API keys."""
    return TestModel()


@pytest.fixture
def handler(mock_model) -> SmallTalkHandler:
    """SmallTalkHandler with TestModel — agent.run() is patched per test."""
    return SmallTalkHandler(mock_model)


@pytest.fixture
def ctx() -> MagicMock:
    return MagicMock()


@pytest.fixture
def successful_agent_run() -> AsyncMock:
    """Mock agent.run() that returns a successful SmallTalkOutput."""
    mock_result = MagicMock()
    mock_result.output = SmallTalkOutput(reply="Happy to help with your bookings!")
    return AsyncMock(return_value=mock_result)


# ---------------------------------------------------------------------------
# TestSmallTalkHandlerStructural
# ---------------------------------------------------------------------------


class TestSmallTalkHandlerStructural:
    """Structural contract tests — is_complete, choices, state shape.

    These tests verify the CapabilityHandler protocol conformance and are
    independent of whether the reply is LLM-generated or a fallback.
    """

    @pytest.mark.asyncio
    async def test_should_return_is_complete_true_on_success(
        self, handler, ctx, successful_agent_run
    ):
        """SmallTalk always completes in one turn — orchestrator pops context."""
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = successful_agent_run
            result = await handler.handle("Hi", {}, [], ctx)
        assert result.is_complete is True

    @pytest.mark.asyncio
    async def test_should_return_choices_none_on_success(
        self, handler, ctx, successful_agent_run
    ):
        """ADR-007: no forced choices after any SmallTalk response."""
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = successful_agent_run
            result = await handler.handle("Hi", {}, [], ctx)
        assert result.choices is None

    @pytest.mark.asyncio
    async def test_should_return_empty_updated_state(
        self, handler, ctx, successful_agent_run
    ):
        """SmallTalk is stateless — updated_state must always be empty dict."""
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = successful_agent_run
            result = await handler.handle("Hi", {}, [], ctx)
        assert result.updated_state == {}

    @pytest.mark.asyncio
    async def test_should_return_exactly_one_message(
        self, handler, ctx, successful_agent_run
    ):
        """SmallTalk returns single-message response — no multi-bubble output."""
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = successful_agent_run
            result = await handler.handle("Hi", {}, [], ctx)
        assert len(result.messages) == 1

    @pytest.mark.asyncio
    async def test_should_preserve_history_unchanged(
        self, handler, ctx, successful_agent_run
    ):
        """FR-6 / EC-6: LLM history must not be persisted; return input history as-is."""
        history = [{"role": "user", "content": "previous message"}]
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = successful_agent_run
            result = await handler.handle("Thanks!", {}, history, ctx)
        assert result.updated_history == history


# ---------------------------------------------------------------------------
# TestSmallTalkHandlerAgent
# ---------------------------------------------------------------------------


class TestSmallTalkHandlerAgent:
    """Tests for LLM agent integration — new in TASK-013 (STORY-003)."""

    @pytest.mark.asyncio
    async def test_should_call_agent_and_return_llm_reply(
        self, handler, ctx, successful_agent_run
    ):
        """FR-1: handler must invoke SmallTalk agent and return its reply."""
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = successful_agent_run
            result = await handler.handle("You're amazing!", {}, [], ctx)
        assert result.messages[0] == "Happy to help with your bookings!"

    @pytest.mark.asyncio
    async def test_should_return_fallback_on_llm_timeout(self, handler, ctx):
        """EC-2: timeout must not raise — return FALLBACK_MESSAGE instead."""
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = AsyncMock(side_effect=asyncio.TimeoutError)
            result = await handler.handle("Hi", {}, [], ctx)
        assert result.messages[0] == FALLBACK_MESSAGE
        assert result.is_complete is True

    @pytest.mark.asyncio
    async def test_should_return_fallback_on_llm_exception(self, handler, ctx):
        """EC-4: any LLM exception must not propagate — return FALLBACK_MESSAGE."""
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = AsyncMock(side_effect=Exception("network error"))
            result = await handler.handle("Hi", {}, [], ctx)
        assert result.messages[0] == FALLBACK_MESSAGE

    @pytest.mark.asyncio
    async def test_should_return_is_complete_true_on_fallback(self, handler, ctx):
        """EC-2: fallback response must still mark handler as complete."""
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = AsyncMock(side_effect=asyncio.TimeoutError)
            result = await handler.handle("Hi", {}, [], ctx)
        assert result.is_complete is True

    @pytest.mark.asyncio
    async def test_should_not_persist_llm_history_in_updated_history(
        self, handler, ctx, successful_agent_run
    ):
        """FR-6: SmallTalk LLM exchange must NOT be added to updated_history."""
        input_history = [{"kind": "request", "messages": []}]
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = successful_agent_run
            result = await handler.handle("Thanks!", {}, input_history, ctx)
        assert result.updated_history == input_history

    @pytest.mark.asyncio
    async def test_should_truncate_long_message_before_agent_call(
        self, handler, ctx, successful_agent_run
    ):
        """EC-10: messages longer than 2000 chars must be truncated before agent call."""
        long_message = "x" * 2500
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = successful_agent_run
            await handler.handle(long_message, {}, [], ctx)
        call_args = mock_agent.run.call_args
        passed_message = (
            call_args[0][0] if call_args[0] else call_args[1].get("message", "")
        )
        assert len(passed_message) == 2000

    @pytest.mark.asyncio
    async def test_should_return_choices_none_on_fallback(self, handler, ctx):
        """ADR-007: choices must be None even on fallback path."""
        with patch.object(handler, "_agent") as mock_agent:
            mock_agent.run = AsyncMock(side_effect=Exception("error"))
            result = await handler.handle("Hi", {}, [], ctx)
        assert result.choices is None
