"""Tests for PolicyQAHandler — TASK-025 (STORY-007) emission audit.

Covers: REQ-007 FR-007-01 — emit before LLM call.
Design: .agents/sprints/SPRINT-7/design/TASK-025-design.md
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

try:
    from app.capabilities.policy.handler import PolicyQAHandler

    _TASK_025_READY = True
except ImportError:
    PolicyQAHandler = None  # type: ignore[assignment,misc]
    _TASK_025_READY = False

pytestmark = pytest.mark.skipif(
    not _TASK_025_READY,
    reason="TASK-025 not yet implemented",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_ctx() -> MagicMock:
    ctx = MagicMock()
    ctx.emitter = MagicMock()
    ctx.emitter.emit = AsyncMock()
    return ctx


def _make_agent_result(text: str = "Policy answer") -> MagicMock:
    result = MagicMock()
    result.output = text
    result.new_messages.return_value = []
    return result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPolicyHandlerEmission:
    """TASK-025: policy/handler.py must emit before calling LLM agent."""

    @pytest.mark.asyncio
    async def test_handle_emits_status_before_agent_run(self):
        """ctx.emitter.emit is called before agent.run completes."""
        from pydantic_ai.models.test import TestModel

        handler = PolicyQAHandler(model=TestModel())
        ctx = _make_ctx()

        # Track call order: emit should be called before the agent responds
        emit_called_at: list[int] = []
        run_called_at: list[int] = []
        counter = [0]

        async def track_emit(*args, **kwargs):
            counter[0] += 1
            emit_called_at.append(counter[0])

        async def track_run(*args, **kwargs):
            counter[0] += 1
            run_called_at.append(counter[0])
            return _make_agent_result()

        ctx.emitter.emit = AsyncMock(side_effect=track_emit)
        handler._agent.run = AsyncMock(side_effect=track_run)

        await handler.handle("What are the rules?", {}, [], ctx)

        assert emit_called_at, "emitter.emit was never called"
        assert run_called_at, "agent.run was never called"
        assert emit_called_at[0] < run_called_at[0], (
            "emit must be called BEFORE agent.run"
        )

    @pytest.mark.asyncio
    async def test_handle_emit_status_contains_policy_keyword(self):
        """Emitted status text references 'policy' or 'information'."""
        from pydantic_ai.models.test import TestModel

        handler = PolicyQAHandler(model=TestModel())
        ctx = _make_ctx()
        handler._agent.run = AsyncMock(return_value=_make_agent_result())

        await handler.handle("Can I extend my booking?", {}, [], ctx)

        ctx.emitter.emit.assert_called_once()
        status_arg = ctx.emitter.emit.call_args.args[0]
        assert any(
            kw in status_arg.lower() for kw in ("policy", "information", "looking")
        ), f"Emit status '{status_arg}' lacks expected keyword"

    @pytest.mark.asyncio
    async def test_handle_emit_called_exactly_once(self):
        """Exactly one emit call per handle invocation — not zero, not two."""
        from pydantic_ai.models.test import TestModel

        handler = PolicyQAHandler(model=TestModel())
        ctx = _make_ctx()
        handler._agent.run = AsyncMock(return_value=_make_agent_result("Answer."))

        await handler.handle("What is the booking limit?", {}, [], ctx)

        assert ctx.emitter.emit.call_count == 1
