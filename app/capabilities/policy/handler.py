"""PolicyQAHandler — conversational handler for answering lab policy questions.

Stateless: each message is answered independently using the policy agent.
Never marks is_complete=True so the user can keep asking follow-up questions.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic_ai.messages import ModelMessagesTypeAdapter

from app.utils.llm_metrics import run_measured
from app.capabilities.base import HandlerContext, HandlerResult
from app.capabilities.policy.agents.policy_agent import create_policy_agent

logger = logging.getLogger(__name__)


class PolicyQAHandler:
    """Answers questions about lab booking policies using a RAG-style agent."""

    capability = "policy.qa"

    def __init__(self, model) -> None:
        self._agent = create_policy_agent(model)

    # ------------------------------------------------------------------
    # CapabilityHandler protocol
    # ------------------------------------------------------------------

    def initial_state(self) -> dict[str, Any]:
        return {}

    def welcome_messages(self) -> list[str] | None:
        return ["Sure! Ask me anything about lab booking policies."]

    async def handle(
        self,
        message: str,
        state: dict[str, Any],
        history: list[dict[str, Any]],
        ctx: HandlerContext,
    ) -> HandlerResult:
        await ctx.emitter.emit(
            "Looking up policy information\u2026", node="policy_lookup"
        )
        h = ModelMessagesTypeAdapter.validate_python(history)
        result = await run_measured(self._agent, "policy.qa", message, message_history=h, deps=None)
        updated_h = h + result.new_messages()
        return HandlerResult(
            messages=[result.output],
            is_complete=False,
            updated_state={},
            updated_history=ModelMessagesTypeAdapter.dump_python(
                updated_h, mode="json"
            ),
        )