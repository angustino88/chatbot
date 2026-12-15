"""SmallTalkHandler — handles greetings, help requests, and off-topic messages.

Stateless and immediately complete: calls the SmallTalk LLM agent to generate
a warm, personality-driven reply. Falls back to a static message on timeout
or any LLM error so the orchestrator always receives a valid HandlerResult.

Design: .agents/sprints/SPRINT-3/design/STORY-003-design.md
Requirements: REQ-003
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.utils.llm_metrics import run_measured
from app.capabilities.base import HandlerContext, HandlerResult
from app.capabilities.smalltalk.agents.smalltalk_agent import (
    SmallTalkAgentDeps,
    create_smalltalk_agent,
)

logger = logging.getLogger(__name__)

FALLBACK_MESSAGE = (
    "I'm having a slow moment — feel free to ask me about lab bookings or policies!"
)

_MAX_MESSAGE_CHARS = 2000
# 2s was too tight for the LLM provider behind a proxy — many replies fell back to
# "I'm having a slow moment", which users perceive as the bot being dumb.
_AGENT_TIMEOUT_SECONDS = 8.0


class SmallTalkHandler:
    """Responds to casual, off-topic, and vague-help messages with LLM-generated replies."""

    capability = "smalltalk"

    def __init__(self, model) -> None:
        self._agent = create_smalltalk_agent(model)

    # ------------------------------------------------------------------
    # CapabilityHandler protocol
    # ------------------------------------------------------------------

    def initial_state(self) -> dict[str, Any]:
        return {}

    def welcome_messages(self) -> list[str] | None:
        return None

    async def handle(
        self,
        message: str,
        state: dict[str, Any],
        history: list[dict[str, Any]],
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Generate a personality-driven reply via the SmallTalk agent.

        Always returns is_complete=True (single-turn stateless handler).
        Falls back to a static message on LLM timeout or any exception.
        History is passed through unchanged — SmallTalk LLM exchange is ephemeral.
        """
        try:
            result = await asyncio.wait_for(
                run_measured(
                    self._agent,
                    "smalltalk",
                    message[:_MAX_MESSAGE_CHARS],
                    deps=SmallTalkAgentDeps(),
                ),
                timeout=_AGENT_TIMEOUT_SECONDS,
            )
            reply = result.output.reply
            if not reply:
                logger.warning("SmallTalk agent returned empty reply")
                return self._fallback(history)
            return HandlerResult(
                messages=[reply],
                choices=None,
                is_complete=True,
                updated_state={},
                updated_history=history,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "SmallTalk agent timeout after %.1fs", _AGENT_TIMEOUT_SECONDS
            )
            return self._fallback(history)
        except Exception as exc:
            logger.error("SmallTalk agent error: %s", exc)
            return self._fallback(history)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fallback(self, history: list[dict[str, Any]]) -> HandlerResult:
        """Return the static fallback message when the agent fails."""
        return HandlerResult(
            messages=[FALLBACK_MESSAGE],
            choices=None,
            is_complete=True,
            updated_state={},
            updated_history=history,
        )