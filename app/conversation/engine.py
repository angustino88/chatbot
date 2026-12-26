"""One user turn: slash commands, the confirmation gate, or an agent run.

The engine is the only code that executes a write. It does so when the message right after a proposal is
exactly the Confirm button; any other message drops the proposal.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage

from app.assistant import actions
from app.assistant.agent import agent
from app.assistant.clock import Clock
from app.assistant.deps import (
    AssistantDeps,
    NeedMoreTools,
    SessionExpired,
    StatusCallback,
)
from app.assistant.knowledge_base import KnowledgeBase
from app.assistant.skills import allowed_skills, next_skills
from app.labmango.client import ApiError, LabMangoClient
from app.labmango.models import CurrentUser

from . import history
from .store import SessionState, SessionStore
from .usage import (
    Budget,
    MemoryCounters,
    Outcome,
    Pricing,
    TurnRecord,
    UsageMeter,
)

logger = logging.getLogger(__name__)

MENU = "/menu"
EXIT = "/exit"
USAGE = "/usage"
MAX_MESSAGE_CHARS = 2000

TROUBLE = "Sorry, I ran into a problem answering that. Please try again in a moment."
TOO_MUCH_WORK = (
    "That question needs more lookups than I can do for one message. "
    "Could you ask about one bench, document, template or kind of equipment at a time?"
)
BUDGET_REACHED = {
    "user": "You have reached today's limit for the assistant. It resets at 00:00 UTC; "
    "LabMango itself still works as usual.",
    "everyone": "The assistant has reached today's usage limit for the lab. It resets at 00:00 UTC; "
    "LabMango itself still works as usual.",
}


def bot_message(
    text: str, *, choices: list[str] | None = None, is_complete: bool = False
) -> dict[str, Any]:
    return {
        "type": "bot_message",
        "text": text,
        "is_complete": is_complete,
        "choices": choices or None,
    }


def greeting(user: CurrentUser) -> dict[str, Any]:
    return bot_message(
        f"Hi {user.name}! I'm the LabMango booking assistant. I can find a free bench and book it, "
        "show, move or cancel your bookings, answer questions about the lab's rules and policies, "
        "and tell you how busy the lab is. What do you need?"
    )


@dataclass
class Conversation:
    key: str
    store: SessionStore
    client: LabMangoClient
    user: CurrentUser
    clock: Clock
    model: Model
    knowledge: KnowledgeBase = field(default_factory=KnowledgeBase)
    max_turns: int = 12
    max_history_tokens: int = 8000
    tool_routing: bool = True
    turn_timeout: float = 90.0
    model_settings: ModelSettings | None = None
    meter: UsageMeter = field(default_factory=lambda: UsageMeter(MemoryCounters()))
    budget: Budget = field(default_factory=lambda: Budget(6, 100_000, 0, 0))
    pricing: Pricing = field(default_factory=lambda: Pricing(0.10, 0.50, 0.01, 0.125))
    cache: dict[str, Any] = field(default_factory=dict)

    async def _state(self) -> SessionState:
        state = await self.store.load(self.key)
        if state is None or state.user_id != self.user.id:
            state = SessionState(user_id=self.user.id)
        return state

    async def _finish(
        self, state: SessionState, message: dict[str, Any]
    ) -> list[dict[str, Any]]:
        state.last_bot = message
        await self.store.save(self.key, state)
        return [message]

    async def session_id(self) -> str:
        state = await self._state()
        await self.store.save(self.key, state)
        return state.session_id

    async def opening(self) -> list[dict[str, Any]]:
        """Replay the last answer on reconnect (with its buttons), or greet a new session."""
        state = await self._state()
        if state.last_bot:
            return [state.last_bot]
        return await self._finish(state, greeting(self.user))

    async def reset(self) -> list[dict[str, Any]]:
        state = SessionState(
            user_id=self.user.id, session_id=(await self._state()).session_id
        )
        return await self._finish(state, greeting(self.user))

    async def end(self) -> None:
        await self.store.delete(self.key)

    async def handle(self, text: str, status: StatusCallback) -> list[dict[str, Any]]:
        """Answer one user message. Raises :class:`SessionExpired` when the token is no longer valid."""
        text = text.strip()[:MAX_MESSAGE_CHARS]
        if not text:
            return []
        if text == MENU:
            return await self.reset()
        if text == USAGE:
            return [bot_message(await self.usage_text())]

        state = await self._state()
        pending, state.pending = state.pending, None

        if pending is not None and text == actions.CONFIRM:
            return await self._confirm(state, pending, status)
        if pending is not None and text == actions.DISCARD:
            reply = "Okay, nothing was changed. What else can I do for you?"
            self._record(state, text, reply)
            return await self._finish(state, bot_message(reply))
        if pending is not None and text == actions.EDIT:
            reply = "Sure, what would you like to change?"
            self._record(state, text, reply)
            return await self._finish(state, bot_message(reply))
        return await self._run_agent(state, text, status)

    async def usage_text(self) -> str:
        today = await self.meter.user_today(self.user.id)
        line = f"Today (UTC) you have used {today.tokens:,} tokens in {today['turns']} messages"
        limit = self.budget.user_daily_tokens
        if limit:
            left = max(limit - today.tokens, 0)
            line += f", {left:,} of your daily {limit:,} are left"
        return line + "."

    # Internals ---------------------------------------------------------------

    async def _measure(self, usage: RunUsage, started: float, outcome: Outcome) -> None:
        record = TurnRecord.from_run(
            self.user.id,
            usage,
            latency_ms=round((time.perf_counter() - started) * 1000),
            outcome=outcome,
            pricing=self.pricing,
        )
        try:
            await self.meter.record(record)
        except Exception:  # measuring must never break the chat
            logger.exception("Could not record token usage for %s", self.key)

    def _history(self, state: SessionState) -> list[ModelMessage]:
        try:
            # Cleaned here too: a session stored by an earlier version may still hold reasoning.
            return history.clean(ModelMessagesTypeAdapter.validate_json(state.history))
        except ValueError:
            logger.warning("Dropping unreadable history for %s", self.key)
            return []

    def _set_history(self, state: SessionState, messages: list[ModelMessage]) -> None:
        kept = history.fit(
            messages, max_turns=self.max_turns, max_tokens=self.max_history_tokens
        )
        state.history = ModelMessagesTypeAdapter.dump_json(kept).decode()

    def _record(self, state: SessionState, user_text: str, reply: str) -> None:
        """Add an exchange the agent did not run (a button press) so later turns know about it."""
        messages = self._history(state)
        messages.append(ModelRequest(parts=[UserPromptPart(content=user_text)]))
        messages.append(ModelResponse(parts=[TextPart(content=reply)]))
        self._set_history(state, messages)

    async def _confirm(
        self,
        state: SessionState,
        pending: actions.PendingAction,
        status: StatusCallback,
    ):
        await status("Saving…")
        try:
            booking = await actions.execute(pending, self.client)
        except ApiError as exc:
            if exc.is_unauthorized:
                state.pending = pending  # keep it: a reconnect with a fresh token can still confirm it
                await self.store.save(self.key, state)
                raise SessionExpired() from exc
            logger.info("Confirmed %s refused: %s", pending.kind, exc.code)
            reply = f"That didn't go through: {exc.describe()}\nShall I look for another option?"
            self._record(state, actions.CONFIRM, reply)
            return await self._finish(state, bot_message(reply))
        reply = actions.describe_result(pending, booking, self.clock)
        self._record(state, actions.CONFIRM, reply)
        return await self._finish(state, bot_message(reply, is_complete=True))

    def _choose_skills(self, state: SessionState, text: str) -> frozenset[str]:
        allowed = allowed_skills(self.user.lab_permissions)
        if not self.tool_routing:
            return allowed
        active = None if state.skills is None else frozenset(state.skills)
        chosen = next_skills(active, text)
        if chosen is None:
            return allowed
        state.skills = sorted(chosen)
        return chosen & allowed

    async def _run_agent(self, state: SessionState, text: str, status: StatusCallback):
        user_today = await self.meter.user_today(self.user.id)
        refusal = self.budget.refusal(user_today, await self.meter.everyone_today())
        if refusal is not None:
            await self.meter.record_blocked(self.user.id)
            logger.warning(
                "Token budget reached (%s) for user %s", refusal, self.user.id
            )
            return await self._finish(state, bot_message(BUDGET_REACHED[refusal]))

        # The time goes with the question, not into the instructions, which must stay the same.
        prompt = f"[{self.clock.now():%A %Y-%m-%d %H:%M}]\n{text}"
        messages = self._history(state)
        limits = self.budget.usage_limits(user_today)

        async def run(skills: frozenset[str]):
            deps = AssistantDeps(
                client=self.client,
                user=self.user,
                clock=self.clock,
                status=status,
                knowledge=self.knowledge,
                cache=self.cache,
                skills=skills,
            )
            result = await agent.run(
                prompt,
                deps=deps,
                model=self.model,
                model_settings=self.model_settings,
                message_history=messages,
                usage_limits=limits,
                usage=usage,
            )
            return deps, result

        async def run_with_enough_tools():
            skills = self._choose_skills(state, text)
            try:
                return await run(skills)
            except NeedMoreTools:
                # From the start, not in the middle: a tool list must not change under a running turn.
                logger.info("Tools %s were not enough", sorted(skills) or "core")
                everything = allowed_skills(self.user.lab_permissions)
                state.skills = sorted(everything)
                return await run(everything)

        usage = RunUsage()
        outcome: Outcome = "error"
        started = time.perf_counter()
        await status("Thinking…")
        try:
            deps, result = await asyncio.wait_for(
                run_with_enough_tools(), timeout=self.turn_timeout
            )
            outcome = "ok"
        except SessionExpired:
            raise
        except UsageLimitExceeded as exc:
            outcome = "turn_limit"
            logger.warning("Turn limit for %s: %s", self.key, exc)
            return await self._finish(state, bot_message(TOO_MUCH_WORK))
        except asyncio.TimeoutError:
            outcome = "timeout"
            logger.warning("Agent run timed out for %s", self.key)
            return await self._finish(state, bot_message(TROUBLE))
        except Exception:
            logger.exception("Agent run failed for %s", self.key)
            return await self._finish(state, bot_message(TROUBLE))
        finally:
            await self._measure(usage, started, outcome)

        self._set_history(state, result.all_messages())
        reply = result.output.strip()
        if deps.pending is not None:
            state.pending = deps.pending
            body = (
                f"{reply}\n\n{deps.pending.summary}" if reply else deps.pending.summary
            )
            return await self._finish(
                state, bot_message(body, choices=list(actions.CONFIRMATION_CHOICES))
            )
        return await self._finish(
            state, bot_message(reply or TROUBLE, choices=deps.choices or None)
        )
