"""Per-turn dependencies handed to the agent's tools."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.labmango.client import LabMangoClient
from app.labmango.models import BookingPolicy, CurrentUser, NamedRef

from .actions import PendingAction
from .clock import Clock
from .knowledge_base import KnowledgeBase
from .skills import ALL_SKILLS, allowed_skills

StatusCallback = Callable[[str], Awaitable[None]]


async def _no_status(_: str) -> None:
    return None


# In-service benches indexed by name for "did you mean".
BENCH_INDEX_PAGES = 3
BENCH_INDEX_PAGE_SIZE = 100


class NeedMoreTools(Exception):
    """The model asked for tools it was not offered; the engine runs the turn again with all of them."""


class SessionExpired(Exception):
    """The user's LabMango token was rejected; the client must reconnect with a fresh one."""


@dataclass
class AssistantDeps:
    client: LabMangoClient
    user: CurrentUser
    clock: Clock
    status: StatusCallback = _no_status
    knowledge: KnowledgeBase = field(default_factory=KnowledgeBase)
    # Tool groups offered in this turn. Fixed for the turn, so the prompt does not change between model calls.
    skills: frozenset[str] = ALL_SKILLS
    # Shared across the turns of one connection (policy is cached by the backend for 5 minutes).
    cache: dict[str, Any] = field(default_factory=dict)
    # Outputs of the turn, read by the conversation engine.
    pending: PendingAction | None = None
    choices: list[str] = field(default_factory=list)

    async def policy(self) -> BookingPolicy:
        if "policy" not in self.cache:
            self.cache["policy"] = await self.client.booking_policy()
        return self.cache["policy"]

    async def rooms(self) -> list[NamedRef]:
        if "rooms" not in self.cache:
            self.cache["rooms"] = await self.client.dashboard_rooms()
        return self.cache["rooms"]

    @property
    def allowed_skills(self) -> frozenset[str]:
        return allowed_skills(self.user.lab_permissions)

    async def bench_names(self) -> list[str]:
        """Names of the benches in service (the first 300), to suggest one when a name is mistyped."""
        if "bench_names" not in self.cache:
            names: list[str] = []
            for number in range(1, BENCH_INDEX_PAGES + 1):
                page = await self.client.dashboard_benches(
                    lifecycle_status="in_service",
                    page=number,
                    page_size=BENCH_INDEX_PAGE_SIZE,
                )
                names.extend(b.name for b in page.items)
                if number * BENCH_INDEX_PAGE_SIZE >= page.count:
                    break
            self.cache["bench_names"] = names
        return self.cache["bench_names"]
