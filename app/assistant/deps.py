"""Per-turn dependencies handed to the agent's tools."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.labmango.client import LabMangoClient
from app.labmango.models import BookingPolicy, CurrentUser, NamedRef

from .actions import PendingAction
from .clock import Clock

StatusCallback = Callable[[str], Awaitable[None]]


async def _no_status(_: str) -> None:
    return None


class SessionExpired(Exception):
    """The user's LabMango token was rejected; the client must reconnect with a fresh one."""


@dataclass
class AssistantDeps:
    client: LabMangoClient
    user: CurrentUser
    clock: Clock
    status: StatusCallback = _no_status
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
