"""Long-lived collaborators shared by all connections, built once at startup."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from pydantic_ai.models import Model

from app.conversation.store import SessionStore
from app.labmango.client import LabMangoClient
from app.settings import Settings


@dataclass
class Services:
    settings: Settings
    store: SessionStore
    model: Model
    client_factory: Callable[[str], LabMangoClient]
    closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)

    async def aclose(self) -> None:
        for close in self.closers:
            await close()
