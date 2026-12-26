"""Long-lived collaborators shared by all connections, built once at startup."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from app.assistant.knowledge_base import KnowledgeBase
from app.conversation.store import SessionStore
from app.conversation.usage import Budget, MemoryCounters, Pricing, UsageMeter
from app.labmango.client import LabMangoClient
from app.settings import Settings


@dataclass
class Services:
    settings: Settings
    store: SessionStore
    model: Model
    client_factory: Callable[[str], LabMangoClient]
    model_settings: ModelSettings | None = None
    knowledge: KnowledgeBase = field(default_factory=KnowledgeBase)
    meter: UsageMeter = field(default_factory=lambda: UsageMeter(MemoryCounters()))
    closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)

    @property
    def budget(self) -> Budget:
        s = self.settings
        return Budget(
            turn_requests=s.TURN_MAX_MODEL_REQUESTS,
            turn_tokens=s.TURN_MAX_TOKENS,
            user_daily_tokens=s.USER_DAILY_MAX_TOKENS,
            daily_cost_usd=s.DAILY_MAX_COST_USD,
        )

    @property
    def pricing(self) -> Pricing:
        s = self.settings
        return Pricing(
            input=s.PRICE_INPUT_PER_MTOK,
            output=s.PRICE_OUTPUT_PER_MTOK,
            cache_read=s.PRICE_CACHE_READ_PER_MTOK,
            cache_write=s.PRICE_CACHE_WRITE_PER_MTOK,
        )

    async def aclose(self) -> None:
        for close in self.closers:
            await close()
