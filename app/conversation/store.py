"""Conversation state persisted between messages and reconnects.

A session belongs to one user in one browser tab: the key holds the authenticated user id, so a tab id
alone never reaches another user's conversation.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Protocol

from pydantic import BaseModel, Field
from redis.asyncio import Redis

from app.assistant.actions import PendingAction

logger = logging.getLogger(__name__)

_TAB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_RELEASE = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end"


def session_key(user_id: int, tab_id: str) -> str:
    if not _TAB_ID.match(tab_id):
        raise ValueError(
            "tab_id must be 1-64 characters of letters, digits, '-' or '_'"
        )
    return f"chatbot:session:{user_id}:{tab_id}"


class SessionState(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: int
    history: str = "[]"  # pydantic-ai ModelMessagesTypeAdapter JSON
    pending: PendingAction | None = None
    # Tool groups the conversation has needed so far (app/assistant/skills.py); None until it is clear.
    skills: list[str] | None = None
    last_bot: dict[str, Any] | None = None


class SessionStore(Protocol):
    async def load(self, key: str) -> SessionState | None: ...
    async def save(self, key: str, state: SessionState) -> None: ...
    async def delete(self, key: str) -> None: ...
    def lock(self, key: str) -> Any:
        """Async context manager yielding True when this caller holds the turn lock."""

    async def ping(self) -> bool: ...
    async def aclose(self) -> None: ...


class RedisSessionStore:
    def __init__(self, redis: Redis, ttl_seconds: int, lock_seconds: int = 120) -> None:
        self._redis = redis
        self._ttl = ttl_seconds
        self._lock_ms = lock_seconds * 1000

    async def load(self, key: str) -> SessionState | None:
        raw = await self._redis.get(key)
        if raw is None:
            return None
        try:
            return SessionState.model_validate_json(raw)
        except ValueError:
            logger.warning("Discarding unreadable session %s", key)
            await self._redis.delete(key)
            return None

    async def save(self, key: str, state: SessionState) -> None:
        await self._redis.set(key, state.model_dump_json(), ex=self._ttl)

    async def delete(self, key: str) -> None:
        await self._redis.delete(key)

    @asynccontextmanager
    async def lock(self, key: str) -> AsyncIterator[bool]:
        lock_key, token = f"{key}:lock", uuid.uuid4().hex
        acquired = bool(
            await self._redis.set(lock_key, token, nx=True, px=self._lock_ms)
        )
        try:
            yield acquired
        finally:
            if acquired:
                await self._redis.eval(_RELEASE, 1, lock_key, token)

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())
        except Exception:  # noqa: BLE001 - health check reports any failure as down
            return False

    async def aclose(self) -> None:
        await self._redis.aclose()


class MemorySessionStore:
    """In-process store for tests and single-process development."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def load(self, key: str) -> SessionState | None:
        raw = self.data.get(key)
        return SessionState.model_validate_json(raw) if raw else None

    async def save(self, key: str, state: SessionState) -> None:
        self.data[key] = state.model_dump_json()

    async def delete(self, key: str) -> None:
        self.data.pop(key, None)

    @asynccontextmanager
    async def lock(self, key: str) -> AsyncIterator[bool]:
        lock = self._locks.setdefault(key, asyncio.Lock())
        if lock.locked():
            yield False
            return
        async with lock:
            yield True

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None
