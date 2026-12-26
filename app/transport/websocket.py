"""The ``/ws/booking`` connection: authenticate, then pump messages through a :class:`Conversation`."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.assistant.clock import Clock, load_time_zone
from app.assistant.deps import SessionExpired
from app.conversation.engine import EXIT, Conversation
from app.conversation.store import session_key
from app.labmango.client import ApiError, BackendUnavailable

from .protocol import (
    PING,
    SESSION_CLEARED,
    AuthError,
    AuthRequest,
    AuthSuccess,
    BotState,
    Pong,
)
from .services import Services

logger = logging.getLogger(__name__)

CLOSE_NORMAL = 1000
CLOSE_GOING_AWAY = 1001
CLOSE_UNAVAILABLE = 1011
CLOSE_BAD_AUTH = 4000
CLOSE_UNAUTHORIZED = 4001

BUSY = "I'm still working on your previous message (maybe in another window). Please wait a moment."


class Connection:
    def __init__(self, websocket: WebSocket, services: Services) -> None:
        self.ws = websocket
        self.services = services
        self.settings = services.settings
        self._send_lock = asyncio.Lock()
        self._closed = False

    async def send(self, message: dict[str, Any]) -> None:
        if self._closed:
            return
        async with self._send_lock:
            await self.ws.send_json(message)

    async def close(self, code: int) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self.ws.close(code=code)
        except RuntimeError:
            pass  # already closed by the client

    async def reject(self, message: str, error_code: str, close_code: int) -> None:
        try:
            await self.send(
                AuthError(message=message, error_code=error_code).model_dump()
            )
        except (WebSocketDisconnect, RuntimeError):
            pass
        await self.close(close_code)

    async def serve(self) -> None:
        await self.ws.accept()
        try:
            auth = await self._authenticate()
        except WebSocketDisconnect:
            return
        if auth is None:
            return
        conversation, client = auth
        heartbeat = asyncio.create_task(self._heartbeat())
        try:
            await self._loop(conversation)
        except WebSocketDisconnect:
            logger.info("Client disconnected (%s)", conversation.key)
        except SessionExpired:
            await self.reject(
                "Your sign-in has expired. Reopen the assistant to continue.",
                "TOKEN_EXPIRED",
                CLOSE_UNAUTHORIZED,
            )
        finally:
            heartbeat.cancel()
            await client.aclose()

    async def _authenticate(self) -> tuple[Conversation, Any] | None:
        try:
            raw = await asyncio.wait_for(
                self.ws.receive_json(), self.settings.AUTH_TIMEOUT_SECONDS
            )
            request = AuthRequest.model_validate(raw)
            if not request.token.count(".") == 2:
                raise ValueError("token is not a JWT")
        except asyncio.TimeoutError:
            await self.reject(
                "No authentication message received.", "AUTH_TIMEOUT", CLOSE_BAD_AUTH
            )
            return None
        except (ValidationError, ValueError, TypeError):
            await self.reject(
                "Expected {type: 'auth', token, tab_id, time_zone} as the first message.",
                "INVALID_AUTH_FORMAT",
                CLOSE_BAD_AUTH,
            )
            return None

        client = self.services.client_factory(request.token)
        try:
            user = await client.me()
            key = session_key(user.id, request.tab_id)
        except BackendUnavailable:
            await client.aclose()
            await self.reject(
                "The LabMango service is not reachable right now. Please try again shortly.",
                "UPSTREAM_UNAVAILABLE",
                CLOSE_UNAVAILABLE,
            )
            return None
        except ApiError as exc:
            await client.aclose()
            if exc.status in (401, 403):
                await self.reject(
                    "Invalid or expired token.", "INVALID_TOKEN", CLOSE_UNAUTHORIZED
                )
            else:
                await self.reject(
                    "Could not verify your sign-in.",
                    "UPSTREAM_ERROR",
                    CLOSE_UNAVAILABLE,
                )
            return None
        except ValueError:
            await client.aclose()
            await self.reject("Invalid tab_id.", "INVALID_AUTH_FORMAT", CLOSE_BAD_AUTH)
            return None

        conversation = Conversation(
            key=key,
            store=self.services.store,
            client=client,
            user=user,
            clock=Clock(load_time_zone(request.time_zone)),
            model=self.services.model,
            knowledge=self.services.knowledge,
            max_turns=self.settings.HISTORY_MAX_TURNS,
            max_history_tokens=self.settings.HISTORY_MAX_TOKENS,
            tool_routing=self.settings.TOOL_ROUTING,
            turn_timeout=self.settings.TURN_TIMEOUT_SECONDS,
            model_settings=self.services.model_settings,
            meter=self.services.meter,
            budget=self.services.budget,
            pricing=self.services.pricing,
        )
        await self.send(
            AuthSuccess(session_id=await conversation.session_id()).model_dump()
        )
        logger.info("User %s connected (%s)", user.id, key)
        for message in await conversation.opening():
            await self.send(message)
        return conversation, client

    async def _heartbeat(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.settings.HEARTBEAT_INTERVAL_SECONDS)
                await self.send(PING)
        except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
            return

    async def _loop(self, conversation: Conversation) -> None:
        idle_limit = (
            self.settings.HEARTBEAT_INTERVAL_SECONDS
            + self.settings.HEARTBEAT_TIMEOUT_SECONDS
        )

        async def status(text: str) -> None:
            await self.send(BotState(status=text).model_dump())

        while True:
            try:
                message = await asyncio.wait_for(self.ws.receive_json(), idle_limit)
            except asyncio.TimeoutError:
                logger.info("Heartbeat lost (%s)", conversation.key)
                await self.close(CLOSE_GOING_AWAY)
                return
            except ValueError:
                continue  # not JSON
            if not isinstance(message, dict):
                continue

            kind = message.get("type")
            if kind == "ping":
                await self.send(Pong().model_dump())
                continue
            if kind != "user_message" or not isinstance(message.get("text"), str):
                continue

            text = message["text"].strip()
            if text == EXIT:
                await conversation.end()
                await self.send(SESSION_CLEARED)
                await self.close(CLOSE_NORMAL)
                return

            async with self.services.store.lock(conversation.key) as acquired:
                if not acquired:
                    await self.send(
                        {
                            "type": "bot_message",
                            "text": BUSY,
                            "is_complete": False,
                            "choices": None,
                        }
                    )
                    continue
                for reply in await conversation.handle(text, status):
                    await self.send(reply)
