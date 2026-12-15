"""MessageLoop — the WebSocket message pump for the new capability architecture.

Replaces WorkflowRunner.  All conversation routing is delegated to the
Orchestrator; this class owns only the transport layer:

  - Greeting on fresh connection
  - Re-sending last message on reconnect (if mid-conversation)
  - Receiving messages (with /exit, /menu, heartbeat, and dead-signal handling)
  - Sending bot frames via the Redis outbox queue (safe-send pattern)
"""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import WebSocket, WebSocketDisconnect

from app.config.client import BookingApiClient
from app.config.redis import RedisManager
from app.config.settings import Settings
from app.capabilities.base import HandlerContext
from app.core.context import ConversationStack
from app.core.orchestrator import Orchestrator
from app.handlers.session_manager import SessionManager
from app.handlers.status_emitter import StatusEmitter
from app.schemas.message import BotMessage, MessageType, PongMessage
from app.services.booking import BookingService
from app.services.lab import LabService
from app.services.session import SessionData, SessionService

logger = logging.getLogger(__name__)

_MENU_SENTINEL = "__menu__"


class MessageLoop:
    """Drives the conversation for one WebSocket connection.

    Responsibilities:
      - Load / save ConversationStack from/to SessionData.
      - Send greeting on fresh session start.
      - Re-send last bot message on reconnect mid-conversation.
      - Receive user messages (handles /exit, /menu, heartbeat).
      - Call Orchestrator.process_message() for each user message.
      - Persist session after each turn.
      - Safe-send via Redis outbox queue.
    """

    def __init__(
        self,
        websocket: WebSocket,
        session_data: SessionData,
        orchestrator: Orchestrator,
        client: BookingApiClient,
        redis_manager: RedisManager,
        settings: Settings,
        session_manager: SessionManager,
        status_emitter: StatusEmitter,
        dead_signal: asyncio.Event,
        pong_event: asyncio.Event,
        processing_event: asyncio.Event,
    ) -> None:
        self._ws = websocket
        self._session = session_data
        self._orchestrator = orchestrator
        self._client = client
        self._redis = redis_manager
        self._settings = settings
        self._session_manager = session_manager
        self._emitter = status_emitter
        self._dead_signal = dead_signal
        self._pong_event = pong_event
        self._processing_event = processing_event
        self._session_service = SessionService(redis_manager, settings)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Main loop — runs until client disconnects or heartbeat times out."""
        try:
            await self._run_loop()
        except WebSocketDisconnect:
            logger.info("Client disconnected (session %s)", self._session.session_id)
        except asyncio.CancelledError:
            logger.info(
                "MessageLoop cancelled for session %s", self._session.session_id
            )
            raise
        except Exception as e:
            logger.error("Unhandled error in MessageLoop: %s", e, exc_info=True)

    # ------------------------------------------------------------------
    # Message loop
    # ------------------------------------------------------------------

    async def _run_loop(self) -> None:
        stack = self._load_stack()
        booking_service = BookingService(self._client)
        lab_service = LabService(self._client, self._redis, self._settings)

        # ── Greet or resume ──────────────────────────────────────────────
        if stack.active is None and not stack.paused:
            if self._session.last_bot_message:
                # Reconnected after a completed conversation — re-show last message
                await self._safe_send(json.loads(self._session.last_bot_message))
            else:
                await self._send_greeting()
        elif self._session.last_bot_message:
            # Reconnected mid-conversation — re-show last prompt so user knows where they are
            await self._safe_send(json.loads(self._session.last_bot_message))

        # ── Message loop ─────────────────────────────────────────────────
        while True:
            msg = await self._receive()
            if msg is None:
                return  # dead signal or disconnect

            # /menu — clear stack and re-greet
            if msg.get("type") == _MENU_SENTINEL:
                stack = ConversationStack()
                self._session.conversation_stack = stack.model_dump(mode="json")
                self._session.last_bot_message = None
                await self._session_service.save_session(self._session)
                await self._send_greeting()
                continue

            if msg.get("type") != MessageType.USER_MESSAGE:
                continue  # pings already handled in _receive

            user_text = msg.get("text", "").strip()
            if not user_text:
                continue

            ctx = HandlerContext(
                booking_service=booking_service,
                lab_service=lab_service,
                settings=self._settings,
                emitter=self._emitter,
                utc_offset_minutes=self._session.utc_offset_minutes,
                last_booking_id=self._session.last_booking_id,
            )

            try:
                last_bot_text: str | None = None
                if self._session.last_bot_message:
                    try:
                        last_bot_text = json.loads(self._session.last_bot_message).get(
                            "text"
                        )
                    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                        last_bot_text = None

                self._processing_event.set()
                try:
                    result = await self._orchestrator.process_message(
                        user_text, stack, ctx, last_bot_text
                    )
                finally:
                    self._processing_event.clear()
            except Exception as e:
                logger.error("Orchestrator error: %s", e, exc_info=True)
                await self._safe_send(
                    BotMessage(
                        text="An error occurred processing your request. Please try again.",
                        is_complete=False,
                    ).model_dump()
                )
                continue

            # Persist updated stack
            self._session.conversation_stack = stack.model_dump(mode="json")
            if result.last_booking_id is not None:
                self._session.last_booking_id = result.last_booking_id

            # Send each message frame; persist session only on the last frame
            for idx, text in enumerate(result.messages):
                is_last = idx == len(result.messages) - 1
                bot_msg = BotMessage(
                    text=text,
                    is_complete=result.is_complete if is_last else False,
                    choices=result.choices if is_last else None,
                )
                if is_last:
                    self._session.last_bot_message = json.dumps(bot_msg.model_dump())
                    await self._session_service.save_session(self._session)
                await self._safe_send(bot_msg.model_dump())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_stack(self) -> ConversationStack:
        """Deserialize ConversationStack from SessionData, returning empty on failure."""
        if self._session.conversation_stack:
            try:
                return ConversationStack.model_validate(
                    self._session.conversation_stack
                )
            except Exception as e:
                logger.error(
                    "Failed to restore conversation stack for session %s: %s",
                    self._session.session_id,
                    e,
                )
        return ConversationStack()

    async def _send_greeting(self) -> None:
        """Send an open-ended welcome message to a freshly connected user.

        choices is intentionally None — free-text input must not be blocked.
        """
        await self._safe_send(
            BotMessage(
                text=(
                    "Hi! I'm the lab booking assistant. "
                    "Tell me what you need — book a lab, check policies, "
                    "update or cancel a booking."
                ),
                choices=None,
                is_complete=False,
            ).model_dump()
        )

    # ------------------------------------------------------------------
    # Safe send (outbox queue pattern — identical to WorkflowRunner)
    # ------------------------------------------------------------------

    async def _safe_send(self, message: dict) -> None:
        """Push to outbox, attempt send, pop on success.

        Undelivered messages stay in the outbox and are replayed on reconnect.
        """
        session_id = self._session.session_id
        await self._session_service.push_outbox(session_id, message)
        try:
            await self._ws.send_json(message)
            await self._session_service.pop_outbox(session_id)
        except Exception as e:
            logger.warning(
                "send_json failed for session %s — message queued in outbox: %s",
                session_id,
                e,
            )
            raise  # re-raise so WebSocketDisconnect path fires

    # ------------------------------------------------------------------
    # Receive (dead-signal + /exit + /menu + heartbeat — identical to WorkflowRunner)
    # ------------------------------------------------------------------

    async def _receive(self) -> dict | None:
        """Wait for the next client message. Returns None when connection is dead."""
        while True:
            if self._dead_signal.is_set():
                logger.info("Dead signal detected — exiting receive loop")
                return None

            try:
                msg = await asyncio.wait_for(
                    self._ws.receive_json(),
                    timeout=self._settings.HEARTBEAT_INTERVAL_SECONDS,
                )
            except asyncio.TimeoutError:
                await self._session_manager.update_activity(self._session)
                continue
            except WebSocketDisconnect:
                return None
            except Exception as e:
                logger.warning("receive_json error: %s", e)
                return None

            await self._session_manager.update_activity(self._session)

            # /exit — delete session and disconnect
            if (
                msg.get("type") == MessageType.USER_MESSAGE
                and msg.get("text", "").strip() == "/exit"
            ):
                logger.info(
                    "Client sent /exit — deleting session %s", self._session.session_id
                )
                await self._session_service.delete_session(self._session.session_id)
                try:
                    await self._ws.send_json({"type": "session_cleared"})
                    await self._ws.close(code=1000)
                except Exception:
                    pass
                return None

            # /menu — return sentinel so the run loop can clear the stack
            if (
                msg.get("type") == MessageType.USER_MESSAGE
                and msg.get("text", "").strip() == "/menu"
            ):
                logger.info(
                    "Client sent /menu — resetting session %s", self._session.session_id
                )
                return {"type": _MENU_SENTINEL}

            # Client-initiated ping — respond with pong
            if msg.get("type") == MessageType.PING:
                try:
                    await self._ws.send_json(PongMessage().model_dump())
                except Exception:
                    pass
                continue

            # Server-heartbeat pong — signal the heartbeat loop
            if msg.get("type") == MessageType.PONG:
                self._pong_event.set()
                continue

            return msg
