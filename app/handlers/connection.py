import asyncio
import logging
from fastapi import WebSocket, WebSocketDisconnect
from app.config.client import BookingApiClient
from app.config.redis import RedisManager
from app.config.settings import Settings
from app.handlers.authenticator import Authenticator
from app.handlers.session_manager import SessionManager, DuplicateConnectionError
from app.core.orchestrator import Orchestrator
from app.handlers.message_loop import MessageLoop
from app.handlers.status_emitter import WebSocketStatusEmitter
from app.schemas.message import PingMessage

logger = logging.getLogger(__name__)


class ConnectionHandler:
    """WebSocket connection coordinator.

    Responsibilities (thin layer only):
    1. Accept the raw WebSocket connection.
    2. Authenticate the client (Authenticator).
    3. Establish / resume the session (SessionManager).
    4. Hand off to MessageLoop for all message-loop logic.
    5. Run a server-side heartbeat concurrently to detect dead connections fast.
    6. Clean up on exit (untrack connection, close HTTP client).
    """

    def __init__(
        self,
        settings: Settings,
        redis_manager: RedisManager,
        authenticator: Authenticator,
        session_manager: SessionManager,
        orchestrator: Orchestrator,
    ) -> None:
        self.settings = settings
        self.redis_manager = redis_manager
        self.authenticator = authenticator
        self.session_manager = session_manager
        self.orchestrator = orchestrator

    async def handle_connection(self, websocket: WebSocket) -> None:
        """Entry point called by the WebSocket endpoint."""
        await websocket.accept()
        logger.info("WebSocket connection accepted, awaiting authentication")

        session_data = None
        client = None
        # Event set by the heartbeat task when a pong timeout is detected
        dead_signal = asyncio.Event()
        # Event set by WorkflowRunner._receive() when a pong arrives from the client.
        # The heartbeat loop waits on this instead of calling receive_json() itself,
        # which would create two concurrent readers on the same WebSocket.
        pong_event = asyncio.Event()
        # Event set by MessageLoop while the orchestrator is processing a message.
        # The heartbeat loop must not declare the connection dead during this window
        # because _receive() is suspended and cannot drain the client's pong reply.
        processing_event = asyncio.Event()

        try:
            # Authenticate
            auth_context, auth_request = await self.authenticator.authenticate(
                websocket
            )
            if auth_context is None:
                return  # authenticator already closed the connection

            # Establish / resume session
            try:
                (
                    session_data,
                    is_resuming,
                ) = await self.session_manager.establish_session(
                    websocket, auth_context, auth_request
                )
            except DuplicateConnectionError:
                return  # session_manager already sent the error and closed

            # Initialise API client
            client = BookingApiClient(
                base_url=self.settings.BOOKING_API_BASE_URL,
                token=auth_context.token,
            )

            # Run heartbeat + message loop concurrently
            emitter = WebSocketStatusEmitter(websocket)
            loop = MessageLoop(
                websocket=websocket,
                session_data=session_data,
                orchestrator=self.orchestrator,
                client=client,
                redis_manager=self.redis_manager,
                settings=self.settings,
                session_manager=self.session_manager,
                status_emitter=emitter,
                dead_signal=dead_signal,
                pong_event=pong_event,
                processing_event=processing_event,
            )

            heartbeat_task = asyncio.create_task(
                self._heartbeat_loop(
                    websocket, dead_signal, pong_event, processing_event
                ),
                name=f"heartbeat-{session_data.session_id}",
            )
            runner_task = asyncio.create_task(
                loop.run(),
                name=f"runner-{session_data.session_id}",
            )

            # Wait for whichever finishes first
            done, pending = await asyncio.wait(
                {heartbeat_task, runner_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            # Cancel the other task gracefully
            for task in pending:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

        except WebSocketDisconnect:
            logger.info(
                "WebSocket disconnected for session: %s",
                session_data.session_id if session_data else "unknown",
            )
        except Exception as e:
            logger.error("Unexpected error in connection handler: %s", e, exc_info=True)
        finally:
            if session_data:
                await self.session_manager.untrack_connection(session_data.session_id)
                logger.info(
                    "WebSocket closed for session %s — session preserved in Redis for %ds",
                    session_data.session_id,
                    self.settings.SESSION_TTL_SECONDS,
                )
            if client:
                await client.close()

    async def _heartbeat_loop(
        self,
        websocket: WebSocket,
        dead_signal: asyncio.Event,
        pong_event: asyncio.Event,
        processing_event: asyncio.Event,
    ) -> None:
        """Send server-initiated pings and detect dead connections via pong_event.

        IMPORTANT: this coroutine never calls websocket.receive_json().
        WorkflowRunner._receive() is the single WebSocket reader.  When it sees
        a pong frame it sets pong_event so this loop can confirm the client is
        still alive — no concurrent-reader race condition.

        When processing_event is set, _receive() is suspended inside the
        orchestrator call and cannot drain pong frames.  A pong timeout during
        that window is expected and must not be treated as a dead connection.
        """
        interval = self.settings.HEARTBEAT_INTERVAL_SECONDS
        timeout = self.settings.HEARTBEAT_TIMEOUT_SECONDS

        while True:
            await asyncio.sleep(interval)

            try:
                await websocket.send_json(PingMessage().model_dump())
                logger.debug("Heartbeat ping sent")
            except Exception:
                logger.info("Heartbeat send failed — connection likely dead")
                dead_signal.set()
                return

            # Wait for WorkflowRunner._receive() to signal that a pong arrived.
            pong_event.clear()
            try:
                await asyncio.wait_for(pong_event.wait(), timeout=timeout)
                logger.debug("Heartbeat pong confirmed")
            except asyncio.TimeoutError:
                if processing_event.is_set():
                    logger.debug(
                        "Heartbeat pong timeout during LLM processing — "
                        "skipping dead-connection decision"
                    )
                    continue
                logger.warning(
                    "Heartbeat pong timeout after %ds — marking connection dead",
                    timeout,
                )
                dead_signal.set()
                return
