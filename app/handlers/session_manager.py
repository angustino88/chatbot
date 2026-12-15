import uuid
import logging
from fastapi import WebSocket
from app.services.session import SessionService, SessionData
from app.schemas.message import (
    AuthRequest,
    AuthContext,
    AuthSuccessResponse,
    AuthErrorResponse,
)

logger = logging.getLogger(__name__)


class SessionManager:
    """Manages WebSocket sessions and connection presence."""

    def __init__(self, session_service: SessionService):
        self.session_service = session_service

    async def establish_session(
        self,
        websocket: WebSocket,
        auth_context: AuthContext,
        auth_request: AuthRequest,
    ) -> tuple[SessionData, bool]:
        """Create or resume a session bound to the client's tab_id.

        Flow:
          1. Look up session_id via tab:{tab_id} mapping in Redis.
          2a. If found and token hash matches -> resume, drain outbox.
          2b. If not found (or token mismatch) -> create fresh session.
          3. Enforce duplicate-connection guard: reject if connection:{session_id}
             already exists (same tab reconnecting before the old socket closes).
          4. Send AuthSuccessResponse to client.

        Returns:
            (SessionData, is_resuming) where is_resuming=True means the session
            had in-progress workflow state.
        """
        tab_id = auth_request.tab_id

        # Step 1 & 2: try to resume, fall back to create
        session_data = await self.session_service.resume_session(
            tab_id, auth_context.token
        )
        is_resuming = False

        if session_data is not None:
            if session_data.conversation_stack:
                is_resuming = True
                logger.info(
                    "Resuming in-progress session %s",
                    session_data.session_id,
                )
        else:
            session_data = await self.session_service.create_session(
                auth_context.token, tab_id, auth_request.utc_offset_minutes
            )

        # Step 3: duplicate-connection guard
        connection_registered = await self.session_service.track_connection(
            session_data.session_id, str(uuid.uuid4())
        )
        if not connection_registered:
            logger.warning(
                "Duplicate connection rejected for session %s", session_data.session_id
            )
            error = AuthErrorResponse(
                message="Session already has an active connection. "
                "Close the existing tab or wait for it to disconnect.",
                error_code="DUPLICATE_CONNECTION",
            )
            await websocket.send_json(error.model_dump())
            await websocket.close(code=4009)
            raise DuplicateConnectionError(session_data.session_id)

        # Step 4: confirm auth to client
        await websocket.send_json(
            AuthSuccessResponse(session_id=session_data.session_id).model_dump()
        )

        # On reconnect, clear the outbox
        if is_resuming:
            await self.session_service.clear_outbox(session_data.session_id)

        return session_data, is_resuming

    async def _drain_and_send_outbox(
        self, websocket: WebSocket, session_id: str
    ) -> None:
        """Send all pending outbox messages and clear the queue on success."""
        pending = await self.session_service.drain_outbox(session_id)
        if not pending:
            return
        logger.info(
            "Draining %d outbox message(s) for session %s", len(pending), session_id
        )
        for msg in pending:
            try:
                await websocket.send_json(msg)
            except Exception as e:
                logger.error("Failed to drain outbox message: %s", e)
                return  # leave remaining messages in outbox for the next reconnect
        await self.session_service.clear_outbox(session_id)

    async def untrack_connection(self, session_id: str) -> None:
        """Remove the active connection marker from Redis."""
        await self.session_service.untrack_connection(session_id)
        logger.debug("Untracked connection for session %s", session_id)

    async def update_activity(self, session_data: SessionData) -> None:
        """Refresh last-activity timestamp and reset TTL."""
        await self.session_service.update_activity(session_data)


class DuplicateConnectionError(Exception):
    """Raised when a second connection attempts to join an already-active session."""

    def __init__(self, session_id: str):
        super().__init__(f"Session {session_id} already has an active connection")
        self.session_id = session_id
