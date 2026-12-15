import hashlib
import time
import uuid
import logging
from typing import Optional
from app.config.redis import RedisManager
from app.config.settings import Settings

logger = logging.getLogger(__name__)


def _hash_token(token: str) -> str:
    """Return a SHA-256 hex digest of the JWT."""
    return hashlib.sha256(token.encode()).hexdigest()


class SessionData:
    """Serializable session data stored in Redis."""

    def __init__(
        self,
        token_hash: str,
        session_id: str,
        created_at: float = None,
        last_activity: float = None,
        conversation_stack: dict = None,
        last_bot_message: Optional[str] = None,
        utc_offset_minutes: int = 420,
        last_booking_id: Optional[int] = None,
    ):
        self.token_hash = token_hash
        self.session_id = session_id
        self.created_at = created_at or time.time()
        self.last_activity = last_activity or time.time()
        self.conversation_stack = (
            conversation_stack or {}
        )  # serialised ConversationStack
        self.last_bot_message = last_bot_message  # last sent message for reconnect
        self.utc_offset_minutes = (
            utc_offset_minutes  # client UTC offset, e.g. 420 for GMT+7
        )
        self.last_booking_id = last_booking_id  # most recently confirmed booking ID

    def to_dict(self) -> dict:
        """Serialize to dict for Redis storage."""
        return {
            "token_hash": self.token_hash,
            "session_id": self.session_id,
            "created_at": self.created_at,
            "last_activity": self.last_activity,
            "conversation_stack": self.conversation_stack,
            "last_bot_message": self.last_bot_message,
            "utc_offset_minutes": self.utc_offset_minutes,
            "last_booking_id": self.last_booking_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Optional["SessionData"]:
        """Deserialize from Redis. Returns None if data is invalid."""
        required = ["token_hash", "session_id", "created_at", "last_activity"]
        if not all(field in data for field in required):
            logger.warning(
                "Session data missing required fields, treating as fresh session"
            )
            return None
        return cls(
            token_hash=data["token_hash"],
            session_id=data["session_id"],
            created_at=data["created_at"],
            last_activity=data["last_activity"],
            # conversation_stack replaces current_workflow + workflow_state_json
            # Old sessions without this key start fresh (empty stack)
            conversation_stack=data.get("conversation_stack") or {},
            last_bot_message=data.get("last_bot_message"),
            utc_offset_minutes=data.get("utc_offset_minutes", 420),
            last_booking_id=data.get("last_booking_id"),
        )

    def verify_token(self, token: str) -> bool:
        """Check that a supplied JWT matches the stored hash."""
        return _hash_token(token) == self.token_hash

    def update_activity(self):
        """Update last activity timestamp."""
        self.last_activity = time.time()


class SessionService:
    """Service for managing user sessions in Redis."""

    def __init__(self, redis_manager: RedisManager, settings: Settings):
        self._redis = redis_manager
        self._settings = settings

    # Key helpers

    def _session_key(self, session_id: str) -> str:
        return f"session:{session_id}"

    def _tab_key(self, tab_id: str) -> str:
        """Maps a browser-tab UUID → session_id."""
        return f"tab:{tab_id}"

    def _connection_key(self, session_id: str) -> str:
        return f"connection:{session_id}"

    def _outbox_key(self, session_id: str) -> str:
        return f"outbox:{session_id}"

    # Session CRUD

    async def create_session(
        self, token: str, tab_id: str, utc_offset_minutes: int = 420
    ) -> "SessionData":
        """Create a new session bound to the given tab_id."""
        session_id = str(uuid.uuid4())
        session_data = SessionData(
            token_hash=_hash_token(token),
            session_id=session_id,
            utc_offset_minutes=utc_offset_minutes,
        )
        await self.save_session(session_data)
        # Bind tab -> session so reconnects from same tab resume this session
        await self._redis.set(
            self._tab_key(tab_id),
            {"session_id": session_id},
            ttl=self._settings.SESSION_TTL_SECONDS,
        )
        logger.info("Created new session %s for tab %s", session_id, tab_id)
        return session_data

    async def load_session(self, session_id: str) -> Optional["SessionData"]:
        """Load session from Redis by session_id."""
        data = await self._redis.get(self._session_key(session_id))
        if data:
            return SessionData.from_dict(data)
        return None

    async def save_session(self, session_data: "SessionData") -> bool:
        """Persist session to Redis with TTL."""
        key = self._session_key(session_data.session_id)
        success = await self._redis.set(
            key,
            session_data.to_dict(),
            ttl=self._settings.SESSION_TTL_SECONDS,
        )
        if not success:
            logger.error("Failed to save session: %s", session_data.session_id)
        return success

    async def delete_session(self, session_id: str) -> bool:
        """Delete session and its outbox from Redis."""
        await self._redis.delete(self._outbox_key(session_id))
        key = self._session_key(session_id)
        success = await self._redis.delete(key)
        if success:
            logger.info("Deleted session: %s", session_id)
        return success

    async def resolve_tab_session(self, tab_id: str) -> Optional[str]:
        """Return the session_id bound to this tab, or None if none exists."""
        data = await self._redis.get(self._tab_key(tab_id))
        if data:
            return data.get("session_id")
        return None

    async def resume_session(self, tab_id: str, token: str) -> Optional["SessionData"]:
        """Attempt to resume the session bound to this tab.

        Returns the SessionData if the session exists and the token hash matches,
        otherwise returns None (caller should create a fresh session).
        """
        session_id = await self.resolve_tab_session(tab_id)
        if not session_id:
            return None

        session_data = await self.load_session(session_id)
        if not session_data:
            return None

        if not session_data.verify_token(token):
            logger.warning("Token mismatch on resume for session %s", session_id)
            return None

        session_data.update_activity()
        await self.save_session(session_data)
        logger.info("Resumed session %s for tab %s", session_id, tab_id)
        return session_data

    async def update_activity(self, session_data: "SessionData") -> bool:
        """Refresh last-activity timestamp and reset TTL."""
        session_data.update_activity()
        return await self.save_session(session_data)

    # Connection tracking

    async def track_connection(self, session_id: str, connection_id: str) -> bool:
        """Mark a connection as active. Returns False if already occupied."""
        key = self._connection_key(session_id)
        if await self._redis.exists(key):
            logger.warning("Duplicate connection attempt for session %s", session_id)
            return False
        return await self._redis.set(
            key,
            {"connection_id": connection_id, "connected_at": time.time()},
            ttl=self._settings.SESSION_TTL_SECONDS,
        )

    async def untrack_connection(self, session_id: str) -> bool:
        """Remove the active connection marker."""
        return await self._redis.delete(self._connection_key(session_id))

    async def is_connection_active(self, session_id: str) -> bool:
        """Check whether a connection is currently tracked for this session."""
        return await self._redis.exists(self._connection_key(session_id))

    # Outbox queue

    async def push_outbox(self, session_id: str, message: dict) -> None:
        """Append a message to the session outbox before attempting delivery.

        The message stays here until delivery is confirmed. On reconnect
        the outbox is drained and all pending messages are replayed.
        """
        import json

        await self._redis.rpush(
            self._outbox_key(session_id),
            json.dumps(message),
            ttl=self._settings.SESSION_TTL_SECONDS,
        )

    async def pop_outbox(self, session_id: str) -> None:
        """Remove the oldest (head) item from the outbox after successful delivery."""
        await self._redis.lpop(self._outbox_key(session_id))

    async def drain_outbox(self, session_id: str) -> list[dict]:
        """Return all pending outbox messages without removing them.

        The caller is responsible for sending each message and then calling
        clear_outbox() once all have been delivered successfully.
        """
        import json

        raw_messages = await self._redis.lrange(self._outbox_key(session_id), 0, -1)
        result = []
        for raw in raw_messages:
            try:
                result.append(json.loads(raw))
            except Exception as e:
                logger.error("Failed to deserialize outbox message: %s", e)
        return result

    async def clear_outbox(self, session_id: str) -> None:
        """Discard all outbox messages after a successful drain+send cycle."""
        await self._redis.delete(self._outbox_key(session_id))

    # Admin / monitoring

    async def list_all_sessions(self) -> list[dict]:
        """List all sessions with metadata (uses SCAN, non-blocking)."""
        current_time = time.time()
        sessions = []
        async for key in self._redis.scan("session:*"):
            data = await self._redis.get(key)
            if data:
                session_data = SessionData.from_dict(data)
                if session_data:
                    sessions.append(
                        {
                            "session_id": session_data.session_id,
                            "created_at": session_data.created_at,
                            "last_activity": session_data.last_activity,
                            "inactive_seconds": current_time
                            - session_data.last_activity,
                            "will_expire_in": max(
                                0,
                                self._settings.SESSION_TTL_SECONDS
                                - (current_time - session_data.last_activity),
                            ),
                            "has_active_connection": await self.is_connection_active(
                                session_data.session_id
                            ),
                        }
                    )
        return sessions

    async def count_active_connections(self) -> int:
        """Count total live connections (uses SCAN, non-blocking)."""
        count = 0
        async for _ in self._redis.scan("connection:*"):
            count += 1
        return count
