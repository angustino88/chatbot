import json
import logging
from typing import Optional, Any, AsyncIterator
import redis.asyncio as redis
from functools import lru_cache
from .settings import get_settings

logger = logging.getLogger(__name__)


class RedisManager:
    """Singleton Redis connection manager with async support."""

    _instance: Optional["RedisManager"] = None

    def __init__(self):
        if RedisManager._instance is not None:
            raise RuntimeError("Use RedisManager.get_instance()")

        settings = get_settings()
        password = (
            settings.REDIS_PASSWORD.get_secret_value() if settings.REDIS_PASSWORD else None
        )
        self.client = redis.Redis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            username=settings.REDIS_USERNAME if password else None,
            password=password,
            decode_responses=settings.REDIS_DECODE_RESPONSES,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
        logger.info(
            f"Redis async connection configured for {settings.REDIS_HOST}:{settings.REDIS_PORT}"
        )

    @classmethod
    def get_instance(cls) -> "RedisManager":
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls):
        """Reset instance (for testing)."""
        if cls._instance and cls._instance.client:
            import asyncio

            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.create_task(cls._instance.client.aclose())
                else:
                    loop.run_until_complete(cls._instance.client.aclose())
            except Exception as e:
                logger.error(f"Error closing Redis during reset: {e}")
        cls._instance = None

    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set a value with optional TTL."""
        try:
            serialized = json.dumps(value)
            if ttl:
                return await self.client.setex(key, ttl, serialized)
            else:
                return await self.client.set(key, serialized)
        except Exception as e:
            logger.error(f"Redis SET error for key {key}: {e}")
            return False

    async def get(self, key: str) -> Optional[Any]:
        """Get and deserialize a value."""
        try:
            value = await self.client.get(key)
            if value is None:
                return None
            return json.loads(value)
        except Exception as e:
            logger.error(f"Redis GET error for key {key}: {e}")
            return None

    async def delete(self, key: str) -> bool:
        """Delete a key."""
        try:
            return await self.client.delete(key) > 0
        except Exception as e:
            logger.error(f"Redis DELETE error for key {key}: {e}")
            return False

    async def exists(self, key: str) -> bool:
        """Check if key exists."""
        try:
            return await self.client.exists(key) > 0
        except Exception as e:
            logger.error(f"Redis EXISTS error for key {key}: {e}")
            return False

    async def scan(self, pattern: str, count: int = 100) -> AsyncIterator[str]:
        """Scan keys matching pattern using cursor-based iteration (async generator).

        Use this instead of keys() for production - it doesn't block Redis.

        Example usage:
            async for key in redis_manager.scan("session:*"):
                data = await redis_manager.get(key)
        """
        try:
            cursor = 0
            while True:
                cursor, keys = await self.client.scan(
                    cursor=cursor, match=pattern, count=count
                )
                for key in keys:
                    yield key
                if cursor == 0:
                    break
        except Exception as e:
            logger.error(f"Redis SCAN error for pattern {pattern}: {e}")
            return

    async def keys(self, pattern: str) -> list[str]:
        """Get keys matching pattern.

        WARNING: This is O(N) and can block Redis. Use scan() in production.
        Only use for debug/admin endpoints with small datasets.
        """
        try:
            return await self.client.keys(pattern)
        except Exception as e:
            logger.error(f"Redis KEYS error for pattern {pattern}: {e}")
            return []

    async def ping(self) -> bool:
        """Test connection."""
        try:
            return await self.client.ping()
        except Exception as e:
            logger.error(f"Redis PING error: {e}")
            return False

    # List operations (used by the session outbox queue)

    async def rpush(self, key: str, value: str, ttl: Optional[int] = None) -> bool:
        """Append a string value to the tail of a Redis list.

        Args:
            key: Redis list key
            value: Pre-serialized string value (caller handles JSON encoding)
            ttl: Optional TTL in seconds applied (or refreshed) after push

        Returns:
            True on success, False on error
        """
        try:
            await self.client.rpush(key, value)
            if ttl:
                await self.client.expire(key, ttl)
            return True
        except Exception as e:
            logger.error(f"Redis RPUSH error for key {key}: {e}")
            return False

    async def lpop(self, key: str) -> Optional[str]:
        """Remove and return the head element of a Redis list.

        Returns:
            The popped string value, or None if the list is empty / key missing
        """
        try:
            return await self.client.lpop(key)
        except Exception as e:
            logger.error(f"Redis LPOP error for key {key}: {e}")
            return None

    async def lrange(self, key: str, start: int, end: int) -> list[str]:
        """Return a slice of a Redis list (inclusive, 0-indexed, -1 = last).

        Args:
            key: Redis list key
            start: Start index (0 = head)
            end: End index (-1 = tail)

        Returns:
            List of string values in the requested range
        """
        try:
            return await self.client.lrange(key, start, end)
        except Exception as e:
            logger.error(f"Redis LRANGE error for key {key}: {e}")
            return []

    async def close(self):
        """Close connection."""
        try:
            await self.client.aclose()
            logger.info("Redis connection closed")
        except Exception as e:
            logger.error(f"Error closing Redis connection: {e}")


@lru_cache()
def get_redis() -> RedisManager:
    """Get cached Redis manager instance."""
    return RedisManager.get_instance()
