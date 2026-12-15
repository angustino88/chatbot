import logging
from typing import List
from app.config.client import BookingApiClient
from app.config.settings import Settings
from app.config.redis import RedisManager
from app.schemas import LabProject, LabInformation

logger = logging.getLogger(__name__)


class LabService:
    def __init__(
        self, client: BookingApiClient, redis_manager: RedisManager, settings: Settings
    ) -> None:
        """Initialize with explicit dependencies.

        Args:
            client: HTTP client for the booking API
            redis_manager: Redis client for caching
            settings: Application settings
        """
        self._client = client
        self._redis = redis_manager
        self._settings = settings

    async def get_lab_projects(self, emitter=None) -> List[LabProject]:
        """Fetch all lab projects with Redis caching."""
        cache_key = "cache:projects"

        # Try to get from cache
        cached_data = await self._redis.get(cache_key)
        if cached_data is not None:
            logger.info("Lab projects: cache HIT")
            return [LabProject(**item) for item in cached_data]

        # Cache miss — emit status only now (real work is about to happen)
        logger.info("Lab projects: cache MISS, fetching from API")
        if emitter is not None:
            await emitter.emit(
                "Fetching project list from server…", node="data_fetch:projects"
            )

        response = await self._client.get("/labs/lab-projects")
        items = response.get("data", [])

        # Store in cache
        await self._redis.set(
            cache_key, items, ttl=self._settings.LAB_DATA_CACHE_TTL_SECONDS
        )

        return [LabProject(**item) for item in items]

    async def get_lab_informations(self, emitter=None) -> List[LabInformation]:
        """Fetch lab information with Redis caching. Only includes labs with computers."""
        cache_key = "cache:labs"

        # Try to get from cache
        cached_data = await self._redis.get(cache_key)
        if cached_data is not None:
            logger.info("Lab informations: cache HIT")
            return [LabInformation(**item) for item in cached_data]

        # Cache miss — emit status only now (real work is about to happen)
        logger.info("Lab informations: cache MISS, fetching from API")
        if emitter is not None:
            await emitter.emit("Fetching lab list from server…", node="data_fetch:labs")

        response = await self._client.get("/labs/lab-informations")
        items = response.get("data", [])

        # Only return labs that have a computer
        filtered_items = [item for item in items if item.get("computer")]

        # Store in cache
        await self._redis.set(
            cache_key, filtered_items, ttl=self._settings.LAB_DATA_CACHE_TTL_SECONDS
        )

        return [LabInformation(**item) for item in filtered_items]

    async def get_lab_dashboard_summary(self) -> dict:
        """Fetch live lab status summary from the dashboard API.

        Returns: {"total": N, "status": {"free": N, "active": N, ...}}
        Never cached — lab status is volatile.
        """
        response = await self._client.get("/labs/lab-dashboard/summary")
        return response.get("data", {})

    async def get_lab_dashboard_list(self, status: str | None = None) -> list[dict]:
        """Fetch full lab list with live computer status from the dashboard API.

        Args:
            status: Optional status filter (e.g. "free"). If provided, passes
                    ``?status={value}`` to the API call. Never cached.

        Returns raw list of LabInformation dicts (with nested 'computer' key
        containing 'computer_name' and 'status').
        """
        url = "/labs/lab-dashboard/"
        if status:
            url = f"/labs/lab-dashboard/?status={status}"
        response = await self._client.get(url)
        data = response.get("data", [])
        # Handle both paginated {items: [...]} and plain list responses
        if isinstance(data, dict):
            return data.get("items", [])
        return data

    async def clear_cache(self) -> None:
        """Clear all cached data. Useful for testing or manual refresh."""
        await self._redis.delete("cache:projects")
        await self._redis.delete("cache:labs")
        logger.info("Lab service cache cleared")
