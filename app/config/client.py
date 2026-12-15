import logging
import httpx
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class BookingApiClient:
    def __init__(self, base_url: str, token: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
            },
            verify=False,  # Warning: Use SSL in production
            timeout=timeout,
        )

    async def close(self):
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def _request(self, method: str, endpoint: str, **kwargs) -> Any:
        try:
            response = await self._client.request(method, endpoint, **kwargs)
            response.raise_for_status()

            if response.status_code == 204:
                return None

            return response.json()

        except httpx.HTTPStatusError as e:
            logger.error(
                f"HTTP Error {e.response.status_code} on {method} {endpoint}: {e.response.text}"
            )
            raise e
        except httpx.RequestError as e:
            logger.error(f"Network Error on {method} {endpoint}: {e}")
            raise e

    async def get(self, endpoint: str, params: Optional[Dict] = None) -> Any:
        return await self._request("GET", endpoint, params=params)

    async def post(self, endpoint: str, data: Optional[Dict] = None) -> Any:
        return await self._request("POST", endpoint, json=data)

    async def put(self, endpoint: str, data: Optional[Dict] = None) -> Any:
        return await self._request("PUT", endpoint, json=data)

    async def patch(self, endpoint: str, data: Optional[Dict] = None) -> Any:
        return await self._request("PATCH", endpoint, json=data)

    async def delete(self, endpoint: str) -> Any:
        return await self._request("DELETE", endpoint)

    async def get_current_user(self) -> Any:
        return await self._request("GET", "/users/me")
