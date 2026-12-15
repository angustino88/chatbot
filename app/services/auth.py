import base64
import logging
from typing import Optional
from app.config.client import BookingApiClient
from app.config.settings import Settings

logger = logging.getLogger(__name__)


class AuthService:
    """Service for authentication."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def validate_jwt_format(self, token: str) -> bool:
        """Cheap pre-flight check"""
        try:
            parts = token.split(".")
            if len(parts) != 3:
                return False
            for part in parts:
                base64.urlsafe_b64decode(part + "====")
            return True
        except Exception as e:
            logger.debug(f"JWT format validation failed: {e}")
            return False

    async def verify_token(self, token: str) -> Optional[str]:
        try:
            async with BookingApiClient(
                self.settings.BOOKING_API_BASE_URL, token
            ) as client:
                data = await client.get_current_user()
                return str(data["id"])
        except Exception as e:
            logger.debug(f"Token verification failed: {e}")
            return None
