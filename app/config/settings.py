from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from the environment or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    BOOKING_API_BASE_URL: str = Field(
        default="http://127.0.0.1:8000/api", description="Upstream booking API URL"
    )

    REDIS_HOST: str = Field(default="127.0.0.1", description="Redis host")
    REDIS_PORT: int = Field(default=10210, description="Redis port")
    REDIS_USERNAME: str = Field(default="default", description="Redis username")
    REDIS_PASSWORD: SecretStr | None = Field(default=None, description="Redis password")
    REDIS_DECODE_RESPONSES: bool = Field(
        default=True, description="Decode Redis responses to strings"
    )

    MIN_BOOKING_DURATION_MINUTES: int = Field(default=30, ge=1)
    MAX_BOOKING_DURATION_MINUTES: int = Field(default=720, le=1440)
    DEFAULT_SEARCH_DAYS: int = Field(default=7, ge=1, le=30)
    MAX_RECOMMENDED_SLOTS: int = Field(default=3, ge=1, le=10)

    LAB_DATA_CACHE_TTL_SECONDS: int = Field(default=300, ge=0)
    SESSION_TTL_SECONDS: int = Field(default=1800, ge=60)
    HEARTBEAT_INTERVAL_SECONDS: int = Field(default=15, ge=5)
    HEARTBEAT_TIMEOUT_SECONDS: int = Field(default=10, ge=3)

    LLM_BASE_URL: str = Field(description="OpenAI-compatible API base URL")
    LLM_API_KEY: SecretStr = Field(
        min_length=1, description="API key for the configured LLM provider"
    )
    MODEL_NAME: str = Field(
        min_length=1, description="Model ID at the configured provider"
    )
    PROXY_URL: str | None = Field(default=None, description="Optional HTTP proxy URL")

    @field_validator("BOOKING_API_BASE_URL", "LLM_BASE_URL")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("API base URLs must start with http:// or https://")
        return value.rstrip("/")

    @field_validator("MAX_BOOKING_DURATION_MINUTES")
    @classmethod
    def validate_duration_range(cls, value: int, info) -> int:
        minimum = info.data.get("MIN_BOOKING_DURATION_MINUTES", 30)
        if value <= minimum:
            raise ValueError(
                f"MAX_BOOKING_DURATION_MINUTES ({value}) must be greater than "
                f"MIN_BOOKING_DURATION_MINUTES ({minimum})"
            )
        return value


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()