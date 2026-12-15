"""Runtime configuration, read from the environment or a local ``.env`` file."""

from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    # LabMango backend -------------------------------------------------------
    LABMANGO_API_URL: str = Field(
        default="http://127.0.0.1:8000/api",
        # BOOKING_API_BASE_URL is the pre-v2 name; still read so old .env files keep working.
        validation_alias=AliasChoices("LABMANGO_API_URL", "BOOKING_API_BASE_URL"),
        description="LabMango REST API root, including the /api prefix",
    )
    LABMANGO_TLS_VERIFY: bool = Field(
        default=True, description="Verify the backend's TLS certificate"
    )
    LABMANGO_CA_BUNDLE: str | None = Field(
        default=None, description="Optional CA bundle path for a private backend CA"
    )
    LABMANGO_TIMEOUT_SECONDS: float = Field(default=20.0, gt=0)

    # LLM ---------------------------------------------------------------------
    LLM_BASE_URL: str = Field(description="OpenAI-compatible API base URL")
    LLM_API_KEY: SecretStr = Field(min_length=1)
    MODEL_NAME: str = Field(min_length=1)
    PROXY_URL: str | None = Field(
        default=None, description="Optional HTTP proxy for LLM calls"
    )
    LLM_TIMEOUT_SECONDS: float = Field(default=45.0, gt=0)

    # Redis -------------------------------------------------------------------
    REDIS_HOST: str = "127.0.0.1"
    REDIS_PORT: int = 6379
    REDIS_USERNAME: str | None = None
    REDIS_PASSWORD: SecretStr | None = None

    # Conversation ------------------------------------------------------------
    SESSION_TTL_SECONDS: int = Field(default=1800, ge=60)
    HISTORY_MAX_TURNS: int = Field(
        default=12, ge=1, description="User turns of model history kept per session"
    )
    TURN_TIMEOUT_SECONDS: float = Field(default=90.0, gt=0)

    # WebSocket ---------------------------------------------------------------
    AUTH_TIMEOUT_SECONDS: float = Field(default=10.0, gt=0)
    HEARTBEAT_INTERVAL_SECONDS: float = Field(default=15.0, ge=1)
    HEARTBEAT_TIMEOUT_SECONDS: float = Field(default=20.0, ge=1)

    @field_validator("LABMANGO_API_URL", "LLM_BASE_URL")
    @classmethod
    def _http_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")

    @property
    def labmango_verify(self) -> bool | str:
        if self.LABMANGO_CA_BUNDLE:
            return self.LABMANGO_CA_BUNDLE
        return self.LABMANGO_TLS_VERIFY


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
