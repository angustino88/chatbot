"""Runtime configuration, read from the environment or a local ``.env`` file."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Request fields the chatbot itself fills in.
RESERVED_BODY_FIELDS = {"model", "messages", "system", "tools", "tool_choice", "stream"}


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
    LLM_PROVIDER: Literal["anthropic", "openai"] = Field(
        default="openai",
        description="anthropic: Claude through the Anthropic API; openai: any OpenAI-compatible API",
    )
    LLM_BASE_URL: str | None = Field(
        default=None,
        description="API base URL. Required for openai; optional for anthropic (defaults to the Anthropic API)",
    )
    LLM_API_KEY: SecretStr | None = Field(
        default=None,
        description="Provider or gateway API key. Optional when the gateway uses OAuth (LLM_OAUTH_TOKEN_URL) alone",
    )
    MODEL_NAME: str = Field(min_length=1, description="e.g. claude-haiku-5-5")
    PROXY_URL: str | None = Field(
        default=None, description="Optional HTTP proxy for LLM calls"
    )
    LLM_TIMEOUT_SECONDS: float = Field(default=45.0, gt=0)
    # Company gateway or proxy in front of the provider -------------------------
    LLM_AUTH_HEADER: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9-]{1,64}$",
        description="Send LLM_API_KEY in this header instead of the provider's own (e.g. api-key, X-Gateway-Key)",
    )
    LLM_AUTH_PREFIX: str = Field(
        default="",
        max_length=32,
        description="Word before the key in LLM_AUTH_HEADER, e.g. Bearer; empty sends the key alone",
    )
    LLM_EXTRA_HEADERS: dict[str, str] = Field(
        default_factory=dict,
        description='JSON object of headers added to every LLM request, e.g. {"X-Team": "lab"}',
    )
    LLM_EXTRA_QUERY: dict[str, str] = Field(
        default_factory=dict,
        description='JSON object of query parameters added to every LLM request, e.g. {"api-version": "2024-10-21"}',
    )
    LLM_TLS_VERIFY: bool = Field(
        default=True, description="Verify the LLM endpoint's TLS certificate"
    )
    LLM_CA_BUNDLE: str | None = Field(
        default=None,
        description="CA bundle path for a gateway with a private (company) CA",
    )
    # Mutual TLS: a client certificate the gateway checks
    LLM_CLIENT_CERT: str | None = Field(
        default=None,
        description="Client certificate (PEM) for a gateway that requires mutual TLS",
    )
    LLM_CLIENT_KEY: str | None = Field(
        default=None,
        description="Private key (PEM) of LLM_CLIENT_CERT, when it is not in the same file",
    )
    LLM_CLIENT_KEY_PASSWORD: SecretStr | None = None
    # OAuth 2.0 client credentials: a short-lived token sent as Authorization: Bearer
    LLM_OAUTH_TOKEN_URL: str | None = Field(
        default=None, description="Token endpoint; turns on OAuth for LLM requests"
    )
    LLM_OAUTH_CLIENT_ID: str | None = None
    LLM_OAUTH_CLIENT_SECRET: SecretStr | None = None
    LLM_OAUTH_SCOPE: str | None = Field(
        default=None, description="e.g. api://llm-gateway/.default"
    )
    LLM_OAUTH_AUDIENCE: str | None = Field(
        default=None,
        description="Sent as audience, for identity providers that need it",
    )
    LLM_OAUTH_CLIENT_AUTH: Literal["body", "basic"] = Field(
        default="body",
        description="How the client authenticates at the token endpoint: form fields or HTTP Basic",
    )
    LLM_MAX_OUTPUT_TOKENS: int = Field(
        default=4096,
        ge=256,
        description="Cap on one model response, thinking included",
    )
    LLM_EFFORT: Literal["off", "low", "medium", "high"] = Field(
        default="low",
        description="Anthropic only: how much the model thinks. low suits chat and short tool tasks; "
        "off sends no effort, for models that do not know the setting (Claude Haiku 4.5)",
    )
    LLM_PROMPT_CACHE: bool = Field(
        default=True,
        description="Anthropic only: cache the tool definitions and the conversation between calls",
    )

    # Endpoints that are only nearly compatible -----------------------------------
    LLM_MAX_TOKENS_FIELD: Literal["max_completion_tokens", "max_tokens"] = Field(
        default="max_completion_tokens",
        description="openai only: request field for the output cap; many self-hosted servers know only max_tokens",
    )
    LLM_STRICT_TOOLS: bool = Field(
        default=True,
        description="openai only: false leaves out the strict flag of tool definitions, for servers that refuse it",
    )
    LLM_EXTRA_BODY: dict[str, Any] = Field(
        default_factory=dict,
        description='JSON object of extra request body fields, e.g. {"chat_template_kwargs": {"thinking": false}}',
    )
    # A second endpoint, used while the first one is down ---------------------------
    LLM_FALLBACK: SecretStr | None = Field(
        default=None,
        description="JSON object with the second endpoint's own LLM_*, MODEL_NAME and PROXY_URL settings",
    )

    # Token budget (0 turns a limit off) ---------------------------------------
    TURN_MAX_MODEL_REQUESTS: int = Field(
        default=6, ge=1, description="Model calls allowed for one user message"
    )
    TURN_MAX_TOKENS: int = Field(
        default=100_000,
        ge=0,
        description="Input + output tokens allowed for one user message, all its model calls together",
    )
    USER_DAILY_MAX_TOKENS: int = Field(
        default=1_000_000, ge=0, description="Tokens one user may use per UTC day"
    )
    DAILY_MAX_COST_USD: float = Field(
        default=20.0,
        ge=0,
        description="Estimated spend allowed per UTC day, all users together",
    )

    # Prices in USD per million tokens, for the cost estimate (defaults: Claude Haiku 5.5, prompts up to 100K)
    PRICE_INPUT_PER_MTOK: float = Field(default=0.10, ge=0)
    PRICE_OUTPUT_PER_MTOK: float = Field(default=0.50, ge=0)
    PRICE_CACHE_READ_PER_MTOK: float = Field(default=0.01, ge=0)
    PRICE_CACHE_WRITE_PER_MTOK: float = Field(default=0.125, ge=0)

    # Usage report ------------------------------------------------------------
    USAGE_RETENTION_DAYS: int = Field(default=40, ge=1)
    USAGE_API_TOKEN: SecretStr | None = Field(
        default=None,
        description="Bearer token for GET /usage/summary; the endpoint is off when unset",
    )

    # Redis -------------------------------------------------------------------
    REDIS_HOST: str = "127.0.0.1"
    REDIS_PORT: int = 6379
    REDIS_USERNAME: str | None = None
    REDIS_PASSWORD: SecretStr | None = None

    # Conversation ------------------------------------------------------------
    SESSION_TTL_SECONDS: int = Field(default=1800, ge=60)
    HISTORY_MAX_TURNS: int = Field(
        default=12,
        ge=1,
        description="Most user turns of model history kept per session",
    )
    HISTORY_MAX_TOKENS: int = Field(
        default=8000,
        ge=0,
        description="Estimated tokens of history sent with a message; older tool results are shortened "
        "first, then old turns dropped (0 turns the limit off)",
    )
    TOOL_ROUTING: bool = Field(
        default=True,
        description="Offer the model only the tools the conversation is about; it can ask for the rest",
    )
    TURN_TIMEOUT_SECONDS: float = Field(default=90.0, gt=0)

    # Lab documents -------------------------------------------------------------
    KNOWLEDGE_DIR: str = Field(
        default="",
        description="Folder with the lab's policies, rules and procedures (.md, .txt, .docx, .pdf); every user "
        "of the assistant can read all of it",
    )
    KNOWLEDGE_UPLOAD_DIR: str = Field(
        default="",
        description="Writable folder for documents that lab administrators upload in LabMango. Empty turns "
        "uploading off",
    )
    CORS_ALLOWED_ORIGINS: str = Field(
        default="",
        description="Comma-separated origins of the LabMango web app, e.g. https://labmango.example.com. Browsers "
        "need it for the document pages; the chat does not",
    )

    # WebSocket ---------------------------------------------------------------
    AUTH_TIMEOUT_SECONDS: float = Field(default=10.0, gt=0)
    HEARTBEAT_INTERVAL_SECONDS: float = Field(default=15.0, ge=1)
    HEARTBEAT_TIMEOUT_SECONDS: float = Field(default=20.0, ge=1)

    @field_validator("LABMANGO_API_URL", "LLM_BASE_URL", "LLM_OAUTH_TOKEN_URL")
    @classmethod
    def _http_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")

    @model_validator(mode="after")
    def _llm_access_is_consistent(self) -> "Settings":
        if self.LLM_PROVIDER == "openai" and not self.LLM_BASE_URL:
            raise ValueError("LLM_BASE_URL is required when LLM_PROVIDER=openai")
        key_headers = {"authorization", "x-api-key", "api-key"}
        if self.LLM_AUTH_HEADER:
            key_headers.add(self.LLM_AUTH_HEADER.lower())
        if key_headers & {name.lower() for name in self.LLM_EXTRA_HEADERS}:
            raise ValueError(
                "Put the key in LLM_API_KEY (and LLM_AUTH_HEADER), not in LLM_EXTRA_HEADERS"
            )
        if self.llm_oauth:
            if not (self.LLM_OAUTH_CLIENT_ID and self.LLM_OAUTH_CLIENT_SECRET):
                raise ValueError(
                    "LLM_OAUTH_TOKEN_URL needs LLM_OAUTH_CLIENT_ID and LLM_OAUTH_CLIENT_SECRET"
                )
            # The token takes Authorization; a key alongside it needs a header of its own.
            if self.LLM_API_KEY and (
                not self.LLM_AUTH_HEADER
                or self.LLM_AUTH_HEADER.lower() == "authorization"
            ):
                raise ValueError(
                    "With OAuth, an LLM_API_KEY needs LLM_AUTH_HEADER other than Authorization "
                    "(e.g. Ocp-Apim-Subscription-Key)"
                )
        elif not self.LLM_API_KEY:
            raise ValueError(
                "LLM_API_KEY is required (or configure LLM_OAUTH_TOKEN_URL)"
            )
        if self.LLM_CLIENT_KEY and not self.LLM_CLIENT_CERT:
            raise ValueError("LLM_CLIENT_KEY needs LLM_CLIENT_CERT")
        if reserved := RESERVED_BODY_FIELDS & set(self.LLM_EXTRA_BODY):
            raise ValueError(f"LLM_EXTRA_BODY cannot set {', '.join(sorted(reserved))}")
        self.fallback_endpoint()  # a mistake in it stops the start, not the first outage
        return self

    def fallback_endpoint(self) -> "Settings | None":
        """Settings of the second endpoint. It never inherits the first one's keys, URL or headers."""
        if not self.LLM_FALLBACK or not self.LLM_FALLBACK.get_secret_value().strip():
            return None
        try:
            values = json.loads(self.LLM_FALLBACK.get_secret_value())
        except ValueError:
            values = None
        if not isinstance(values, dict):
            raise ValueError("LLM_FALLBACK must be a JSON object")
        known = {
            name
            for name in Settings.model_fields
            if name.startswith("LLM_") or name in {"MODEL_NAME", "PROXY_URL"}
        } - {"LLM_FALLBACK"}
        if unknown := set(values) - known:
            raise ValueError(
                f"LLM_FALLBACK has unknown settings: {', '.join(sorted(unknown))}"
            )
        limits = {
            "LLM_TIMEOUT_SECONDS": self.LLM_TIMEOUT_SECONDS,
            "LLM_MAX_OUTPUT_TOKENS": self.LLM_MAX_OUTPUT_TOKENS,
        }
        return _EndpointSettings(**{**limits, **values})

    @property
    def knowledge_dir(self) -> Path | None:
        return Path(self.KNOWLEDGE_DIR) if self.KNOWLEDGE_DIR else None

    @property
    def knowledge_upload_dir(self) -> Path | None:
        return Path(self.KNOWLEDGE_UPLOAD_DIR) if self.KNOWLEDGE_UPLOAD_DIR else None

    @property
    def cors_allowed_origins(self) -> list[str]:
        origins = (o.strip().rstrip("/") for o in self.CORS_ALLOWED_ORIGINS.split(","))
        return [o for o in origins if o]

    @property
    def llm_oauth(self) -> bool:
        return bool(self.LLM_OAUTH_TOKEN_URL)

    @property
    def labmango_verify(self) -> bool | str:
        if self.LABMANGO_CA_BUNDLE:
            return self.LABMANGO_CA_BUNDLE
        return self.LABMANGO_TLS_VERIFY


class _EndpointSettings(Settings):
    """Settings from explicit values only: the environment describes the first endpoint."""

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, **_):  # type: ignore[override]
        return (init_settings,)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
