"""The chat model: Claude through the Anthropic API, or any OpenAI-compatible endpoint."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from app.settings import Settings


@dataclass
class ChatModel:
    model: Model
    settings: ModelSettings
    closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)


# Headers the SDKs put the key in. A gateway gets the key only in LLM_AUTH_HEADER.
SDK_KEY_HEADERS = ("authorization", "x-api-key", "api-key")
# What the SDKs are given as key when a gateway reads it from another header: never sent.
PLACEHOLDER_KEY = "sent-by-gateway-auth"


class GatewayAuth(httpx.Auth):
    """Moves the API key into the gateway's header (e.g. ``api-key: <key>``) on every request."""

    def __init__(self, header: str, prefix: str, key: str) -> None:
        self.header = header
        self.value = f"{prefix} {key}" if prefix else key

    def auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response, None]:
        for name in SDK_KEY_HEADERS:
            request.headers.pop(name, None)
        request.headers[self.header] = self.value
        yield request


def _http_options(settings: Settings) -> dict[str, Any]:
    """httpx client options shared by both providers: proxy, TLS and gateway auth."""
    options: dict[str, Any] = {"verify": settings.llm_verify}
    if settings.PROXY_URL:
        options["proxy"] = settings.PROXY_URL
    if settings.LLM_AUTH_HEADER:
        options["auth"] = GatewayAuth(
            settings.LLM_AUTH_HEADER,
            settings.LLM_AUTH_PREFIX,
            settings.LLM_API_KEY.get_secret_value(),
        )
    return options


def _sdk_key(settings: Settings) -> str:
    if settings.LLM_AUTH_HEADER:
        return PLACEHOLDER_KEY
    return settings.LLM_API_KEY.get_secret_value()


def build_chat_model(settings: Settings) -> ChatModel:
    if settings.LLM_PROVIDER == "anthropic":
        return _anthropic(settings)
    return _openai(settings)


def _anthropic(settings: Settings) -> ChatModel:
    from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

    client = AsyncAnthropic(
        api_key=_sdk_key(settings),
        base_url=settings.LLM_BASE_URL or None,
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_retries=1,
        default_headers=settings.LLM_EXTRA_HEADERS or None,
        default_query=settings.LLM_EXTRA_QUERY or None,
        http_client=DefaultAsyncHttpxClient(**_http_options(settings)),
    )
    model = AnthropicModel(
        settings.MODEL_NAME, provider=AnthropicProvider(anthropic_client=client)
    )
    model_settings = AnthropicModelSettings(
        max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
        anthropic_effort=settings.LLM_EFFORT,
    )
    if settings.LLM_PROMPT_CACHE:
        # Tools come first in the prompt and never change: one breakpoint there. The instructions hold the
        # current minute, so the conversation breakpoint pays off between the model calls of one turn.
        model_settings["anthropic_cache_tool_definitions"] = True
        model_settings["anthropic_cache_messages"] = True
    return ChatModel(model=model, settings=model_settings, closers=[client.close])


def _openai(settings: Settings) -> ChatModel:
    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    llm_http = httpx.AsyncClient(
        timeout=httpx.Timeout(settings.LLM_TIMEOUT_SECONDS, connect=5.0),
        **_http_options(settings),
    )
    client = AsyncOpenAI(
        base_url=settings.LLM_BASE_URL,
        api_key=_sdk_key(settings),
        default_headers=settings.LLM_EXTRA_HEADERS or None,
        default_query=settings.LLM_EXTRA_QUERY or None,
        http_client=llm_http,
        max_retries=1,
    )
    model = OpenAIChatModel(
        settings.MODEL_NAME, provider=OpenAIProvider(openai_client=client)
    )
    return ChatModel(
        model=model,
        settings=ModelSettings(max_tokens=settings.LLM_MAX_OUTPUT_TOKENS),
        closers=[llm_http.aclose],
    )
