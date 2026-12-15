"""The chat model: Claude through the Anthropic API, or any OpenAI-compatible endpoint."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from app.settings import Settings


@dataclass
class ChatModel:
    model: Model
    settings: ModelSettings
    closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)


def build_chat_model(settings: Settings) -> ChatModel:
    if settings.LLM_PROVIDER == "anthropic":
        return _anthropic(settings)
    return _openai(settings)


def _anthropic(settings: Settings) -> ChatModel:
    from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

    client = AsyncAnthropic(
        api_key=settings.LLM_API_KEY.get_secret_value(),
        base_url=settings.LLM_BASE_URL or None,
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_retries=1,
        http_client=DefaultAsyncHttpxClient(proxy=settings.PROXY_URL)
        if settings.PROXY_URL
        else None,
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
    import httpx
    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    llm_http = httpx.AsyncClient(
        proxy=settings.PROXY_URL or None,
        timeout=httpx.Timeout(settings.LLM_TIMEOUT_SECONDS, connect=5.0),
    )
    client = AsyncOpenAI(
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY.get_secret_value(),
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
