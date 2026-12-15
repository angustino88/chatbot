import logging
from functools import lru_cache

import httpx
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from app.config.settings import get_settings

logger = logging.getLogger(__name__)
_http_client: httpx.AsyncClient | None = None


@lru_cache(maxsize=1)
def get_openai_client() -> AsyncOpenAI:
    """Get the configured OpenAI-compatible client."""
    global _http_client

    settings = get_settings()
    _http_client = httpx.AsyncClient(
        proxy=settings.PROXY_URL or None,
        timeout=httpx.Timeout(25.0, connect=5.0),
    )
    return AsyncOpenAI(
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY.get_secret_value(),
        http_client=_http_client,
        max_retries=1,
    )


@lru_cache(maxsize=1)
def get_model() -> OpenAIChatModel:
    """Get the chat model configured by the deployment."""
    settings = get_settings()
    provider = OpenAIProvider(openai_client=get_openai_client())
    return OpenAIChatModel(model_name=settings.MODEL_NAME, provider=provider)


model = get_model()


async def cleanup_llm_resources():
    """Close the shared HTTP client on shutdown."""
    global _http_client
    if _http_client:
        await _http_client.aclose()
        logger.info("Closed LLM HTTP client")
        _http_client = None