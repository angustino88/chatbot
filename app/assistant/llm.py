"""The chat model: Claude through the Anthropic API, or any OpenAI-compatible endpoint.

Either can sit behind a company gateway: the key in a header of the gateway's choice, extra headers and query
parameters, a company CA, a client certificate (mutual TLS), and OAuth 2.0 client-credentials tokens. A second
endpoint can stand in while the first one is down.
"""

from __future__ import annotations

import asyncio
import logging
import ssl
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any

import certifi
import httpx
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelAPIError,
    ModelHTTPError,
)
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.settings import ModelSettings

from app.settings import Settings

logger = logging.getLogger(__name__)


@dataclass
class ChatModel:
    model: Model
    settings: ModelSettings
    closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)


# Headers the SDKs put the key in. With a gateway, they are replaced by what the gateway expects.
SDK_KEY_HEADERS = ("authorization", "x-api-key", "api-key")
# What the SDKs are given as key when the gateway gets its credentials another way: never sent.
PLACEHOLDER_KEY = "sent-by-gateway-auth"
# Renew an OAuth token this long before it expires (or at half its lifetime, if that is shorter).
TOKEN_RENEW_SECONDS = 60


class TokenError(RuntimeError):
    """The token endpoint did not issue a token."""


class TokenSource:
    """OAuth 2.0 client-credentials token, fetched when needed and reused until shortly before it expires."""

    def __init__(
        self,
        settings: Settings,
        http: httpx.AsyncClient,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        assert settings.LLM_OAUTH_TOKEN_URL and settings.LLM_OAUTH_CLIENT_ID
        assert settings.LLM_OAUTH_CLIENT_SECRET
        self.url = settings.LLM_OAUTH_TOKEN_URL
        self.client_id = settings.LLM_OAUTH_CLIENT_ID
        self.client_secret = settings.LLM_OAUTH_CLIENT_SECRET.get_secret_value()
        self.scope = settings.LLM_OAUTH_SCOPE
        self.audience = settings.LLM_OAUTH_AUDIENCE
        self.client_auth = settings.LLM_OAUTH_CLIENT_AUTH
        self.http = http
        self.clock = clock
        self._token: str | None = None
        self._renew_at = 0.0
        self._lock = asyncio.Lock()

    async def token(self) -> str:
        async with self._lock:  # one fetch, however many requests wait for it
            if self._token is None or self.clock() >= self._renew_at:
                await self._fetch()
            assert self._token is not None
            return self._token

    def invalidate(self, token: str) -> None:
        """The gateway refused ``token``: fetch a new one next time (unless another request already did)."""
        if self._token == token:
            self._token = None

    async def _fetch(self) -> None:
        form = {"grant_type": "client_credentials"}
        if self.scope:
            form["scope"] = self.scope
        if self.audience:
            form["audience"] = self.audience
        auth: httpx.Auth | None = None
        if self.client_auth == "basic":
            auth = httpx.BasicAuth(self.client_id, self.client_secret)
        else:
            form |= {"client_id": self.client_id, "client_secret": self.client_secret}
        try:
            response = await self.http.post(self.url, data=form, auth=auth)
        except httpx.HTTPError as exc:
            raise TokenError(
                f"Token endpoint unreachable: {type(exc).__name__}"
            ) from exc
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code != 200 or not body.get("access_token"):
            error = body.get("error") if isinstance(body, dict) else None
            raise TokenError(
                f"Token endpoint answered {response.status_code}"
                + (f" ({error})" if error else "")
            )
        lifetime = float(body.get("expires_in") or 3600)
        self._token = str(body["access_token"])
        self._renew_at = self.clock() + max(
            lifetime - TOKEN_RENEW_SECONDS, lifetime / 2
        )
        logger.info("LLM gateway token issued, valid %.0f s", lifetime)


class GatewayAuth(httpx.Auth):
    """Puts the gateway's credentials on every request: the key in its header, and/or an OAuth token.

    The SDK's own key headers are removed first. A 401 with a token renews the token once and retries.
    """

    requires_request_body = True  # the request is sent again after a 401

    def __init__(
        self, headers: dict[str, str] | None = None, tokens: TokenSource | None = None
    ) -> None:
        self.headers = headers or {}
        self.tokens = tokens

    def sync_auth_flow(self, request: httpx.Request):
        raise RuntimeError("GatewayAuth works with async clients only")

    async def async_auth_flow(self, request: httpx.Request):
        for name in SDK_KEY_HEADERS:
            request.headers.pop(name, None)
        request.headers.update(self.headers)
        if self.tokens is None:
            yield request
            return
        token = await self.tokens.token()
        request.headers["Authorization"] = f"Bearer {token}"
        response = yield request
        if response.status_code == 401:
            self.tokens.invalidate(token)
            request.headers["Authorization"] = f"Bearer {await self.tokens.token()}"
            yield request


def _verify(settings: Settings) -> bool | ssl.SSLContext:
    """TLS for the gateway: the company CA, and a client certificate when it requires mutual TLS."""
    if not (settings.LLM_CA_BUNDLE or settings.LLM_CLIENT_CERT):
        return settings.LLM_TLS_VERIFY
    context = ssl.create_default_context(
        cafile=settings.LLM_CA_BUNDLE or certifi.where()
    )
    if not settings.LLM_TLS_VERIFY and not settings.LLM_CA_BUNDLE:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    if settings.LLM_CLIENT_CERT:
        password = settings.LLM_CLIENT_KEY_PASSWORD
        context.load_cert_chain(
            settings.LLM_CLIENT_CERT,
            settings.LLM_CLIENT_KEY,
            password.get_secret_value() if password else None,
        )
    return context


@dataclass
class Connection:
    """httpx options shared by both providers, and what to close at shutdown."""

    options: dict[str, Any]
    closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)


def _connection(settings: Settings) -> Connection:
    verify = _verify(settings)
    options: dict[str, Any] = {"verify": verify}
    if settings.PROXY_URL:
        options["proxy"] = settings.PROXY_URL
    connection = Connection(options)

    headers: dict[str, str] = {}
    if settings.LLM_AUTH_HEADER and settings.LLM_API_KEY:
        key = settings.LLM_API_KEY.get_secret_value()
        prefix = settings.LLM_AUTH_PREFIX
        headers[settings.LLM_AUTH_HEADER] = f"{prefix} {key}" if prefix else key
    tokens = None
    if settings.llm_oauth:
        token_http = httpx.AsyncClient(
            verify=verify,
            proxy=settings.PROXY_URL or None,
            timeout=httpx.Timeout(15.0, connect=5.0),
        )
        connection.closers.append(token_http.aclose)
        tokens = TokenSource(settings, token_http)
    if headers or tokens:
        options["auth"] = GatewayAuth(headers, tokens)
    return connection


def _sdk_key(settings: Settings) -> str:
    if settings.LLM_AUTH_HEADER or settings.llm_oauth or not settings.LLM_API_KEY:
        return PLACEHOLDER_KEY
    return settings.LLM_API_KEY.get_secret_value()


# How long a failed endpoint is left alone before it is tried again.
COOL_DOWN_SECONDS = 60
# The request itself is wrong, or too large: another endpoint would be sent the same mistake.
NOT_AN_OUTAGE = frozenset({400, 413, 422})


def _is_outage(exc: Exception) -> bool:
    if isinstance(exc, ModelHTTPError):
        return exc.status_code not in NOT_AN_OUTAGE
    return isinstance(exc, ModelAPIError)


class FailoverModel(FallbackModel):
    """Tries the endpoints in order, and leaves one that just failed for last.

    Without the pause, every model call of a turn would wait for the dead endpoint's timeout again. Each
    endpoint keeps its own settings (effort, extra body fields) on its model.
    """

    def __init__(
        self, *models: Model, clock: Callable[[], float] = time.monotonic
    ) -> None:
        super().__init__(models[0], *models[1:], fallback_on=_is_outage)
        self._clock = clock
        self._retry_at = [0.0] * len(models)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        now = self._clock()
        # Rested endpoints first, in order; one that just failed only when nothing else is left.
        order = sorted(range(len(self.models)), key=lambda i: self._retry_at[i] > now)
        failures: list[Exception] = []
        for i in order:
            model = self.models[i]
            try:
                response = await model.request(
                    messages, model_settings, model_request_parameters
                )
            except Exception as exc:
                if not _is_outage(exc):
                    raise
                status = getattr(exc, "status_code", None)
                logger.warning(
                    "LLM endpoint %d (%s) failed: %s",
                    i + 1,
                    model.model_name,
                    status or type(exc).__name__,
                )
                self._retry_at[i] = self._clock() + COOL_DOWN_SECONDS
                failures.append(exc)
                continue
            self._retry_at[i] = 0.0
            return response
        raise FallbackExceptionGroup("Every LLM endpoint failed", failures)


def build_chat_model(settings: Settings) -> ChatModel:
    second = settings.fallback_endpoint()
    if second is None:
        return build_endpoint(settings)
    # No retry on the same endpoint: the other one is the retry, and the turn has a time limit.
    chats = [build_endpoint(s, max_retries=0) for s in (settings, second)]
    return ChatModel(
        model=FailoverModel(*(chat.model for chat in chats)),
        settings=ModelSettings(),
        closers=[close for chat in chats for close in chat.closers],
    )


def build_endpoint(settings: Settings, max_retries: int = 1) -> ChatModel:
    """The model of one endpoint, ignoring LLM_FALLBACK."""
    if settings.LLM_PROVIDER == "anthropic":
        return _anthropic(settings, max_retries)
    return _openai(settings, max_retries)


def _anthropic(settings: Settings, max_retries: int) -> ChatModel:
    from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

    connection = _connection(settings)
    client = AsyncAnthropic(
        api_key=_sdk_key(settings),
        base_url=settings.LLM_BASE_URL or None,
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_retries=max_retries,
        default_headers=settings.LLM_EXTRA_HEADERS or None,
        default_query=settings.LLM_EXTRA_QUERY or None,
        http_client=DefaultAsyncHttpxClient(**connection.options),
    )
    model_settings = AnthropicModelSettings(max_tokens=settings.LLM_MAX_OUTPUT_TOKENS)
    if settings.LLM_EFFORT != "off":
        model_settings["anthropic_effort"] = settings.LLM_EFFORT
    if settings.LLM_EXTRA_BODY:
        model_settings["extra_body"] = settings.LLM_EXTRA_BODY
    if settings.LLM_PROMPT_CACHE:
        # The prompt is tools, instructions, conversation. The first two stay the same while a conversation
        # keeps its skills, and history only grows until it is shortened, so all three are worth a breakpoint.
        model_settings["anthropic_cache_tool_definitions"] = True
        model_settings["anthropic_cache_instructions"] = True
        model_settings["anthropic_cache_messages"] = True
    model = AnthropicModel(
        settings.MODEL_NAME,
        provider=AnthropicProvider(anthropic_client=client),
        settings=model_settings,
    )
    return ChatModel(
        model=model,
        settings=model_settings,
        closers=[client.close, *connection.closers],
    )


def _openai(settings: Settings, max_retries: int) -> ChatModel:
    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.openai import OpenAIProvider

    connection = _connection(settings)
    llm_http = httpx.AsyncClient(
        timeout=httpx.Timeout(settings.LLM_TIMEOUT_SECONDS, connect=5.0),
        **connection.options,
    )
    client = AsyncOpenAI(
        base_url=settings.LLM_BASE_URL,
        api_key=_sdk_key(settings),
        default_headers=settings.LLM_EXTRA_HEADERS or None,
        default_query=settings.LLM_EXTRA_QUERY or None,
        http_client=llm_http,
        max_retries=max_retries,
    )
    provider = OpenAIProvider(openai_client=client)
    profile = OpenAIModelProfile.from_profile(
        provider.model_profile(settings.MODEL_NAME)
    )
    if not settings.LLM_STRICT_TOOLS:
        profile = replace(profile, openai_supports_strict_tool_definition=False)

    model_settings = ModelSettings()
    body = dict(settings.LLM_EXTRA_BODY)
    if settings.LLM_MAX_TOKENS_FIELD == "max_tokens":
        body["max_tokens"] = settings.LLM_MAX_OUTPUT_TOKENS
    else:
        model_settings["max_tokens"] = settings.LLM_MAX_OUTPUT_TOKENS
    if body:
        model_settings["extra_body"] = body
    model = OpenAIChatModel(
        settings.MODEL_NAME, provider=provider, profile=profile, settings=model_settings
    )
    return ChatModel(
        model=model,
        settings=model_settings,
        closers=[llm_http.aclose, *connection.closers],
    )
