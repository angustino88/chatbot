"""FastAPI application: ``/ws/booking`` (chat) and ``/health``."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

import httpx
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from redis.asyncio import Redis

from app.conversation.store import RedisSessionStore
from app.labmango.client import LabMangoClient
from app.settings import Settings, get_settings
from app.transport.services import Services
from app.transport.websocket import Connection

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def build_services(settings: Settings) -> Services:
    llm_http = httpx.AsyncClient(
        proxy=settings.PROXY_URL or None,
        timeout=httpx.Timeout(settings.LLM_TIMEOUT_SECONDS, connect=5.0),
    )
    openai_client = AsyncOpenAI(
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY.get_secret_value(),
        http_client=llm_http,
        max_retries=1,
    )
    model = OpenAIChatModel(
        settings.MODEL_NAME, provider=OpenAIProvider(openai_client=openai_client)
    )

    # Compose sets REDIS_PASSWORD="" for the bundled Redis: send AUTH only when a password is set.
    password = (
        settings.REDIS_PASSWORD.get_secret_value() if settings.REDIS_PASSWORD else ""
    )
    redis = Redis(
        host=settings.REDIS_HOST,
        port=settings.REDIS_PORT,
        username=(settings.REDIS_USERNAME or None) if password else None,
        password=password or None,
        decode_responses=True,
    )
    store = RedisSessionStore(redis, ttl_seconds=settings.SESSION_TTL_SECONDS)

    client_factory = partial(
        LabMangoClient,
        settings.LABMANGO_API_URL,
        verify=settings.labmango_verify,
        timeout=settings.LABMANGO_TIMEOUT_SECONDS,
    )
    return Services(
        settings=settings,
        store=store,
        model=model,
        client_factory=client_factory,
        closers=[store.aclose, llm_http.aclose],
    )


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = services or build_services(get_settings())
        if not await app.state.services.store.ping():
            logger.error("Session store (Redis) is not reachable")
        yield
        await app.state.services.aclose()

    app = FastAPI(title="LabMango booking assistant", lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        store_ok = await request.app.state.services.store.ping()
        return JSONResponse(
            {"status": "ok" if store_ok else "degraded", "session_store": store_ok},
            status_code=200 if store_ok else 503,
        )

    @app.websocket("/ws/booking")
    async def booking(websocket: WebSocket) -> None:
        await Connection(websocket, websocket.app.state.services).serve()

    return app


app = create_app()
