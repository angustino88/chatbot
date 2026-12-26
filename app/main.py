"""FastAPI application: ``/ws/booking`` (chat), ``/knowledge/documents`` (administrators) and ``/health``."""

from __future__ import annotations

import hmac
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from redis.asyncio import Redis

from app.assistant.knowledge_base import KnowledgeBase
from app.assistant.llm import build_chat_model
from app.conversation.store import RedisSessionStore
from app.conversation.usage import RedisCounters, UsageMeter
from app.labmango.client import LabMangoClient
from app.settings import Settings, get_settings
from app.transport import documents
from app.transport.services import Services
from app.transport.websocket import Connection

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def build_services(settings: Settings) -> Services:
    chat = build_chat_model(settings)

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
        model=chat.model,
        model_settings=chat.settings,
        knowledge=KnowledgeBase(settings.knowledge_dir, settings.knowledge_upload_dir),
        meter=UsageMeter(
            RedisCounters(redis), retention_days=settings.USAGE_RETENTION_DAYS
        ),
        client_factory=client_factory,
        closers=[store.aclose, *chat.closers],
    )


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = services or build_services(get_settings())
        if not await app.state.services.store.ping():
            logger.error("Session store (Redis) is not reachable")
        # Read now, so the first question does not wait and unusable files show in the startup log
        await app.state.services.knowledge.library()
        yield
        await app.state.services.aclose()

    app = FastAPI(title="LabMango booking assistant", lifespan=lifespan)
    app.include_router(documents.router)
    app.add_exception_handler(documents.Refused, documents.refused)
    settings = services.settings if services else get_settings()
    if settings.cors_allowed_origins:
        # No cookies: the token comes in the Authorization header.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allowed_origins,
            allow_methods=["GET", "PUT", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        store_ok = await request.app.state.services.store.ping()
        return JSONResponse(
            {"status": "ok" if store_ok else "degraded", "session_store": store_ok},
            status_code=200 if store_ok else 503,
        )

    @app.get("/usage/summary")
    async def usage_summary(
        request: Request, days: int = Query(default=7, ge=1, le=90)
    ) -> JSONResponse:
        """Token usage and estimated cost per day. Needs ``Authorization: Bearer <USAGE_API_TOKEN>``."""
        services = request.app.state.services
        expected = services.settings.USAGE_API_TOKEN
        if expected is None:
            raise HTTPException(status_code=404)
        given = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not hmac.compare_digest(
            given.encode(), expected.get_secret_value().encode()
        ):
            raise HTTPException(status_code=401)
        summary = await services.meter.summary(days)
        budget = services.budget
        summary["budget"] = {
            "turn_max_model_requests": budget.turn_requests,
            "turn_max_tokens": budget.turn_tokens,
            "user_daily_max_tokens": budget.user_daily_tokens,
            "daily_max_cost_usd": budget.daily_cost_usd,
            "spent_today_usd": round(
                (await services.meter.everyone_today()).cost_usd, 4
            ),
        }
        summary["model"] = services.settings.MODEL_NAME
        return JSONResponse(summary)

    @app.websocket("/ws/booking")
    async def booking(websocket: WebSocket) -> None:
        await Connection(websocket, websocket.app.state.services).serve()

    return app


app = create_app()
