from functools import lru_cache
from typing import Annotated
from fastapi import Depends
from app.config.redis import RedisManager, get_redis
from app.config.settings import Settings, get_settings
from app.core.orchestrator import Orchestrator
from app.services.session import SessionService
from app.services.auth import AuthService
from app.handlers.connection import ConnectionHandler
from app.handlers.authenticator import Authenticator
from app.handlers.session_manager import SessionManager


# Core infrastructure dependencies
def get_redis_dependency() -> RedisManager:
    return get_redis()


def get_settings_dependency() -> Settings:
    return get_settings()


# Service dependencies
def get_auth_service(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> AuthService:
    return AuthService(settings=settings)


def get_session_service(
    redis_manager: Annotated[RedisManager, Depends(get_redis_dependency)],
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> SessionService:
    return SessionService(redis_manager=redis_manager, settings=settings)


# WebSocket component dependencies
def get_authenticator(
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
) -> Authenticator:
    return Authenticator(auth_service=auth_service)


def get_session_manager(
    session_service: Annotated[SessionService, Depends(get_session_service)],
) -> SessionManager:
    return SessionManager(session_service=session_service)


@lru_cache(maxsize=1)
def get_orchestrator() -> Orchestrator:
    """Singleton Orchestrator — handlers and intent agent are created once at startup."""
    from app.config.llm import get_model
    from app.capabilities.booking.create import BookingCreateHandler
    from app.capabilities.booking.update import BookingUpdateHandler
    from app.capabilities.booking.cancel import BookingCancelHandler
    from app.capabilities.booking.list import BookingListHandler
    from app.capabilities.policy.handler import PolicyQAHandler
    from app.capabilities.smalltalk.handler import SmallTalkHandler
    from app.capabilities.lab_status.handler import LabStatusHandler

    model = get_model()
    handlers = {
        BookingCreateHandler.capability: BookingCreateHandler(model),
        BookingUpdateHandler.capability: BookingUpdateHandler(model),
        BookingCancelHandler.capability: BookingCancelHandler(),
        BookingListHandler.capability: BookingListHandler(),
        PolicyQAHandler.capability: PolicyQAHandler(model),
        SmallTalkHandler.capability: SmallTalkHandler(model),
        LabStatusHandler.capability: LabStatusHandler(),
    }
    return Orchestrator(handlers=handlers, model=model)


def get_connection_handler(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
    redis_manager: Annotated[RedisManager, Depends(get_redis_dependency)],
    authenticator: Annotated[Authenticator, Depends(get_authenticator)],
    session_manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> ConnectionHandler:
    return ConnectionHandler(
        settings=settings,
        redis_manager=redis_manager,
        authenticator=authenticator,
        session_manager=session_manager,
        orchestrator=get_orchestrator(),
    )


# Type aliases for cleaner handler signatures
RedisManagerDep = Annotated[RedisManager, Depends(get_redis_dependency)]
SettingsDep = Annotated[Settings, Depends(get_settings_dependency)]
AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]
SessionServiceDep = Annotated[SessionService, Depends(get_session_service)]
ConnectionHandlerDep = Annotated[ConnectionHandler, Depends(get_connection_handler)]
