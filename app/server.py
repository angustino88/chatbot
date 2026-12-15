import logging
from fastapi import FastAPI, WebSocket
from fastapi.concurrency import asynccontextmanager

from .config.llm import cleanup_llm_resources
from .dependencies import get_redis_dependency, ConnectionHandlerDep
from .handlers.http import router as http_router

# Configure logging at application level
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    force=True,  # Override any existing configuration
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle manager - handles startup and shutdown."""
    logger.info("Starting lab booking chatbot")

    # Test Redis connection on startup
    redis_manager = get_redis_dependency()
    if await redis_manager.ping():
        logger.info("Redis connection successful")
    else:
        logger.error("Redis connection failed!")

    yield

    # Cleanup on shutdown
    logger.info("Shutting down lab booking chatbot")
    await redis_manager.close()
    await cleanup_llm_resources()


app = FastAPI(lifespan=lifespan)

app.include_router(http_router)


@app.websocket("/ws/booking")
async def booking_ws(websocket: WebSocket, handler: ConnectionHandlerDep) -> None:
    """WebSocket endpoint for booking chat with dependency injection."""
    await handler.handle_connection(websocket)
