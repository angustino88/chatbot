import logging
from fastapi import APIRouter, HTTPException
from app.dependencies import SessionServiceDep, RedisManagerDep
from app.utils.llm_metrics import get_llm_stats, reset_llm_stats

logger = logging.getLogger(__name__)

# Create router for session and health endpoints
router = APIRouter()


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, session_service: SessionServiceDep) -> dict:
    if await session_service.delete_session(session_id):
        return {"status": "deleted", "session_id": session_id}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/sessions")
async def list_sessions(session_service: SessionServiceDep) -> dict:
    """List all active sessions"""
    sessions = await session_service.list_all_sessions()
    active_connections = await session_service.count_active_connections()

    return {
        "total_sessions": len(sessions),
        "active_connections": active_connections,
        "sessions": sessions,
    }


@router.get("/health")
async def health_check(
    redis_manager: RedisManagerDep, session_service: SessionServiceDep
) -> dict:
    redis_healthy = await redis_manager.ping()
    session_keys = await redis_manager.keys("session:*") if redis_healthy else []
    active_connections = (
        await session_service.count_active_connections() if redis_healthy else 0
    )

    return {
        "status": "healthy" if redis_healthy else "degraded",
        "redis_connected": redis_healthy,
        "active_sessions": len(session_keys),
        "active_connections": active_connections,
    }


@router.get("/llm-stats")
async def llm_stats() -> dict:
    """Per-agent LLM latency / token usage since process start (or last reset)."""
    return get_llm_stats()


@router.delete("/llm-stats")
async def llm_stats_reset() -> dict:
    reset_llm_stats()
    return {"status": "reset"}