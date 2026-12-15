import logging
from typing import Optional, Protocol, runtime_checkable
from fastapi import WebSocket
from app.schemas.message import BotStateMessage

logger = logging.getLogger(__name__)

"""Agent status emitter — pushes real-time processing updates over WebSocket.

Architecture:
  - StatusEmitter is a Protocol (structural subtyping).  Graph nodes depend only
    on the protocol, never on a concrete class, so tests can inject a no-op.
  - WebSocketStatusEmitter is the production implementation that serialises a
    BotStateMessage and sends it over the active WebSocket connection.
  - NullStatusEmitter is the test/no-op implementation.
"""


@runtime_checkable
class StatusEmitter(Protocol):
    """Contract for pushing agent status messages to the client.

    Implementations must be safe to call from inside graph node coroutines.
    Errors must be swallowed — a failed status push must never abort the workflow.
    """

    async def emit(self, status: str, node: Optional[str] = None) -> None:
        """Send a status update.

        Args:
            status: Human-readable text shown to the user, e.g.
                    "Checking lab availability…"
            node:   Internal graph node name for debugging, e.g. "checking".
                    Optional — the client may ignore it.
        """
        ...


class WebSocketStatusEmitter:
    """Production StatusEmitter — sends BotStateMessage frames over WebSocket."""

    def __init__(self, websocket: WebSocket) -> None:
        self._ws = websocket

    async def emit(self, status: str, node: Optional[str] = None) -> None:
        """Serialise and push a BotStateMessage.

        Errors are logged and swallowed so a transient send failure never
        interrupts the agent workflow.
        """
        try:
            msg = BotStateMessage(status=status, node=node)
            await self._ws.send_json(msg.model_dump())
            logger.debug("Status emitted [node=%s]: %s", node, status)
        except Exception as e:
            # Non-fatal — the user just misses this one status update
            logger.warning("Failed to emit status '%s': %s", status, e)


class NullStatusEmitter:
    """No-op StatusEmitter for use in unit tests and offline scenarios."""

    async def emit(self, status: str, node: Optional[str] = None) -> None:
        logger.debug("NullStatusEmitter.emit [node=%s]: %s", node, status)
