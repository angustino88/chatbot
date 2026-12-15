"""WebSocket message shapes. Compatible with the LabMango web chat widget.

Client → server: ``auth`` (first frame), ``user_message``, ``ping``, ``pong``.
Server → client: ``auth_success``, ``auth_error``, ``bot_message``, ``bot_state``, ``ping``, ``pong``,
``error``, ``session_cleared``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def _now() -> str:
    return (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )


class AuthRequest(BaseModel):
    type: Literal["auth"]
    token: str = Field(
        min_length=1, max_length=8192, description="The user's LabMango access token"
    )
    tab_id: str = Field(
        min_length=1, max_length=64, description="Client UUID, one per browser tab"
    )
    utc_offset_minutes: int | None = Field(
        default=None,
        ge=-14 * 60,
        le=14 * 60,
        description="-new Date().getTimezoneOffset()",
    )
    time_zone: str | None = Field(
        default=None,
        max_length=64,
        description="IANA zone, Intl.DateTimeFormat().resolvedOptions().timeZone. Preferred over the offset.",
    )


class AuthSuccess(BaseModel):
    type: Literal["auth_success"] = "auth_success"
    session_id: str


class AuthError(BaseModel):
    type: Literal["auth_error"] = "auth_error"
    message: str
    error_code: str


class BotState(BaseModel):
    type: Literal["bot_state"] = "bot_state"
    status: str
    node: str | None = None
    timestamp: str = Field(default_factory=_now)


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    message: str
    error_code: str | None = None


class Pong(BaseModel):
    type: Literal["pong"] = "pong"
    timestamp: str = Field(default_factory=_now)


PING = {"type": "ping"}
SESSION_CLEARED = {"type": "session_cleared"}
