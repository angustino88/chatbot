"""WebSocket message shapes spoken with the LabMango web chat widget.

Client → server: ``auth`` (first frame), ``user_message``, ``ping``, ``pong``.
Server → client: ``auth_success``, ``auth_error``, ``bot_message``, ``bot_state``, ``ping``, ``pong``,
``error``, ``session_cleared``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.assistant.clock import load_time_zone


def _now() -> str:
    return (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )


class AuthRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["auth"]
    token: str = Field(
        min_length=1, max_length=8192, description="The user's LabMango access token"
    )
    tab_id: str = Field(
        min_length=1, max_length=64, description="Client UUID, one per browser tab"
    )
    time_zone: str = Field(
        min_length=1,
        max_length=64,
        description="IANA zone: Intl.DateTimeFormat().resolvedOptions().timeZone",
    )

    @field_validator("time_zone")
    @classmethod
    def _known_zone(cls, value: str) -> str:
        load_time_zone(value)
        return value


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
