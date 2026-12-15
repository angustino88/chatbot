from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest
import respx

os.environ.setdefault("LLM_BASE_URL", "http://llm.test/v1")
os.environ.setdefault("LLM_API_KEY", "test-key")
os.environ.setdefault("MODEL_NAME", "test-model")

from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.assistant.clock import Clock
from app.conversation.engine import Conversation
from app.conversation.store import MemorySessionStore
from app.labmango.client import LabMangoClient
from app.labmango.models import CurrentUser

API = "http://labmango.test/api"
TZ = ZoneInfo("Asia/Ho_Chi_Minh")
TOKEN = "aaa.bbb.ccc"


def at(text: str) -> datetime:
    """Local (UTC+7) datetime in the tests' time zone."""
    return datetime.fromisoformat(text).replace(tzinfo=TZ)


def utc(text: str) -> str:
    """API form of a local test time: UTC with Z."""
    return at(text).astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")


def choice(value: str) -> dict[str, str]:
    return {"value": value, "label": value.replace("_", " ").capitalize()}


def booking_json(
    *,
    id: int = 41,
    code: str = "BK-0041",
    bench: tuple[int, str] = (7, "RF Bench 7"),
    starts: str = "2030-01-02T14:00",
    ends: str = "2030-01-02T16:00",
    status: str = "reserved",
    approval: str = "approved",
    project: tuple[int, str] | None = (3, "Radar X"),
    reason: str = "Antenna test",
) -> dict[str, Any]:
    return {
        "id": id,
        "booking_code": code,
        "creator": {"id": 5, "username": "alice", "display_name": "Alice"},
        "bench": {
            "id": bench[0],
            "uid": "00000000-0000-0000-0000-000000000007",
            "name": bench[1],
        },
        "starts_at": utc(starts),
        "ends_at": utc(ends),
        "completed_at": None,
        "status": choice(status),
        "approval_status": choice(approval),
        "project": {"id": project[0], "name": project[1]} if project else None,
        "reason": reason,
        "created_at": utc("2029-12-01T09:00"),
        "updated_at": utc("2029-12-01T09:00"),
    }


def check_json(
    *,
    bookable: bool = True,
    starts: str = "2030-01-02T14:00",
    ends: str = "2030-01-02T16:00",
    approval: str | None = "approved",
    problems: list[dict[str, Any]] | None = None,
    alternatives: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "data": {
            "results": [
                {
                    "starts_at": utc(starts),
                    "ends_at": utc(ends),
                    "is_bookable": bookable,
                    "approval_status": choice(approval)
                    if approval and bookable
                    else None,
                    "problems": problems or [],
                    "alternatives": alternatives or [],
                }
            ],
            "can_book_all": bookable,
        }
    }


POLICY = {
    "time_zone": "Asia/Ho_Chi_Minh",
    "min_duration_minutes": 30,
    "start_grace_minutes": 15,
    "approval_required_above_minutes": 240,
    "max_horizon_days": 60,
    "is_computing_required": False,
    "can_book_during_operator_downtime": False,
    "can_manage_others_bookings": False,
    "can_approve": False,
    "slot_watch": {"is_enabled": True, "lead_minutes": 15, "max_active": 5},
}

ME = {
    "id": 5,
    "username": "alice",
    "display_name": "Alice",
    "avatar_url": None,
    "groups": [],
}


def availability_json(
    bench: tuple[int, str] = (7, "RF Bench 7"), **window: str
) -> dict[str, Any]:
    return {
        "data": {
            "window_starts_at": utc(window.get("starts", "2030-01-02T14:00")),
            "window_ends_at": utc(window.get("ends", "2030-01-02T16:00")),
            "is_truncated": False,
            "benches": [
                {
                    "bench": {
                        "id": bench[0],
                        "uid": "00000000-0000-0000-0000-000000000007",
                        "name": bench[1],
                    },
                    "station": {
                        "id": 2,
                        "uid": "00000000-0000-0000-0000-000000000002",
                        "name": "Station A",
                    },
                    "room": {
                        "id": 1,
                        "uid": "00000000-0000-0000-0000-000000000001",
                        "name": "Room 101",
                    },
                    "type": {"id": 1, "name": "RF"},
                    "has_computing": True,
                    "is_fully_free": True,
                    "is_favorite": False,
                    "next_free_at": None,
                    "free_periods": [
                        {
                            "starts_at": utc(window.get("starts", "2030-01-02T14:00")),
                            "ends_at": utc(window.get("ends", "2030-01-02T16:00")),
                        }
                    ],
                    "busy_periods": [],
                }
            ],
        }
    }


Step = tuple[str, Any]


class Script:
    """A FunctionModel driven by a list of steps: ("tool", (name, args)) or ("text", "...").

    Records the tool results the model saw so tests can assert on them.
    """

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.seen: list[ModelMessage] = []
        self.model = FunctionModel(self._respond)

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.seen = messages
        kind, value = self.steps.pop(0)
        if kind == "tool":
            name, args = value
            return ModelResponse(
                parts=[ToolCallPart(tool_name=name, args=json.dumps(args))]
            )
        return ModelResponse(parts=[TextPart(content=value)])

    def tool_returns(self) -> list[Any]:
        return [
            part.content
            for msg in self.seen
            for part in getattr(msg, "parts", [])
            if part.part_kind == "tool-return"
        ]


@pytest.fixture
def api():
    with respx.mock(base_url=API, assert_all_called=False) as router:
        router.get("/labs/bench-bookings/policy").respond(json={"data": POLICY})
        yield router


@pytest.fixture
def clock() -> Clock:
    return Clock(TZ)


@pytest.fixture
async def client():
    c = LabMangoClient(API, TOKEN)
    yield c
    await c.aclose()


@pytest.fixture
def store() -> MemorySessionStore:
    return MemorySessionStore()


@pytest.fixture
def make_conversation(client, store, clock) -> Callable[[Script], Conversation]:
    def make(script: Script) -> Conversation:
        return Conversation(
            key="chatbot:v2:session:5:tab-1",
            store=store,
            client=client,
            user=CurrentUser.model_validate(ME),
            clock=clock,
            model=script.model,
        )

    return make


async def no_status(_: str) -> None:
    return None
