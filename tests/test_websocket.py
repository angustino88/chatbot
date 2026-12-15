"""The /ws/booking protocol end to end, as the web chat widget speaks it."""

from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from app.assistant.actions import CONFIRM, CONFIRMATION_CHOICES
from app.conversation.store import MemorySessionStore
from app.labmango.client import LabMangoClient
from app.main import create_app
from app.settings import get_settings
from app.transport.services import Services
from tests.conftest import (
    API,
    ME,
    TOKEN,
    Script,
    availability_json,
    booking_json,
    check_json,
)

AUTH = {
    "type": "auth",
    "token": TOKEN,
    "tab_id": "tab-1",
    "time_zone": "Asia/Ho_Chi_Minh",
}


@pytest.fixture
def make_app(api):
    def make(script: Script | None = None, store: MemorySessionStore | None = None):
        services = Services(
            settings=get_settings(),
            store=store or MemorySessionStore(),
            model=(script or Script()).model,
            client_factory=lambda token: LabMangoClient(API, token),
        )
        return TestClient(create_app(services))

    return make


@contextmanager
def connect(client: TestClient, auth=AUTH):
    with client.websocket_connect("/ws/booking") as ws:
        ws.send_json(auth)
        yield ws


def bot_messages(ws, count: int = 1):
    """Read frames until ``count`` bot messages arrived, skipping bot_state progress frames."""
    out = []
    while len(out) < count:
        frame = ws.receive_json()
        if frame["type"] == "bot_message":
            out.append(frame)
        else:
            assert frame["type"] in ("bot_state", "ping"), frame
    return out


def test_auth_then_greeting(make_app, api):
    api.get("/users/me").respond(json={"data": ME})
    with make_app() as client, connect(client) as ws:
        assert ws.receive_json()["type"] == "auth_success"
        [greet] = bot_messages(ws)
        assert greet["text"].startswith("Hi Alice!") and greet["choices"] is None


def test_rejected_token(make_app, api):
    api.get("/users/me").respond(
        401,
        json={"error": {"code": "not_authenticated", "message": "No.", "details": []}},
    )
    with make_app() as client, connect(client) as ws:
        assert ws.receive_json() == {
            "type": "auth_error",
            "message": "Invalid or expired token.",
            "error_code": "INVALID_TOKEN",
        }


@pytest.mark.parametrize(
    "frame",
    [
        {**AUTH, "token": "not-a-jwt"},
        {**AUTH, "time_zone": "Mars/Olympus"},
        {k: v for k, v in AUTH.items() if k != "time_zone"},
        {**AUTH, "utc_offset_minutes": 420},
    ],
    ids=["not-a-jwt", "unknown-zone", "no-zone", "unknown-field"],
)
def test_malformed_auth(make_app, frame):
    with make_app() as client, connect(client, frame) as ws:
        assert ws.receive_json()["error_code"] == "INVALID_AUTH_FORMAT"


def test_ping_pong_and_exit(make_app, api):
    api.get("/users/me").respond(json={"data": ME})
    store = MemorySessionStore()
    with make_app(store=store) as client, connect(client) as ws:
        ws.receive_json()
        bot_messages(ws)
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
        ws.send_json({"type": "user_message", "text": "/exit"})
        assert ws.receive_json() == {"type": "session_cleared"}
    assert store.data == {}


def test_book_and_confirm_over_the_socket(make_app, api):
    api.get("/users/me").respond(json={"data": ME})
    api.post("/labs/bench-bookings/actions/check").respond(json=check_json())
    api.get("/labs/benches/availability").respond(json=availability_json())
    api.get("/labs/lab-projects/3").respond(
        json={"data": {"id": 3, "name": "Radar X", "code": None, "is_active": True}}
    )
    create = api.post("/labs/bench-bookings").respond(
        201, json={"data": booking_json()}
    )
    script = Script(
        (
            "tool",
            (
                "propose_new_booking",
                {
                    "bench_id": 7,
                    "starts_at": "2030-01-02T14:00",
                    "ends_at": "2030-01-02T16:00",
                    "project_id": 3,
                    "reason": "Antenna test",
                },
            ),
        ),
        ("text", "Please check and confirm."),
    )
    store = MemorySessionStore()
    with make_app(script, store) as client:
        with connect(client) as ws:
            ws.receive_json()
            bot_messages(ws)
            ws.send_json(
                {"type": "user_message", "text": "Book RF Bench 7 on 2 Jan 2030 14-16"}
            )
            [proposal] = bot_messages(ws)
            assert proposal["choices"] == CONFIRMATION_CHOICES

        # Reconnect: the proposal comes back with its buttons and can still be confirmed.
        with connect(client) as ws:
            ws.receive_json()
            [replayed] = bot_messages(ws)
            assert replayed == proposal
            ws.send_json({"type": "user_message", "text": CONFIRM})
            [done] = bot_messages(ws)
            assert done["is_complete"] is True and "BK-0041" in done["text"]
    assert create.call_count == 1


def test_sessions_are_per_user(make_app, api):
    """The same tab id under another user never sees the first user's conversation."""
    store = MemorySessionStore()
    me = api.get("/users/me")
    me.respond(json={"data": ME})
    with make_app(Script(("text", "Private answer.")), store) as client:
        with connect(client) as ws:
            ws.receive_json()
            bot_messages(ws)
            ws.send_json({"type": "user_message", "text": "hi"})
            bot_messages(ws)

        me.respond(
            json={"data": {**ME, "id": 6, "username": "bob", "display_name": "Bob"}}
        )
        with connect(client) as ws:
            ws.receive_json()
            [greet] = bot_messages(ws)
            assert greet["text"].startswith("Hi Bob!")


def test_health(make_app):
    with make_app() as client:
        assert client.get("/health").json() == {"status": "ok", "session_store": True}


def test_usage_summary_needs_its_token(api):
    from pydantic import SecretStr

    from app.conversation.usage import TurnRecord

    def app_with(token):
        settings = get_settings().model_copy(update={"USAGE_API_TOKEN": token})
        services = Services(
            settings=settings,
            store=MemorySessionStore(),
            model=Script().model,
            client_factory=lambda t: LabMangoClient(API, t),
        )
        return services, TestClient(create_app(services))

    _, client = app_with(None)
    with client:
        assert client.get("/usage/summary").status_code == 404

    services, client = app_with(SecretStr("s3cret"))
    with client:
        assert client.get("/usage/summary").status_code == 401
        wrong = {"Authorization": "Bearer nope"}
        assert client.get("/usage/summary", headers=wrong).status_code == 401
        client.portal.call(
            services.meter.record,
            TurnRecord(user_id=5, input_tokens=900, cost_usd=0.002),
        )
        ok = client.get(
            "/usage/summary?days=2", headers={"Authorization": "Bearer s3cret"}
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["totals"]["turns"] == 1 and body["totals"]["total_tokens"] == 900
        assert len(body["per_day"]) == 2
        assert body["budget"]["spent_today_usd"] == 0.002
        assert body["top_users"] == [{"user_id": 5, "tokens": 900}]
