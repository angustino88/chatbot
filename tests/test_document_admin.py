"""/knowledge/documents: lab administrators manage the documents the assistant answers from."""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.assistant.knowledge_base import KnowledgeBase
from app.conversation.store import MemorySessionStore
from app.labmango.client import LabMangoClient
from app.main import create_app
from app.settings import Settings
from app.transport.documents import ADMIN_PERMISSION
from app.transport.services import Services
from tests.conftest import API, ME, TOKEN, Script

URL = "/knowledge/documents"
ORIGIN = "https://labmango.test"
RULES = b"# Lab rules\n## Food\nNo food at the benches.\n"


def me(*permissions: str) -> dict:
    labs = [{"value": p, "label": p} for p in permissions]
    return {"data": {**ME, "effective_permissions": {"labs": labs}}}


@pytest.fixture
def uploads(tmp_path):
    return tmp_path / "uploads"


@pytest.fixture
def make_client(api, uploads):
    api.get("/users/me").respond(json=me("dashboard.read", ADMIN_PERMISSION))

    def make(knowledge: KnowledgeBase | None = None) -> TestClient:
        services = Services(
            settings=Settings(_env_file=None, CORS_ALLOWED_ORIGINS=f" {ORIGIN}/ ,"),
            store=MemorySessionStore(),
            model=Script().model,
            client_factory=lambda token: LabMangoClient(API, token),
            knowledge=knowledge or KnowledgeBase(uploads=uploads),
        )
        return TestClient(
            create_app(services), headers={"Authorization": f"Bearer {TOKEN}"}
        )

    return make


def stored(uploads) -> list[str]:
    return sorted(p.name for p in uploads.iterdir())


def names(client) -> list[str]:
    return [d["name"] for d in client.get(URL).json()["data"]["documents"]]


def test_upload_list_replace_and_delete(make_client, uploads):
    with make_client() as client:
        first = client.get(URL).json()["data"]
        assert first["can_upload"] and ".pdf" in first["accepted_extensions"]
        assert {d["source"] for d in first["documents"]} == {"example"}

        added = client.put(f"{URL}/Lab rules.md", content=RULES)
        assert added.status_code == 200
        assert added.json()["data"] | {"modified_at": ""} == {
            "name": "Lab rules.md",
            "title": "Lab rules",
            "source": "upload",
            "size_bytes": len(RULES),
            "modified_at": "",
            "page_count": None,
            "is_used": True,
            "problem": None,
        }
        assert names(client) == ["Lab rules.md"]  # the examples step aside

        again = client.put(f"{URL}/Lab rules.md", content=b"Food is fine.")
        assert (again.status_code, again.json()["error"]["code"]) == (
            409,
            "document_exists",
        )
        assert (uploads / "Lab rules.md").read_bytes() == RULES
        client.put(f"{URL}/Lab rules.md?replace=true", content=b"Food is fine.")
        assert (uploads / "Lab rules.md").read_bytes() == b"Food is fine."

        assert client.delete(f"{URL}/Lab rules.md").status_code == 204
        assert client.delete(f"{URL}/Lab rules.md").status_code == 404
        assert stored(uploads) == []


async def test_the_chat_uses_an_upload_at_once(uploads):
    base = KnowledgeBase(uploads=uploads)
    assert "benches" not in str((await base.library()).search("food"))

    async def content():
        yield RULES

    await base.save("rules.md", content())
    assert "No food at the benches" in str((await base.library()).search("food"))


@pytest.mark.parametrize(
    ("response", "headers", "status"),
    [
        (httpx.Response(200, json=me("lab_operations.manage")), {}, 403),
        (httpx.Response(200, json={"data": ME}), {}, 403),  # permissions not reported
        (httpx.Response(401, json={"error": {"code": "x", "message": "x"}}), {}, 401),
        (httpx.ConnectError("down"), {}, 503),
        (httpx.Response(200, json=me(ADMIN_PERMISSION)), {"Authorization": ""}, 401),
    ],
)
def test_only_lab_administrators_get_in(
    api, make_client, uploads, response, headers, status
):
    with make_client() as client:
        route = api.get("/users/me")
        if isinstance(response, Exception):
            route.mock(side_effect=response)
        else:
            route.mock(return_value=response)
        (uploads / "kept.md").write_text("Kept.")
        for method, url in (
            ("GET", URL),
            ("PUT", f"{URL}/new.md"),
            ("DELETE", f"{URL}/kept.md"),
        ):
            answer = client.request(method, url, content=RULES, headers=headers)
            assert answer.status_code == status, method
            assert answer.json()["error"]["message"]
        assert stored(uploads) == ["kept.md"]


def test_a_file_that_cannot_be_read_never_replaces_a_good_one(
    make_client, uploads, monkeypatch
):
    monkeypatch.setattr("app.assistant.knowledge_base.MAX_FILE_BYTES", 100)
    with make_client() as client:
        client.put(f"{URL}/rules.md", content=RULES)
        for name, content, reason in (
            ("rules.md", b"", "no text"),
            ("rules.md", b"x" * 101, "larger than"),
            ("rules.docx", b"not a zip", "damaged"),
            ("rules.exe", b"MZ", ".exe is not supported"),
            (".hidden.md", RULES, "file name"),
            ("..%5Crules.md", RULES, "file name"),
            ("a%0Ab.md", RULES, "file name"),
            ("x" * 250 + ".md", RULES, "too long"),
        ):
            answer = client.put(f"{URL}/{name}?replace=true", content=content)
            assert answer.status_code == 422, name
            assert reason in answer.json()["error"]["message"]
        assert client.put(f"{URL}/..%2Frules.md", content=RULES).status_code == 404
        assert stored(uploads) == ["rules.md"]
        assert (uploads / "rules.md").read_bytes() == RULES
    assert [p.name for p in uploads.parent.iterdir()] == ["uploads"]


def test_files_in_the_servers_folder_are_listed_but_not_changed(
    make_client, tmp_path, uploads
):
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "policy.md").write_text("Ask first.")
    (folder / "old.doc").write_bytes(b"x")
    with make_client(KnowledgeBase(folder, uploads)) as client:
        listed = {d["name"]: d for d in client.get(URL).json()["data"]["documents"]}
        assert listed["policy.md"]["source"] == "folder"
        assert not listed["old.doc"]["is_used"] and listed["old.doc"]["problem"]
        assert client.delete(f"{URL}/policy.md").status_code == 404
        taken = client.put(f"{URL}/policy.md?replace=true", content=RULES)
        assert "server's documents folder" in taken.json()["error"]["message"]
    assert (folder / "policy.md").read_text() == "Ask first."


def test_uploading_can_be_off(make_client, tmp_path):
    with make_client(KnowledgeBase(tmp_path)) as client:
        assert client.get(URL).json()["data"]["can_upload"] is False
        answer = client.put(f"{URL}/rules.md", content=RULES)
        assert answer.json()["error"]["code"] == "uploads_disabled"
        assert client.delete(f"{URL}/rules.md").status_code == 409


def test_leftovers_of_a_stopped_server_are_removed(uploads):
    uploads.mkdir()
    (uploads / ".upload-1.pdf").write_bytes(b"half")
    KnowledgeBase(uploads=uploads)
    assert stored(uploads) == []


def test_only_the_web_app_may_call_from_a_browser(make_client):
    preflight = {
        "Access-Control-Request-Method": "PUT",
        "Access-Control-Request-Headers": "authorization,content-type",
    }
    with make_client() as client:
        ours = client.options(f"{URL}/a.md", headers={"Origin": ORIGIN, **preflight})
        assert ours.headers["access-control-allow-origin"] == ORIGIN
        other = client.options(
            f"{URL}/a.md", headers={"Origin": "https://evil.test", **preflight}
        )
        assert "access-control-allow-origin" not in other.headers
