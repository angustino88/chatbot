"""The LLM behind a company gateway: key header, extra headers and query, for both providers."""

import asyncio
import json
import shutil
import ssl
import subprocess

import httpx
import pytest
import respx
from pydantic import SecretStr, ValidationError
from pydantic_ai import Agent

from app.assistant.llm import PLACEHOLDER_KEY, TokenError, TokenSource, build_chat_model
from app.settings import Settings, get_settings

KEY = "real-gateway-key"

OPENAI_REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gw-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "pong"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
}
ANTHROPIC_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "pong"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 3},
}


def gateway_settings(**update) -> Settings:
    return get_settings().model_copy(
        update={
            "LLM_API_KEY": SecretStr(KEY),
            "LLM_AUTH_HEADER": "X-Gateway-Key",
            "LLM_AUTH_PREFIX": "",
            "LLM_EXTRA_HEADERS": {"X-Team": "lab-chatbot"},
            "LLM_EXTRA_QUERY": {"api-version": "2024-10-21"},
            **update,
        }
    )


async def ask(settings: Settings) -> tuple[str, object]:
    chat = build_chat_model(settings)
    result = await Agent(chat.model).run("ping", model_settings=chat.settings)
    for close in chat.closers:
        await close()
    return result.output, result.usage()


def assert_key_only_in_gateway_header(request, header: str, value: str) -> None:
    headers = {name.lower(): v for name, v in request.headers.items()}
    assert headers[header.lower()] == value
    for name in ("authorization", "x-api-key", "api-key"):
        if name != header.lower():
            assert name not in headers, name
    assert PLACEHOLDER_KEY not in str(request.headers)
    assert headers["x-team"] == "lab-chatbot"
    assert request.url.params["api-version"] == "2024-10-21"


async def test_openai_compatible_gateway():
    settings = gateway_settings(
        LLM_PROVIDER="openai",
        LLM_BASE_URL="https://gw.test/openai/v1",
        MODEL_NAME="gw-model",
    )
    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://gw.test/openai/v1/chat/completions").respond(
            json=OPENAI_REPLY
        )
        output, usage = await ask(settings)
    assert output == "pong" and usage.input_tokens == 12
    assert_key_only_in_gateway_header(route.calls.last.request, "X-Gateway-Key", KEY)


async def test_anthropic_gateway_with_a_prefixed_header():
    settings = gateway_settings(
        LLM_PROVIDER="anthropic",
        LLM_BASE_URL="https://gw.test/anthropic",
        MODEL_NAME="claude-haiku-5-5",
        LLM_AUTH_HEADER="Authorization",
        LLM_AUTH_PREFIX="Token",
    )
    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://gw.test/anthropic/v1/messages").respond(
            json=ANTHROPIC_REPLY
        )
        output, usage = await ask(settings)
    assert output == "pong" and usage.output_tokens == 3
    assert_key_only_in_gateway_header(
        route.calls.last.request, "Authorization", f"Token {KEY}"
    )


async def test_without_a_gateway_header_the_provider_header_is_used():
    settings = get_settings().model_copy(
        update={
            "LLM_PROVIDER": "anthropic",
            "LLM_BASE_URL": "https://gw.test/anthropic",
            "LLM_API_KEY": SecretStr(KEY),
            "MODEL_NAME": "claude-haiku-5-5",
        }
    )
    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://gw.test/anthropic/v1/messages").respond(
            json=ANTHROPIC_REPLY
        )
        await ask(settings)
    assert route.calls.last.request.headers["x-api-key"] == KEY


def test_a_key_in_extra_headers_is_refused(monkeypatch):
    monkeypatch.setenv("LLM_EXTRA_HEADERS", '{"Authorization": "Bearer oops"}')
    with pytest.raises(ValidationError, match="not in LLM_EXTRA_HEADERS"):
        Settings()


def test_gateway_settings_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_AUTH_HEADER", "api-key")
    monkeypatch.setenv("LLM_EXTRA_HEADERS", '{"X-Team": "lab"}')
    monkeypatch.setenv("LLM_EXTRA_QUERY", '{"api-version": "2024-10-21"}')
    monkeypatch.setenv("LLM_CA_BUNDLE", "/etc/ssl/company-ca.pem")
    settings = Settings()
    assert settings.LLM_EXTRA_HEADERS == {"X-Team": "lab"}
    assert settings.LLM_EXTRA_QUERY == {"api-version": "2024-10-21"}
    assert settings.LLM_CA_BUNDLE == "/etc/ssl/company-ca.pem"
    monkeypatch.setenv("LLM_AUTH_HEADER", "bad header: x")
    with pytest.raises(ValidationError):
        Settings()


# OAuth 2.0 client credentials -------------------------------------------------

TOKEN_URL = "https://login.test/oauth2/token"


def oauth_settings(**update) -> Settings:
    return get_settings().model_copy(
        update={
            "LLM_PROVIDER": "openai",
            "LLM_BASE_URL": "https://gw.test/openai/v1",
            "MODEL_NAME": "gw-model",
            "LLM_API_KEY": None,
            "LLM_OAUTH_TOKEN_URL": TOKEN_URL,
            "LLM_OAUTH_CLIENT_ID": "chatbot",
            "LLM_OAUTH_CLIENT_SECRET": SecretStr("client-secret"),
            "LLM_OAUTH_SCOPE": "api://llm-gateway/.default",
            **update,
        }
    )


def form(request) -> dict[str, str]:
    from urllib.parse import parse_qsl

    return dict(parse_qsl(request.content.decode()))


async def test_oauth_token_is_fetched_once_and_sent_as_bearer():
    with respx.mock(assert_all_called=True) as router:
        token = router.post(TOKEN_URL).respond(
            json={"access_token": "tok-1", "expires_in": 3600, "token_type": "Bearer"}
        )
        chat = router.post("https://gw.test/openai/v1/chat/completions").respond(
            json=OPENAI_REPLY
        )
        await ask(oauth_settings())
        await ask(oauth_settings())  # a new model: a new token source

    assert token.call_count == 2 and chat.call_count == 2
    assert form(token.calls.last.request) == {
        "grant_type": "client_credentials",
        "scope": "api://llm-gateway/.default",
        "client_id": "chatbot",
        "client_secret": "client-secret",
    }
    sent = chat.calls.last.request.headers
    assert sent["authorization"] == "Bearer tok-1"
    assert PLACEHOLDER_KEY not in str(sent) and "x-api-key" not in sent


async def test_one_token_serves_many_requests():
    settings = oauth_settings()
    chat_model = build_chat_model(settings)
    agent = Agent(chat_model.model)
    with respx.mock(assert_all_called=True) as router:
        token = router.post(TOKEN_URL).respond(
            json={"access_token": "tok-1", "expires_in": 3600}
        )
        router.post("https://gw.test/openai/v1/chat/completions").respond(
            json=OPENAI_REPLY
        )
        for _ in range(3):
            await agent.run("ping", model_settings=chat_model.settings)
    for close in chat_model.closers:
        await close()
    assert token.call_count == 1


async def test_a_refused_token_is_renewed_and_the_request_retried():
    with respx.mock(assert_all_called=True) as router:
        token = router.post(TOKEN_URL).mock(
            side_effect=[
                httpx.Response(200, json={"access_token": "old", "expires_in": 3600}),
                httpx.Response(200, json={"access_token": "new", "expires_in": 3600}),
            ]
        )
        chat = router.post("https://gw.test/openai/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(401, json={"error": {"message": "token revoked"}}),
                httpx.Response(200, json=OPENAI_REPLY),
            ]
        )
        output, _ = await ask(oauth_settings())
    assert output == "pong"
    assert token.call_count == 2
    assert [c.request.headers["authorization"] for c in chat.calls] == [
        "Bearer old",
        "Bearer new",
    ]


async def test_token_is_renewed_before_it_expires():
    now = [1000.0]
    async with httpx.AsyncClient() as http:
        source = TokenSource(oauth_settings(), http, clock=lambda: now[0])
        with respx.mock(assert_all_called=True) as router:
            router.post(TOKEN_URL).mock(
                side_effect=[
                    httpx.Response(200, json={"access_token": "a", "expires_in": 300}),
                    httpx.Response(200, json={"access_token": "b", "expires_in": 300}),
                ]
            )
            assert await source.token() == "a"
            now[0] += 239  # renewed 60 s before the 300 s lifetime ends
            assert await source.token() == "a"
            now[0] += 1
            assert await source.token() == "b"


async def test_basic_client_auth_keeps_the_secret_out_of_the_form():
    settings = oauth_settings(
        LLM_OAUTH_CLIENT_AUTH="basic", LLM_OAUTH_AUDIENCE="llm-gw"
    )
    async with httpx.AsyncClient() as http:
        source = TokenSource(settings, http)
        with respx.mock(assert_all_called=True) as router:
            route = router.post(TOKEN_URL).respond(json={"access_token": "t"})
            await source.token()
    request = route.calls.last.request
    assert request.headers["authorization"].startswith("Basic ")
    assert form(request) == {
        "grant_type": "client_credentials",
        "scope": "api://llm-gateway/.default",
        "audience": "llm-gw",
    }


async def test_token_endpoint_errors_are_clear_and_keep_the_secret_out():
    async with httpx.AsyncClient() as http:
        source = TokenSource(oauth_settings(), http)
        with respx.mock() as router:
            router.post(TOKEN_URL).respond(
                400,
                json={"error": "invalid_client", "error_description": "bad secret"},
            )
            with pytest.raises(TokenError) as raised:
                await source.token()
    assert str(raised.value) == "Token endpoint answered 400 (invalid_client)"
    assert "client-secret" not in str(raised.value)


async def test_oauth_together_with_a_subscription_key():
    settings = oauth_settings(
        LLM_API_KEY=SecretStr("sub-key"), LLM_AUTH_HEADER="Ocp-Apim-Subscription-Key"
    )
    with respx.mock(assert_all_called=True) as router:
        router.post(TOKEN_URL).respond(json={"access_token": "tok"})
        chat = router.post("https://gw.test/openai/v1/chat/completions").respond(
            json=OPENAI_REPLY
        )
        await ask(settings)
    sent = chat.calls.last.request.headers
    assert sent["authorization"] == "Bearer tok"
    assert sent["ocp-apim-subscription-key"] == "sub-key"


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"LLM_OAUTH_TOKEN_URL": TOKEN_URL}, "needs LLM_OAUTH_CLIENT_ID"),
        (
            {
                "LLM_OAUTH_TOKEN_URL": TOKEN_URL,
                "LLM_OAUTH_CLIENT_ID": "c",
                "LLM_OAUTH_CLIENT_SECRET": "s",
            },
            "needs LLM_AUTH_HEADER other than Authorization",
        ),
        ({"LLM_API_KEY": ""}, "LLM_API_KEY is required"),
        ({"LLM_CLIENT_KEY": "/k.pem"}, "LLM_CLIENT_KEY needs LLM_CLIENT_CERT"),
    ],
    ids=["no-client", "key-in-authorization", "no-credentials", "key-without-cert"],
)
def test_inconsistent_gateway_settings_are_refused(monkeypatch, env, message):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    if env.get("LLM_API_KEY") == "":
        monkeypatch.delenv("LLM_API_KEY")
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None)


# Mutual TLS -------------------------------------------------------------------


@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    """A test CA, a server certificate for 127.0.0.1, and a client certificate, all from that CA."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl not installed")
    d = tmp_path_factory.mktemp("pki")

    def run(*args: str) -> None:
        subprocess.run(["openssl", *args], cwd=d, check=True, capture_output=True)

    run("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
        "-keyout", "ca.key", "-out", "ca.pem", "-subj", "/CN=test-ca",
        "-addext", "keyUsage=critical,keyCertSign,cRLSign")  # fmt: skip
    # Python 3.13+ verifies strictly (RFC 5280): CA key usage and authority key identifiers are required.
    key_ids = "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid\n"
    (d / "client.ext").write_text(key_ids)
    (d / "server.ext").write_text(
        f"{key_ids}subjectAltName=IP:127.0.0.1,DNS:localhost\n"
    )
    for name, cn in (("server", "127.0.0.1"), ("client", "chatbot")):
        run("req", "-newkey", "rsa:2048", "-nodes", "-keyout", f"{name}.key",
            "-out", f"{name}.csr", "-subj", f"/CN={cn}")  # fmt: skip
        run("x509", "-req", "-in", f"{name}.csr", "-CA", "ca.pem", "-CAkey", "ca.key",
            "-CAcreateserial", "-days", "1", "-out", f"{name}.pem",
            "-extfile", f"{name}.ext")  # fmt: skip
    return d


@pytest.fixture
async def mtls_gateway(pki, monkeypatch):
    """An HTTPS server that requires a client certificate from the test CA and answers like OpenAI."""
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=pki / "ca.pem")
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_cert_chain(pki / "server.pem", pki / "server.key")
    clients: list[str] = []

    async def handle(reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = int(
                next(
                    (line.split(b":")[1] for line in head.split(b"\r\n")
                     if line.lower().startswith(b"content-length")),
                    b"0",
                )
            )  # fmt: skip
            await reader.readexactly(length)
            peer = writer.get_extra_info("peercert")
            clients.append(dict(x[0] for x in peer["subject"])["commonName"])
            body = json.dumps(OPENAI_REPLY).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        except ssl.SSLError, ConnectionError, asyncio.IncompleteReadError:
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0, ssl=context)
    port = server.sockets[0].getsockname()[1]
    yield f"https://127.0.0.1:{port}/v1", clients
    server.close()
    await server.wait_closed()


def mtls_settings(url: str, pki, **update) -> Settings:
    return get_settings().model_copy(
        update={
            "LLM_PROVIDER": "openai",
            "LLM_BASE_URL": url,
            "MODEL_NAME": "gw-model",
            "LLM_API_KEY": SecretStr(KEY),
            "LLM_CA_BUNDLE": str(pki / "ca.pem"),
            "LLM_CLIENT_CERT": str(pki / "client.pem"),
            "LLM_CLIENT_KEY": str(pki / "client.key"),
            **update,
        }
    )


async def test_mutual_tls_presents_the_client_certificate(mtls_gateway, pki):
    url, clients = mtls_gateway
    output, _ = await ask(mtls_settings(url, pki))
    assert output == "pong" and clients == ["chatbot"]


async def test_without_the_client_certificate_the_gateway_refuses(mtls_gateway, pki):
    url, clients = mtls_gateway
    with pytest.raises(Exception, match="(?i)connection"):
        await ask(mtls_settings(url, pki, LLM_CLIENT_CERT=None, LLM_CLIENT_KEY=None))
    assert clients == []


def test_a_key_that_does_not_match_the_certificate_fails_at_startup(pki):
    settings = mtls_settings(
        "https://127.0.0.1:1/v1", pki, LLM_CLIENT_KEY=str(pki / "server.key")
    )
    with pytest.raises(ssl.SSLError):
        build_chat_model(settings)
