"""The LLM behind a company gateway: key header, extra headers and query, for both providers."""

import pytest
import respx
from pydantic import SecretStr, ValidationError
from pydantic_ai import Agent

from app.assistant.llm import PLACEHOLDER_KEY, build_chat_model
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
    assert settings.llm_verify == "/etc/ssl/company-ca.pem"
    monkeypatch.setenv("LLM_AUTH_HEADER", "bad header: x")
    with pytest.raises(ValidationError):
        Settings()
