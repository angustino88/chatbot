"""Endpoints that are only nearly compatible, the second endpoint, and the endpoint check."""

import json

import httpx
import pytest
import respx
from pydantic import SecretStr, ValidationError
from pydantic_ai import Agent
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelHTTPError

from app import llm_check
from app.assistant.llm import COOL_DOWN_SECONDS, FailoverModel, build_chat_model
from app.settings import Settings, get_settings
from tests.test_llm_gateway import ANTHROPIC_REPLY, OPENAI_REPLY, ask

CHAT_URL = "https://main.test/v1/chat/completions"
CLAUDE_URL = "https://spare.test/v1/messages"
FALLBACK = {
    "LLM_PROVIDER": "anthropic",
    "LLM_BASE_URL": "https://spare.test",
    "LLM_API_KEY": "spare-key",
    "MODEL_NAME": "claude-haiku-5-5",
}


def endpoint(**update) -> Settings:
    return get_settings().model_copy(
        update={
            "LLM_PROVIDER": "openai",
            "LLM_BASE_URL": "https://main.test/v1",
            "LLM_API_KEY": SecretStr("main-key"),
            "MODEL_NAME": "house-model",
            **update,
        }
    )


def with_fallback(**update) -> Settings:
    return endpoint(LLM_FALLBACK=SecretStr(json.dumps(FALLBACK)), **update)


async def body_of_a_tool_request(settings: Settings) -> dict:
    chat = build_chat_model(settings)
    agent = Agent(chat.model, instructions="Be brief.")

    @agent.tool_plain
    def bench_code(name: str) -> str:
        return name

    url = CHAT_URL if settings.LLM_PROVIDER == "openai" else CLAUDE_URL
    reply = OPENAI_REPLY if settings.LLM_PROVIDER == "openai" else ANTHROPIC_REPLY
    with respx.mock() as router:
        route = router.post(url).respond(json=reply)
        await agent.run("ping", model_settings=chat.settings)
    for close in chat.closers:
        await close()
    return json.loads(route.calls.last.request.content)


async def test_default_openai_request():
    body = await body_of_a_tool_request(endpoint())
    assert body["max_completion_tokens"] == 4096 and "max_tokens" not in body
    assert body["messages"][0]["role"] == "system"
    assert body["tools"][0]["function"]["strict"] is True


async def test_openai_request_for_a_simpler_server():
    body = await body_of_a_tool_request(
        endpoint(
            LLM_MAX_TOKENS_FIELD="max_tokens",
            LLM_STRICT_TOOLS=False,
            LLM_EXTRA_BODY={"top_k": 20},
        )
    )
    assert body["max_tokens"] == 4096 and "max_completion_tokens" not in body
    assert "strict" not in body["tools"][0]["function"]
    assert body["top_k"] == 20


async def test_claude_request_caches_the_stable_prefix():
    settings = endpoint(
        LLM_PROVIDER="anthropic",
        LLM_BASE_URL="https://spare.test",
        MODEL_NAME="claude-haiku-5-5",
    )
    body = await body_of_a_tool_request(settings)
    assert body["output_config"] == {"effort": "low"}
    assert "cache_control" in body["tools"][-1]
    assert "cache_control" in body["system"][-1]
    assert "cache_control" in body["messages"][-1]["content"][-1]

    older = settings.model_copy(update={"LLM_EFFORT": "off"})
    assert "output_config" not in await body_of_a_tool_request(older)


def test_extra_body_cannot_replace_the_conversation(monkeypatch):
    monkeypatch.setenv("LLM_EXTRA_BODY", '{"messages": []}')
    with pytest.raises(ValidationError, match="cannot set messages"):
        Settings()


# The second endpoint ----------------------------------------------------------------------


async def test_an_outage_moves_to_the_second_endpoint_with_its_own_key():
    with respx.mock() as router:
        main = router.post(CHAT_URL).respond(503)
        spare = router.post(CLAUDE_URL).respond(json=ANTHROPIC_REPLY)
        output, _ = await ask(with_fallback(LLM_EXTRA_BODY={"top_k": 20}))
    assert output == "pong"
    assert main.call_count == 1  # no retry: the turn has a time limit
    request = spare.calls.last.request
    assert request.headers["x-api-key"] == "spare-key"
    assert "main-key" not in str(request.headers)
    assert "top_k" not in json.loads(request.content)


async def test_a_refused_request_is_not_sent_to_the_second_endpoint():
    with respx.mock(assert_all_called=False) as router:
        router.post(CHAT_URL).respond(400, json={"error": {"message": "bad"}})
        spare = router.post(CLAUDE_URL).respond(json=ANTHROPIC_REPLY)
        with pytest.raises(ModelHTTPError):
            await ask(with_fallback())
    assert not spare.called


async def test_a_failed_endpoint_rests_before_it_is_tried_again():
    now = [1000.0]
    chat = build_chat_model(with_fallback())
    assert isinstance(chat.model, FailoverModel)
    chat.model._clock = lambda: now[0]
    agent = Agent(chat.model)
    with respx.mock() as router:
        main = router.post(CHAT_URL).mock(side_effect=httpx.ConnectTimeout("slow"))
        spare = router.post(CLAUDE_URL).respond(json=ANTHROPIC_REPLY)
        await agent.run("one")
        await agent.run("two")
        assert (main.call_count, spare.call_count) == (1, 2)

        now[0] += COOL_DOWN_SECONDS + 1
        main.mock(return_value=httpx.Response(200, json=OPENAI_REPLY))
        await agent.run("three")
        assert (main.call_count, spare.call_count) == (2, 2)

        # The second one fails while the first rests: the first gets another chance.
        main.mock(side_effect=httpx.ConnectTimeout("slow"))
        spare.respond(500)
        with pytest.raises(FallbackExceptionGroup):
            await agent.run("four")
        main.mock(return_value=httpx.Response(200, json=OPENAI_REPLY))
        await agent.run("five")
    for close in chat.closers:
        await close()


@pytest.mark.parametrize(
    "value, problem",
    [
        ("not json", "must be a JSON object"),
        ('{"MODEL": "x"}', "unknown settings: MODEL"),
        (
            '{"LLM_PROVIDER": "openai", "LLM_API_KEY": "k", "MODEL_NAME": "m"}',
            "LLM_BASE_URL is required",
        ),
        ('{"LLM_PROVIDER": "anthropic", "MODEL_NAME": "m"}', "LLM_API_KEY is required"),
    ],
)
def test_a_mistake_in_the_second_endpoint_stops_the_start(monkeypatch, value, problem):
    monkeypatch.setenv("LLM_FALLBACK", value)
    with pytest.raises(ValidationError, match=problem):
        Settings()


def test_the_second_endpoint_inherits_no_credentials(monkeypatch):
    monkeypatch.setenv("LLM_AUTH_HEADER", "X-Main-Key")
    monkeypatch.setenv("LLM_EXTRA_HEADERS", '{"X-Team": "lab"}')
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "20")
    monkeypatch.setenv("LLM_FALLBACK", json.dumps(FALLBACK))
    settings = Settings()
    second = settings.fallback_endpoint()
    assert second.LLM_API_KEY.get_secret_value() == "spare-key"
    assert second.LLM_AUTH_HEADER is None and second.LLM_EXTRA_HEADERS == {}
    assert second.LLM_TIMEOUT_SECONDS == 20
    assert "spare-key" not in repr(settings)


# python -m app.llm_check --------------------------------------------------------------------


def tool_call_reply(name: str) -> dict:
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": '{"bench_name": "RF Bench 7"}'},
    }
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    choice = {"index": 0, "message": message, "finish_reason": "tool_calls"}
    return {**OPENAI_REPLY, "choices": [choice]}


def text_reply(text: str) -> dict:
    choice = {
        **OPENAI_REPLY["choices"][0],
        "message": {"role": "assistant", "content": text},
    }
    return {**OPENAI_REPLY, "choices": [choice]}


async def test_check_passes_for_an_endpoint_with_tools(capsys):
    with respx.mock() as router:
        router.post(CHAT_URL).mock(
            side_effect=[
                httpx.Response(200, json=text_reply("ready")),
                httpx.Response(200, json=tool_call_reply("bench_code")),
                httpx.Response(200, json=text_reply(f"It is {llm_check.BENCH_CODE}.")),
            ]
        )
        assert await llm_check.main(endpoint()) is True
    assert "FAIL" not in capsys.readouterr().out


async def test_check_reports_an_endpoint_without_tool_calls(capsys):
    with respx.mock() as router:
        router.post(CHAT_URL).respond(json=text_reply("I do not know."))
        assert await llm_check.main(endpoint()) is False
    assert "FAIL calls tools" in capsys.readouterr().out


async def test_check_gives_a_hint_and_never_the_key(capsys):
    with respx.mock() as router:
        router.post(CHAT_URL).respond(
            400, json={"error": {"message": "max_completion_tokens"}}
        )
        assert await llm_check.main(endpoint()) is False
    out = capsys.readouterr().out
    assert "LLM_MAX_TOKENS_FIELD=max_tokens" in out and "main-key" not in out
