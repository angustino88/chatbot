"""Check that the configured LLM endpoint can run the assistant: ``python -m app.llm_check``.

Asks each configured endpoint (the main one and LLM_FALLBACK) two tiny questions and reports what the chatbot
relies on: a plain answer, a tool call whose result comes back in the answer, and token counts. It costs a few
hundred tokens and never contacts LabMango. Exits 1 when an endpoint fails.
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai.usage import UsageLimits

from app.assistant.llm import ChatModel, build_endpoint
from app.settings import Settings, get_settings

BENCH_CODE = "ZX-4172"
HINTS = {
    400: "the endpoint refused the request: try LLM_MAX_TOKENS_FIELD=max_tokens, LLM_STRICT_TOOLS=false "
    "or (Claude) LLM_EFFORT=off",
    401: "check LLM_API_KEY, LLM_AUTH_HEADER and LLM_AUTH_PREFIX",
    403: "the key is known but may not use this model",
    404: "check LLM_BASE_URL (openai: usually ends in /v1; anthropic: without /v1) and MODEL_NAME",
    422: "the endpoint refused the request: try LLM_MAX_TOKENS_FIELD=max_tokens or LLM_STRICT_TOOLS=false",
    429: "the endpoint is rate limited or out of quota",
}


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


def _explain(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    text = f"{type(exc).__name__}: {exc}"[:300]
    return f"{text}\n         hint: {HINTS[status]}" if status in HINTS else text


async def check_endpoint(chat: ChatModel) -> list[Check]:
    limits = UsageLimits(request_limit=3)
    try:
        plain = await Agent(chat.model).run(
            "Answer with the single word: ready",
            model_settings=chat.settings,
            usage_limits=limits,
        )
    except Exception as exc:  # noqa: BLE001 - every failure is a finding here
        return [Check("answers", False, _explain(exc))]
    checks = [Check("answers", bool(plain.output.strip()), plain.output.strip()[:60])]

    called: list[str] = []
    agent = Agent(chat.model, instructions="Use the tool to look benches up.")

    @agent.tool_plain
    def bench_code(bench_name: str) -> dict[str, str]:
        """The code of a bench.

        Args:
            bench_name: The bench's name.
        """
        called.append(bench_name)
        return {"code": BENCH_CODE}

    try:
        looked_up = await agent.run(
            "What is the code of RF Bench 7?",
            model_settings=chat.settings,
            usage_limits=limits,
        )
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("calls tools", False, _explain(exc)))
        return checks
    checks.append(
        Check(
            "calls tools",
            bool(called),
            ""
            if called
            else "no tool call came back; the assistant cannot work with this model or endpoint",
        )
    )
    if called:
        checks.append(
            Check(
                "uses tool results",
                BENCH_CODE in looked_up.output,
                looked_up.output.strip()[:80],
            )
        )
    usage = looked_up.usage()
    counted = usage.input_tokens > 0 and usage.output_tokens > 0
    checks.append(
        Check(
            "reports tokens",
            counted,
            f"{usage.input_tokens} in, {usage.output_tokens} out"
            if counted
            else "none reported: the usage report and token limits would see zero",
        )
    )
    return checks


async def main(settings: Settings) -> bool:
    all_ok = True
    for label, endpoint in (
        ("Main endpoint", settings),
        ("Fallback endpoint", settings.fallback_endpoint()),
    ):
        if endpoint is None:
            continue
        print(f"{label}: {endpoint.LLM_PROVIDER}, {endpoint.MODEL_NAME}")
        chat = build_endpoint(endpoint)
        try:
            checks = await check_endpoint(chat)
        finally:
            for close in chat.closers:
                await close()
        for check in checks:
            print(
                f"  {'ok  ' if check.ok else 'FAIL'} {check.name}  {check.detail}".rstrip()
            )
        all_ok = all_ok and all(check.ok for check in checks)
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main(get_settings())) else 1)
