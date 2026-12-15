# LabMango booking assistant

A chat assistant for LabMango bench bookings, served over a WebSocket. Users can find free benches, book
them, view, move or cancel their own bookings, ask about the booking rules, check how busy the lab is, and check
the live status of a bench, its computer and its equipment ("is DEMO-C-00969 free?", "which computers are
offline in Room 101?", "what is on RF Bench 7?"). Lab coordinators can also query the equipment inventory:
find units with their status, product model, serial number, location, loan and calibration, and count them
by status, category, manufacturer or product model ("where is SN MY12345?", "how many N9020B analyzers are
broken?"). They can also check a bench setup template against the inventory or a bench ("can we set up
RF conducted test on RF Bench 7?"): per line, what is on the bench, which units to take, and what is
missing.

It is a FastAPI service with one [Pydantic AI](https://ai.pydantic.dev) tool-calling agent. The agent works
on the LabMango REST API (`/api/labs/bench-bookings`, `/api/labs/benches/availability`, ...) as the signed-in
user, so the backend applies that user's permissions. Conversation state lives in Redis.

## Quick start

1. Copy [.env.example](.env.example) to `.env`. Set `LABMANGO_API_URL` (including `/api`) and the LLM settings:
   Claude Haiku 5.5 through the Anthropic API (`LLM_PROVIDER=anthropic`, `MODEL_NAME=claude-haiku-5-5`, your
   Anthropic API key in `LLM_API_KEY`), or any OpenAI-compatible endpoint with tool calling
   (`LLM_PROVIDER=openai`, `LLM_BASE_URL`, `LLM_API_KEY`, `MODEL_NAME`).
2. Start the development stack:

   ```bash
   docker compose -f docker-compose.dev.yml up --build
   ```

| Endpoint | URL |
| --- | --- |
| WebSocket (direct) | `ws://localhost:1305/ws/booking` |
| WebSocket (via Nginx) | `ws://localhost:1306/ws/booking` |
| Health check | `http://localhost:1305/health` |

Local development without Docker needs Python 3.10+, [uv](https://docs.astral.sh/uv/) and a Redis server:

```bash
uv sync
uv run uvicorn app.main:app --reload --port 1305
```

## Token usage and budget

Every answered message is measured: model calls, tool calls, input tokens (uncached, cache reads and cache
writes), output tokens, estimated cost and latency. Totals are kept in Redis per UTC day, for everyone and
per user, for `USAGE_RETENTION_DAYS` (40). Each turn is also logged as a `turn_usage {...}` JSON line.

Read the summary in any of three ways:

- `uv run python -m app.usage_report --days 7` prints a table per day (add `--json` for the raw summary);
- `GET /usage/summary?days=7` with `Authorization: Bearer <USAGE_API_TOKEN>` returns the same JSON, plus
  the budget and today's spend (the endpoint answers 404 while `USAGE_API_TOKEN` is unset);
- a user sends `/usage` in the chat to see their own tokens today and what is left of their daily limit.

Limits keep spend bounded (0 turns one off):

| Setting | Default | Effect |
| --- | --- | --- |
| `LLM_MAX_OUTPUT_TOKENS` | 4096 | Cap on one model response, thinking included |
| `TURN_MAX_MODEL_REQUESTS` | 6 | Model calls for one user message |
| `TURN_MAX_TOKENS` | 100000 | Tokens for one user message, all its model calls together |
| `USER_DAILY_MAX_TOKENS` | 1000000 | Tokens per user per UTC day |
| `DAILY_MAX_COST_USD` | 20 | Estimated spend per UTC day, all users together |

A turn that hits a per-turn limit ends with a short apology that asks the user to narrow the question. Once a
daily limit is reached, the assistant answers without calling the model until 00:00 UTC. A turn never gets
more tokens than are left of the user's day, so the user limit is overshot by at most one model response; the
lab-wide cost limit is checked when a turn starts, so turns running at that moment can pass it by one turn
each. The cost is an estimate from `PRICE_*_PER_MTOK` (defaults: Claude Haiku 5.5 for prompts up to 100K
tokens); check it against the provider's bill.

With Claude, `LLM_EFFORT` (default `low`, suited to chat) sets how much the model thinks, and
`LLM_PROMPT_CACHE` (default on) caches the tool definitions and the conversation, so the later model calls of
a turn read most of their input from the cache at a tenth of the price.

## WebSocket protocol

The first frame must be `auth`, within 10 seconds. The token is the user's LabMango access token. The
chatbot checks it with `GET /api/users/me`. `time_zone` is the browser's IANA zone
(`Intl.DateTimeFormat().resolvedOptions().timeZone`); all four fields are required and no others are
accepted.

```json
{ "type": "auth", "token": "<jwt>", "tab_id": "<uuid per browser tab>", "time_zone": "Asia/Ho_Chi_Minh" }
```

| Direction | Frame | Notes |
| --- | --- | --- |
| → | `{"type": "user_message", "text": "..."}` | `/menu` restarts the conversation, `/exit` deletes it, `/usage` shows the user's tokens today |
| → | `ping` / `pong` | Keep-alive. The server pings every 15 s and closes after 35 s of silence |
| ← | `auth_success` `{session_id}` | Followed by a greeting, or by the last answer when reconnecting |
| ← | `auth_error` `{message, error_code}` | `INVALID_AUTH_FORMAT`, `AUTH_TIMEOUT`, `INVALID_TOKEN`, `TOKEN_EXPIRED`, `UPSTREAM_UNAVAILABLE`, `UPSTREAM_ERROR` |
| ← | `bot_state` `{status}` | Progress such as "Searching for free benches…" |
| ← | `bot_message` `{text, choices, is_complete}` | Plain text. When `choices` is set, the user answers with one of them |
| ← | `session_cleared` | After `/exit` |

`TOKEN_EXPIRED` means the backend rejected the token in the middle of a conversation. The client should
reconnect with a fresh token. The conversation, including any unconfirmed booking, is kept.

## How bookings are made safely

The model can only **propose** a booking, a change or a cancellation. A proposal runs the backend's
`POST /labs/bench-bookings/actions/check`, which writes nothing. The details are then shown to the user
with **Confirm / Change details / Discard** buttons. Only an exact `Confirm` as the very next message
carries out the write. Any other message drops the proposal. Every proposal has its own
`Idempotency-Key`, so a repeated confirmation, for example after a reconnect, cannot book twice.

See [docs/architecture.md](docs/architecture.md) for the design.

## Development

```bash
uv run pytest                       # unit and protocol tests; no LLM, Redis or backend needed
uv run pre-commit run --all-files   # ruff, formatting, gitleaks
```

The tests use a scripted model (`pydantic_ai.models.function.FunctionModel`) and a mocked LabMango API
(`respx`).

The lab guidelines in [app/assistant/knowledge](app/assistant/knowledge) are examples. Replace them with
your approved policies before deployment.

No license is granted by this README. Confirm that you have permission before redistributing the project.
