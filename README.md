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

1. Copy [.env.example](.env.example) to `.env`. Set `LABMANGO_API_URL` (including `/api`) and the LLM settings.
   The model must support tool calling.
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
| → | `{"type": "user_message", "text": "..."}` | `/menu` restarts the conversation, `/exit` deletes it |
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
