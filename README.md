# LabMango booking assistant

A chat assistant for LabMango bench bookings, served over a WebSocket. Users can find free benches, book
them, view, move or cancel their own bookings, ask about the booking rules and the lab's own policies, rules and
procedures (answered from [your documents](#lab-documents), with the source), check how busy the lab is, and check
the live status of a bench, its computer and its equipment ("is DEMO-C-00969 free?", "which computers are
offline in Room 101?", "what is on RF Bench 7?"). Lab coordinators can also query the equipment inventory:
find units with their status, product model, serial number, location, loan and calibration, and count them
by status, category, manufacturer or product model ("where is SN MY12345?", "how many N9020B analyzers are
broken?"). They can find equipment by specification and free time ("a 4-channel scope, at least 1 GHz, free
on Friday"). They can also check a bench setup template against the inventory or a bench ("can we set up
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

## Which LLM endpoints work

Any endpoint that speaks the Anthropic Messages API or OpenAI-style chat completions **and supports tool calling**:

| Endpoint | `LLM_PROVIDER` | `LLM_BASE_URL` |
| --- | --- | --- |
| Claude (Anthropic API) | `anthropic` | leave out |
| OpenAI | `openai` | `https://api.openai.com/v1` |
| Azure OpenAI | `openai` | see the example under "Company LLM gateway" |
| Google Gemini | `openai` | `https://generativelanguage.googleapis.com/v1beta/openai` |
| vLLM, Ollama, LiteLLM, OpenRouter, your own server | `openai` | the server's `/v1` URL |
| Your own server in front of Claude | `anthropic` | the URL before `/v1/messages` |

After changing the endpoint, check it. This asks the model two tiny questions (a few hundred tokens), without
Redis or LabMango, and reports whether it answers, calls tools, uses their results and counts tokens:

```bash
uv run python -m app.llm_check
```

Compatible servers differ in small ways. When one refuses a request:

| Setting | Use |
| --- | --- |
| `LLM_MAX_TOKENS_FIELD=max_tokens` | The server does not know `max_completion_tokens` (many self-hosted ones). Without it such a server may also ignore the output cap |
| `LLM_STRICT_TOOLS=false` | The server refuses `strict` in tool definitions |
| `LLM_EXTRA_BODY` | JSON object of extra request fields, for example to turn a model's thinking off |
| `LLM_EFFORT=off` | Claude models that do not know effort, such as Claude Haiku 4.5 |

### A second endpoint

`LLM_FALLBACK` names an endpoint that takes over while the first one is down (unreachable, timed out, refusing the
key, rate limited or answering 5xx). It is a JSON object of the same `LLM_*`, `MODEL_NAME` and `PROXY_URL`
settings. Only the timeout and the output cap carry over from the first endpoint; keys, headers and certificates
never do. A failed endpoint is left alone for 60 seconds. A request the first endpoint refuses as wrong (400, 413,
422) is not repeated on the second.

Conversations, including LabMango data, then go to both providers, so choose one your data policy allows. The
cost estimate uses the one set of `PRICE_*` settings for both.

## Company LLM gateway

Both providers can go through a company gateway or proxy instead of the provider's own API. Point
`LLM_BASE_URL` at the gateway: for `LLM_PROVIDER=openai`, the URL the gateway gives for OpenAI-style chat
completions (`.../v1`); for `anthropic`, the URL in front of the Anthropic Messages API (without `/v1`).
Then describe what the gateway expects:

| Setting | Use | Example |
| --- | --- | --- |
| `LLM_AUTH_HEADER` | Header the gateway reads the key from, instead of the provider's own (`Authorization: Bearer` for openai, `x-api-key` for anthropic). The key in `LLM_API_KEY` is then sent only in this header. | `api-key`, `X-Gateway-Key`, `Authorization` |
| `LLM_AUTH_PREFIX` | Word before the key in that header; empty sends the key alone | `Bearer`, `Token` |
| `LLM_EXTRA_HEADERS` | JSON object of headers added to every request (team, project or cost-center tags). Keys are refused here; use `LLM_API_KEY`. | `{"X-Team": "lab", "X-Cost-Center": "4711"}` |
| `LLM_EXTRA_QUERY` | JSON object of query parameters added to every request | `{"api-version": "2024-10-21"}` |
| `LLM_CA_BUNDLE` | CA bundle for a gateway signed by a company CA (or `LLM_TLS_VERIFY=false`, for testing only) | `/etc/ssl/certs/company-ca.pem` |
| `PROXY_URL` | HTTP proxy between the chatbot and the gateway | `http://proxy.corp:3128` |
| `LLM_CLIENT_CERT`, `LLM_CLIENT_KEY`, `LLM_CLIENT_KEY_PASSWORD` | Client certificate and key (PEM) for a gateway that requires mutual TLS | `/etc/llm/chatbot.pem` |
| `LLM_OAUTH_TOKEN_URL`, `LLM_OAUTH_CLIENT_ID`, `LLM_OAUTH_CLIENT_SECRET` | OAuth 2.0 client credentials: the chatbot fetches a token and sends it as `Authorization: Bearer` | `https://login.microsoftonline.com/<tenant>/oauth2/v2.0/token` |
| `LLM_OAUTH_SCOPE`, `LLM_OAUTH_AUDIENCE` | What the token is for, as the identity provider expects it | `api://llm-gateway/.default` |
| `LLM_OAUTH_CLIENT_AUTH` | `body` (default) sends the client id and secret as form fields, `basic` as HTTP Basic | `basic` |

Azure OpenAI, for example: `LLM_PROVIDER=openai`,
`LLM_BASE_URL=https://<resource>.openai.azure.com/openai/deployments/<deployment>`, `LLM_AUTH_HEADER=api-key`,
`LLM_EXTRA_QUERY={"api-version": "2024-10-21"}`.

With OAuth, `LLM_API_KEY` is optional. When the gateway wants both (an Azure API Management subscription key
next to the token, for example), set `LLM_API_KEY` with `LLM_AUTH_HEADER=Ocp-Apim-Subscription-Key`. The
token is reused until 60 seconds before it expires; if the gateway still answers 401, the chatbot fetches a
new token and retries that request once. A failing token endpoint ends the turn with the usual apology and is
logged with its status and OAuth error code, never the secret.

The gateway must pass tool calls through and return token usage in its responses, or the usage report and
the token limits see zero.

## Lab documents

The assistant answers questions about policies, rules, safety and procedures ("may I bring a visitor?", "summarize
the laser safety rules") only from documents you provide, and names the document and the section or page. When
they do not cover a question, it is told to say so.

There are two ways to provide them, and both can be used together:

- **Upload in LabMango.** Lab Administrators (permission `workbook.import`) add, replace and delete documents on the
  page **Assistant documents**. It needs `KNOWLEDGE_UPLOAD_DIR`, a writable folder that the compose files set to the
  volume `knowledge_uploads` (back it up), and `CORS_ALLOWED_ORIGINS`, the address of the web app. A file is
  checked first: one that cannot be read is refused and never replaces the version in use.
- **A folder on the server.** Set `KNOWLEDGE_DIR` in `.env` to it. Subfolders are included, and the compose files mount
  it read-only. The page lists these files but cannot change them.

Check what the assistant can read, and what it finds for some key words:

```bash
uv run python -m app.knowledge_check "visitor badge"
docker compose -f docker-compose.dev.yml exec app python -m app.knowledge_check "visitor badge"
```

New, changed and removed files count from the next question on; no restart is needed.

| File | Read as |
| --- | --- |
| `.md`, `.markdown` | Sections by `#` headings. HTML comments are left out |
| `.docx` | Sections by heading styles, with lists and tables. Tracked changes are read as accepted. Left out: automatic numbers ("3.2"), footnotes, headers and footers |
| `.pdf` | One section per page. Scanned pages need OCR first |
| `.txt` | Plain text without sections |

Other files (`.doc` too), files over 20 MB, and damaged or password-protected files are skipped with the reason, in the log
and in the check. Clear headings give better answers and sources.

**Who can read them:** every user of the assistant can ask about every document, and the text goes to the
configured LLM provider. Leave out documents that are not meant for all of them.

While there is no document in either place, the assistant uses the examples in
[app/assistant/knowledge](app/assistant/knowledge). They are not real policies: add your own before deployment.

### Document endpoints

The web app calls these with the user's LabMango access token as `Authorization: Bearer`. The chatbot asks LabMango
who that is on every request and answers `403` without `workbook.import`. Errors are `{"error": {"code", "message"}}`.

| Request | Result |
| --- | --- |
| `GET /knowledge/documents` | `{"data": {documents, can_upload, max_file_bytes, accepted_extensions}}` |
| `PUT /knowledge/documents/{name}?replace=false` | The body is the file. `409 document_exists` unless `replace=true`; `422 document_unusable` with the reason when it cannot be read |
| `DELETE /knowledge/documents/{name}` | `204`; uploaded documents only |

## What the model is sent

Each question is sent with only the context it needs. This keeps answers on topic with small models and saves tokens:

- **Tools.** Users without the `lab_operations.manage` permission are not offered the equipment and bench setup
  tools. From the rest, the chatbot offers those the conversation is about, going by words in English and Vietnamese.
  When a message does not say, all are offered, and the model can ask for the ones it misses. Set
  `TOOL_ROUTING=false` to always offer all permitted tools.
- **Lab documents.** Once they are longer than about a page together, only the sections that match the question, or
  one part of a document the user asked to go through.
- **History.** At most `HISTORY_MAX_TURNS` (12) user turns and about `HISTORY_MAX_TOKENS` (8000) tokens. Old tool
  results are shortened first; old turns are dropped only when that is not enough.

[docs/architecture.md](docs/architecture.md#narrowing-the-context) has the details.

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
`LLM_PROMPT_CACHE` (default on) caches the tool definitions, the instructions and the conversation, so later model
calls, in the same turn and in the next ones, read most of their input from the cache at a tenth of the price.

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

No license is granted by this README. Confirm that you have permission before redistributing the project.
