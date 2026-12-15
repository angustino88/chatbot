# Codebase Summary

## At a Glance

| Metric | Value |
|--------|-------|
| **Language** | Python 3.11.6 |
| **Framework** | FastAPI 0.128+ |
| **LLM Framework** | Pydantic AI (slim, openai provider) |
| **LLM Model** | Configurable OpenAI-compatible provider |
| **Total LOC** | ~6,000+ |
| **Test LOC** | ~1,200+ |
| **Capabilities** | 7 |
| **Pydantic AI Agents** | 4 |

## Directory Map

```
app/
├── server.py                   # 44 LOC — FastAPI app, lifespan, /ws/booking endpoint
├── dependencies.py             # ~100 LOC — FastAPI Depends wiring
├── __init__.py
│
├── config/                     # ~430 LOC total
│   ├── settings.py             # Pydantic BaseSettings, all env vars
│   ├── llm.py                  # OpenAI-compatible chat model
│   ├── client.py               # BookingApiClient (httpx async, Bearer auth)
│   └── redis.py                # RedisManager singleton, async JSON store
│
├── core/                       # ~930 LOC total
│   ├── orchestrator.py         # ~350 LOC — 4-level routing pipeline
│   ├── context.py              # ConversationStack + ConversationContext
│   ├── intent.py               # Intent constants, IntentResult
│   ├── resume_hints.py         # Context-aware resume message builder
│   └── agents/
│       └── intent_agent.py     # Intent classification Pydantic AI agent
│
├── capabilities/               # ~1,400+ LOC total
│   ├── base.py                 # HandlerResult, HandlerContext, Protocol
│   ├── booking/
│   │   ├── create_handler.py   # booking.create — stateful, multi-phase
│   │   ├── update_handler.py   # booking.update — stateful
│   │   ├── cancel_handler.py   # booking.cancel — stateful
│   │   ├── list_handler.py     # booking.list — stateful
│   │   ├── state.py            # Pydantic state models per booking phase
│   │   ├── agents/
│   │   │   ├── extract_agent.py         # Extract booking params from NL
│   │   │   ├── recommend_agent.py       # Select best alternative slots
│   │   │   └── update_extract_agent.py  # Extract update changes from NL
│   │   └── utils/
│   │       ├── confirm_utils.py  # Confirmation message helpers
│   │       └── formatting.py     # Booking display formatting
│   ├── policy/
│   │   └── handler.py          # Policy Q&A (stateless, LLM)
│   ├── smalltalk/
│   │   └── handler.py          # Greetings, menu (stateless)
│   └── lab_status/
│       └── handler.py          # Lab availability query (stateless)
│
├── handlers/                   # ~782 LOC total
│   ├── connection.py           # Main coordinator (auth → session → race loop)
│   ├── message_loop.py         # Core message pump
│   ├── session_manager.py      # Session lifecycle, duplicate-tab guard
│   ├── authenticator.py        # JWT validation
│   ├── status_emitter.py       # Protocol-based in-progress WS status
│   └── http.py                 # REST: DELETE session, GET health
│
├── services/                   # ~810 LOC total
│   ├── booking.py              # Booking CRUD, free slots, availability
│   ├── lab.py                  # Lab/project lookups, Redis cache, rapidfuzz
│   ├── session.py              # Redis session persistence (SessionService)
│   └── auth.py                 # JWT validation via upstream API
│
├── schemas/                    # ~300 LOC total
│   ├── message.py              # WS protocol models (Auth*, Bot*, User*, Ping/Pong)
│   ├── booking.py              # Booking request/response DTOs
│   └── lab.py                  # Lab info DTOs
│
└── utils/
    └── timezone.py             # UTC ↔ client timezone conversion
```

## Key Files

### `app/server.py`
Entry point. Defines `FastAPI(lifespan=lifespan)`, includes the HTTP router, and wires the `/ws/booking` WebSocket endpoint. The lifespan context manager tests Redis on startup and cleans up on shutdown.

### `app/core/orchestrator.py`
The brain of the service. `Orchestrator.process_message()` implements the 4-level routing pipeline (button fast-path → context-aware LLM → context-free LLM → dispatch). Mutates the `ConversationStack` in place; caller is responsible for Redis persistence.

### `app/core/context.py`
`ConversationStack` holds the active `ConversationContext` and up to 2 paused contexts. Fully JSON-serializable for Redis storage. `ConversationContext` stores `capability`, `phase`, `state` (capability state dict), and `history` (serialized LLM messages).

### `app/capabilities/base.py`
Defines the contracts for the capability system: `HandlerResult` (Pydantic), `HandlerContext` (dataclass with live service objects), and `CapabilityHandler` (Protocol with `runtime_checkable`).

### `app/handlers/connection.py`
`ConnectionHandler.handle_connection()` is the single entry point for every WebSocket connection. It races a heartbeat task against the message loop task using `asyncio.wait()`.

### `app/dependencies.py`
Wires all FastAPI `Depends()` relationships. Defines type aliases like `ConnectionHandlerDep` for clean injection in `server.py`.

## Dependency Graph

```
server.py
  └── ConnectionHandlerDep (Depends)
        └── ConnectionHandler
              ├── Settings          (lru_cache)
              ├── RedisManager      (lru_cache)
              ├── Authenticator
              │     └── BookingApiClient
              ├── SessionManager
              │     └── SessionService
              │           └── RedisManager
              └── Orchestrator
                    ├── IntentAgent  (LLM model)
                    └── handlers: dict[str, CapabilityHandler]
                          ├── BookingCreateHandler
                          │     ├── BookingService → BookingApiClient
                          │     └── LabService → BookingApiClient + RedisManager
                          ├── BookingUpdateHandler
                          ├── BookingCancelHandler
                          ├── BookingListHandler
                          ├── PolicyHandler
                          ├── SmallTalkHandler
                          └── LabStatusHandler
```

## Test Coverage Map

```
tests/
├── capabilities/
│   ├── booking/
│   │   ├── test_create_handler.py
│   │   ├── test_update_handler.py
│   │   ├── test_cancel_handler.py
│   │   └── test_list_handler.py
│   └── policy/
│       └── test_handler.py
├── core/
│   ├── test_orchestrator.py
│   └── test_context.py
├── handlers/
│   ├── test_connection.py
│   └── test_message_loop.py
└── services/
    ├── test_booking_service.py
    ├── test_lab_service.py
    └── test_session_service.py
```

## Third-Party Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `fastapi[standard]` | ≥0.128.0 | Web framework + WebSocket |
| `pydantic-ai-slim[openai]` | ≥1.64.0 | AI agent framework (OpenAI provider) |
| `pydantic-settings` | ≥2.12.0 | Env-var configuration |
| `python-dotenv` | ≥1.2.1 | `.env` file loading |
| `rapidfuzz` | ≥3.14.3 | Fuzzy string matching for lab name resolution |
| `redis` | ≥7.1.0 | Async Redis client |
| `tzdata` | ≥2025.3 | Timezone data (IANA) |

**Dev only:**
| Package | Purpose |
|---------|---------|
| `pytest` | Test runner |
| `pytest-asyncio` | Async test support (`asyncio_mode = "auto"`) |
| `pytest-cov` | Coverage reporting |
| `respx` | httpx mock library |
| `pre-commit` | Git hooks (ruff linting) |
