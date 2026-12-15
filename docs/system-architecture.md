# System Architecture

## Overview

Lab Booking Chatbot is a **FastAPI WebSocket service** that sits between browser clients and an upstream booking API.

```
┌─────────────────────────────────────────────────────────────┐
│                     Browser Client                          │
│          WebSocket ws://{host}/ws/booking                   │
└────────────────────────┬────────────────────────────────────┘
                         │ WebSocket / JSON
┌────────────────────────▼────────────────────────────────────┐
│                    Transport Layer                           │
│   ConnectionHandler → Authenticator → SessionManager        │
│   MessageLoop → StatusEmitter                               │
└────────────────────────┬────────────────────────────────────┘
                         │ HandlerContext
┌────────────────────────▼────────────────────────────────────┐
│                  Orchestration Layer                         │
│   Orchestrator (4-level routing pipeline)                   │
│   ConversationStack ↔ Redis                                 │
└────────────────────────┬────────────────────────────────────┘
                         │ HandlerResult
┌────────────────────────▼────────────────────────────────────┐
│                  Capability Layer                            │
│   booking.create / booking.update / booking.cancel          │
│   booking.list / policy.handler / smalltalk / lab_status    │
└────────────────────────┬────────────────────────────────────┘
                         │ Service calls / LLM
┌──────────────┬─────────▼──────────┬────────────────────────┐
│  Booking API │   LLM provider     │   Redis                 │
│  (httpx)     │   (openai-compat)  │   (sessions + cache)    │
└──────────────┴────────────────────┴────────────────────────┘
```

## Layer Responsibilities

### Transport Layer (`app/handlers/`)

Handles the WebSocket lifecycle. Nothing in this layer contains business logic.

| Component | File | Responsibility |
|-----------|------|---------------|
| `ConnectionHandler` | `connection.py` | Accept WS → auth → session → race(heartbeat, message loop) |
| `Authenticator` | `authenticator.py` | Validate JWT via the upstream booking API's `/auth/verify` endpoint |
| `SessionManager` | `session_manager.py` | Session lifecycle; duplicate-tab guard |
| `MessageLoop` | `message_loop.py` | Greeting → route → safe-send pump |
| `WebSocketStatusEmitter` | `status_emitter.py` | Push `BOT_STATE` progress frames to client |
| HTTP routes | `http.py` | `DELETE /session/{tab_id}`, `GET /health` |

**Heartbeat racing pattern:**
```python
# connection.py — simplified
done, pending = await asyncio.wait(
    {heartbeat_task, runner_task},
    return_when=asyncio.FIRST_COMPLETED,
)
```
The first task to complete (dead connection or message loop exit) wins; the other is cancelled.

### Orchestration Layer (`app/core/`)

Routes each message to the correct capability without knowing capability internals.

**4-level routing pipeline** (executed in order):

1. **Button fast-path** — If the message text matches a known `BUTTON_INTENTS` label, classify immediately without an LLM call
2. **Context-aware LLM classify** — If an active context exists and no button matched, call `_classify_with_context()` (context-aware intent agent)
3. **Context-free LLM classify** — No active context → `_llm_classify()` (context-free intent agent)
4. **Dispatch** — Based on classified intent + stack state:
   - `continuation` or same capability → `_continue_active()`
   - Stateless capability (policy, smalltalk) → `_handle_stateless_interrupt()`
   - Different stateful capability → `_handle_stateful_interrupt()` (abandon confirm)
   - No active context → `_start_new_capability()`

**Conversation Stack (`context.py`):**
```
ConversationStack
├── active: ConversationContext | None   ← currently running capability
└── paused: list[ConversationContext]    ← max 2, LIFO

ConversationContext
├── capability: str          ← e.g. "booking.create"
├── phase: str               ← current phase within the capability
├── state: dict              ← JSON-serializable capability state
└── history: list[dict]      ← serialized LLM message history
```

The stack is serialized to Redis on every message and deserialized on every reconnect.

### Capability Layer (`app/capabilities/`)

Each capability is a self-contained vertical slice. All handlers implement the `CapabilityHandler` protocol:

```python
@runtime_checkable
class CapabilityHandler(Protocol):
    async def handle(
        self,
        message: str,
        context: ConversationContext | None,
        ctx: HandlerContext,
    ) -> HandlerResult: ...
```

`HandlerResult` carries: `messages`, `choices`, `is_complete`, `updated_state`, `updated_history`.

**Capability map:**

| Capability ID | Type | Phase Model |
|--------------|------|-------------|
| `booking.create` | Stateful | `extracting → confirming / recommending → selecting` |
| `booking.update` | Stateful | `selecting → extracting → confirming` |
| `booking.cancel` | Stateful | `selecting → confirming` |
| `booking.list` | Stateful | `listing → (redirect to cancel/update)` |
| `policy.handler` | Stateless | — |
| `smalltalk.handler` | Stateless | — |
| `lab_status.handler` | Stateless | — |

**Pydantic AI agents** within capabilities:

| Agent | Purpose |
|-------|---------|
| `intent_agent` | Classify intent from user message |
| `extract_agent` | Extract booking parameters from natural language |
| `recommend_agent` | Select best alternative slots |
| `update_extract_agent` | Extract change parameters for booking update |

### Service Layer (`app/services/`)

Domain services accessed via `HandlerContext`. All are async.

| Service | Responsibility |
|---------|---------------|
| `BookingService` | CRUD operations, free slot search, availability check |
| `LabService` | Lab/project lookup with Redis caching + rapidfuzz fuzzy name matching |
| `SessionService` | Redis session persistence (get, set, delete, extend TTL) |
| `AuthService` | JWT validation forwarded to upstream `/api/auth/verify/` |

### Configuration Layer (`app/config/`)

All configuration is loaded at startup via Pydantic `BaseSettings`. Singletons are created via `@lru_cache`.

| Module | Singleton | Purpose |
|--------|-----------|---------|
| `settings.py` | `get_settings()` | All env vars, validated with `Field(...)` constraints |
| `llm.py` | `get_model()` | Chat model via configurable OpenAI-compatible provider |
| `client.py` | `BookingApiClient` | `httpx.AsyncClient` with bearer auth |
| `redis.py` | `get_redis_manager()` | `RedisManager` (async, JSON store) |

## WebSocket Protocol

### Connection Lifecycle

```
Client                              Server
  │                                    │
  ├──── WS Connect ──────────────────► │
  │◄─── Accept ────────────────────── │
  │                                    │
  ├──── AuthRequest ─────────────────► │  {type:"auth", token, tab_id, utc_offset_minutes}
  │◄─── AuthSuccessResponse ────────── │  {type:"auth_success", session_id}
  │                                    │  (or AuthErrorResponse on failure)
  │                                    │
  ├──── UserMessage ─────────────────► │  {type:"user_message", text}
  │◄─── BotMessage(is_complete:false)  │  streaming progress (optional)
  │◄─── BotMessage(is_complete:true) ─ │  final response
  │◄─── BotMessage(choices:[...]) ──── │  button options (optional)
  │                                    │
  ├──── PingMessage ─────────────────► │  {type:"ping"}
  │◄─── PongMessage ────────────────── │  {type:"pong"}
```

### Message Types

| Type | Direction | Schema |
|------|-----------|--------|
| `auth` | C→S | `AuthRequest`: `token`, `tab_id`, `utc_offset_minutes` |
| `auth_success` | S→C | `AuthSuccessResponse`: `session_id` |
| `auth_error` | S→C | `AuthErrorResponse`: `message` |
| `user_message` | C→S | `UserMessage`: `text` |
| `bot_message` | S→C | `BotMessage`: `text`, `is_complete`, `choices?` |
| `bot_state` | S→C | `BotStateMessage`: `state` (processing indicator) |
| `error` | S→C | `ErrorMessage`: `message` |
| `ping` | C→S | `PingMessage` |
| `pong` | S→C | `PongMessage` |

### Session Resumption

When a client reconnects with the same `token` + `tab_id`:
1. `Authenticator` re-validates the JWT
2. `SessionManager` loads the stored `ConversationStack` from Redis
3. `MessageLoop` replays any queued (undelivered) bot messages from the outbox
4. Conversation continues from the exact state where it left off

## Data Storage (Redis)

| Key Pattern | TTL | Content |
|------------|-----|---------|
| `session:{tab_id}` | `SESSION_TTL_SECONDS` | `ConversationStack` (JSON) |
| `outbox:{tab_id}` | `SESSION_TTL_SECONDS` | Undelivered `BotMessage` list |
| `lab_data:{project_id}` | `LAB_DATA_CACHE_TTL_SECONDS` | Lab/equipment info |
| `connection:{tab_id}` | `SESSION_TTL_SECONDS` | Active connection guard |

## Dependency Injection

FastAPI's `Depends()` system wires all components. Singletons use `@lru_cache`:

```python
# dependencies.py
def get_connection_handler(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
    redis_manager: Annotated[RedisManager, Depends(get_redis_dependency)],
    ...
) -> ConnectionHandler:
    ...

ConnectionHandlerDep = Annotated[ConnectionHandler, Depends(get_connection_handler)]
```

The WebSocket endpoint receives a fully-assembled `ConnectionHandler` without knowing about its dependencies.

## External Dependencies

| System | Protocol | Purpose |
|--------|----------|---------|
| Booking API | HTTPS/REST | Auth validation, booking CRUD, lab data |
| LLM provider | HTTPS/REST (OpenAI-compatible) | Chat model inference |
| Redis | TCP | Session persistence, caching, outbox |
