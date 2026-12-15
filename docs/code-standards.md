# Code Standards & Architecture Conventions

## Project Structure

```
lab-booking-chatbot/
├── app/                        # Application source
│   ├── server.py               # FastAPI app + WebSocket endpoint
│   ├── dependencies.py         # FastAPI Depends wiring
│   ├── config/                 # Settings, LLM, Redis, HTTP client
│   ├── core/                   # Orchestrator, context, intent routing
│   │   └── agents/             # Pydantic AI agents
│   ├── capabilities/           # Vertical-slice capability handlers
│   │   ├── base.py             # HandlerResult, HandlerContext, Protocol
│   │   ├── booking/            # booking.create/update/cancel/list
│   │   │   ├── agents/         # extract_agent, recommend_agent, etc.
│   │   │   ├── utils/          # confirm_utils, formatting helpers
│   │   │   └── state.py        # Pydantic state models per phase
│   │   ├── policy/
│   │   ├── smalltalk/
│   │   └── lab_status/
│   ├── handlers/               # WebSocket transport layer
│   ├── services/               # Domain services (booking, lab, session, auth)
│   ├── schemas/                # Pydantic DTOs (message, booking, lab)
│   └── utils/                  # Timezone helpers
├── tests/                      # Mirrors app/ structure
├── docs/                       # Project documentation
├── nginx/                      # Nginx configs for dev/prod
├── pyproject.toml
├── Dockerfile
├── docker-compose.dev.yml
└── docker-compose.prod.yml
```

## Python Standards

### Version & Tooling
- Python **3.11.6** (pinned in `.python-version`)
- Package management: **`uv`** (never pip directly)
- Linting: **ruff** (via pre-commit)
- Type checking: **mypy** (`.mypy_cache/` present)

### File Size Limit
Keep individual Python files under **200 lines**. If a file grows beyond this:
1. Identify logical separation points (classes, concern groups)
2. Extract to a new module with a descriptive kebab-case filename
3. Re-export from the original if needed for backward compat

### Imports
```python
# Standard library first
from __future__ import annotations
import asyncio
import logging

# Third-party
from fastapi import WebSocket
from pydantic import BaseModel

# Internal — absolute imports only
from app.config.settings import Settings
from app.core.context import ConversationStack
```

- Always use **absolute imports** (`from app.xxx import ...`)
- No relative imports (`from ..xxx import ...`)
- `from __future__ import annotations` in all files using forward references

### Type Annotations
- Annotate all function signatures: parameters + return types
- Use `|` union syntax (Python 3.10+): `str | None` not `Optional[str]`
- Use `list[str]` not `List[str]`

```python
# Correct
async def handle(self, message: str, context: ConversationContext | None) -> HandlerResult:
    ...

# Wrong
async def handle(self, message, context=None):
    ...
```

### Async
- All I/O operations must be `async` — no blocking calls in async code
- Use `asyncio.wait()` for racing concurrent tasks, not `asyncio.gather()` when first-done semantics are needed
- Prefer `asyncio.Event` over polling for signaling between coroutines

### Logging
```python
logger = logging.getLogger(__name__)  # Module-level, always __name__

logger.info("WebSocket connection accepted, awaiting authentication")
logger.error("Redis connection failed!")
logger.debug("Routing to capability: %s", capability_id)  # Use % formatting
```

- No `print()` statements in production code
- Use structured log messages with context (user_id, tab_id, capability_id where relevant)
- Log at `INFO` for significant lifecycle events, `DEBUG` for routing/state details, `ERROR` for failures

## Architecture Conventions

### Dependency Injection Pattern

All runtime dependencies are injected via FastAPI `Depends()`. Singletons use `@lru_cache`.

```python
from functools import lru_cache
from fastapi import Depends
from typing import Annotated

@lru_cache
def get_settings() -> Settings:
    return Settings()

SettingsDep = Annotated[Settings, Depends(get_settings)]
```

**Rules:**
- Never instantiate services directly inside handlers or capabilities
- Singleton services live in `app/config/` or `app/dependencies.py`
- `HandlerContext` is the dependency bag injected into capability handlers

### Capability Handler Pattern

Every capability handler must implement the `CapabilityHandler` protocol:

```python
from app.capabilities.base import CapabilityHandler, HandlerContext, HandlerResult
from app.core.context import ConversationContext

class MyCapabilityHandler:
    """Single-line description of what this capability does."""

    async def handle(
        self,
        message: str,
        context: ConversationContext | None,
        ctx: HandlerContext,
    ) -> HandlerResult:
        ...
        return HandlerResult(
            messages=["Response text"],
            choices=["Option A", "Option B"],  # optional
            is_complete=True,
            updated_state={},
            updated_history=[],
        )
```

**Rules:**
- Each capability lives in its own subdirectory under `app/capabilities/`
- State is always a Pydantic model; serialize with `.model_dump()` before returning
- History is always `list[dict]` produced by `ModelMessagesTypeAdapter.dump_python(..., mode="json")`
- Return `is_complete=True` only when the capability is fully done

### Pydantic Models

```python
from pydantic import BaseModel, Field

class BookingState(BaseModel):
    phase: str = "extracting"
    lab_id: int | None = None
    start_time: str | None = None  # ISO 8601 UTC string
    duration_minutes: int | None = None
```

**Rules:**
- All Pydantic models use `Field(...)` with a `description` for required fields
- Use `model_config = ConfigDict(...)` for model-level settings, not `class Config`
- State models must be JSON-serializable (no datetime objects — use ISO strings)
- DTO schemas live in `app/schemas/`; domain state models live alongside their capability

### Settings

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    REDIS_HOST: str = Field(default="127.0.0.1")
    API_KEY: str = Field(...)  # required — no default
```

**Rules:**
- Required env vars use `Field(...)` with no default
- Optional env vars have a documented default
- Add `@field_validator` for non-trivial validation (URL format, range checks)
- Env var names are `SCREAMING_SNAKE_CASE`

### Error Handling

```python
try:
    result = await booking_service.create_booking(params)
except BookingConflictError as exc:
    return HandlerResult(
        messages=[f"That slot is no longer available: {exc}"],
        is_complete=True,
        updated_state=state.model_dump(),
        updated_history=history,
    )
except Exception:
    logger.exception("Unexpected error creating booking for user %s", ctx.user_id)
    return HandlerResult(
        messages=["Something went wrong. Please try again."],
        is_complete=True,
        updated_state={},
        updated_history=[],
    )
```

**Rules:**
- Catch specific exceptions first; bare `except Exception` is the last resort
- Log unexpected exceptions with `logger.exception()` (includes traceback)
- Always return a user-friendly message — never let the stack trace leak to the client
- Capabilities must not raise exceptions up to the Orchestrator

## Testing Standards

### Structure

Tests mirror `app/` structure exactly:

```
tests/
├── capabilities/
│   ├── booking/
│   └── policy/
├── core/
├── handlers/
└── services/
```

### Test File Conventions

```python
import pytest
from unittest.mock import AsyncMock, MagicMock
from pydantic_ai.models.test import TestModel

# Fixtures at module level
@pytest.fixture
def mock_booking_service() -> AsyncMock:
    service = AsyncMock()
    service.create_booking.return_value = {"id": 42, "status": "confirmed"}
    return service

# Test classes group related tests
class TestBookingCreateHandler:
    @pytest.mark.asyncio
    async def test_extracts_booking_params_from_natural_language(
        self, mock_booking_service: AsyncMock
    ) -> None:
        ...
```

### LLM Mocking

Always use `TestModel` from `pydantic_ai.models.test` for unit tests. Never call a live LLM in unit tests.

```python
from pydantic_ai.models.test import TestModel

model = TestModel()
agent = create_intent_agent(model)
result = await agent.run("book lab A tomorrow at 2pm")
```

### HTTP Mocking

Use `respx` for mocking `httpx` calls:

```python
import respx
import httpx

@respx.mock
async def test_booking_service_creates_booking():
    respx.post("http://127.0.0.1:8000/api/bookings/").mock(
        return_value=httpx.Response(201, json={"id": 42})
    )
    ...
```

### Markers

| Marker | When to use |
|--------|------------|
| `@pytest.mark.asyncio` | All async test functions |
| `@pytest.mark.integration` | Tests requiring live Redis or upstream API |
| `@pytest.mark.skipif(...)` | Skip when optional dependency is unavailable |

### Running Tests

```bash
uv run pytest                          # all tests
uv run pytest tests/capabilities/      # specific directory
uv run pytest -m "not integration"     # skip integration tests
uv run pytest --cov=app --cov-report=html  # with coverage
```

## Git & Pre-commit

Pre-commit hooks are configured in `.pre-commit-config.yaml`:
- `ruff` — linting + import sorting
- Runs on every `git commit`

```bash
uv run pre-commit install    # one-time setup
uv run pre-commit run --all  # run manually
```

## Naming Conventions

| Entity | Convention | Example |
|--------|-----------|---------|
| Python files | `snake_case` | `session_manager.py` |
| Classes | `PascalCase` | `ConnectionHandler` |
| Functions/methods | `snake_case` | `handle_connection()` |
| Constants | `SCREAMING_SNAKE_CASE` | `SESSION_TTL_SECONDS` |
| Capability IDs | `domain.action` | `booking.create` |
| Redis keys | `type:{id}` | `session:{tab_id}` |
| Doc files | `kebab-case` | `code-standards.md` |
