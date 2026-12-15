# Lab Booking Chatbot

A conversational assistant for booking, updating, and cancelling lab equipment reservations over a WebSocket connection. It uses FastAPI, Pydantic AI, Redis, and a configurable OpenAI-compatible LLM provider.

## Quick Start

1. Copy [.env.example](.env.example) to a local environment file named `.env` and replace the sample LLM settings. Configure the booking API URL so it is reachable from the app; loopback inside a container refers to the container itself.
2. For a container deployment, install Docker with Compose v2 and start the development stack:

   ```bash
   docker compose -f docker-compose.dev.yml up --build
   ```

| Endpoint | URL |
| --- | --- |
| WebSocket (direct) | `ws://localhost:1305/ws/booking` |
| WebSocket (via Nginx) | `ws://localhost:1306/ws/booking` |
| Health check | `http://localhost:1305/health` |

For local Python development, see the [deployment guide](docs/deployment-guide.md#option-2-local-python-no-docker).

## WebSocket Protocol

Connect to `/ws/booking` and send an `auth` message first:

```json
{
  "type": "auth",
  "token": "<booking-api-token>",
  "tab_id": "<client-generated-uuid>",
  "utc_offset_minutes": 0
}
```

After `auth_success`, send text in a `user_message`:

```json
{ "type": "user_message", "text": "Book Lab A tomorrow at 2 pm for two hours" }
```

The assistant responds with `bot_message` messages, which may include `choices`. Reply to server `ping` messages with `pong` to keep the connection open.

## Capabilities

- Create, update, cancel, or list lab bookings.
- Check lab availability.
- Ask questions about the supplied lab policy documents. Replace the bundled examples with your approved policies before deployment.

## Development

```bash
uv sync
uv run pytest
uv run pytest -m "not integration"
uv run pre-commit run --all-files
```

## Documentation

- [Deployment guide](docs/deployment-guide.md)
- [System architecture](docs/system-architecture.md)
- [Codebase summary](docs/codebase-summary.md)
- [Coding standards](docs/code-standards.md)
- [Project overview](docs/project-overview-pdr.md)
- [Roadmap](docs/project-roadmap.md)

No license is granted by this README. Confirm that you have permission before redistributing the project.
