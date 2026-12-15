# Deployment Guide

## Prerequisites

- Docker 24+ and Docker Compose v2
- Access to public container images and package registries
- A local `.env` file based on [the template](../.env.example)
- Network access to your upstream booking API and OpenAI-compatible LLM provider

## Environment Variables

Copy the template to `.env` in the project root and replace the sample LLM values. Do not commit real credentials or TLS keys.

```bash
# Booking API
BOOKING_API_BASE_URL=http://127.0.0.1:8000/api

# Redis
REDIS_HOST=127.0.0.1       # Override to 'redis' when running in Docker Compose
REDIS_PORT=10210            # Override to 6379 when using the compose Redis service
REDIS_USERNAME=default
# REDIS_PASSWORD=replace-with-your-redis-password

# OpenAI-compatible LLM provider (required; replace these sample values)
LLM_BASE_URL=https://llm.example.com/v1
LLM_API_KEY=replace-with-your-provider-key
MODEL_NAME=your-model-id
# PROXY_URL=http://127.0.0.1:3128

# Booking Configuration
MIN_BOOKING_DURATION_MINUTES=30
MAX_BOOKING_DURATION_MINUTES=720
DEFAULT_SEARCH_DAYS=7
MAX_RECOMMENDED_SLOTS=3

# Cache & Session
LAB_DATA_CACHE_TTL_SECONDS=300
SESSION_TTL_SECONDS=1800

# WebSocket Heartbeat
HEARTBEAT_INTERVAL_SECONDS=15
HEARTBEAT_TIMEOUT_SECONDS=10
```

> Compose overrides `REDIS_HOST`, `REDIS_PORT`, and `REDIS_PASSWORD` for the bundled Redis service. When using Compose, set `BOOKING_API_BASE_URL` to an address reachable from the app container; `127.0.0.1` refers to the container itself.

## Local Development

### Option 1: Docker Compose (recommended)

```bash
# Build and start Redis + App + Nginx
docker compose -f docker-compose.dev.yml up --build

# Access points:
# App (direct):  http://localhost:1305
# App (nginx):   http://localhost:1306
# WebSocket:     ws://localhost:1305/ws/booking
#                ws://localhost:1306/ws/booking
```

**Services started:**

| Service | Image | Port |
| --- | --- | --- |
| `redis` | `redis:7.4-alpine` | `127.0.0.1:2004:6379` |
| `app` | Built from `Dockerfile` | `1305:8080` |
| `nginx` | `nginx:1.30-alpine` | `1306:80` |

### Option 2: Local Python (no Docker)

```bash
# Install dependencies
uv sync

# Start Redis separately (e.g. via Docker)
docker run -d -p 127.0.0.1:10210:6379 redis:7.4-alpine

# Run the app
uv run uvicorn app.server:app --host 0.0.0.0 --port 8080 --reload

# WebSocket available at: ws://localhost:8080/ws/booking
```

## Production Deployment

### Docker Compose (prod)

Provision a certificate for your deployment hostname and its private key outside version control. Place them in the local TLS directory as `fullchain.pem` and `privkey.pem`, or set `TLS_CERT_DIR` to a directory containing those files. Compose mounts that directory read-only.

```bash
docker compose -f docker-compose.prod.yml up -d --build
```

**Differences from dev:**

- Nginx terminates TLS on port 443 and redirects HTTP on port 80
- Redis stays on an internal network shared only with the app
- `restart: unless-stopped` on all services
- No port exposure for `app` — traffic only via Nginx

> Review the [production Compose file](../docker-compose.prod.yml) and set `server_name` in the [Nginx config](../nginx/conf-pro.d/default.conf) to the hostname covered by your certificate.

### Nginx Configuration

- Dev config: `nginx/conf-dev.d/`
- Prod config: [nginx/conf-pro.d/default.conf](../nginx/conf-pro.d/default.conf)

Nginx proxies WebSocket connections with the required headers:

```nginx
location /ws/ {
    proxy_pass http://app:8080;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
}
```

## Docker Image

### Build

```bash
docker build -t lab-booking-chatbot:latest .
```

### Multi-stage Build Details

| Stage | Base Image | Purpose |
| --- | --- | --- |
| `builder` | `python:3.11.6-slim-bullseye` | Install deps with `uv`, compile `.pyc` |
| `runtime` | `python:3.11.6-slim-bullseye` | Minimal image, non-root user |

**Security hardening in runtime stage:**

- Non-root user: `fastapi` (UID/GID 10001)
- App files: `chmod -R 550` (owner + group read/execute, no write)
- `tini` as PID 1 for proper signal handling and zombie process reaping
- No dev dependencies in image

### Run Standalone

```bash
docker run -d \
  --name lab-booking-chatbot \
  --env-file .env \
  -e REDIS_HOST=host.docker.internal \
  -e REDIS_PORT=10210 \
  -p 8080:8080 \
  lab-booking-chatbot:latest
```

## Health Check

```bash
curl http://localhost:8080/health
# 200 OK — {"status": "ok"}
```

The app logs `"Redis connection successful"` on startup. If Redis is unreachable, it logs an error but does not crash (degraded mode).

## Session Management

```bash
# Delete a specific session (force disconnect + cleanup)
curl -X DELETE http://localhost:8080/session/{tab_id}
```

## Running Tests

```bash
# All tests
uv run pytest

# Skip integration tests (no Redis/API needed)
uv run pytest -m "not integration"

# With coverage report
uv run pytest --cov=app --cov-report=html
open htmlcov/index.html
```

## Logs

The app uses Python's standard `logging` module configured in `server.py`:

```text
2025-01-15 10:30:00,123 - app.server - INFO - Starting lab booking chatbot
2025-01-15 10:30:00,145 - app.server - INFO - Redis connection successful
2025-01-15 10:30:05,201 - app.handlers.connection - INFO - WebSocket connection accepted
```

View logs in Docker:

```bash
docker compose -f docker-compose.dev.yml logs -f app
```

## Upgrading Dependencies

```bash
uv lock --upgrade          # Upgrade all dependencies
uv sync                    # Sync the local environment
uv run pytest              # Verify nothing broke
```

## Troubleshooting

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| `Redis connection failed!` on startup | Wrong `REDIS_HOST`/`REDIS_PORT` | Check env vars; in compose use `REDIS_HOST=redis` |
| `auth_error` on connect | Invalid JWT or wrong `BOOKING_API_BASE_URL` | Verify the token and upstream API URL |
| WebSocket immediately disconnects | `tab_id` already active in another tab | Use a new UUID for `tab_id` |
| LLM calls fail | Incorrect LLM base URL, key, or model ID | Verify `LLM_BASE_URL`, `LLM_API_KEY`, and `MODEL_NAME` |
| Proxy errors | `PROXY_URL` set but unreachable | Unset `PROXY_URL` or fix proxy |
