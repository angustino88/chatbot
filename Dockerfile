# syntax=docker/dockerfile:1.7

# Stage 1: Builder
FROM python:3.11.6-slim-bullseye AS builder

# Import the uv binary directly from the official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Configure uv behavior:
# UV_COMPILE_BYTECODE: Pre-compiles .pyc files for faster application cold-starts.
# UV_LINK_MODE: Ensures dependencies are fully copied, not symlinked to the cache.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Step 1: Copy dependency definitions first to maximize Docker layer caching
COPY pyproject.toml uv.lock ./

# Step 2: Install production dependencies into a virtual environment (.venv)
# --mount=type=cache: Persists uv's cache across builds for instant rebuilds.
# --frozen: Strictly enforces the uv.lock file (no silent updates).
# --no-install-project: This repo runs as source code (no package install step required).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# Step 3: Copy application source code
COPY ./app ./app

# Stage 2: Runtime
FROM python:3.11.6-slim-bullseye AS runtime

# Enforce Python environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    APP_MODULE="app.main:app" \
    PORT=8080

# Install tini for proper PID 1 signal handling and zombie process reaping
RUN apt-get update && apt-get install -y --no-install-recommends tini \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create a dedicated non-root user and group
RUN groupadd --system --gid 10001 fastapi \
    && useradd --system --uid 10001 --gid fastapi --no-create-home fastapi

# Copy the isolated virtual environment and application code from the builder
COPY --from=builder --chown=fastapi:fastapi /app/.venv /app/.venv
COPY --from=builder --chown=fastapi:fastapi /app/app ./app

# Apply strict read-only permissions to the application directory
RUN chown fastapi:fastapi /app && \
    chmod -R 550 /app && \
    chmod +x /app/.venv/bin/uvicorn

# Uploaded lab documents: a new volume mounted here takes over this owner
RUN mkdir -p /data/knowledge && chown -R fastapi:fastapi /data

# Switch to the non-root user
USER fastapi

EXPOSE ${PORT}

# Native Python Healthcheck (Eliminates the need for curl/wget in the runtime image)
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=2)" || exit 1

# Use tini as the entrypoint to handle SIGTERM gracefully
ENTRYPOINT ["/usr/bin/tini", "--"]

# Execute the application via Uvicorn
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
