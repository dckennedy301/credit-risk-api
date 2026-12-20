# Small runtime image: API + model only (no training dependencies).
FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app

# Install dependencies first so code changes don't invalidate this layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra server --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --extra server

COPY models ./models

# /data holds the monitoring score log (a Docker volume, see compose.yaml).
RUN useradd --create-home appuser && mkdir /data && chown appuser /data
USER appuser

ENV PATH="/app/.venv/bin:$PATH" MODEL_DIR=/app/models PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "uvicorn credit_risk.api:app --host 0.0.0.0 --port ${PORT}"]
