FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SWANGO_HOST=127.0.0.1 \
    SWANGO_PORT=8020 \
    SWANGO_DATA_DIR=/app/data

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
RUN uv sync --frozen --no-dev

COPY src ./src
COPY dbt ./dbt

RUN mkdir -p /app/data && chown -R appuser:appuser /app
USER appuser

EXPOSE 8020

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8020/health', timeout=3)"]

CMD ["uv", "run", "--no-sync", "swango", "serve", "--host", "127.0.0.1", "--port", "8020"]
