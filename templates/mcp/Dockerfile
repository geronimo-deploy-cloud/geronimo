FROM python:3.11.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.5.26 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

RUN groupadd -g 1000 app && useradd -u 1000 -g 1000 -m app

WORKDIR /app

COPY pyproject.toml uv.lock* ./
RUN uv sync --no-dev --no-install-project

COPY --chown=1000:1000 src/ ./src/

ENV PATH="/app/.venv/bin:$PATH"

USER 1000:1000

EXPOSE 8080

CMD ["sh", "-c", "uvicorn src.server:app --host 0.0.0.0 --port ${PORT:-8080}"]
