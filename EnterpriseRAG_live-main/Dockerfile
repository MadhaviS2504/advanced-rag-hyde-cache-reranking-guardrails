# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
ARG INSTALL_LOCAL_RERANK=0
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALL_LOCAL_RERANK" = "1" ]; then \
        uv sync --locked --no-dev --no-install-project --extra local-embeddings --extra local-rerank; \
    else \
        uv sync --locked --no-dev --no-install-project --extra local-embeddings; \
    fi

COPY app/ ./app/
COPY scripts/serve.py ./scripts/serve.py

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/root/.cache/huggingface

EXPOSE 8000

CMD ["python", "scripts/serve.py"]