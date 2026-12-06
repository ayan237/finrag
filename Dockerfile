FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    FASTEMBED_CACHE_PATH=/app/.fastembed_cache
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY web ./web
COPY scripts ./scripts
RUN uv sync --frozen --no-dev
# Bake the ONNX models into the image so containers start fast and work offline.
RUN uv run python -c "from finrag.store import dense_model, sparse_model; from finrag.retrieve import reranker; dense_model(); sparse_model(); reranker()"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uv", "run", "--no-dev", "uvicorn", "finrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
