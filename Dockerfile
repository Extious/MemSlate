# syntax=docker/dockerfile:1
# ==============================================================================
# Stage 1: Wheel & ONNX Model Warmup Builder
# ==============================================================================
FROM python:3.12-slim AS builder

ARG PRELOAD_MODELS=true
ARG PRELOAD_RERANKER=false
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
ARG HF_ENDPOINT=https://huggingface.co

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_ENDPOINT=${HF_ENDPOINT}

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md LICENSE ./
COPY memslate ./memslate

RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir ".[onnx]" && \
    mkdir -p /opt/memslate/models && \
    if [ "${PRELOAD_MODELS}" = "true" ]; then \
        MEMSLATE_EMBEDDING_MODEL="${EMBEDDING_MODEL}" \
        MEMSLATE_RERANK_MODEL="${RERANK_MODEL}" \
        memslate --preload-models --cache-dir /opt/memslate/models \
        $( [ "${PRELOAD_RERANKER}" = "true" ] && echo "--include-reranker" || true ); \
    fi

# ==============================================================================
# Stage 2: Minimal Hardened Production Runtime (tini + non-root gosu + WAL safe)
# ==============================================================================
FROM python:3.12-slim AS runtime

RUN apt-get update && \
    apt-get install -y --no-install-recommends tini gosu ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd -g 10001 memslate && \
    useradd -u 10001 -g memslate -d /data -s /sbin/nologin memslate && \
    mkdir -p /data/models /opt/memslate/models && \
    chown -R memslate:memslate /data /opt/memslate

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=memslate:memslate /opt/memslate/models /opt/memslate/models
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MEMSLATE_HOST=0.0.0.0 \
    MEMSLATE_PORT=6767 \
    MEMSLATE_DATA_DIR=/data \
    MEMSLATE_ENABLE_WORKER=true \
    MEMSLATE_VECTOR_BACKEND=auto \
    MEMSLATE_EMBEDDING_PROVIDER=auto \
    MEMSLATE_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 \
    MEMSLATE_RERANK_PROVIDER=auto

WORKDIR /data
VOLUME ["/data"]
EXPOSE 6767
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["memslate", "--healthcheck"]

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/docker-entrypoint.sh"]
CMD ["memslate", "--host", "0.0.0.0", "--port", "6767", "--server", "uvicorn"]
