"""Production configuration management for MemSlate v1.0."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MemSlateConfig:
    """Runtime configuration supporting ONNX neural models, sqlite-vec/pgvector, and durable workers."""

    host: str = "0.0.0.0"
    port: int = 6767
    data_dir: Path = Path.home() / ".memslate"
    db_path: Path | None = None
    postgres_dsn: str = ""
    api_key: str = ""

    # Durable background worker settings
    enable_worker: bool = False
    worker_concurrency: int = 2
    worker_poll_interval: float = 0.25
    job_lease_seconds: int = 60
    job_max_attempts: int = 5

    # Neural Embedding configuration:
    # "fastembed" (local ONNX Runtime neural embeddings, e.g. BAAI/bge-small-en-v1.5)
    # "openai" (pooled httpx client with batching & 429 exponential backoff)
    # "local_hash" (lightweight deterministic unit-test / air-gapped fallback)
    embedding_provider: str = "auto"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = 384
    embedding_batch_size: int = 128

    # Vector index engine: "auto" -> sqlite-vec C extension if available, else NumPy BLAS SIMD
    vector_backend: str = "auto"

    # Two-stage LLM Reconciler configuration ("openai" or "semantic")
    llm_provider: str = "auto"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    reconcile_top_k: int = 8

    # Neural Cross-Encoder Reranker:
    # "fastembed" (local ONNX TextCrossEncoder, e.g. Xenova/ms-marco-MiniLM-L-6-v2)
    # "rerank_api" (/v1/rerank HTTP API for Jina/Cohere/vLLM/TEI/BGE)
    # "bm25_span" (IDF + minimal-window span cross-scorer)
    rerank_provider: str = "auto"
    rerank_base_url: str = "https://api.jina.ai/v1"
    rerank_api_key: str = ""
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Notion OAuth 2.0 optional credentials
    notion_client_id: str = ""
    notion_client_secret: str = ""
    notion_redirect_uri: str = ""

    # Container / ONNX model cache directory (defaults to <data_dir>/models, with /opt/memslate/models image layer support)
    model_cache_dir: str = ""

    # Chunking defaults
    chunk_size: int = 800
    chunk_overlap: int = 120

    def resolved_db_path(self) -> Path:
        if self.db_path is not None:
            return Path(self.db_path)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "memslate.db"

    def resolved_model_cache_dir(self) -> Path:
        if self.model_cache_dir.strip():
            p = Path(self.model_cache_dir.strip())
            p.mkdir(parents=True, exist_ok=True)
            return p
        base = self.db_path.parent if self.db_path is not None else self.data_dir
        target = Path(base) / "models"
        target.mkdir(parents=True, exist_ok=True)
        return target

    @classmethod
    def from_env(cls) -> "MemSlateConfig":
        data_dir_raw = os.environ.get("MEMSLATE_DATA_DIR", "").strip()
        data_dir = Path(data_dir_raw) if data_dir_raw else Path.home() / ".memslate"
        db_path_raw = os.environ.get("MEMSLATE_DB_PATH", "").strip()
        db_path = Path(db_path_raw) if db_path_raw else None

        api_key = (
            os.environ.get("MEMSLATE_API_KEY")
            or os.environ.get("SUPERMEMORY_API_KEY")
            or ""
        ).strip()

        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        openai_base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()

        emb_provider = os.environ.get("MEMSLATE_EMBEDDING_PROVIDER", "auto").strip()
        emb_model_default = (
            "text-embedding-3-small"
            if emb_provider == "openai"
            else "BAAI/bge-small-en-v1.5"
        )

        llm_provider = os.environ.get("MEMSLATE_LLM_PROVIDER", "auto").strip()
        rerank_provider = os.environ.get("MEMSLATE_RERANK_PROVIDER", "auto").strip()
        model_cache_dir = (
            os.environ.get("MEMSLATE_MODEL_CACHE_DIR")
            or os.environ.get("FASTEMBED_CACHE_PATH")
            or ""
        ).strip()

        enable_worker = os.environ.get(
            "MEMSLATE_ENABLE_WORKER",
            os.environ.get("MEMSLATE_ENABLE_DREAMING_WORKER", "false"),
        ).lower() in ("1", "true", "yes")

        return cls(
            host=os.environ.get("MEMSLATE_HOST", os.environ.get("HOST", "0.0.0.0")),
            port=int(os.environ.get("MEMSLATE_PORT", os.environ.get("PORT", "6767"))),
            data_dir=data_dir,
            db_path=db_path,
            postgres_dsn=os.environ.get("MEMSLATE_POSTGRES_DSN", os.environ.get("DATABASE_URL", "")).strip(),
            api_key=api_key,
            enable_worker=enable_worker,
            worker_concurrency=int(os.environ.get("MEMSLATE_WORKER_CONCURRENCY", "2")),
            embedding_provider=emb_provider,
            embedding_base_url=os.environ.get("MEMSLATE_EMBEDDING_BASE_URL", openai_base),
            embedding_api_key=os.environ.get("MEMSLATE_EMBEDDING_API_KEY", openai_key),
            embedding_model=os.environ.get("MEMSLATE_EMBEDDING_MODEL", emb_model_default),
            embedding_dimensions=int(os.environ.get("MEMSLATE_EMBEDDING_DIMENSIONS", "384")),
            vector_backend=os.environ.get("MEMSLATE_VECTOR_BACKEND", "auto"),
            llm_provider=llm_provider,
            llm_base_url=os.environ.get("MEMSLATE_LLM_BASE_URL", openai_base),
            llm_api_key=os.environ.get("MEMSLATE_LLM_API_KEY", openai_key),
            llm_model=os.environ.get("MEMSLATE_LLM_MODEL", os.environ.get("OPENAI_MODEL", "gpt-4o-mini")),
            rerank_provider=rerank_provider,
            rerank_base_url=os.environ.get("MEMSLATE_RERANK_BASE_URL", "https://api.jina.ai/v1"),
            rerank_api_key=os.environ.get("MEMSLATE_RERANK_API_KEY", ""),
            rerank_model=os.environ.get("MEMSLATE_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"),
            notion_client_id=os.environ.get("NOTION_CLIENT_ID", ""),
            notion_client_secret=os.environ.get("NOTION_CLIENT_SECRET", ""),
            notion_redirect_uri=os.environ.get("NOTION_REDIRECT_URI", ""),
            model_cache_dir=model_cache_dir,
            chunk_size=int(os.environ.get("MEMSLATE_CHUNK_SIZE", "800")),
            chunk_overlap=int(os.environ.get("MEMSLATE_CHUNK_OVERLAP", "120")),
        )
