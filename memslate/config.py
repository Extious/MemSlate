"""Configuration management for MemSlate."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MemSlateConfig:
    """Runtime configuration loaded from environment variables or constructor args."""

    host: str = "0.0.0.0"
    port: int = 6767
    data_dir: Path = Path.home() / ".memslate"
    db_path: Path | None = None
    api_key: str = ""
    enable_dreaming_worker: bool = False

    # Embedding configuration ("local" uses zero-dependency deterministic L2 embeddings;
    # "openai" calls any OpenAI-compatible /v1/embeddings endpoint including Ollama/vLLM/Novita)
    embedding_provider: str = "local"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 384

    # LLM extraction & query rewriting configuration ("heuristic" or "openai")
    llm_provider: str = "heuristic"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"

    # Reranker configuration ("local" = phrase/span/IDF cross-scorer;
    # "rerank_api" = standard /v1/rerank endpoint for Cohere/Jina/vLLM/TEI/BGE;
    # "llm" = OpenAI-compatible listwise LLM reranker)
    rerank_provider: str = "local"
    rerank_base_url: str = "https://api.jina.ai/v1"
    rerank_api_key: str = ""
    rerank_model: str = "jina-reranker-v2-base-multilingual"

    # Chunking defaults
    chunk_size: int = 800
    chunk_overlap: int = 120

    def resolved_db_path(self) -> Path:
        if self.db_path is not None:
            return Path(self.db_path)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "memslate.db"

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

        emb_provider = os.environ.get("MEMSLATE_EMBEDDING_PROVIDER", "").strip()
        if not emb_provider:
            emb_provider = "openai" if os.environ.get("MEMSLATE_EMBEDDING_API_KEY") else "local"

        llm_provider = os.environ.get("MEMSLATE_LLM_PROVIDER", "").strip()
        if not llm_provider:
            llm_provider = "openai" if (os.environ.get("MEMSLATE_LLM_API_KEY") or openai_key) else "heuristic"

        rerank_provider = os.environ.get("MEMSLATE_RERANK_PROVIDER", "").strip()
        if not rerank_provider:
            rerank_provider = "rerank_api" if os.environ.get("MEMSLATE_RERANK_API_KEY") else "local"

        dreaming_flag = os.environ.get("MEMSLATE_ENABLE_DREAMING_WORKER", "false").lower() in ("1", "true", "yes")

        return cls(
            host=os.environ.get("MEMSLATE_HOST", os.environ.get("HOST", "0.0.0.0")),
            port=int(os.environ.get("MEMSLATE_PORT", os.environ.get("PORT", "6767"))),
            data_dir=data_dir,
            db_path=db_path,
            api_key=api_key,
            enable_dreaming_worker=dreaming_flag,
            embedding_provider=emb_provider,
            embedding_base_url=os.environ.get("MEMSLATE_EMBEDDING_BASE_URL", openai_base),
            embedding_api_key=os.environ.get("MEMSLATE_EMBEDDING_API_KEY", openai_key),
            embedding_model=os.environ.get("MEMSLATE_EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_dimensions=int(os.environ.get("MEMSLATE_EMBEDDING_DIMENSIONS", "384")),
            llm_provider=llm_provider,
            llm_base_url=os.environ.get("MEMSLATE_LLM_BASE_URL", openai_base),
            llm_api_key=os.environ.get("MEMSLATE_LLM_API_KEY", openai_key),
            llm_model=os.environ.get("MEMSLATE_LLM_MODEL", os.environ.get("OPENAI_MODEL", "gpt-4o-mini")),
            rerank_provider=rerank_provider,
            rerank_base_url=os.environ.get("MEMSLATE_RERANK_BASE_URL", "https://api.jina.ai/v1"),
            rerank_api_key=os.environ.get("MEMSLATE_RERANK_API_KEY", ""),
            rerank_model=os.environ.get("MEMSLATE_RERANK_MODEL", "jina-reranker-v2-base-multilingual"),
            chunk_size=int(os.environ.get("MEMSLATE_CHUNK_SIZE", "800")),
            chunk_overlap=int(os.environ.get("MEMSLATE_CHUNK_OVERLAP", "120")),
        )
