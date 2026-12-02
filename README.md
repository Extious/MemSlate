# MemSlate (`v1.1.0`)

**MemSlate** is a 100% open-source ([MIT License](https://choosealicense.com/licenses/mit/)), Docker-first AI memory, bi-temporal entity graph, and context engine written in Python.

It provides a clean-room implementation compatible with the public [Supermemory v5 API specification](https://supermemory.ai/docs), [Supermemory MCP](https://supermemory.ai/docs/supermemory-mcp/mcp), and the [Memory Router](https://ai-sdk.dev/providers/community-providers/supermemory) proxy contract (plus `/v3` and `/v4` migration routes inspired by [s11ngh/supermemory-selfhosted](https://github.com/s11ngh/supermemory-selfhosted)) — eliminating closed-source server binaries and the 10,000-document self-hosted Lite cap ([Local vs. Enterprise documentation](https://supermemory.ai/docs/self-hosting/local-vs-enterprise)).

## Docker Deployment (Primary)

MemSlate ships with a multi-stage hardened container (`tini` PID-1 signal handling, non-root `gosu` volume permissions, SQLite WAL graceful shutdown, and pre-warmed ONNX neural embedding weights for sub-second cold starts).

### 1. One-Command Docker Compose Startup

From the repository root, launch the full service in one command:

```bash
docker compose up -d --build
```

Verify container readiness and follow logs:

```bash
docker compose ps
docker compose logs -f memslate
```

### 2. Mirror Acceleration & Air-Gapped Intranet Builds

If Hugging Face downloads are slow on your server, set `HF_ENDPOINT` in `.env` or inline during build:

```bash
HF_ENDPOINT=https://hf-mirror.com docker compose up -d --build
```

To also bake the ONNX Cross-Encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2`) into the image layer for 100% offline intranet operation:

```bash
PRELOAD_RERANKER=true MEMSLATE_RERANK_PROVIDER=fastembed docker compose up -d --build
```

### 3. Persistent Volumes & Optional PostgreSQL Profile

All SQLite WAL databases (`/data/memslate.db`) and runtime-cached ONNX models (`/data/models`) persist inside the `memslate_data` Docker volume (`stop_grace_period: 20s` ensures clean WAL checkpointing on restart). For multi-node PostgreSQL `pgvector` mode, run `docker compose --profile postgres up -d`.

## Production Kernel Architecture (`v1.1.0`)

1. **Native C SIMD Vector Index (`sqlite-vec`) + ONNX Neural Embeddings (`fastembed`) + True RRF**:
   - Partition-isolated KNN search via `sqlite-vec` `vec0` virtual tables (`namespace TEXT PARTITION KEY`) paired with SQLite **FTS5 BM25** lexical search and **Reciprocal Rank Fusion (RRF)** ([v5 Search Specification](https://supermemory.ai/docs/migration/api-v5-recall)).
   - Runs pre-baked local ONNX neural embeddings (`BAAI/bge-small-en-v1.5`) via `fastembed` out of the box, or pooled `httpx` OpenAI-compatible `/v1/embeddings` with automatic batching and `429 Retry-After` exponential backoff.
   - Includes PostgreSQL `pgvector` HNSW schema support (`memslate/vector_index.py`) for multi-node deployments.
2. **Two-Stage LLM Memory Reconciler & Cross-Alias Entity Disambiguation (`memslate/reconciler.py`)**:
   - **Stage 1**: Extracts atomic candidate facts, temporal validity windows (`expires_at`), pronoun coreference (`She`/`He` -> canonical subject), and inline alias definitions (`Project Apollo (aka PA)`).
   - **Stage 2**: Retrieves Top-K semantically related active memories via `sqlite-vec` ANN and executes structured **`ADD` / `UPDATE` / `SUPERSEDE` / `DELETE` / `NOOP`** reconciliation — resolving implicit transitions (e.g., migrating off AWS onto GCP), unifying cross-alias duplicates (`NYC` == `New York City`, `PG` == `PostgreSQL`), and evicting superseded vectors from active KNN while preserving full lineage history ([Memory vs RAG](https://supermemory.ai/docs/concepts/memory-vs-rag)).
3. **Modularity Graph Community Detection & Reflection (`memslate/graph.py`)**:
   - Maintains bi-temporal entity-relation edges (`valid_from` / `valid_until`), alias-resolved multi-hop BFS traversal (`/ns/{ns}/graph/traverse`), and **two-phase Louvain Newman-Girvan modularity community detection** producing hierarchical `aggregated_*` community reflections ([v5 Profiles & Consolidation](https://supermemory.ai/docs/migration/api-v5-profiles)).
4. **Crash-Safe Durable Job Queue, Industrial Notion Sync & Multi-Modal AST Ingestion**:
   - **Durable SQLite Job Queue (`memslate/worker.py`)**: Lease-locked (`locked_until`) background workers with automatic boot-time stale-job recovery, jittered exponential backoff, and dead-letter isolation.
   - **Industrial Notion Connector (`memslate/connectors.py`)**: Full Notion OAuth 2.0 flow (`/oauth/notion/callback`), Page + Database row pagination (`POST /v1/databases/{id}/query`), `last_edited_time` incremental cursor watermarking, `429 Retry-After` backoff, and real-time `X-Notion-Signature` HMAC-SHA256 webhooks ([Notion Webhooks Reference](https://developers.notion.com/reference/webhooks), [Notion Connector Guide](https://supermemory.ai/docs/connectors/notion)).
   - **PDF, Webpage & AST Chunker (`memslate/ingestion.py`)**: Binary PDF text & metadata extraction via `pypdf`, clean HTML/URL Markdown extraction, Python `ast` class/function boundary chunking, and polyglot code symbol chunking.
5. **FastAPI ASGI Server, Neural Cross-Encoder Reranker, Streamable HTTP + SSE MCP & Memory Router**:
   - **ONNX Cross-Encoder Reranking (`memslate/reranker.py`)**: Local `fastembed` `TextCrossEncoder` (`Xenova/ms-marco-MiniLM-L-6-v2`) plus `/v1/rerank` HTTP support (Jina / Cohere / vLLM / TEI).
   - **Streamable HTTP + SSE MCP (`memslate/mcp_server.py`)**: Supports `Mcp-Session-Id` stateful sessions, `GET /mcp/sse` Server-Sent Events, `POST /mcp`, and `memslate-mcp` (`stdio` & container attach).
   - **Transparent Memory Router (`memslate/router_proxy.py`)**: OpenAI-compatible `/router/{namespace}/v1/chat/completions` proxy (`stream=False` and `stream=True` SSE) that injects `<memslate_context>` automatically and learns from every turn.

## Local Python Development (Optional)

```bash
pip install -e ".[onnx,dev]"
pytest -v
memslate --host 0.0.0.0 --port 6767
```

## License

Released under the [MIT License](./LICENSE). MemSlate is an independent clean-room Python implementation built from publicly documented REST, MCP, and webhook specifications ([Supermemory Documentation](https://supermemory.ai/docs), [Notion Webhooks](https://developers.notion.com/reference/webhooks)).
