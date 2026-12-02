# MemSlate (`v1.0.0`)

**MemSlate** is a 100% open-source ([MIT License](https://choosealicense.com/licenses/mit/)), production-grade AI memory, bi-temporal entity graph, and context engine written in Python.

It provides a clean-room implementation compatible with the public [Supermemory v5 API specification](https://supermemory.ai/docs), [Supermemory MCP](https://supermemory.ai/docs/supermemory-mcp/mcp), and the [Memory Router](https://ai-sdk.dev/providers/community-providers/supermemory) proxy contract (plus `/v3` and `/v4` migration routes inspired by [s11ngh/supermemory-selfhosted](https://github.com/s11ngh/supermemory-selfhosted)) — eliminating closed-source server binaries and the 10,000-document self-hosted Lite cap ([Local vs. Enterprise documentation](https://supermemory.ai/docs/self-hosting/local-vs-enterprise)).

## Production Kernel Architecture (`v1.0.0`)

1. **Native C SIMD Vector Index (`sqlite-vec`) + ONNX Neural Embeddings (`fastembed`) + True RRF**:
   - Partition-isolated KNN search via `sqlite-vec` `vec0` virtual tables (`namespace TEXT PARTITION KEY`) paired with SQLite **FTS5 BM25** lexical search and **Reciprocal Rank Fusion (RRF)** ([v5 Search Specification](https://supermemory.ai/docs/migration/api-v5-recall)).
   - Runs local ONNX neural embeddings (`BAAI/bge-small-en-v1.5`, `BAAI/bge-m3`, etc.) via `fastembed` out of the box, or pooled `httpx` OpenAI-compatible `/v1/embeddings` with automatic batching and `429 Retry-After` exponential backoff.
   - Includes PostgreSQL `pgvector` HNSW schema support (`memslate/vector_index.py`) for multi-node deployments.
2. **Two-Stage LLM Memory Reconciler & Cross-Alias Entity Disambiguation (`memslate/reconciler.py`)**:
   - **Stage 1**: Extracts atomic candidate facts, temporal validity windows (`expires_at`), pronoun coreference (`She`/`He` -> canonical subject), and inline alias definitions (`Project Apollo (aka PA)`).
   - **Stage 2**: Retrieves Top-K semantically related active memories via `sqlite-vec` ANN and executes structured **`ADD` / `UPDATE` / `SUPERSEDE` / `DELETE` / `NOOP`** reconciliation — resolving implicit transitions (e.g., migrating off AWS onto GCP), unifying cross-alias duplicates (`NYC` == `New York City`, `PG` == `PostgreSQL`), and evicting superseded vectors from active KNN while preserving full lineage history ([Memory vs RAG](https://supermemory.ai/docs/concepts/memory-vs-rag)).
3. **Modularity Graph Community Detection & Reflection (`memslate/graph.py`)**:
   - Maintains bi-temporal entity-relation edges (`valid_from` / `valid_until`), alias-resolved multi-hop BFS traversal (`/ns/{ns}/graph/traverse`), and **Newman-Girvan modularity (Louvain local-moving) community detection** producing hierarchical `aggregated_*` community reflections ([v5 Profiles & Consolidation](https://supermemory.ai/docs/migration/api-v5-profiles)).
4. **Crash-Safe Durable Job Queue, Industrial Notion Sync & Multi-Modal AST Ingestion**:
   - **Durable SQLite Job Queue (`memslate/worker.py`)**: Lease-locked (`locked_until`) background workers with automatic boot-time stale-job recovery, jittered exponential backoff, and dead-letter isolation.
   - **Industrial Notion Connector (`memslate/connectors.py`)**: Full Notion OAuth 2.0 flow (`/oauth/notion/callback`), Page + Database row pagination (`POST /v1/databases/{id}/query`), `last_edited_time` incremental cursor watermarking, `429 Retry-After` backoff, and real-time `X-Notion-Signature` HMAC-SHA256 webhooks ([Notion Webhooks Reference](https://developers.notion.com/reference/webhooks), [Notion Connector Guide](https://supermemory.ai/docs/connectors/notion)).
   - **PDF, Webpage & AST Chunker (`memslate/ingestion.py`)**: Binary PDF text & metadata extraction via `pypdf`, clean HTML/URL Markdown extraction, Python `ast` class/function boundary chunking, and polyglot code symbol chunking.
5. **FastAPI ASGI Server, Neural Cross-Encoder Reranker, Streamable HTTP + SSE MCP & Memory Router**:
   - **ONNX Cross-Encoder Reranking (`memslate/reranker.py`)**: Local `fastembed` `TextCrossEncoder` (`Xenova/ms-marco-MiniLM-L-6-v2`) plus `/v1/rerank` HTTP support (Jina / Cohere / vLLM / TEI).
   - **Streamable HTTP + SSE MCP (`memslate/mcp_server.py`)**: Supports `Mcp-Session-Id` stateful sessions, `GET /mcp/sse` Server-Sent Events, `POST /mcp`, and `memslate-mcp` (`stdio`).
   - **Transparent Memory Router (`memslate/router_proxy.py`)**: OpenAI-compatible `/router/{namespace}/v1/chat/completions` proxy (`stream=False` and `stream=True` SSE) that injects `<memslate_context>` automatically and learns from every turn.

## Installation & Quickstart

```bash
pip install -e ".[onnx,dev]"
memslate --host 0.0.0.0 --port 6767
```

Run the full unit & production kernel test suite:

```bash
pytest -v
```

## License

Released under the [MIT License](./LICENSE). MemSlate is an independent clean-room Python implementation built from publicly documented REST, MCP, and webhook specifications ([Supermemory Documentation](https://supermemory.ai/docs), [Notion Webhooks](https://developers.notion.com/reference/webhooks)).
