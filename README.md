# MemSlate

**MemSlate** (`v0.2.0`) is a 100% open-source ([MIT License](https://choosealicense.com/licenses/mit/)), clean-room AI memory, knowledge graph, and context engine written from scratch in Python.

It implements an HTTP REST & MCP contract compatible with the public [Supermemory v5 API specification](https://supermemory.ai/docs) (along with legacy `/v3` and `/v4` migration routes inspired by [s11ngh/supermemory-selfhosted](https://github.com/s11ngh/supermemory-selfhosted)), enabling [Supermemory](https://github.com/supermemoryai/supermemory) SDKs, Claude Code, Cursor, and custom AI agents to connect to an auditable, zero-document-limit Python backend.

## Core Capabilities

- **Full v5 Namespace-Scoped API (`/ns/{namespace}/*`)**: Strict tenant isolation (`^[a-zA-Z0-9_:-]+$`), document append/diff on repeated IDs, canonical `PATCH` replacement, batch ingestion, multipart file uploads, and unified resource listing ([v5 Content Management Reference](https://supermemory.ai/docs/v5/api-reference/content-management)).
- **Real-Time Notion Connector & Signed Webhooks**: Pulls Notion pages, database properties, and recursive block trees into structured Markdown (`/ns/{namespace}/connectors`), and processes real-time incremental `page.*` / `comment.*` updates verified via HMAC-SHA256 `X-Notion-Signature` ([Notion Webhooks Reference](https://developers.notion.com/reference/webhooks), [Notion Connector Guide](https://supermemory.ai/docs/connectors/notion)).
- **Bi-Temporal Entity Graph & Async Dynamic Dreaming**: Extracts `(source, relation, target)` entity triples, supersedes functional edges while preserving historical `valid_until` lineage, supports multi-hop BFS traversal (`/ns/{namespace}/graph/traverse`), and runs a background consolidation worker producing `aggregated_*` cluster summaries ([v5 Profiles & Consolidation](https://supermemory.ai/docs/migration/api-v5-profiles)).
- **Native MCP Server (Stdio + Streamable HTTP)**: Built-in Model Context Protocol JSON-RPC 2.0 server via `memslate-mcp` (`stdio`) and `POST /mcp` / `POST /ns/{namespace}/mcp`, exposing `add_memory`, `search_memory`, `recall`, `get_profile`, `context`, `forget_memory`, `memory_graph`, `list_spaces`, and `select_space` ([MCP Overview](https://supermemory.ai/docs/supermemory-mcp/mcp)).
- **Query Rewriting & Cross-Encoder Reranking**: Supports `rewriteQuery: true` (LLM or bilingual synonym/denoising query expansion with multi-query RRF consensus) and `rerank: "order" | "aggregate"` (compatible with standard `/v1/rerank` endpoints for Jina, Cohere, BGE/vLLM/TEI, plus offline IDF + token-span proximity scoring) ([v5 Search Specification](https://supermemory.ai/docs/migration/api-v5-recall)).
- **Zero Mandatory Dependencies & Dual Runtime**: Runs out of the box on Python 3.9+ standard library (`sqlite3` WAL + FTS5 BM25 + multi-threaded HTTP server), and upgrades cleanly to **FastAPI + Uvicorn** when installed.

## Quickstart

### 1. Run HTTP + MCP Server Directly (Zero Dependencies)

```bash
python3 -m memslate --port 6767
```

### 2. Connect Claude Code / Cursor / Claude Desktop via Native MCP

**Option A — Remote Streamable HTTP MCP (`/mcp`):**

```json
{
  "mcpServers": {
    "memslate": {
      "url": "http://localhost:6767/ns/my_workspace/mcp"
    }
  }
}
```

**Option B — Local Stdio MCP (`memslate-mcp`):**

```json
{
  "mcpServers": {
    "memslate": {
      "command": "python3",
      "args": ["-m", "memslate.mcp_server", "--namespace", "my_workspace"]
    }
  }
}
```

### 3. Run with FastAPI + Uvicorn or Docker Compose

```bash
pip install -e ".[fastapi]"
memslate --host 0.0.0.0 --port 6767
# or via Docker:
cp .env.example .env && docker compose up -d
```

## API Overview

| Category | Endpoint | Description |
| :--- | :--- | :--- |
| **System** | `GET /health` | Unauthenticated server & SQLite FTS5 status check |
| **Namespaces** | `GET /ns`, `GET/PATCH/DELETE /ns/{ns}` | Manage isolated namespaces (`moveTo` migration supported) |
| **Ingest** | `POST /ns/{ns}/document` (`/batch`, `/file`) | Ingest text, batches (1–600), or multipart files (`memory` / `superrag`) |
| **Documents & Memories** | `GET/PATCH/DELETE /ns/{ns}/document/{id}`, `GET /ns/{ns}/memories/{id}` | Inspect derived chunks/memories, lineage `history`, or replace source |
| **Forgetting** | `DELETE /ns/{ns}/memories` (`/semantic`) | Exact ID soft-delete or semantic forget (`dryRun: true` preview) |
| **Hybrid Search** | `POST /ns/{ns}/search` | `hybrid` / `memories` / `chunks` recall with `rewriteQuery` & `rerank` |
| **User Profiles** | `POST /ns/{ns}/profile`, `GET/PUT/DELETE .../buckets` | Instant `static`, dated `dynamic`, and custom namespace buckets |
| **Entity Graph & Dreaming** | `GET /ns/{ns}/graph`, `POST .../graph/traverse`, `POST .../dream` | Bi-temporal knowledge graph snapshot, multi-hop BFS, & cluster synthesis |
| **Notion Connector** | `POST/GET /ns/{ns}/connectors`, `POST .../{id}/sync`, `POST /webhooks/notion/{id}` | Pull Notion pages/blocks & handle real-time `X-Notion-Signature` webhooks |
| **Native MCP** | `POST /mcp`, `POST /ns/{ns}/mcp`, CLI `memslate-mcp` | JSON-RPC 2.0 tools, `context` prompt, and `memslate://` resources |
| **Legacy Bridge** | `/v3/documents*`, `/v3/search`, `/v4/search`, `/v4/profile` | Drop-in v3/v4 backward compatibility |

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License & Clean-Room Attribution

Released under the [MIT License](./LICENSE). MemSlate is an independent clean-room Python implementation built from publicly documented REST & webhook specifications ([Supermemory Documentation](https://supermemory.ai/docs), [Notion Webhooks](https://developers.notion.com/reference/webhooks)) and inspired by the MIT-licensed API compatibility design of [s11ngh/supermemory-selfhosted](https://github.com/s11ngh/supermemory-selfhosted). It contains zero code or assets from any proprietary server binary.
