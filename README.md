# MemSlate

**MemSlate** is a 100% open-source ([MIT License](https://choosealicense.com/licenses/mit/)), clean-room AI memory and context engine written from scratch in Python.

It implements an HTTP REST contract compatible with the public [Supermemory v5 API specification](https://supermemory.ai/docs) (along with legacy `/v3` and `/v4` migration routes inspired by [s11ngh/supermemory-selfhosted](https://github.com/s11ngh/supermemory-selfhosted)), enabling [Supermemory](https://github.com/supermemoryai/supermemory) SDKs and AI coding agent plugins to connect to a fully auditable, zero-document-limit Python backend.

## Why MemSlate?

While client SDKs in [supermemoryai/supermemory](https://github.com/supermemoryai/supermemory) are MIT-licensed, the official self-hosted server binary (`supermemory-server`) is compiled from a closed-source repository with a 10,000-document Lite cap ([Local vs. Enterprise documentation](https://supermemory.ai/docs/self-hosting/local-vs-enterprise)), and community implementations such as [s11ngh/supermemory-selfhosted](https://github.com/s11ngh/supermemory-selfhosted) target deprecated `/v3` and `/v4` endpoints.

MemSlate provides a clean-room Python implementation built from the ground up:

- **Full v5 Namespace-Scoped API (`/ns/{namespace}/*`)**: Strict tenant isolation (`^[a-zA-Z0-9_:-]+$`), document append/diff on repeated IDs, canonical `PATCH` replacement, batch ingestion, multipart file uploads, and unified resource listing ([v5 Content Management Reference](https://supermemory.ai/docs/v5/api-reference/content-management)).
- **Temporal Contradiction Supersession & Auto-Forgetting**: Tracks `(subject, predicate)` slots so updated facts (for example, moving from New York to San Francisco) deterministically mark stale facts as `superseded` while preserving full lineage history, and automatically expires time-bounded memories (`expires_at`).
- **Hybrid Recall (`memories` + `chunks`)**: Combines SQLite **FTS5 BM25** full-text search, packed `float32` cosine vector similarity, and lexical overlap in a single ranked query ([v5 Search Specification](https://supermemory.ai/docs/migration/api-v5-recall)).
- **Instant User Profiles & Custom Buckets**: Maintains `static` traits, dated `[YYYY-MM-DD]` `dynamic` context, and customizable namespace buckets (`GET/PUT/DELETE /ns/{namespace}/profile/buckets`) ([v5 Profiles Specification](https://supermemory.ai/docs/migration/api-v5-profiles)).
- **Zero Mandatory Dependencies & Dual Runtime**: Runs out of the box on standard Python 3.9+ (`sqlite3` WAL + multi-threaded HTTP server + offline local feature-hash embeddings & heuristic fact extraction), and upgrades cleanly to **FastAPI + Uvicorn** and any **OpenAI-compatible / Ollama** provider when configured.

## Quickstart

### 1. Run Directly with Python (Zero Dependencies)

```bash
python3 -m memslate --port 6767
```

### 2. Run with FastAPI + Uvicorn (Production ASGI)

```bash
pip install -e ".[fastapi]"
memslate --host 0.0.0.0 --port 6767
```

### 3. Run with Docker Compose

```bash
cp .env.example .env
docker compose up -d
```

## API Overview

| Operation | Endpoint | Description |
| :--- | :--- | :--- |
| Health Check | `GET /health` | Unauthenticated server & FTS5 status check |
| List Namespaces | `GET /ns` or `GET /namespaces` | List active namespaces with document & memory counts |
| Add / Append Document | `POST /ns/{namespace}/document` | Ingest conversation or document (`taskType`: `memory` or `superrag`) |
| Batch Ingest | `POST /ns/{namespace}/document/batch` | Batch ingest 1–600 documents (accepted first, then failed) |
| Upload File | `POST /ns/{namespace}/document/file` | Multipart file ingestion with metadata |
| Get / Replace Document | `GET` / `PATCH /ns/{namespace}/document/{id}` | Fetch with `?include=chunks,memories` or replace canonical content |
| Delete Documents | `DELETE /ns/{namespace}/document` | Delete by `ids` (supports `force: true`) |
| Hybrid Search | `POST /ns/{namespace}/search` | Search `hybrid` (default), `memories`, or `chunks` |
| User Profile | `POST /ns/{namespace}/profile` | Fetch `static`, `dynamic`, and `buckets` user context |
| Profile Buckets | `GET` / `PUT` / `DELETE /ns/{namespace}/profile/buckets` | Manage custom namespace profile buckets |
| Get Memory Lineage | `GET /ns/{namespace}/memories/{id}` | Inspect memory details, supersession `history`, and siblings |
| Forget Memories | `DELETE /ns/{namespace}/memories` | Soft-delete memories by exact IDs |
| Semantic Forget | `DELETE /ns/{namespace}/memories/semantic` | Forget memories matching query (`dryRun: true` preview supported) |
| List Resources | `POST /ns/{namespace}/list/{type}` | Paginate and filter `documents`, `chunks`, or `memories` |
| Legacy Bridge | `/v3/documents*`, `/v3/search`, `/v4/search`, `/v4/profile` | Backward-compatible v3/v4 routes for older clients |

## Python Embedded Library Example

You can also use `MemSlateEngine` directly inside Python agents without starting a network server:

```python
from memslate import MemSlateConfig, MemSlateEngine

engine = MemSlateEngine(MemSlateConfig(db_path="./agent_memory.db"))

# 1. Ingest initial facts
engine.add_document("user_123", {
    "id": "conv_1",
    "content": "I live in New York. I love Python and prefer dark mode.",
    "dreaming": "instant",
})

# 2. Append an update (automatically supersedes "New York" with "San Francisco")
engine.add_document("user_123", {
    "id": "conv_1",
    "content": "I just moved to San Francisco.",
    "dreaming": "instant",
})

# 3. Inspect maintained user profile & hybrid search
profile = engine.get_profile("user_123")
results = engine.search("user_123", {"query": "Where does the user live?", "searchMode": "hybrid"})
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License & Clean-Room Attribution

Released under the [MIT License](./LICENSE). MemSlate is an independent clean-room Python implementation built from publicly documented REST contracts ([Supermemory Documentation](https://supermemory.ai/docs)) and inspired by the MIT-licensed API compatibility design of [s11ngh/supermemory-selfhosted](https://github.com/s11ngh/supermemory-selfhosted). It contains zero code or assets from any proprietary server binary.
