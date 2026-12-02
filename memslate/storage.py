"""Production SQLite WAL + sqlite-vec ANN + FTS5 BM25 + durable job queue + entity alias store."""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Sequence

from memslate.vector_index import VectorIndex

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def matches_filter(metadata: dict[str, Any], group_name: str | None, filter_spec: dict[str, Any] | None) -> bool:
    """Evaluate v5 metadata and group filter specifications deterministically."""
    if not filter_spec:
        return True

    if "group" in filter_spec and filter_spec["group"] is not None:
        if group_name != filter_spec["group"]:
            return False

    meta_conds = filter_spec.get("metadata")
    if isinstance(meta_conds, dict):
        for k, expected in meta_conds.items():
            actual = metadata.get(k)
            if isinstance(expected, dict):
                if "$eq" in expected and actual != expected["$eq"]:
                    return False
                if "$ne" in expected and actual == expected["$ne"]:
                    return False
                if "$in" in expected and actual not in expected["$in"]:
                    return False
                if "$gte" in expected and (actual is None or actual < expected["$gte"]):
                    return False
                if "$lte" in expected and (actual is None or actual > expected["$lte"]):
                    return False
            elif actual != expected:
                return False

    reserved = {"group", "metadata", "AND", "OR"}
    for k, expected in filter_spec.items():
        if k in reserved:
            continue
        if metadata.get(k) != expected:
            return False

    if "AND" in filter_spec and isinstance(filter_spec["AND"], list):
        if not all(matches_filter(metadata, group_name, sub) for sub in filter_spec["AND"]):
            return False
    if "OR" in filter_spec and isinstance(filter_spec["OR"], list):
        if not any(matches_filter(metadata, group_name, sub) for sub in filter_spec["OR"]):
            return False

    return True


def lexical_overlap_score(query: str, candidate: str) -> float:
    q_tokens = set(_WORD_RE.findall((query or "").lower()))
    if not q_tokens:
        return 0.0
    c_tokens = set(_WORD_RE.findall((candidate or "").lower()))
    if not c_tokens:
        return 0.0
    overlap = len(q_tokens & c_tokens)
    if overlap == 0:
        return 0.0
    return overlap / math.sqrt(len(q_tokens) * max(1, min(len(c_tokens), len(q_tokens) * 3)))


class SQLiteStore:
    """Thread-safe SQLite WAL database integrating `sqlite-vec` ANN, FTS5 BM25, and durable job queue."""

    def __init__(
        self,
        db_path: Path | str,
        vector_dimensions: int = 384,
        vector_backend: str = "auto",
    ) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.has_fts5 = False
        self._init_schema()
        self.vec_index = VectorIndex(
            self._conn,
            self._lock,
            dimensions=vector_dimensions,
            backend_preference=vector_backend,
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.execute("PRAGMA temp_store=MEMORY;")
            cur.execute("PRAGMA mmap_size=268435456;")
            cur.execute("PRAGMA foreign_keys=ON;")

            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS org_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS namespaces (
                    namespace TEXT PRIMARY KEY,
                    settings_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS profile_buckets (
                    namespace TEXT NOT NULL,
                    bucket_name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'namespace',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (namespace, bucket_name)
                );

                CREATE TABLE IF NOT EXISTS documents (
                    namespace TEXT NOT NULL,
                    id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    supporting_context TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    group_name TEXT,
                    doc_date TEXT,
                    task_type TEXT NOT NULL DEFAULT 'memory',
                    dreaming TEXT NOT NULL DEFAULT 'dynamic',
                    status TEXT NOT NULL DEFAULT 'done',
                    dreaming_status TEXT NOT NULL DEFAULT 'done',
                    file_name TEXT,
                    mime_type TEXT,
                    embedding BLOB,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (namespace, id)
                );

                CREATE INDEX IF NOT EXISTS idx_docs_ns_created
                    ON documents (namespace, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_docs_ns_group
                    ON documents (namespace, group_name);
                CREATE INDEX IF NOT EXISTS idx_docs_dreaming
                    ON documents (namespace, dreaming_status);

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    group_name TEXT,
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_ns_doc
                    ON chunks (namespace, document_id);

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    document_id TEXT,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'static',
                    subject TEXT NOT NULL DEFAULT 'user',
                    predicate TEXT NOT NULL DEFAULT '',
                    object_value TEXT NOT NULL DEFAULT '',
                    buckets_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    group_name TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    superseded_by TEXT,
                    supersedes TEXT,
                    expires_at TEXT,
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_memories_ns_status
                    ON memories (namespace, status, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_memories_supersede_slot
                    ON memories (namespace, status, subject, predicate);

                CREATE TABLE IF NOT EXISTS connectors (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    account TEXT,
                    access_token TEXT,
                    verification_token TEXT,
                    oauth_state TEXT,
                    cursor_watermark TEXT,
                    config_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'active',
                    syncing INTEGER NOT NULL DEFAULT 0,
                    last_synced_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_connectors_ns
                    ON connectors (namespace, provider);

                CREATE TABLE IF NOT EXISTS connector_sync_runs (
                    id TEXT PRIMARY KEY,
                    connector_id TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    trigger_type TEXT NOT NULL DEFAULT 'manual',
                    status TEXT NOT NULL DEFAULT 'done',
                    documents_synced INTEGER NOT NULL DEFAULT 0,
                    documents_skipped INTEGER NOT NULL DEFAULT 0,
                    documents_deleted INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_sync_runs_connector
                    ON connector_sync_runs (connector_id, started_at DESC);

                CREATE TABLE IF NOT EXISTS webhook_events (
                    event_id TEXT PRIMARY KEY,
                    connector_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    entity_id TEXT,
                    received_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    name TEXT NOT NULL,
                    canonical_name TEXT NOT NULL,
                    entity_type TEXT NOT NULL DEFAULT 'concept',
                    community_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    mention_count INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (namespace, canonical_name)
                );

                CREATE INDEX IF NOT EXISTS idx_entities_ns
                    ON entities (namespace, canonical_name);

                CREATE TABLE IF NOT EXISTS entity_aliases (
                    namespace TEXT NOT NULL,
                    alias_norm TEXT NOT NULL,
                    canonical_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (namespace, alias_norm)
                );

                CREATE TABLE IF NOT EXISTS entity_relations (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    source_entity TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    target_entity TEXT NOT NULL,
                    memory_id TEXT,
                    document_id TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    weight REAL NOT NULL DEFAULT 1.0,
                    valid_from TEXT NOT NULL,
                    valid_until TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_relations_src
                    ON entity_relations (namespace, source_entity, status);
                CREATE INDEX IF NOT EXISTS idx_relations_dst
                    ON entity_relations (namespace, target_entity, status);

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    job_type TEXT NOT NULL,
                    target_id TEXT,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 5,
                    run_after REAL NOT NULL,
                    locked_until REAL,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_poll
                    ON jobs (status, run_after ASC);
                """
            )

            try:
                cur.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS fts_items USING fts5(
                        item_id UNINDEXED,
                        namespace UNINDEXED,
                        item_type UNINDEXED,
                        content
                    );
                    """
                )
                self.has_fts5 = True
            except sqlite3.OperationalError:
                self.has_fts5 = False

            self._conn.commit()

    def index_item(
        self,
        item_id: str,
        namespace: str,
        item_type: str,
        content: str,
        vector: Sequence[float] | bytes,
    ) -> None:
        self.index_fts(item_id, namespace, item_type, content)
        self.vec_index.upsert(item_id, namespace, item_type, vector)

    def remove_items(self, item_ids: list[str]) -> None:
        self.remove_fts(item_ids)
        self.vec_index.delete(item_ids)

    def index_fts(self, item_id: str, namespace: str, item_type: str, content: str) -> None:
        if not self.has_fts5:
            return
        with self._lock:
            self._conn.execute("DELETE FROM fts_items WHERE item_id = ?", (item_id,))
            self._conn.execute(
                "INSERT INTO fts_items (item_id, namespace, item_type, content) VALUES (?, ?, ?, ?)",
                (item_id, namespace, item_type, content),
            )

    def remove_fts(self, item_ids: list[str]) -> None:
        if not self.has_fts5 or not item_ids:
            return
        with self._lock:
            placeholders = ",".join("?" for _ in item_ids)
            self._conn.execute(f"DELETE FROM fts_items WHERE item_id IN ({placeholders})", item_ids)

    def fts_ranked(
        self,
        namespace: str,
        query: str,
        item_type: str | None = None,
        limit: int = 100,
    ) -> list[tuple[str, float]]:
        """Query SQLite FTS5 BM25 and return ordered `(item_id, normalized_score)` pairs."""
        if not self.has_fts5:
            return []
        tokens = _WORD_RE.findall((query or "").lower())
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:20])
        sql = (
            "SELECT item_id, -bm25(fts_items) AS raw_score "
            "FROM fts_items WHERE fts_items MATCH ? AND namespace = ?"
        )
        params: list[Any] = [fts_query, namespace]
        if item_type:
            sql += " AND item_type = ?"
            params.append(item_type)
        sql += " ORDER BY raw_score DESC LIMIT ?"
        params.append(int(limit))

        with self._lock:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []
        if not rows:
            return []
        max_raw = max(max(float(r["raw_score"]), 1e-6) for r in rows)
        return [(str(r["item_id"]), min(1.0, max(0.0, float(r["raw_score"])) / max_raw)) for r in rows]

    def fts_scores(self, namespace: str, query: str, item_type: str | None = None) -> dict[str, float]:
        return dict(self.fts_ranked(namespace, query, item_type=item_type, limit=200))

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()
