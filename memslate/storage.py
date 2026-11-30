"""Disk-backed SQLite WAL storage with FTS5 BM25, binary float32 vectors, and metadata filtering."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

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
            elif actual != expected:
                return False

    # Also allow direct top-level key matching when callers pass flat filter dicts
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
    """Normalized lexical token overlap score in [0.0, 1.0] for hybrid ranking."""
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
    """Thread-safe SQLite WAL store supporting namespaces, documents, chunks, memories, and buckets."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.has_fts5 = False
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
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

    def fts_scores(self, namespace: str, query: str, item_type: str | None = None) -> dict[str, float]:
        """Query SQLite FTS5 BM25 and return normalized relevance scores in (0, 1]."""
        if not self.has_fts5:
            return {}
        tokens = _WORD_RE.findall((query or "").lower())
        if not tokens:
            return {}
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:16])
        sql = (
            "SELECT item_id, -bm25(fts_items) AS raw_score "
            "FROM fts_items WHERE fts_items MATCH ? AND namespace = ?"
        )
        params: list[Any] = [fts_query, namespace]
        if item_type:
            sql += " AND item_type = ?"
            params.append(item_type)
        sql += " LIMIT 200"

        scores: dict[str, float] = {}
        with self._lock:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return {}
        if not rows:
            return {}
        max_raw = max(max(float(r["raw_score"]), 1e-6) for r in rows)
        for r in rows:
            val = max(0.0, float(r["raw_score"])) / max_raw
            scores[str(r["item_id"])] = min(1.0, val)
        return scores

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()
