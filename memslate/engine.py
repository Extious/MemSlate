"""Core MemSlate memory, SuperRAG chunking, hybrid recall, and user profile engine."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from memslate.config import MemSlateConfig
from memslate.embeddings import (
    EmbeddingService,
    cosine_similarity,
    pack_vector,
    unpack_vector,
)
from memslate.extractor import ExtractedFact, ExtractionService, chunk_text
from memslate.graph import GraphManager
from memslate.reranker import QueryRewriter, RerankerService
from memslate.storage import SQLiteStore, lexical_overlap_score, matches_filter

NAMESPACE_RE = re.compile(r"^[a-zA-Z0-9_:-]+$")
BUILTIN_BUCKETS: dict[str, str] = {
    "preferences": "User preferences, habits, likes, dislikes, and tool choices",
}


class MemSlateError(Exception):
    """Structured domain error mapped to HTTP status codes by server adapters."""

    def __init__(self, message: str, status_code: int = 400, code: str = "bad_request") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def _utc_now(now: datetime | None = None) -> datetime:
    return now or datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


class MemSlateEngine:
    """Clean-room Python engine implementing Supermemory v5 + legacy v3/v4 contracts."""

    def __init__(self, config: MemSlateConfig | None = None) -> None:
        self.config = config or MemSlateConfig.from_env()
        self.store = SQLiteStore(self.config.resolved_db_path())
        self.embedder = EmbeddingService(self.config)
        self.extractor = ExtractionService(self.config)
        self.graph = GraphManager(self)
        self.rewriter = QueryRewriter(self.config)
        self.reranker = RerankerService(self.config)
        if getattr(self.config, 'enable_dreaming_worker', False):
            self.graph.start_background_worker()

    def close(self) -> None:
        self.graph.stop_background_worker()
        self.store.close()

    # ------------------------------------------------------------------
    # Namespace & Organization Management
    # ------------------------------------------------------------------
    def validate_namespace(self, namespace: str) -> str:
        ns = (namespace or "").strip()
        if not ns or not NAMESPACE_RE.match(ns):
            raise MemSlateError(
                f"Invalid namespace '{namespace}'. Must match ^[a-zA-Z0-9_:-]+$",
                status_code=400,
                code="invalid_namespace",
            )
        return ns

    def ensure_namespace(self, namespace: str, now_iso: str | None = None) -> str:
        ns = self.validate_namespace(namespace)
        ts = now_iso or _iso(_utc_now())
        row = self.store.execute(
            "SELECT namespace FROM namespaces WHERE namespace = ?",
            (ns,),
        ).fetchone()
        if row is None:
            self.store.execute(
                "INSERT INTO namespaces (namespace, settings_json, created_at, updated_at) VALUES (?, '{}', ?, ?)",
                (ns, ts, ts),
            )
            for b_name, b_desc in BUILTIN_BUCKETS.items():
                self.store.execute(
                    """
                    INSERT OR IGNORE INTO profile_buckets
                    (namespace, bucket_name, description, owner, created_at, updated_at)
                    VALUES (?, ?, ?, 'builtin', ?, ?)
                    """,
                    (ns, b_name, b_desc, ts, ts),
                )
            self.store.commit()
        return ns

    def list_namespaces(self) -> dict[str, Any]:
        rows = self.store.execute(
            "SELECT namespace, settings_json, created_at, updated_at FROM namespaces ORDER BY namespace ASC"
        ).fetchall()
        items = []
        for r in rows:
            ns = str(r["namespace"])
            doc_count = self.store.execute(
                "SELECT COUNT(*) AS c FROM documents WHERE namespace = ?", (ns,)
            ).fetchone()["c"]
            mem_count = self.store.execute(
                "SELECT COUNT(*) AS c FROM memories WHERE namespace = ? AND status = 'active'", (ns,)
            ).fetchone()["c"]
            items.append(
                {
                    "namespace": ns,
                    "settings": json.loads(r["settings_json"] or "{}"),
                    "documentCount": int(doc_count),
                    "memoryCount": int(mem_count),
                    "createdAt": r["createdAt"] if "createdAt" in r.keys() else r["created_at"],
                    "updatedAt": r["updated_at"],
                }
            )
        return {"namespaces": items, "count": len(items)}

    def get_namespace_settings(self, namespace: str) -> dict[str, Any]:
        ns = self.validate_namespace(namespace)
        row = self.store.execute(
            "SELECT namespace, settings_json, created_at, updated_at FROM namespaces WHERE namespace = ?",
            (ns,),
        ).fetchone()
        if row is None:
            raise MemSlateError(f"Namespace '{ns}' not found", status_code=404, code="not_found")
        return {
            "namespace": ns,
            "settings": json.loads(row["settings_json"] or "{}"),
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }

    def update_namespace_settings(self, namespace: str, updates: dict[str, Any]) -> dict[str, Any]:
        ns = self.ensure_namespace(namespace)
        row = self.store.execute(
            "SELECT settings_json, created_at FROM namespaces WHERE namespace = ?",
            (ns,),
        ).fetchone()
        merged = json.loads(row["settings_json"] or "{}")
        merged.update(updates or {})
        ts = _iso(_utc_now())
        self.store.execute(
            "UPDATE namespaces SET settings_json = ?, updated_at = ? WHERE namespace = ?",
            (json.dumps(merged), ts, ns),
        )
        self.store.commit()
        return {"namespace": ns, "settings": merged, "createdAt": row["created_at"], "updatedAt": ts}

    def delete_namespace(self, namespace: str, move_to: str | None = None) -> dict[str, Any]:
        ns = self.validate_namespace(namespace)
        op_id = f"op_{uuid.uuid4().hex[:12]}"
        if move_to:
            target = self.ensure_namespace(move_to)
            if target == ns:
                raise MemSlateError("moveTo target must differ from source namespace", status_code=400)
            self.store.execute("UPDATE OR IGNORE documents SET namespace = ? WHERE namespace = ?", (target, ns))
            self.store.execute("UPDATE chunks SET namespace = ? WHERE namespace = ?", (target, ns))
            self.store.execute("UPDATE memories SET namespace = ? WHERE namespace = ?", (target, ns))
            if self.store.has_fts5:
                self.store.execute("UPDATE fts_items SET namespace = ? WHERE namespace = ?", (target, ns))

        chunk_ids = [
            r["id"] for r in self.store.execute("SELECT id FROM chunks WHERE namespace = ?", (ns,)).fetchall()
        ]
        mem_ids = [
            r["id"] for r in self.store.execute("SELECT id FROM memories WHERE namespace = ?", (ns,)).fetchall()
        ]
        self.store.remove_fts(chunk_ids + mem_ids)
        self.store.execute("DELETE FROM chunks WHERE namespace = ?", (ns,))
        self.store.execute("DELETE FROM memories WHERE namespace = ?", (ns,))
        self.store.execute("DELETE FROM documents WHERE namespace = ?", (ns,))
        self.store.execute("DELETE FROM entity_relations WHERE namespace = ?", (ns,))
        self.store.execute("DELETE FROM entities WHERE namespace = ?", (ns,))
        self.store.execute("DELETE FROM profile_buckets WHERE namespace = ?", (ns,))
        self.store.execute("DELETE FROM namespaces WHERE namespace = ?", (ns,))
        self.store.commit()
        return {"deleted": True, "namespace": ns, "movedTo": move_to, "operationId": op_id}

    def get_org_settings(self) -> dict[str, Any]:
        rows = self.store.execute("SELECT key, value_json FROM org_settings").fetchall()
        settings: dict[str, Any] = {r["key"]: json.loads(r["value_json"]) for r in rows}
        ns_count = self.store.execute("SELECT COUNT(*) AS c FROM namespaces").fetchone()["c"]
        settings["namespaceCount"] = int(ns_count)
        return settings

    def update_org_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        if "namespaceCount" in (updates or {}):
            raise MemSlateError("namespaceCount is informational and read-only", status_code=400)
        for k, v in (updates or {}).items():
            self.store.execute(
                "INSERT INTO org_settings (key, value_json) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                (str(k), json.dumps(v)),
            )
        self.store.commit()
        return self.get_org_settings()

    # ------------------------------------------------------------------
    # Expiration Maintenance
    # ------------------------------------------------------------------
    def _expire_stale_memories(self, namespace: str, now: datetime | None = None) -> int:
        ts = _iso(_utc_now(now))
        cur = self.store.execute(
            """
            UPDATE memories
            SET status = 'expired', updated_at = ?
            WHERE namespace = ? AND status = 'active' AND expires_at IS NOT NULL AND expires_at <= ?
            """,
            (ts, namespace, ts),
        )
        if cur.rowcount > 0:
            self.store.commit()
        return cur.rowcount

    # ------------------------------------------------------------------
    # Document Ingestion, Append/Diff, Batch, and Updates
    # ------------------------------------------------------------------
    def add_document(
        self,
        namespace: str,
        payload: dict[str, Any],
        now: datetime | None = None,
    ) -> dict[str, Any]:
        now_dt = _utc_now(now)
        ts = _iso(now_dt)
        ns = self.ensure_namespace(namespace, ts)

        content = payload.get("content")
        if not isinstance(content, str) or not content.strip():
            raise MemSlateError("'content' must be a non-empty string", status_code=400)
        content = content.strip()

        doc_id = str(payload.get("id") or payload.get("customId") or f"doc_{uuid.uuid4().hex[:16]}")
        task_type = str(payload.get("taskType") or "memory").lower()
        if task_type not in ("memory", "superrag"):
            raise MemSlateError("taskType must be 'memory' or 'superrag'", status_code=400)

        dreaming = str(payload.get("dreaming") or "dynamic").lower()
        if dreaming not in ("dynamic", "instant"):
            raise MemSlateError("dreaming must be 'dynamic' or 'instant'", status_code=400)

        supporting_ctx = payload.get("supportingContext") or payload.get("entityContext")
        metadata = payload.get("metadata")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise MemSlateError("'metadata' must be a JSON object", status_code=400)

        group_name = payload.get("group") or payload.get("filterByMetadata")
        doc_date = payload.get("date") or payload.get("documentDate")
        file_name = payload.get("fileName")
        mime_type = payload.get("mimeType")

        existing = self.store.execute(
            "SELECT * FROM documents WHERE namespace = ? AND id = ?",
            (ns, doc_id),
        ).fetchone()

        if existing is not None:
            old_content = str(existing["content"])
            merged_meta = json.loads(existing["metadata_json"] or "{}")
            merged_meta.update(metadata)
            effective_group = group_name if group_name is not None else existing["group_name"]
            effective_ctx = supporting_ctx if supporting_ctx is not None else existing["supporting_context"]
            effective_date = doc_date if doc_date is not None else existing["doc_date"]

            # Unchanged duplicate -> idempotent return of current status
            if content == old_content or old_content.endswith(content):
                self.store.execute(
                    """
                    UPDATE documents
                    SET metadata_json = ?, group_name = ?, supporting_context = ?, doc_date = ?, updated_at = ?
                    WHERE namespace = ? AND id = ?
                    """,
                    (
                        json.dumps(merged_meta),
                        effective_group,
                        effective_ctx,
                        effective_date,
                        ts,
                        ns,
                        doc_id,
                    ),
                )
                self.store.commit()
                return {"id": doc_id, "status": existing["status"], "namespace": ns}

            # v5 Append/diff behavior: append novel delta while keeping canonical document evolving
            combined_content = f"{old_content}\n\n{content}"
            doc_vec = pack_vector(self.embedder.embed_one(combined_content[:4000]))
            self.store.execute(
                """
                UPDATE documents
                SET content = ?, supporting_context = ?, metadata_json = ?, group_name = ?,
                    doc_date = ?, task_type = ?, dreaming = ?, status = 'done',
                    dreaming_status = 'done', embedding = ?, updated_at = ?
                WHERE namespace = ? AND id = ?
                """,
                (
                    combined_content,
                    effective_ctx,
                    json.dumps(merged_meta),
                    effective_group,
                    effective_date,
                    task_type,
                    dreaming,
                    doc_vec,
                    ts,
                    ns,
                    doc_id,
                ),
            )
            self._rebuild_chunks(ns, doc_id, combined_content, merged_meta, effective_group, ts)
            if task_type == "memory":
                self._ingest_memories_from_text(
                    ns,
                    doc_id,
                    content,
                    effective_ctx,
                    merged_meta,
                    effective_group,
                    now_dt,
                )
            self.store.commit()
            return {"id": doc_id, "status": "done", "namespace": ns}

        # Fresh document insert
        doc_vec = pack_vector(self.embedder.embed_one(content[:4000]))
        self.store.execute(
            """
            INSERT INTO documents (
                namespace, id, content, supporting_context, metadata_json, group_name,
                doc_date, task_type, dreaming, status, dreaming_status, file_name,
                mime_type, embedding, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'done', 'done', ?, ?, ?, ?, ?)
            """,
            (
                ns,
                doc_id,
                content,
                supporting_ctx,
                json.dumps(metadata),
                group_name,
                doc_date,
                task_type,
                dreaming,
                file_name,
                mime_type,
                doc_vec,
                ts,
                ts,
            ),
        )
        self._rebuild_chunks(ns, doc_id, content, metadata, group_name, ts)
        if task_type == "memory":
            self._ingest_memories_from_text(
                ns,
                doc_id,
                content,
                supporting_ctx,
                metadata,
                group_name,
                now_dt,
            )
        self.store.commit()
        return {"id": doc_id, "status": "done", "namespace": ns}

    def batch_add_documents(
        self,
        namespace: str,
        payload: dict[str, Any],
        now: datetime | None = None,
    ) -> dict[str, Any]:
        ns = self.ensure_namespace(namespace)
        docs = payload.get("documents")
        if not isinstance(docs, list) or not (1 <= len(docs) <= 600):
            raise MemSlateError("'documents' must be a list of 1 to 600 items", status_code=400)

        top_task_type = payload.get("taskType")
        top_dreaming = payload.get("dreaming")

        accepted: list[dict[str, Any]] = []
        failed_items: list[dict[str, Any]] = []

        for idx, item in enumerate(docs):
            if isinstance(item, str):
                item_dict: dict[str, Any] = {"content": item}
            elif isinstance(item, dict):
                item_dict = dict(item)
            else:
                failed_items.append({"id": f"item_{idx}", "status": "error", "error": "Invalid document object"})
                continue

            if top_task_type and "taskType" not in item_dict:
                item_dict["taskType"] = top_task_type
            if top_dreaming and "dreaming" not in item_dict:
                item_dict["dreaming"] = top_dreaming

            try:
                res = self.add_document(ns, item_dict, now=now)
                accepted.append({"id": res["id"], "status": res["status"]})
            except MemSlateError as exc:
                err_entry: dict[str, Any] = {
                    "id": item_dict.get("id") or f"item_{idx}",
                    "status": "error",
                    "error": exc.message,
                }
                if "url" in item_dict:
                    err_entry["url"] = item_dict["url"]
                failed_items.append(err_entry)

        return {
            "count": len(accepted),
            "failed": len(failed_items),
            "results": accepted + failed_items,
        }

    def update_document(
        self,
        namespace: str,
        doc_id: str,
        payload: dict[str, Any],
        now: datetime | None = None,
    ) -> dict[str, Any]:
        ns = self.validate_namespace(namespace)
        row = self.store.execute(
            "SELECT * FROM documents WHERE namespace = ? AND id = ?",
            (ns, doc_id),
        ).fetchone()
        if row is None:
            raise MemSlateError(f"Document '{doc_id}' not found", status_code=404, code="not_found")

        has_content = "content" in payload and payload["content"] is not None
        if "group" in payload and not has_content:
            raise MemSlateError("'group' requires 'content' so memories can be re-ingested", status_code=400)

        changeable_keys = {"content", "supportingContext", "metadata", "date"}
        if not any(k in payload for k in changeable_keys):
            raise MemSlateError(
                "PATCH body must include at least one of content, supportingContext, metadata, or date",
                status_code=400,
            )

        now_dt = _utc_now(now)
        ts = _iso(now_dt)
        new_meta = json.loads(row["metadata_json"] or "{}")
        if "metadata" in payload:
            if not isinstance(payload["metadata"], dict):
                raise MemSlateError("'metadata' must be an object", status_code=400)
            new_meta = payload["metadata"]

        new_ctx = payload.get("supportingContext", row["supporting_context"])
        new_date = payload.get("date", row["doc_date"])
        new_group = payload.get("group", row["group_name"])
        new_task_type = str(payload.get("taskType") or row["task_type"]).lower()
        new_dreaming = str(payload.get("dreaming") or row["dreaming"]).lower()

        if not has_content:
            self.store.execute(
                """
                UPDATE documents
                SET supporting_context = ?, metadata_json = ?, doc_date = ?, updated_at = ?
                WHERE namespace = ? AND id = ?
                """,
                (new_ctx, json.dumps(new_meta), new_date, ts, ns, doc_id),
            )
            self.store.execute(
                "UPDATE chunks SET metadata_json = ? WHERE namespace = ? AND document_id = ?",
                (json.dumps(new_meta), ns, doc_id),
            )
            self.store.execute(
                "UPDATE memories SET metadata_json = ?, updated_at = ? WHERE namespace = ? AND document_id = ?",
                (json.dumps(new_meta), ts, ns, doc_id),
            )
            self.store.commit()
            return {"id": doc_id, "status": row["status"], "namespace": ns}

        # Canonical content replacement -> purge old chunks & memories from this source and reprocess
        new_content = str(payload["content"]).strip()
        if not new_content:
            raise MemSlateError("'content' cannot be empty", status_code=400)

        old_mem_ids = [
            r["id"]
            for r in self.store.execute(
                "SELECT id FROM memories WHERE namespace = ? AND document_id = ?",
                (ns, doc_id),
            ).fetchall()
        ]
        self.store.remove_fts(old_mem_ids)
        self.store.execute("DELETE FROM memories WHERE namespace = ? AND document_id = ?", (ns, doc_id))
        self.graph.purge_document_graph(ns, doc_id)

        doc_vec = pack_vector(self.embedder.embed_one(new_content[:4000]))
        self.store.execute(
            """
            UPDATE documents
            SET content = ?, supporting_context = ?, metadata_json = ?, group_name = ?,
                doc_date = ?, task_type = ?, dreaming = ?, status = 'done',
                dreaming_status = 'done', embedding = ?, updated_at = ?
            WHERE namespace = ? AND id = ?
            """,
            (
                new_content,
                new_ctx,
                json.dumps(new_meta),
                new_group,
                new_date,
                new_task_type,
                new_dreaming,
                doc_vec,
                ts,
                ns,
                doc_id,
            ),
        )
        self._rebuild_chunks(ns, doc_id, new_content, new_meta, new_group, ts)
        if new_task_type == "memory":
            self._ingest_memories_from_text(ns, doc_id, new_content, new_ctx, new_meta, new_group, now_dt)
        self.store.commit()
        return {"id": doc_id, "status": "done", "namespace": ns}

    def _rebuild_chunks(
        self,
        namespace: str,
        doc_id: str,
        content: str,
        metadata: dict[str, Any],
        group_name: str | None,
        ts: str,
    ) -> None:
        old_chunk_ids = [
            r["id"]
            for r in self.store.execute(
                "SELECT id FROM chunks WHERE namespace = ? AND document_id = ?",
                (namespace, doc_id),
            ).fetchall()
        ]
        self.store.remove_fts(old_chunk_ids)
        self.store.execute("DELETE FROM chunks WHERE namespace = ? AND document_id = ?", (namespace, doc_id))

        pieces = chunk_text(content, self.config.chunk_size, self.config.chunk_overlap)
        if not pieces:
            return
        vectors = self.embedder.embed_many(pieces)
        meta_json = json.dumps(metadata or {})
        for idx, (piece, vec) in enumerate(zip(pieces, vectors)):
            chunk_id = f"chk_{uuid.uuid4().hex[:16]}"
            self.store.execute(
                """
                INSERT INTO chunks (
                    id, namespace, document_id, chunk_index, content, metadata_json,
                    group_name, embedding, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (chunk_id, namespace, doc_id, idx, piece, meta_json, group_name, pack_vector(vec), ts),
            )
            self.store.index_fts(chunk_id, namespace, "chunk", piece)

    def _ingest_memories_from_text(
        self,
        namespace: str,
        doc_id: str,
        text: str,
        supporting_ctx: str | None,
        metadata: dict[str, Any],
        group_name: str | None,
        now_dt: datetime,
    ) -> list[str]:
        buckets_map = self.get_profile_buckets(namespace)["buckets"]
        facts: list[ExtractedFact] = self.extractor.extract_facts(
            text,
            supporting_context=supporting_ctx,
            reference_time=now_dt,
            available_buckets=buckets_map,
        )
        if not facts:
            return []

        vectors = self.embedder.embed_many([f.content for f in facts])
        ts = _iso(now_dt)
        meta_json = json.dumps(metadata or {})
        created_ids: list[str] = []

        for fact, vec in zip(facts, vectors):
            # Deduplicate exact active memory in the same namespace & group
            dup = self.store.execute(
                """
                SELECT id FROM memories
                WHERE namespace = ? AND status = 'active' AND LOWER(content) = LOWER(?)
                  AND COALESCE(group_name, '') = COALESCE(?, '')
                """,
                (namespace, fact.content, group_name),
            ).fetchone()
            if dup is not None:
                continue

            mem_id = f"mem_{uuid.uuid4().hex[:16]}"
            supersedes_id: str | None = None

            # Deterministic slot supersession when predicate is non-empty (e.g. location, role, ui_theme)
            if fact.predicate:
                prior = self.store.execute(
                    """
                    SELECT id, object_value FROM memories
                    WHERE namespace = ? AND status = 'active'
                      AND subject = ? AND predicate = ?
                      AND COALESCE(group_name, '') = COALESCE(?, '')
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (namespace, fact.subject, fact.predicate, group_name),
                ).fetchone()
                if prior is not None and str(prior["object_value"]).lower() != fact.object_value.lower():
                    supersedes_id = str(prior["id"])
                    self.store.execute(
                        """
                        UPDATE memories
                        SET status = 'superseded', superseded_by = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (mem_id, ts, supersedes_id),
                    )

            self.store.execute(
                """
                INSERT INTO memories (
                    id, namespace, document_id, content, category, subject, predicate,
                    object_value, buckets_json, metadata_json, group_name, status,
                    superseded_by, supersedes, expires_at, embedding, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?, ?, ?)
                """,
                (
                    mem_id,
                    namespace,
                    doc_id,
                    fact.content,
                    fact.category,
                    fact.subject,
                    fact.predicate,
                    fact.object_value,
                    json.dumps(fact.buckets),
                    meta_json,
                    group_name,
                    supersedes_id,
                    fact.expires_at,
                    pack_vector(vec),
                    ts,
                    ts,
                ),
            )
            self.store.index_fts(mem_id, namespace, "memory", fact.content)
            created_ids.append(mem_id)

        mem_records = [
            {"id": cid, "subject": f.subject, "predicate": f.predicate, "object_value": f.object_value}
            for cid, f in zip(created_ids, facts[:len(created_ids)])
        ]
        self.graph.index_document_graph(namespace, doc_id, text, mem_records, ts)
        if self.graph._worker_thread is not None and self.graph._worker_thread.is_alive():
            self.graph.enqueue_dreaming(namespace)

        return created_ids

    # ------------------------------------------------------------------
    # Content Management (Get, List, Delete, Forget)
    # ------------------------------------------------------------------
    def get_document(
        self,
        namespace: str,
        doc_id: str,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        ns = self.validate_namespace(namespace)
        self._expire_stale_memories(ns)
        row = self.store.execute(
            "SELECT * FROM documents WHERE namespace = ? AND id = ?",
            (ns, doc_id),
        ).fetchone()
        if row is None:
            raise MemSlateError(f"Document '{doc_id}' not found", status_code=404, code="not_found")

        inc = set(include or [])
        result: dict[str, Any] = {
            "id": row["id"],
            "namespace": ns,
            "content": row["content"],
            "supportingContext": row["supporting_context"],
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "group": row["group_name"],
            "date": row["doc_date"],
            "system": {
                "status": row["status"],
                "dreamingStatus": row["dreaming_status"],
                "taskType": row["task_type"],
                "dreaming": row["dreaming"],
            },
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }
        if "chunks" in inc:
            c_rows = self.store.execute(
                "SELECT id, chunk_index, content, created_at FROM chunks WHERE namespace = ? AND document_id = ? ORDER BY chunk_index ASC",
                (ns, doc_id),
            ).fetchall()
            result["chunks"] = [
                {"id": r["id"], "index": r["chunk_index"], "content": r["content"], "createdAt": r["created_at"]}
                for r in c_rows
            ]
        if "memories" in inc:
            m_rows = self.store.execute(
                "SELECT id, content, category, status, expires_at, created_at FROM memories WHERE namespace = ? AND document_id = ? ORDER BY created_at ASC",
                (ns, doc_id),
            ).fetchall()
            result["memories"] = [
                {
                    "id": r["id"],
                    "memory": r["content"],
                    "category": r["category"],
                    "status": r["status"],
                    "expiresAt": r["expires_at"],
                    "createdAt": r["created_at"],
                }
                for r in m_rows
            ]
        return result

    def get_memory(self, namespace: str, mem_id: str) -> dict[str, Any]:
        ns = self.validate_namespace(namespace)
        self._expire_stale_memories(ns)
        row = self.store.execute(
            "SELECT * FROM memories WHERE namespace = ? AND id = ?",
            (ns, mem_id),
        ).fetchone()
        if row is None:
            raise MemSlateError(f"Memory '{mem_id}' not found", status_code=404, code="not_found")

        # Reconstruct temporal supersession lineage
        history: list[dict[str, Any]] = []
        cursor_id = row["supersedes"]
        visited: set[str] = {mem_id}
        while cursor_id and cursor_id not in visited:
            visited.add(cursor_id)
            prev = self.store.execute(
                "SELECT id, content, status, created_at, updated_at FROM memories WHERE namespace = ? AND id = ?",
                (ns, cursor_id),
            ).fetchone()
            if prev is None:
                break
            history.append(
                {
                    "id": prev["id"],
                    "memory": prev["content"],
                    "status": prev["status"],
                    "createdAt": prev["created_at"],
                    "updatedAt": prev["updated_at"],
                }
            )
            next_row = self.store.execute(
                "SELECT supersedes FROM memories WHERE namespace = ? AND id = ?",
                (ns, cursor_id),
            ).fetchone()
            cursor_id = next_row["supersedes"] if next_row else None

        related: list[dict[str, Any]] = []
        if row["document_id"]:
            sibs = self.store.execute(
                """
                SELECT id, content, status FROM memories
                WHERE namespace = ? AND document_id = ? AND id != ? AND status = 'active'
                LIMIT 10
                """,
                (ns, row["document_id"], mem_id),
            ).fetchall()
            related = [{"id": s["id"], "memory": s["content"], "status": s["status"]} for s in sibs]

        return {
            "id": row["id"],
            "namespace": ns,
            "memory": row["content"],
            "category": row["category"],
            "status": row["status"],
            "buckets": json.loads(row["buckets_json"] or "[]"),
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "group": row["group_name"],
            "documentId": row["document_id"],
            "supersedes": row["supersedes"],
            "supersededBy": row["superseded_by"],
            "expiresAt": row["expires_at"],
            "history": history,
            "related": related,
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }

    def list_resources(
        self,
        namespace: str,
        resource_type: str,
        page: int = 1,
        limit: int = 50,
        sort: str = "createdAt",
        order: str = "desc",
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ns = self.validate_namespace(namespace)
        self._expire_stale_memories(ns)
        rtype = resource_type.lower()
        if rtype not in ("documents", "chunks", "memories"):
            raise MemSlateError("List resource type must be 'documents', 'chunks', or 'memories'", status_code=400)

        page = max(1, int(page))
        limit = max(1, min(200, int(limit)))
        order_sql = "ASC" if str(order).lower() == "asc" else "DESC"
        sort_col = "updated_at" if sort == "updatedAt" else "created_at"
        body = body or {}
        filter_spec = body.get("filter")
        include_spec = body.get("include") if isinstance(body.get("include"), dict) else {}
        include_content = bool(include_spec.get("content", False))

        if rtype == "documents":
            rows = self.store.execute(
                f"SELECT * FROM documents WHERE namespace = ? ORDER BY {sort_col} {order_sql}",
                (ns,),
            ).fetchall()
            filtered = []
            for r in rows:
                meta = json.loads(r["metadata_json"] or "{}")
                if not matches_filter(meta, r["group_name"], filter_spec):
                    continue
                item: dict[str, Any] = {
                    "id": r["id"],
                    "metadata": meta,
                    "group": r["group_name"],
                    "date": r["doc_date"],
                    "system": {
                        "status": r["status"],
                        "dreamingStatus": r["dreaming_status"],
                        "taskType": r["task_type"],
                        "dreaming": r["dreaming"],
                    },
                    "createdAt": r["created_at"],
                    "updatedAt": r["updated_at"],
                }
                if include_content:
                    item["content"] = r["content"]
                filtered.append(item)
        elif rtype == "chunks":
            rows = self.store.execute(
                f"SELECT * FROM chunks WHERE namespace = ? ORDER BY created_at {order_sql}",
                (ns,),
            ).fetchall()
            filtered = []
            for r in rows:
                meta = json.loads(r["metadata_json"] or "{}")
                if not matches_filter(meta, r["group_name"], filter_spec):
                    continue
                filtered.append(
                    {
                        "id": r["id"],
                        "documentId": r["document_id"],
                        "index": r["chunk_index"],
                        "chunk": r["content"],
                        "metadata": meta,
                        "group": r["group_name"],
                        "createdAt": r["created_at"],
                    }
                )
        else:
            include_forgotten = bool(include_spec.get("forgotten", False))
            status_clause = "" if include_forgotten else "AND status = 'active'"
            rows = self.store.execute(
                f"SELECT * FROM memories WHERE namespace = ? {status_clause} ORDER BY {sort_col} {order_sql}",
                (ns,),
            ).fetchall()
            filtered = []
            for r in rows:
                meta = json.loads(r["metadata_json"] or "{}")
                if not matches_filter(meta, r["group_name"], filter_spec):
                    continue
                filtered.append(
                    {
                        "id": r["id"],
                        "memory": r["content"],
                        "category": r["category"],
                        "status": r["status"],
                        "buckets": json.loads(r["buckets_json"] or "[]"),
                        "metadata": meta,
                        "group": r["group_name"],
                        "documentId": r["document_id"],
                        "expiresAt": r["expires_at"],
                        "createdAt": r["created_at"],
                        "updatedAt": r["updated_at"],
                    }
                )

        total = len(filtered)
        start = (page - 1) * limit
        sliced = filtered[start : start + limit]
        return {
            rtype: sliced,
            "pagination": {
                "page": page,
                "limit": limit,
                "total": total,
                "totalPages": max(1, (total + limit - 1) // limit) if total else 0,
            },
        }

    def delete_documents(
        self,
        namespace: str,
        ids: list[str],
        force: bool = True,
    ) -> dict[str, Any]:
        ns = self.validate_namespace(namespace)
        if not isinstance(ids, list) or not ids:
            raise MemSlateError("'ids' must be a non-empty list", status_code=400)

        deleted = 0
        errors: list[dict[str, str]] = []
        for doc_id in ids:
            row = self.store.execute(
                "SELECT id, status FROM documents WHERE namespace = ? AND id = ?",
                (ns, doc_id),
            ).fetchone()
            if row is None:
                errors.append({"id": str(doc_id), "error": "Document not found"})
                continue
            if not force and row["status"] in ("queued", "extracting", "chunking", "embedding", "indexing"):
                errors.append({"id": str(doc_id), "error": "Document is still processing (pass force=true to override)"})
                continue

            c_ids = [
                r["id"]
                for r in self.store.execute(
                    "SELECT id FROM chunks WHERE namespace = ? AND document_id = ?", (ns, doc_id)
                ).fetchall()
            ]
            m_ids = [
                r["id"]
                for r in self.store.execute(
                    "SELECT id FROM memories WHERE namespace = ? AND document_id = ?", (ns, doc_id)
                ).fetchall()
            ]
            self.store.remove_fts(c_ids + m_ids)
            self.store.execute("DELETE FROM chunks WHERE namespace = ? AND document_id = ?", (ns, doc_id))
            self.graph.purge_document_graph(ns, str(doc_id))
            self.store.execute("DELETE FROM memories WHERE namespace = ? AND document_id = ?", (ns, doc_id))
            self.store.execute("DELETE FROM documents WHERE namespace = ? AND id = ?", (ns, doc_id))
            deleted += 1

        self.store.commit()
        return {"count": deleted, "errors": errors}

    def forget_memories_by_ids(self, namespace: str, ids: list[str]) -> dict[str, Any]:
        ns = self.validate_namespace(namespace)
        if not isinstance(ids, list) or not ids:
            raise MemSlateError("'ids' must be a non-empty list", status_code=400)
        ts = _iso(_utc_now())
        forgotten_ids: list[str] = []
        for mid in ids:
            cur = self.store.execute(
                "UPDATE memories SET status = 'forgotten', updated_at = ? WHERE namespace = ? AND id = ? AND status != 'forgotten'",
                (ts, ns, str(mid)),
            )
            if cur.rowcount > 0:
                forgotten_ids.append(str(mid))
        self.store.commit()
        return {"count": len(forgotten_ids), "ids": forgotten_ids}

    def forget_memories_semantic(
        self,
        namespace: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        ns = self.validate_namespace(namespace)
        query = str(payload.get("query") or "").strip()
        if not query:
            raise MemSlateError("'query' is required for semantic forgetting", status_code=400)
        threshold = float(payload.get("threshold", 0.35))
        dry_run = bool(payload.get("dryRun", False))
        filter_spec = payload.get("filter")

        search_res = self.search(
            ns,
            {
                "query": query,
                "searchMode": "memories",
                "threshold": threshold,
                "limit": int(payload.get("limit", 100)),
                "filter": filter_spec,
            },
        )
        matched = [{"id": item["id"], "memory": item["memory"], "score": item["score"]} for item in search_res["results"]]
        if dry_run:
            return {"dryRun": True, "count": len(matched), "matches": matched}

        ids_to_forget = [m["id"] for m in matched]
        if ids_to_forget:
            self.forget_memories_by_ids(ns, ids_to_forget)
        return {"dryRun": False, "count": len(ids_to_forget), "matches": matched}

    # ------------------------------------------------------------------
    # Hybrid Search (Memories + Chunks + BM25 + Cosine Similarity)
    # ------------------------------------------------------------------
    def search(self, namespace: str, payload: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
        ns = self.validate_namespace(namespace)
        self._expire_stale_memories(ns, now=now)

        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            raise MemSlateError("'query' must be a non-empty string", status_code=400)
        query = query.strip()

        mode = str(payload.get("searchMode") or "hybrid").lower()
        if mode not in ("hybrid", "memories", "chunks"):
            raise MemSlateError("searchMode must be 'hybrid', 'memories', or 'chunks'", status_code=400)

        limit = max(1, min(100, int(payload.get("limit", 10))))
        threshold = float(payload.get("threshold", 0.3))
        if not (0.0 <= threshold <= 1.0):
            raise MemSlateError("threshold must be between 0 and 1", status_code=400)

        filter_spec = payload.get("filter")
        include_spec = payload.get("include") if isinstance(payload.get("include"), dict) else {}
        include_docs = bool(include_spec.get("documents", False))
        include_related = bool(include_spec.get("related", False))
        include_forgotten = bool(include_spec.get("forgotten", False))
        rerank = str(payload.get("rerank") or "none").lower()
        if rerank not in ("none", "order", "aggregate"):
            raise MemSlateError("rerank must be 'none', 'order', or 'aggregate'", status_code=400)
        rewrite_flag = bool(payload.get("rewriteQuery", False))
        active_queries = self.rewriter.rewrite(query) if rewrite_flag else [query]

        q_bundles = [
            (qv, self.embedder.embed_one(qv), self.store.fts_scores(ns, qv))
            for qv in active_queries
        ]

        def _score_item(item_id: str, content_str: str, emb_blob: bytes) -> float:
            item_vec = unpack_vector(emb_blob)
            best = 0.0
            hits = 0
            for qv, qv_vec, qv_fts in q_bundles:
                vec_s = cosine_similarity(qv_vec, item_vec)
                bm25_s = qv_fts.get(item_id, 0.0)
                lex_s = lexical_overlap_score(qv, content_str)
                s = min(1.0, 0.55 * vec_s + 0.25 * max(bm25_s, lex_s) + 0.20 * lex_s)
                if vec_s > 0.85:
                    s = max(s, vec_s)
                if s >= max(0.15, threshold * 0.8):
                    hits += 1
                if s > best:
                    best = s
            if hits > 1:
                best = min(1.0, best + 0.03 * (hits - 1))
            return best

        candidates: list[dict[str, Any]] = []

        if mode in ("hybrid", "memories"):
            status_sql = "" if include_forgotten else "AND status = 'active'"
            mem_rows = self.store.execute(
                f"SELECT * FROM memories WHERE namespace = ? {status_sql}",
                (ns,),
            ).fetchall()
            for r in mem_rows:
                meta = json.loads(r["metadata_json"] or "{}")
                if not matches_filter(meta, r["group_name"], filter_spec):
                    continue
                blended = _score_item(r["id"], r["content"], r["embedding"])
                if blended < threshold:
                    continue

                entry: dict[str, Any] = {
                    "id": r["id"],
                    "type": "memory",
                    "memory": r["content"],
                    "category": r["category"],
                    "status": r["status"],
                    "score": round(blended, 4),
                    "metadata": meta,
                    "group": r["group_name"],
                    "documentId": r["document_id"],
                    "createdAt": r["created_at"],
                    "updatedAt": r["updated_at"],
                }
                if include_docs and r["document_id"]:
                    doc_row = self.store.execute(
                        "SELECT id, content, metadata_json, created_at FROM documents WHERE namespace = ? AND id = ?",
                        (ns, r["document_id"]),
                    ).fetchone()
                    if doc_row:
                        entry["document"] = {
                            "id": doc_row["id"],
                            "content": doc_row["content"],
                            "metadata": json.loads(doc_row["metadata_json"] or "{}"),
                            "createdAt": doc_row["created_at"],
                        }
                if include_related and r["document_id"]:
                    sibs = self.store.execute(
                        """
                        SELECT id, content, metadata_json, group_name FROM memories
                        WHERE namespace = ? AND document_id = ? AND id != ? AND status = 'active'
                        LIMIT 5
                        """,
                        (ns, r["document_id"], r["id"]),
                    ).fetchall()
                    rel_items = [
                        {"id": s["id"], "memory": s["content"]}
                        for s in sibs
                        if matches_filter(json.loads(s["metadata_json"] or "{}"), s["group_name"], filter_spec)
                    ]
                    seen_rel = {x["id"] for x in rel_items} | {r["id"]}
                    ent_rows = self.store.execute(
                        "SELECT source_entity, target_entity FROM entity_relations WHERE namespace = ? AND document_id = ? AND status = 'active'",
                        (ns, r["document_id"]),
                    ).fetchall()
                    shared_ents = ({er["source_entity"] for er in ent_rows} | {er["target_entity"] for er in ent_rows}) - {"user"}
                    if shared_ents and len(rel_items) < 5:
                        eph = ",".join("?" for _ in shared_ents)
                        linked_docs = self.store.execute(
                            f"SELECT DISTINCT document_id FROM entity_relations WHERE namespace = ? AND status = 'active' AND (source_entity IN ({eph}) OR target_entity IN ({eph}))",
                            [ns, *shared_ents, *shared_ents],
                        ).fetchall()
                        other_docs = [ld["document_id"] for ld in linked_docs if ld["document_id"] and ld["document_id"] != r["document_id"]]
                        if other_docs:
                            dph = ",".join("?" for _ in other_docs)
                            g_mems = self.store.execute(
                                f"SELECT id, content, metadata_json, group_name FROM memories WHERE namespace = ? AND document_id IN ({dph}) AND status = 'active' LIMIT 5",
                                [ns, *other_docs],
                            ).fetchall()
                            for gm in g_mems:
                                if gm["id"] not in seen_rel and matches_filter(json.loads(gm["metadata_json"] or "{}"), gm["group_name"], filter_spec):
                                    rel_items.append({"id": gm["id"], "memory": gm["content"]})
                                    seen_rel.add(gm["id"])
                    entry["related"] = rel_items[:5]
                candidates.append(entry)

        if mode in ("hybrid", "chunks"):
            chk_rows = self.store.execute(
                "SELECT * FROM chunks WHERE namespace = ?",
                (ns,),
            ).fetchall()
            for r in chk_rows:
                meta = json.loads(r["metadata_json"] or "{}")
                if not matches_filter(meta, r["group_name"], filter_spec):
                    continue
                blended = _score_item(r["id"], r["content"], r["embedding"])
                if blended < threshold:
                    continue

                entry = {
                    "id": r["id"],
                    "type": "chunk",
                    "chunk": r["content"],
                    "index": r["chunk_index"],
                    "score": round(blended, 4),
                    "metadata": meta,
                    "group": r["group_name"],
                    "documentId": r["document_id"],
                    "createdAt": r["created_at"],
                }
                if include_docs and r["document_id"]:
                    doc_row = self.store.execute(
                        "SELECT id, content, metadata_json, created_at FROM documents WHERE namespace = ? AND id = ?",
                        (ns, r["document_id"]),
                    ).fetchone()
                    if doc_row:
                        entry["document"] = {
                            "id": doc_row["id"],
                            "content": doc_row["content"],
                            "metadata": json.loads(doc_row["metadata_json"] or "{}"),
                            "createdAt": doc_row["created_at"],
                        }
                candidates.append(entry)

        if rerank in ("order", "aggregate"):
            rerank_query = " ".join(dict.fromkeys(active_queries[:2])) if rewrite_flag else query
            candidates = self.reranker.rerank(rerank_query, candidates, mode=rerank)
        else:
            candidates.sort(key=lambda item: (item["score"], item.get("createdAt", "")), reverse=True)

        top = candidates[:limit]
        response: dict[str, Any] = {"results": top, "count": len(top), "searchMode": mode}
        if rewrite_flag:
            response["rewrittenQueries"] = active_queries
        return response

    # ------------------------------------------------------------------
    # Profiles & Namespace Buckets (v5)
    # ------------------------------------------------------------------
    def get_profile_buckets(self, namespace: str) -> dict[str, Any]:
        ns = self.ensure_namespace(namespace)
        rows = self.store.execute(
            "SELECT bucket_name, description FROM profile_buckets WHERE namespace = ? ORDER BY bucket_name ASC",
            (ns,),
        ).fetchall()
        buckets = {str(r["bucket_name"]): str(r["description"]) for r in rows}
        for k, v in BUILTIN_BUCKETS.items():
            buckets.setdefault(k, v)
        return {"buckets": buckets}

    def put_profile_buckets(self, namespace: str, buckets: dict[str, str]) -> dict[str, Any]:
        ns = self.ensure_namespace(namespace)
        if not isinstance(buckets, dict) or not (1 <= len(buckets) <= 50):
            raise MemSlateError("'buckets' must be a non-empty map of 1 to 50 bucket definitions", status_code=400)
        ts = _iso(_utc_now())
        for name, desc in buckets.items():
            b_name = str(name).strip()
            if not b_name:
                raise MemSlateError("Bucket name cannot be empty", status_code=400)
            existing = self.store.execute(
                "SELECT owner FROM profile_buckets WHERE namespace = ? AND bucket_name = ?",
                (ns, b_name),
            ).fetchone()
            if existing is not None and existing["owner"] in ("builtin", "organization"):
                raise MemSlateError(
                    f"Bucket '{b_name}' is built-in or organization-owned and cannot be modified",
                    status_code=409,
                    code="conflict",
                )
            self.store.execute(
                """
                INSERT INTO profile_buckets (namespace, bucket_name, description, owner, created_at, updated_at)
                VALUES (?, ?, ?, 'namespace', ?, ?)
                ON CONFLICT(namespace, bucket_name) DO UPDATE SET
                    description = excluded.description,
                    updated_at = excluded.updated_at
                """,
                (ns, b_name, str(desc), ts, ts),
            )
        self.store.commit()
        return self.get_profile_buckets(ns)

    def delete_profile_buckets(self, namespace: str, bucket_names: list[str]) -> dict[str, Any]:
        ns = self.ensure_namespace(namespace)
        if not isinstance(bucket_names, list) or not bucket_names:
            raise MemSlateError("'buckets' must be a non-empty list of bucket names", status_code=400)
        for name in bucket_names:
            b_name = str(name).strip()
            if b_name in BUILTIN_BUCKETS:
                raise MemSlateError(
                    f"Built-in bucket '{b_name}' cannot be deleted",
                    status_code=409,
                    code="conflict",
                )
            existing = self.store.execute(
                "SELECT owner FROM profile_buckets WHERE namespace = ? AND bucket_name = ?",
                (ns, b_name),
            ).fetchone()
            if existing is not None and existing["owner"] in ("builtin", "organization"):
                raise MemSlateError(
                    f"Organization bucket '{b_name}' cannot be deleted at namespace scope",
                    status_code=409,
                    code="conflict",
                )
            self.store.execute(
                "DELETE FROM profile_buckets WHERE namespace = ? AND bucket_name = ? AND owner = 'namespace'",
                (ns, b_name),
            )
        self.store.commit()
        return self.get_profile_buckets(ns)

    def get_profile(
        self,
        namespace: str,
        payload: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        ns = self.ensure_namespace(namespace)
        self._expire_stale_memories(ns, now=now)
        body = payload or {}
        if any(legacy_key in body for legacy_key in ("q", "query", "threshold", "include")):
            raise MemSlateError(
                "v5 profile takes no search query/threshold/include; call /ns/{namespace}/search separately",
                status_code=400,
            )

        filter_spec = body.get("filter")
        requested_buckets = body.get("buckets")
        effective_buckets = self.get_profile_buckets(ns)["buckets"]
        if requested_buckets is not None:
            if not isinstance(requested_buckets, list) or len(requested_buckets) > 50:
                raise MemSlateError("'buckets' filter must be a list of up to 50 bucket names", status_code=400)
            selected_bucket_names = [b for b in requested_buckets if b in effective_buckets]
        else:
            selected_bucket_names = list(effective_buckets.keys())

        rows = self.store.execute(
            "SELECT * FROM memories WHERE namespace = ? AND status = 'active' ORDER BY created_at DESC",
            (ns,),
        ).fetchall()

        static_entries: list[dict[str, str]] = []
        dynamic_entries: list[dict[str, str]] = []
        bucket_entries: dict[str, list[dict[str, str]]] = {b: [] for b in selected_bucket_names}

        for r in rows:
            meta = json.loads(r["metadata_json"] or "{}")
            if not matches_filter(meta, r["group_name"], filter_spec):
                continue
            mem_id = str(r["id"])
            content = str(r["content"])
            date_prefix = str(r["created_at"])[:10]

            if r["category"] == "dynamic":
                formatted = content if content.startswith("[") else f"[{date_prefix}] {content}"
                dynamic_entries.append({"id": mem_id, "memory": formatted})
            else:
                static_entries.append({"id": mem_id, "memory": content})

            assigned = json.loads(r["buckets_json"] or "[]")
            for b_name in assigned:
                if b_name in bucket_entries:
                    bucket_entries[b_name].append({"id": mem_id, "memory": content})

        return {
            "static": static_entries,
            "dynamic": dynamic_entries,
            "buckets": bucket_entries,
        }
