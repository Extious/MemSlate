"""Multi-hop entity-relationship knowledge graph & background dynamic dreaming worker."""

from __future__ import annotations

import collections
import hashlib
import json
import queue
import re
import threading
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from memslate.embeddings import cosine_similarity, pack_vector, unpack_vector

if TYPE_CHECKING:
    from memslate.engine import MemSlateEngine

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

FUNCTIONAL_RELATIONS = {
    "location",
    "lives_in",
    "works_at",
    "employer",
    "role",
    "ui_theme",
    "primary_tool",
    "reports_to",
    "headquartered_in",
}


@dataclass
class GraphTriple:
    source: str
    relation: str
    target: str
    source_type: str = "entity"
    target_type: str = "entity"


_SENTENCE_RE = re.compile(r"(?:[\n\r]+|(?<=[.!?。！？；;])\s+)")

# Clean-room bilingual entity-relation extraction patterns for zero-API-key operation
_TRIPLE_PATTERNS: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s+"
            r"(?:works\s+at|works\s+for|joined)\s+"
            r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})",
        ),
        "works_at",
        "person",
        "organization",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s+"
            r"(?:lives\s+in|moved\s+to|relocated\s+to|is\s+based\s+in)\s+"
            r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})",
        ),
        "lives_in",
        "person",
        "location",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s+"
            r"(?:reports\s+to)\s+"
            r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})",
        ),
        "reports_to",
        "person",
        "person",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s+"
            r"(?:leads|manages|maintains|owns|created)\s+"
            r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})",
        ),
        "manages",
        "person",
        "project",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s+"
            r"(?:uses|depends\s+on|runs\s+on|is\s+built\s+with|integrates\s+with)\s+"
            r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})",
        ),
        "uses",
        "entity",
        "technology",
    ),
    # Chinese patterns
    (
        re.compile(r"([\u4e00-\u9fffA-Za-z0-9_-]{2,16})在([\u4e00-\u9fffA-Za-z0-9_-]{2,20})(?:工作|任职)"),
        "works_at",
        "person",
        "organization",
    ),
    (
        re.compile(r"([\u4e00-\u9fffA-Za-z0-9_-]{2,16})(?:负责|管理|主导)([\u4e00-\u9fffA-Za-z0-9_-]{2,20})"),
        "manages",
        "person",
        "project",
    ),
    (
        re.compile(r"([\u4e00-\u9fffA-Za-z0-9_-]{2,20})(?:使用|依赖|基于)([\u4e00-\u9fffA-Za-z0-9_-]{2,20})"),
        "uses",
        "project",
        "technology",
    ),
]


def canonicalize_entity(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip(" .,;:\"'()[]")).lower()


def extract_triples_heuristic(text: str) -> list[GraphTriple]:
    triples: list[GraphTriple] = []
    seen: set[tuple[str, str, str]] = set()
    for sentence in _SENTENCE_RE.split(text or ""):
        s = sentence.strip()
        if not s:
            continue
        for pat, rel, src_t, dst_t in _TRIPLE_PATTERNS:
            for m in pat.finditer(s):
                src = m.group(1).strip(" .,;:")
                dst = m.group(2).strip(" .,;:")
                if not src or not dst or canonicalize_entity(src) == canonicalize_entity(dst):
                    continue
                key = (canonicalize_entity(src), rel, canonicalize_entity(dst))
                if key not in seen:
                    seen.add(key)
                    triples.append(GraphTriple(src, rel, dst, src_t, dst_t))
    return triples


class GraphManager:
    """Maintains bi-temporal entity-relation triples, multi-hop BFS traversal, and dynamic dreaming."""

    def __init__(self, engine: "MemSlateEngine") -> None:
        self.engine = engine
        self.store = engine.store
        self._dream_queue: "queue.Queue[str | None]" = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # Entity-Relationship Indexing & Bi-Temporal Supersession
    # ------------------------------------------------------------------
    def index_document_graph(
        self,
        namespace: str,
        doc_id: str,
        text: str,
        memory_rows: list[dict[str, Any]],
        ts: str,
    ) -> int:
        triples = self._extract_triples(text)
        # Also convert structured (subject, predicate, object_value) facts into graph edges
        for m in memory_rows:
            pred = str(m.get("predicate") or "").strip()
            obj = str(m.get("object_value") or "").strip()
            subj = str(m.get("subject") or "user").strip()
            if pred and obj:
                triples.append(GraphTriple(subj, pred, obj, "person", "entity"))

        added = 0
        default_mem_id = memory_rows[0]["id"] if memory_rows else None
        for tri in triples:
            src_canon = canonicalize_entity(tri.source)
            dst_canon = canonicalize_entity(tri.target)
            if not src_canon or not dst_canon:
                continue
            self._upsert_entity(namespace, tri.source.strip(), src_canon, tri.source_type, ts)
            self._upsert_entity(namespace, tri.target.strip(), dst_canon, tri.target_type, ts)

            # Skip duplicate active edge
            dup = self.store.execute(
                """
                SELECT id FROM entity_relations
                WHERE namespace = ? AND source_entity = ? AND relation = ? AND target_entity = ?
                  AND status = 'active'
                """,
                (namespace, src_canon, tri.relation, dst_canon),
            ).fetchone()
            if dup is not None:
                continue

            # Bi-temporal supersession for functional relations
            if tri.relation in FUNCTIONAL_RELATIONS:
                self.store.execute(
                    """
                    UPDATE entity_relations
                    SET status = 'superseded', valid_until = ?
                    WHERE namespace = ? AND source_entity = ? AND relation = ?
                      AND target_entity != ? AND status = 'active'
                    """,
                    (ts, namespace, src_canon, tri.relation, dst_canon),
                )

            rel_id = f"rel_{uuid.uuid4().hex[:16]}"
            self.store.execute(
                """
                INSERT INTO entity_relations (
                    id, namespace, source_entity, relation, target_entity,
                    memory_id, document_id, status, weight, valid_from, valid_until, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', 1.0, ?, NULL, ?)
                """,
                (rel_id, namespace, src_canon, tri.relation, dst_canon, default_mem_id, doc_id, ts, ts),
            )
            added += 1

        return added

    def purge_document_graph(self, namespace: str, doc_id: str) -> None:
        self.store.execute(
            "DELETE FROM entity_relations WHERE namespace = ? AND document_id = ?",
            (namespace, doc_id),
        )

    def _upsert_entity(
        self,
        namespace: str,
        display_name: str,
        canonical_name: str,
        entity_type: str,
        ts: str,
    ) -> None:
        row = self.store.execute(
            "SELECT id, mention_count FROM entities WHERE namespace = ? AND canonical_name = ?",
            (namespace, canonical_name),
        ).fetchone()
        if row is None:
            ent_id = f"ent_{uuid.uuid4().hex[:14]}"
            self.store.execute(
                """
                INSERT INTO entities
                (id, namespace, name, canonical_name, entity_type, metadata_json, mention_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, '{}', 1, ?, ?)
                """,
                (ent_id, namespace, display_name, canonical_name, entity_type, ts, ts),
            )
        else:
            self.store.execute(
                "UPDATE entities SET mention_count = ?, updated_at = ? WHERE id = ?",
                (int(row["mention_count"]) + 1, ts, row["id"]),
            )

    def _extract_triples(self, text: str) -> list[GraphTriple]:
        cfg = self.engine.config
        if cfg.llm_provider.lower() == "openai" and cfg.llm_api_key:
            try:
                return self._extract_triples_llm(text)
            except Exception:
                pass
        return extract_triples_heuristic(text)

    def _extract_triples_llm(self, text: str) -> list[GraphTriple]:
        cfg = self.engine.config
        url = cfg.llm_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": cfg.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Extract entity-relationship triples from the text. Return JSON with key 'triples' "
                        "containing objects: {'source': str, 'relation': snake_case str, 'target': str, "
                        "'source_type': str, 'target_type': str}."
                    ),
                },
                {"role": "user", "content": text},
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg.llm_api_key}",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        parsed = json.loads(body["choices"][0]["message"]["content"])
        out: list[GraphTriple] = []
        for item in parsed.get("triples", []):
            if item.get("source") and item.get("relation") and item.get("target"):
                out.append(
                    GraphTriple(
                        source=str(item["source"]),
                        relation=str(item["relation"]),
                        target=str(item["target"]),
                        source_type=str(item.get("source_type") or "entity"),
                        target_type=str(item.get("target_type") or "entity"),
                    )
                )
        return out

    # ------------------------------------------------------------------
    # Graph Snapshot & Multi-Hop BFS Traversal
    # ------------------------------------------------------------------
    def get_namespace_graph(self, namespace: str, include_superseded: bool = False) -> dict[str, Any]:
        ns = self.engine.validate_namespace(namespace)
        ent_rows = self.store.execute(
            "SELECT * FROM entities WHERE namespace = ? ORDER BY mention_count DESC, canonical_name ASC",
            (ns,),
        ).fetchall()
        status_clause = "" if include_superseded else "AND status = 'active'"
        rel_rows = self.store.execute(
            f"SELECT * FROM entity_relations WHERE namespace = ? {status_clause} ORDER BY created_at DESC",
            (ns,),
        ).fetchall()

        nodes = [
            {
                "id": r["canonical_name"],
                "entityId": r["id"],
                "name": r["name"],
                "type": r["entity_type"],
                "mentionCount": int(r["mention_count"]),
            }
            for r in ent_rows
        ]
        edges = [
            {
                "id": r["id"],
                "source": r["source_entity"],
                "relation": r["relation"],
                "target": r["target_entity"],
                "status": r["status"],
                "documentId": r["document_id"],
                "memoryId": r["memory_id"],
                "validFrom": r["valid_from"],
                "validUntil": r["valid_until"],
            }
            for r in rel_rows
        ]
        return {
            "namespace": ns,
            "nodes": nodes,
            "edges": edges,
            "stats": {"entityCount": len(nodes), "edgeCount": len(edges)},
        }

    def traverse(
        self,
        namespace: str,
        seed_entity: str,
        max_hops: int = 2,
        include_superseded: bool = False,
    ) -> dict[str, Any]:
        ns = self.engine.validate_namespace(namespace)
        seed = canonicalize_entity(seed_entity)
        hops = max(1, min(5, int(max_hops)))
        status_sql = "" if include_superseded else "AND status = 'active'"

        visited_entities: set[str] = {seed}
        frontier: collections.deque[tuple[str, list[dict[str, str]]]] = collections.deque([(seed, [])])
        discovered_edges: dict[str, dict[str, Any]] = {}
        paths: list[list[dict[str, str]]] = []
        doc_ids: set[str] = set()

        while frontier:
            current, path_so_far = frontier.popleft()
            if len(path_so_far) >= hops:
                continue

            rows = self.store.execute(
                f"""
                SELECT * FROM entity_relations
                WHERE namespace = ? AND (source_entity = ? OR target_entity = ?) {status_sql}
                """,
                (ns, current, current),
            ).fetchall()

            for r in rows:
                eid = str(r["id"])
                src = str(r["source_entity"])
                dst = str(r["target_entity"])
                neighbor = dst if src == current else src
                if r["document_id"]:
                    doc_ids.add(str(r["document_id"]))

                discovered_edges[eid] = {
                    "id": eid,
                    "source": src,
                    "relation": r["relation"],
                    "target": dst,
                    "status": r["status"],
                    "documentId": r["document_id"],
                    "validFrom": r["valid_from"],
                    "validUntil": r["valid_until"],
                }

                step = {"source": src, "relation": str(r["relation"]), "target": dst}
                next_path = path_so_far + [step]
                paths.append(next_path)

                if neighbor not in visited_entities:
                    visited_entities.add(neighbor)
                    frontier.append((neighbor, next_path))

        placeholders = ",".join("?" for _ in visited_entities)
        ent_rows = self.store.execute(
            f"SELECT * FROM entities WHERE namespace = ? AND canonical_name IN ({placeholders})",
            [ns, *visited_entities],
        ).fetchall()
        nodes = [
            {
                "id": r["canonical_name"],
                "name": r["name"],
                "type": r["entity_type"],
                "mentionCount": int(r["mention_count"]),
            }
            for r in ent_rows
        ]

        connected_memories: list[dict[str, Any]] = []
        if doc_ids:
            d_ph = ",".join("?" for _ in doc_ids)
            m_rows = self.store.execute(
                f"""
                SELECT id, content, document_id, created_at FROM memories
                WHERE namespace = ? AND status = 'active' AND document_id IN ({d_ph})
                ORDER BY created_at DESC LIMIT 25
                """,
                [ns, *doc_ids],
            ).fetchall()
            connected_memories = [
                {"id": m["id"], "memory": m["content"], "documentId": m["document_id"]} for m in m_rows
            ]

        return {
            "namespace": ns,
            "seed": seed,
            "maxHops": hops,
            "nodes": nodes,
            "edges": list(discovered_edges.values()),
            "paths": paths,
            "connectedMemories": connected_memories,
        }

    # ------------------------------------------------------------------
    # Background Dynamic Dreaming & Cross-Document Memory Clustering
    # ------------------------------------------------------------------
    def start_background_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="memslate-dreamer",
            daemon=True,
        )
        self._worker_thread.start()

    def stop_background_worker(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        self._dream_queue.put(None)
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)

    def enqueue_dreaming(self, namespace: str) -> None:
        self._dream_queue.put(namespace)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                ns = self._dream_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if ns is None:
                break
            try:
                self.consolidate_namespace(ns)
            except Exception:
                pass
            finally:
                self._dream_queue.task_done()

    def consolidate_namespace(
        self,
        namespace: str,
        min_cluster_size: int = 2,
        similarity_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Cluster related memories across documents and synthesize `aggregated_*` summary memories."""
        ns = self.engine.ensure_namespace(namespace)
        rows = self.store.execute(
            """
            SELECT id, document_id, content, category, buckets_json, group_name, embedding
            FROM memories
            WHERE namespace = ? AND status = 'active' AND id NOT LIKE 'aggregated_%'
            ORDER BY created_at ASC
            """,
            (ns,),
        ).fetchall()

        if len(rows) < min_cluster_size:
            self.store.execute(
                "UPDATE documents SET dreaming_status = 'done' WHERE namespace = ? AND dreaming_status != 'done'",
                (ns,),
            )
            self.store.commit()
            return {"namespace": ns, "clustersFormed": 0, "aggregatedIds": []}

        # Precompute entity sets per document to combine graph co-reference + vector similarity
        doc_entities: dict[str, set[str]] = collections.defaultdict(set)
        rel_rows = self.store.execute(
            "SELECT document_id, source_entity, target_entity FROM entity_relations WHERE namespace = ? AND status = 'active'",
            (ns,),
        ).fetchall()
        for rr in rel_rows:
            if rr["document_id"]:
                doc_entities[str(rr["document_id"])].update([str(rr["source_entity"]), str(rr["target_entity"])])

        items = [
            {
                "id": str(r["id"]),
                "doc_id": str(r["document_id"] or ""),
                "content": str(r["content"]),
                "buckets": json.loads(r["buckets_json"] or "[]"),
                "group": r["group_name"],
                "vec": unpack_vector(r["embedding"]),
                "entities": doc_entities.get(str(r["document_id"] or ""), set()),
            }
            for r in rows
        ]

        assigned: set[int] = set()
        clusters: list[list[dict[str, Any]]] = []

        for i, anchor in enumerate(items):
            if i in assigned:
                continue
            cluster = [anchor]
            assigned.add(i)
            for j in range(i + 1, len(items)):
                if j in assigned:
                    continue
                cand = items[j]
                if cand["group"] != anchor["group"]:
                    continue
                sim = cosine_similarity(anchor["vec"], cand["vec"])
                shared_ents = (anchor["entities"] & cand["entities"]) - {"user"}
                if sim >= similarity_threshold or bool(shared_ents):
                    cluster.append(cand)
                    assigned.add(j)

            # Consolidate clusters that span at least min_cluster_size memories
            if len(cluster) >= min_cluster_size:
                clusters.append(cluster)

        ts = datetime.now(timezone.utc).isoformat()
        aggregated_ids: list[str] = []

        for cluster in clusters:
            member_ids = sorted(m["id"] for m in cluster)
            digest = hashlib.sha1("|".join(member_ids).encode("utf-8")).hexdigest()[:14]
            agg_id = f"aggregated_{digest}"

            merged_buckets = sorted({b for m in cluster for b in m["buckets"]})
            summary_text = self._synthesize_cluster_summary([m["content"] for m in cluster])
            vec = pack_vector(self.engine.embedder.embed_one(summary_text))
            meta_json = json.dumps({"consolidatedFrom": member_ids, "clusterSize": len(member_ids)})

            self.store.execute(
                """
                INSERT INTO memories (
                    id, namespace, document_id, content, category, subject, predicate,
                    object_value, buckets_json, metadata_json, group_name, status,
                    superseded_by, supersedes, expires_at, embedding, created_at, updated_at
                ) VALUES (?, ?, NULL, ?, 'static', 'user', '', '', ?, ?, ?, 'active', NULL, NULL, NULL, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    content = excluded.content,
                    metadata_json = excluded.metadata_json,
                    embedding = excluded.embedding,
                    updated_at = excluded.updated_at
                """,
                (
                    agg_id,
                    ns,
                    summary_text,
                    json.dumps(merged_buckets),
                    meta_json,
                    cluster[0]["group"],
                    vec,
                    ts,
                    ts,
                ),
            )
            self.store.index_fts(agg_id, ns, "memory", summary_text)
            aggregated_ids.append(agg_id)

        self.store.execute(
            "UPDATE documents SET dreaming_status = 'done' WHERE namespace = ? AND dreaming_status != 'done'",
            (ns,),
        )
        self.store.commit()
        return {
            "namespace": ns,
            "clustersFormed": len(aggregated_ids),
            "aggregatedIds": aggregated_ids,
        }

    def _synthesize_cluster_summary(self, facts: list[str]) -> str:
        cfg = self.engine.config
        if cfg.llm_provider.lower() == "openai" and cfg.llm_api_key:
            try:
                url = cfg.llm_base_url.rstrip("/") + "/chat/completions"
                payload = {
                    "model": cfg.llm_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Synthesize these related user/project facts into one concise, factual sentence.",
                        },
                        {"role": "user", "content": "\n".join(f"- {f}" for f in facts)},
                    ],
                    "temperature": 0.0,
                }
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {cfg.llm_api_key}",
                        "User-Agent": USER_AGENT,
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"]).strip()
            except Exception:
                pass

        cleaned = [f.rstrip(".。") for f in facts[:6]]
        return "; ".join(cleaned) + "."
