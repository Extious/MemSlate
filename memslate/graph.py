"""Alias-aware bi-temporal entity graph & weighted modularity/label-propagation community detection."""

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
from memslate.reconciler import BUILTIN_ENTITY_ALIASES

if TYPE_CHECKING:
    from memslate.engine import MemSlateEngine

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
    "stack_or_location",
}


@dataclass
class GraphTriple:
    source: str
    relation: str
    target: str
    source_type: str = "entity"
    target_type: str = "entity"


_SENTENCE_RE = re.compile(r"(?:[\n\r]+|(?<=[.!?。！？；;])\s+)")

_TRIPLE_PATTERNS: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s+"
            r"(?:works\s+at|works\s+for|joined)\s+"
            r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})"
        ),
        "works_at",
        "person",
        "organization",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s+"
            r"(?:lives\s+in|moved\s+to|relocated\s+to|is\s+based\s+in)\s+"
            r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})"
        ),
        "lives_in",
        "person",
        "location",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s+"
            r"(?:reports\s+to)\s+"
            r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})"
        ),
        "reports_to",
        "person",
        "person",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s+"
            r"(?:leads|manages|maintains|owns|created)\s+"
            r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})"
        ),
        "manages",
        "person",
        "project",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s+"
            r"(?:uses|depends\s+on|runs\s+on|is\s+built\s+with|integrates\s+with)\s+"
            r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})"
        ),
        "uses",
        "entity",
        "technology",
    ),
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


_INLINE_PAREN_RE = re.compile(r"\s*\((?i:also\s+known\s+as|aka|abbr\.?|简称)[^)]*\)")
_GRAPH_PRONOUN_RE = re.compile(r"^(He|She|They)\b")
_GRAPH_SUBJ_RE = re.compile(
    r"^([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,2})\s+"
    r"\b(?:works|lives|moved|relocated|leads|manages|maintains|owns|created|joined|uses|reports)\b"
)


def extract_triples_syntactic(text: str) -> list[GraphTriple]:
    triples: list[GraphTriple] = []
    seen: set[tuple[str, str, str]] = set()
    last_named_subject: str | None = None
    for sentence in _SENTENCE_RE.split(text or ""):
        s = _INLINE_PAREN_RE.sub("", sentence.strip())
        if not s:
            continue
        if last_named_subject and _GRAPH_PRONOUN_RE.match(s):
            s = _GRAPH_PRONOUN_RE.sub(last_named_subject, s, count=1)
        else:
            subj_m = _GRAPH_SUBJ_RE.match(s)
            if subj_m and subj_m.group(1).strip(" .,;:").lower() not in ("he", "she", "they", "i", "we", "user"):
                last_named_subject = subj_m.group(1).strip(" .,;:")

        for pat, rel, src_t, dst_t in _TRIPLE_PATTERNS:
            for m in pat.finditer(s):
                src = m.group(1).strip(" .,;:")
                dst = m.group(2).strip(" .,;:")
                if not src or not dst or src.lower() == dst.lower():
                    continue
                key = (src.lower(), rel, dst.lower())
                if key not in seen:
                    seen.add(key)
                    triples.append(GraphTriple(src, rel, dst, src_t, dst_t))
    return triples


def detect_weighted_communities(
    node_ids: list[str],
    edges: list[tuple[str, str, float]],
    max_iterations: int = 25,
) -> dict[str, str]:
    """
    Deterministic Weighted Label Propagation + Modularity (Q) refinement community detection.
    Partitions connected components/subgraphs by edge density without external C++ graph deps.
    """
    if not node_ids:
        return {}

    adj: dict[str, dict[str, float]] = {nid: {} for nid in node_ids}
    degrees: dict[str, float] = {nid: 0.0 for nid in node_ids}
    total_weight = 0.0

    for u, v, w in edges:
        if u == v or w <= 0 or u not in adj or v not in adj:
            continue
        adj[u][v] = adj[u].get(v, 0.0) + w
        adj[v][u] = adj[v].get(u, 0.0) + w
        degrees[u] += w
        degrees[v] += w
        total_weight += w

    labels: dict[str, str] = {nid: nid for nid in sorted(node_ids)}
    if total_weight <= 1e-9:
        return labels

    two_m = 2.0 * total_weight

    # Phase 1: Modularity-aware weighted label propagation (Louvain local moving pass)
    for _ in range(max_iterations):
        changed = False
        for u in sorted(node_ids, key=lambda n: (-degrees[n], n)):
            if not adj[u]:
                continue
            current_comm = labels[u]
            comm_weights: dict[str, float] = collections.defaultdict(float)
            for v, w in adj[u].items():
                comm_weights[labels[v]] += w

            best_comm = current_comm
            best_gain = 0.0
            k_u = degrees[u]

            # Compute sum of degrees in candidate communities
            sigma_tot: dict[str, float] = collections.defaultdict(float)
            for n_other, c_other in labels.items():
                if n_other != u:
                    sigma_tot[c_other] += degrees[n_other]

            base_in = comm_weights.get(current_comm, 0.0)
            base_tot = sigma_tot.get(current_comm, 0.0)

            for cand_comm in sorted(comm_weights.keys()):
                if cand_comm == current_comm:
                    continue
                k_u_in = comm_weights[cand_comm]
                cand_tot = sigma_tot.get(cand_comm, 0.0)
                # Exact Newman-Girvan modularity delta for moving node u -> cand_comm
                delta_q = ((k_u_in - base_in) / total_weight) - (
                    k_u * (cand_tot - base_tot) / (two_m * total_weight)
                )
                if delta_q > best_gain + 1e-7:
                    best_gain = delta_q
                    best_comm = cand_comm

            if best_comm != current_comm:
                labels[u] = best_comm
                changed = True
        if not changed:
            break

    # Phase 2: Louvain super-node community aggregation (merge community pairs with positive Newman-Girvan delta_Q)
    for _ in range(max_iterations):
        comm_sigma: dict[str, float] = collections.defaultdict(float)
        for nid, cid in labels.items():
            comm_sigma[cid] += degrees[nid]

        inter_weights: dict[tuple[str, str], float] = collections.defaultdict(float)
        for u in node_ids:
            cu = labels[u]
            for v, w in adj[u].items():
                cv = labels[v]
                if cu < cv:
                    inter_weights[(cu, cv)] += w

        best_pair: tuple[str, str] | None = None
        best_merge_gain = 0.0
        for (ca, cb), w_ab in sorted(inter_weights.items()):
            delta_q_merge = (w_ab / total_weight) - (
                comm_sigma[ca] * comm_sigma[cb] / (two_m * total_weight)
            )
            if delta_q_merge > best_merge_gain + 1e-7:
                best_merge_gain = delta_q_merge
                best_pair = (ca, cb)

        if best_pair is None:
            break
        keep_c, old_c = best_pair
        for nid in node_ids:
            if labels[nid] == old_c:
                labels[nid] = keep_c

    return labels


class GraphManager:
    """Alias-resolving bi-temporal entity graph, multi-hop BFS, and modularity community consolidation."""

    def __init__(self, engine: "MemSlateEngine") -> None:
        self.engine = engine
        self.store = engine.store
        self._dream_queue: "queue.Queue[str | None]" = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def resolve_entity(self, namespace: str, raw_name: str) -> str:
        if hasattr(self.engine, "reconciler"):
            return self.engine.reconciler.resolver.resolve(namespace, raw_name)
        norm = re.sub(r"\s+", " ", (raw_name or "").strip(" .,;:\"'()[]")).lower()
        return BUILTIN_ENTITY_ALIASES.get(norm, norm)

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
        triples = extract_triples_syntactic(text)
        for m in memory_rows:
            pred = str(m.get("predicate") or "").strip()
            obj = str(m.get("object_value") or "").strip()
            subj = str(m.get("subject") or "user").strip()
            if pred and obj:
                triples.append(GraphTriple(subj, pred, obj, "person", "entity"))

        added = 0
        default_mem_id = memory_rows[0]["id"] if memory_rows else None
        for tri in triples:
            src_canon = self.resolve_entity(namespace, tri.source)
            dst_canon = self.resolve_entity(namespace, tri.target)
            if not src_canon or not dst_canon or src_canon == dst_canon:
                continue

            self._upsert_entity(namespace, tri.source.strip(), src_canon, tri.source_type, ts)
            self._upsert_entity(namespace, tri.target.strip(), dst_canon, tri.target_type, ts)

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

    def invalidate_superseded_memory_edges(self, namespace: str, old_memory_id: str, ts: str) -> None:
        self.store.execute(
            """
            UPDATE entity_relations
            SET status = 'superseded', valid_until = ?
            WHERE namespace = ? AND memory_id = ? AND status = 'active'
            """,
            (ts, namespace, old_memory_id),
        )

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
            "SELECT id, mention_count, name FROM entities WHERE namespace = ? AND canonical_name = ?",
            (namespace, canonical_name),
        ).fetchone()
        if row is None:
            ent_id = f"ent_{uuid.uuid4().hex[:14]}"
            best_display = canonical_name.title() if display_name.isupper() and len(display_name) <= 4 else display_name
            self.store.execute(
                """
                INSERT INTO entities
                (id, namespace, name, canonical_name, entity_type, metadata_json, mention_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, '{}', 1, ?, ?)
                """,
                (ent_id, namespace, best_display, canonical_name, entity_type, ts, ts),
            )
        else:
            # Prefer fuller display name over short acronym (e.g., "New York" over "NYC")
            chosen_name = display_name if len(display_name) > len(str(row["name"])) else row["name"]
            self.store.execute(
                "UPDATE entities SET name = ?, mention_count = ?, updated_at = ? WHERE id = ?",
                (chosen_name, int(row["mention_count"]) + 1, ts, row["id"]),
            )

    # ------------------------------------------------------------------
    # Graph Snapshot & Alias-Resolved Multi-Hop BFS Traversal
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
                "communityId": r["community_id"],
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
        seed = self.resolve_entity(ns, seed_entity)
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
                "communityId": r["community_id"],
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
            "resolvedFrom": seed_entity,
            "maxHops": hops,
            "nodes": nodes,
            "edges": list(discovered_edges.values()),
            "paths": paths,
            "connectedMemories": connected_memories,
        }

    # ------------------------------------------------------------------
    # Modularity Graph Community Detection & Consolidation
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
        similarity_threshold: float = 0.30,
    ) -> dict[str, Any]:
        """
        Run Louvain-style modularity community detection over both entities and memories,
        persist `entities.community_id`, and synthesize `aggregated_*` reflection memories.
        """
        ns = self.engine.ensure_namespace(namespace)

        # 1. Entity-graph community assignment
        ent_rows = self.store.execute(
            "SELECT canonical_name FROM entities WHERE namespace = ?",
            (ns,),
        ).fetchall()
        ent_names = [str(r["canonical_name"]) for r in ent_rows if r["canonical_name"] != "user"]
        rel_rows = self.store.execute(
            "SELECT document_id, source_entity, target_entity, weight FROM entity_relations WHERE namespace = ? AND status = 'active'",
            (ns,),
        ).fetchall()
        ent_edges = [
            (str(r["source_entity"]), str(r["target_entity"]), float(r["weight"]))
            for r in rel_rows
            if r["source_entity"] != "user" and r["target_entity"] != "user"
        ]
        if ent_names:
            ent_comms = detect_weighted_communities(ent_names, ent_edges)
            for ename, cid in ent_comms.items():
                self.store.execute(
                    "UPDATE entities SET community_id = ? WHERE namespace = ? AND canonical_name = ?",
                    (f"comm_{hashlib.sha1(cid.encode()).hexdigest()[:8]}", ns, ename),
                )

        # 2. Memory affinity graph + modularity community clustering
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

        doc_entities: dict[str, set[str]] = collections.defaultdict(set)
        for rr in rel_rows:
            if rr["document_id"]:
                doc_entities[str(rr["document_id"])].update(
                    [str(rr["source_entity"]), str(rr["target_entity"])]
                )

        items = [
            {
                "id": str(r["id"]),
                "doc_id": str(r["document_id"] or ""),
                "content": str(r["content"]),
                "buckets": json.loads(r["buckets_json"] or "[]"),
                "group": r["group_name"],
                "vec": unpack_vector(r["embedding"]),
                "entities": doc_entities.get(str(r["document_id"] or ""), set()) - {"user"},
            }
            for r in rows
        ]

        mem_ids = [it["id"] for it in items]
        affinity_edges: list[tuple[str, str, float]] = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i]["group"] != items[j]["group"]:
                    continue
                sim = cosine_similarity(items[i]["vec"], items[j]["vec"])
                e1, e2 = items[i]["entities"], items[j]["entities"]
                ent_jacc = (len(e1 & e2) / len(e1 | e2)) if (e1 and e2) else 0.0
                weight = 0.65 * sim + 0.35 * ent_jacc
                if sim >= similarity_threshold or ent_jacc > 0.0:
                    affinity_edges.append((items[i]["id"], items[j]["id"], max(weight, 0.35)))

        comm_map = detect_weighted_communities(mem_ids, affinity_edges)
        grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        by_id = {it["id"]: it for it in items}
        for mid, comm_label in comm_map.items():
            grouped[comm_label].append(by_id[mid])

        ts = datetime.now(timezone.utc).isoformat()
        aggregated_ids: list[str] = []

        for cluster in grouped.values():
            if len(cluster) < min_cluster_size:
                continue
            member_ids = sorted(m["id"] for m in cluster)
            digest = hashlib.sha1("|".join(member_ids).encode("utf-8")).hexdigest()[:14]
            agg_id = f"aggregated_{digest}"

            merged_buckets = sorted({b for m in cluster for b in m["buckets"]})
            summary_text = self._synthesize_cluster_summary([m["content"] for m in cluster])
            vec_list = self.engine.embedder.embed_one(summary_text)
            vec_blob = pack_vector(vec_list)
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
                    vec_blob,
                    ts,
                    ts,
                ),
            )
            self.store.index_item(agg_id, ns, "memory", summary_text, vec_blob)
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
        if cfg.llm_provider.lower() in ("auto", "openai") and cfg.llm_api_key:
            try:
                url = cfg.llm_base_url.rstrip("/") + "/chat/completions"
                payload = {
                    "model": cfg.llm_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Synthesize these related community facts into one cohesive, factual insight.",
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
