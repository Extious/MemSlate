"""Production vector indexing: C-native `sqlite-vec` partition KNN, NumPy SIMD, pgvector HNSW DDL, and RRF."""

from __future__ import annotations

import math
import sqlite3
import struct
import threading
from typing import Any, Sequence

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import sqlite_vec  # type: ignore[import-untyped]

    HAS_SQLITE_VEC = True
except ImportError:  # pragma: no cover
    sqlite_vec = None
    HAS_SQLITE_VEC = False


POSTGRES_PGVECTOR_DDL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS memslate_vectors (
    item_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    item_type TEXT NOT NULL,
    embedding vector({dimensions}) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memslate_vectors_ns_type
    ON memslate_vectors (namespace, item_type);

CREATE INDEX IF NOT EXISTS idx_memslate_vectors_hnsw
    ON memslate_vectors USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
"""


def pack_f32(vec: Sequence[float]) -> bytes:
    if HAS_NUMPY:
        arr = np.asarray(vec, dtype=np.float32)
        return arr.tobytes()
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_f32(blob: bytes) -> list[float]:
    if not blob:
        return []
    if HAS_NUMPY:
        return np.frombuffer(blob, dtype=np.float32).tolist()
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[list[tuple[str, float]], float]],
    k: int = 60,
) -> dict[str, float]:
    """
    Standard Reciprocal Rank Fusion (Cormack et al.) combining dense KNN & sparse BM25 rankings.
    Each entry in `ranked_lists` is `(ordered_id_score_pairs, list_weight)`.
    Returns normalized RRF relevance scores in `(0.0, 1.0]`.
    """
    raw_rrf: dict[str, float] = {}
    best_raw_sim: dict[str, float] = {}
    max_theoretical = sum(weight / (k + 1.0) for _, weight in ranked_lists if weight > 0) or 1.0

    for items, weight in ranked_lists:
        if weight <= 0 or not items:
            continue
        valid_rank = 0
        for item_id, sim_score in items:
            if sim_score <= 0.02:
                continue
            valid_rank += 1
            raw_rrf[item_id] = raw_rrf.get(item_id, 0.0) + (weight / (k + valid_rank))
            if sim_score > best_raw_sim.get(item_id, 0.0):
                best_raw_sim[item_id] = sim_score

    fused: dict[str, float] = {}
    for item_id, rrf_val in raw_rrf.items():
        norm_rrf = min(1.0, rrf_val / max_theoretical)
        # Multiplicatively scale calibrated similarity by RRF rank consensus without inflating near-zero matches
        raw_sim = best_raw_sim.get(item_id, 0.0)
        fused[item_id] = min(1.0, raw_sim * (0.70 + 0.45 * norm_rrf))
    return fused


class VectorIndex:
    """
    Partitioned vector index using `sqlite-vec` C SIMD `vec0` virtual tables when available,
    with automatic fallback to NumPy BLAS float32 matrix multiplication.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        lock: threading.RLock,
        dimensions: int = 384,
        backend_preference: str = "auto",
    ) -> None:
        self._conn = conn
        self._lock = lock
        self.dimensions = max(8, int(dimensions))
        self.backend = "python"
        self._init_backend(backend_preference)

    def _init_backend(self, preference: str) -> None:
        pref = (preference or "auto").lower()
        if pref in ("auto", "sqlite_vec") and HAS_SQLITE_VEC:
            try:
                with self._lock:
                    self._conn.enable_load_extension(True)
                    sqlite_vec.load(self._conn)
                    self._conn.enable_load_extension(False)
                    self._conn.execute(
                        f"""
                        CREATE VIRTUAL TABLE IF NOT EXISTS vec_items USING vec0(
                            item_id TEXT PRIMARY KEY,
                            namespace TEXT PARTITION KEY,
                            item_type TEXT,
                            embedding float[{self.dimensions}] distance_metric=cosine
                        );
                        """
                    )
                    self._conn.commit()
                self.backend = "sqlite_vec"
                return
            except Exception:
                pass

        self.backend = "numpy_blas" if HAS_NUMPY else "python"

    def upsert(self, item_id: str, namespace: str, item_type: str, vector: Sequence[float] | bytes) -> None:
        if self.backend != "sqlite_vec":
            return
        blob = vector if isinstance(vector, (bytes, bytearray)) else pack_f32(vector)
        expected_bytes = self.dimensions * 4
        if len(blob) != expected_bytes:
            return
        with self._lock:
            self._conn.execute("DELETE FROM vec_items WHERE item_id = ?", (item_id,))
            self._conn.execute(
                "INSERT INTO vec_items (item_id, namespace, item_type, embedding) VALUES (?, ?, ?, ?)",
                (item_id, namespace, item_type, blob),
            )

    def delete(self, item_ids: list[str]) -> None:
        if self.backend != "sqlite_vec" or not item_ids:
            return
        placeholders = ",".join("?" for _ in item_ids)
        with self._lock:
            self._conn.execute(f"DELETE FROM vec_items WHERE item_id IN ({placeholders})", item_ids)

    def delete_namespace(self, namespace: str) -> None:
        if self.backend != "sqlite_vec":
            return
        with self._lock:
            self._conn.execute("DELETE FROM vec_items WHERE namespace = ?", (namespace,))

    def search_knn(
        self,
        namespace: str,
        query_vec: Sequence[float],
        item_type: str | None = None,
        top_k: int = 50,
        fallback_rows: list[tuple[str, bytes]] | None = None,
    ) -> list[tuple[str, float]]:
        """Return `(item_id, cosine_similarity)` ordered descending."""
        if self.backend == "sqlite_vec" and len(query_vec) == self.dimensions:
            q_blob = pack_f32(query_vec)
            k_fetch = max(top_k * 2, 50)
            sql = """
                SELECT item_id, item_type, distance
                FROM vec_items
                WHERE embedding MATCH ? AND k = ? AND namespace = ?
            """
            params: list[Any] = [q_blob, k_fetch, namespace]
            with self._lock:
                rows = self._conn.execute(sql, params).fetchall()
            out: list[tuple[str, float]] = []
            for r in rows:
                if item_type and r["item_type"] != item_type:
                    continue
                # sqlite-vec cosine distance is (1 - cosine_similarity) in [0, 2]
                sim = max(0.0, min(1.0, 1.0 - float(r["distance"])))
                out.append((str(r["item_id"]), sim))
                if len(out) >= top_k:
                    break
            return out

        # SIMD NumPy BLAS matrix inner-product path
        if not fallback_rows:
            return []
        if HAS_NUMPY:
            q_arr = np.asarray(query_vec, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_arr))
            if q_norm <= 1e-12:
                return []
            q_unit = q_arr / q_norm

            valid_ids: list[str] = []
            mat_rows: list[Any] = []
            dim = len(query_vec)
            for item_id, blob in fallback_rows:
                if not blob or len(blob) != dim * 4:
                    continue
                valid_ids.append(item_id)
                mat_rows.append(np.frombuffer(blob, dtype=np.float32))
            if not mat_rows:
                return []

            mat = np.vstack(mat_rows)
            norms = np.linalg.norm(mat, axis=1)
            norms = np.where(norms > 1e-12, norms, 1.0)
            sims = (mat @ q_unit) / norms
            sims = np.clip(sims, 0.0, 1.0)

            k_eff = min(top_k, len(valid_ids))
            top_indices = np.argsort(-sims)[:k_eff]
            return [(valid_ids[int(i)], float(sims[int(i)])) for i in top_indices]

        # Pure-Python fallback if neither sqlite-vec nor numpy is present
        results: list[tuple[str, float]] = []
        q_norm = math.sqrt(sum(x * x for x in query_vec))
        if q_norm <= 1e-12:
            return []
        for item_id, blob in fallback_rows:
            cand = unpack_f32(blob)
            if len(cand) != len(query_vec):
                continue
            c_norm = math.sqrt(sum(x * x for x in cand))
            if c_norm <= 1e-12:
                continue
            sim = max(0.0, min(1.0, sum(a * b for a, b in zip(query_vec, cand)) / (q_norm * c_norm)))
            results.append((item_id, sim))
        results.sort(key=lambda pair: pair[1], reverse=True)
        return results[:top_k]
