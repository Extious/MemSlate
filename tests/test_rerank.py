"""Tests for multi-query rewriting (`rewriteQuery`) and Cross-Encoder / proximity reranking (`rerank`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from memslate.config import MemSlateConfig
from memslate.engine import MemSlateEngine
from memslate.reranker import QueryRewriter, RerankerService


class QueryRewriteAndRerankTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = MemSlateConfig(db_path=Path(self.tmpdir.name) / "rerank_test.db")
        self.engine = MemSlateEngine(self.cfg)

    def tearDown(self) -> None:
        self.engine.close()
        self.tmpdir.cleanup()

    def test_query_rewriting_recovers_indirect_conversational_queries(self) -> None:
        # Stored memory uses "moved to San Francisco", while user asks indirectly "Where is my home?"
        self.engine.add_document("u_rw", {"id": "d1", "content": "I moved to San Francisco."})

        without_rw = self.engine.search(
            "u_rw",
            {"query": "Wait could you tell me where my home is?", "threshold": 0.25, "rewriteQuery": False},
        )
        with_rw = self.engine.search(
            "u_rw",
            {"query": "Wait could you tell me where my home is?", "threshold": 0.15, "rewriteQuery": True},
        )

        self.assertIn("rewrittenQueries", with_rw)
        self.assertGreaterEqual(len(with_rw["rewrittenQueries"]), 2)
        self.assertGreaterEqual(with_rw["count"], 1)
        self.assertIn("San Francisco", with_rw["results"][0]["memory"])
        self.assertGreaterEqual(
            with_rw["results"][0]["score"],
            without_rw["results"][0]["score"] if without_rw["results"] else 0.0,
        )

    def test_proximity_rerank_and_external_cross_encoder_transport(self) -> None:
        # Doc A has scattered keywords far apart; Doc B has tight contiguous phrase match
        self.engine.add_document(
            "u_rk",
            {
                "id": "loose",
                "taskType": "superrag",
                "content": (
                    "PostgreSQL is mentioned at the start of this note, followed by many unrelated words "
                    "about frontend styling, typography, layout grids, color tokens, and finally replication."
                ),
            },
        )
        self.engine.add_document(
            "u_rk",
            {
                "id": "tight",
                "taskType": "superrag",
                "content": "Configure PostgreSQL replication slots for zero-downtime failover.",
            },
        )

        ordered = self.engine.search(
            "u_rk",
            {
                "query": "PostgreSQL replication",
                "searchMode": "chunks",
                "threshold": 0.05,
                "rerank": "order",
            },
        )
        self.assertEqual(ordered["results"][0]["documentId"], "tight")
        self.assertIn("rerankScore", ordered["results"][0])

        # Verify pluggable Cross-Encoder /v1/rerank transport overrides ordering deterministically
        def fake_cross_encoder(query: str, docs: list[str]) -> list[float]:
            return [0.99 if "frontend styling" in d else 0.10 for d in docs]

        self.engine.reranker = RerankerService(self.cfg, rerank_transport=fake_cross_encoder)
        overridden = self.engine.search(
            "u_rk",
            {
                "query": "PostgreSQL replication",
                "searchMode": "chunks",
                "threshold": 0.05,
                "rerank": "order",
            },
        )
        self.assertEqual(overridden["results"][0]["documentId"], "loose")

    def test_aggregate_rerank_boosts_multi_evidence_documents(self) -> None:
        # doc_multi has 2 corroborating memories about Kubernetes; doc_single has 1
        self.engine.add_document(
            "u_agg",
            {
                "id": "doc_single",
                "content": "We deploy services on Kubernetes clusters.",
            },
        )
        self.engine.add_document(
            "u_agg",
            {
                "id": "doc_multi",
                "content": "We deploy services on Kubernetes namespaces. We monitor Kubernetes pods with Prometheus.",
            },
        )
        agg_res = self.engine.search(
            "u_agg",
            {
                "query": "Kubernetes deploy services",
                "searchMode": "memories",
                "threshold": 0.05,
                "rerank": "aggregate",
            },
        )
        self.assertEqual(agg_res["results"][0]["documentId"], "doc_multi")


if __name__ == "__main__":
    unittest.main()
