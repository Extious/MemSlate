"""Tests for multi-hop entity-relationship graph traversal and background dynamic dreaming."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from memslate.config import MemSlateConfig
from memslate.engine import MemSlateEngine
from memslate.server import MemSlateRouter


class EntityGraphAndDreamingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = MemSlateConfig(db_path=Path(self.tmpdir.name) / "graph_test.db")
        self.engine = MemSlateEngine(self.cfg)
        self.router = MemSlateRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()
        self.tmpdir.cleanup()

    def _call(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        raw = json.dumps(body).encode("utf-8") if body is not None else b""
        return self.router.dispatch(method, path, {"Content-Type": "application/json"}, raw)

    def test_two_hop_cross_document_traversal_and_related_recall(self) -> None:
        self._call(
            "POST",
            "/ns/eng_kb/document",
            {"id": "doc_1", "content": "Alice works at Acme Corp. Alice lives in Austin."},
        )
        self._call(
            "POST",
            "/ns/eng_kb/document",
            {"id": "doc_2", "content": "Acme Corp uses PostgreSQL. Alice moved to Seattle."},
        )

        # 1. Bi-temporal functional edge supersession: Austin -> Seattle
        code, snap = self._call("GET", "/ns/eng_kb/graph")
        self.assertEqual(code, 200)
        active_targets = {e["target"] for e in snap["edges"] if e["source"] == "alice" and e["relation"] == "lives_in"}
        self.assertEqual(active_targets, {"seattle"})

        code, full_snap = self._call("GET", "/ns/eng_kb/graph?includeSuperseded=true")
        sup_targets = {
            e["target"]
            for e in full_snap["edges"]
            if e["source"] == "alice" and e["relation"] == "lives_in" and e["status"] == "superseded"
        }
        self.assertEqual(sup_targets, {"austin"})

        # 2. 2-hop BFS from Alice discovers PostgreSQL via Acme Corp
        code, trav = self._call(
            "POST",
            "/ns/eng_kb/graph/traverse",
            {"entity": "Alice", "maxHops": 2},
        )
        self.assertEqual(code, 200)
        node_ids = {n["id"] for n in trav["nodes"]}
        self.assertIn("acme corp", node_ids)
        self.assertIn("postgresql", node_ids)

        # 3. Cross-document graph-linked related memories in search(include={'related': True})
        code, sr = self._call(
            "POST",
            "/ns/eng_kb/search",
            {
                "query": "Where does Alice work?",
                "searchMode": "memories",
                "threshold": 0.1,
                "include": {"related": True},
            },
        )
        self.assertEqual(code, 200)
        self.assertGreaterEqual(sr["count"], 1)
        all_related_texts = [
            rel["memory"] for item in sr["results"] for rel in item.get("related", [])
        ]
        self.assertTrue(any("PostgreSQL" in t or "Seattle" in t for t in all_related_texts))

    def test_background_dreaming_worker_forms_aggregated_summaries(self) -> None:
        self.engine.graph.start_background_worker()
        try:
            self.engine.add_document(
                "u_dream",
                {"id": "s1", "content": "Acme Corp uses FastAPI for services.", "dreaming": "dynamic"},
            )
            self.engine.add_document(
                "u_dream",
                {"id": "s2", "content": "Acme Corp uses Redis for caching.", "dreaming": "dynamic"},
            )
            self.engine.graph._dream_queue.join()
            time.sleep(0.05)

            prof = self.engine.get_profile("u_dream")
            agg_items = [x for x in prof["static"] if x["id"].startswith("aggregated_")]
            self.assertGreaterEqual(len(agg_items), 1)
            self.assertIn("FastAPI", agg_items[0]["memory"])
            self.assertIn("Redis", agg_items[0]["memory"])
        finally:
            self.engine.graph.stop_background_worker()


if __name__ == "__main__":
    unittest.main()
