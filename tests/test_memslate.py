"""Comprehensive unit and HTTP router integration test suite for MemSlate."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from memslate.config import MemSlateConfig
from memslate.engine import MemSlateEngine, MemSlateError
from memslate.server import MemSlateRouter


class MemSlateEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = MemSlateConfig(
            db_path=Path(self.tmpdir.name) / "test.db",
            api_key="secret-test-key",
            embedding_provider="local_hash",
        )
        self.engine = MemSlateEngine(self.cfg)

    def tearDown(self) -> None:
        self.engine.close()
        self.tmpdir.cleanup()

    def test_namespace_isolation_and_validation(self) -> None:
        with self.assertRaises(MemSlateError):
            self.engine.add_document("bad namespace!", {"content": "hello"})

        self.engine.add_document("user_a", {"id": "d1", "content": "I love Rust programming."})
        self.engine.add_document("user_b", {"id": "d1", "content": "I love Python programming."})

        res_a = self.engine.search("user_a", {"query": "Rust", "threshold": 0.1})
        res_b = self.engine.search("user_b", {"query": "Rust", "threshold": 0.5})
        self.assertGreaterEqual(res_a["count"], 1)
        self.assertEqual(res_b["count"], 0)

    def test_document_append_vs_patch_replace(self) -> None:
        self.engine.add_document("u1", {"id": "conv_1", "content": "I love TypeScript."})
        self.engine.add_document("u1", {"id": "conv_1", "content": "I work at Acme Corp."})

        doc = self.engine.get_document("u1", "conv_1", include=["chunks", "memories"])
        self.assertIn("TypeScript", doc["content"])
        self.assertIn("Acme Corp", doc["content"])
        self.assertGreaterEqual(len(doc["memories"]), 2)

        # PATCH with content replaces canonical source and reprocesses memories
        self.engine.update_document("u1", "conv_1", {"content": "I work at Globex Labs."})
        updated = self.engine.get_document("u1", "conv_1", include=["memories"])
        self.assertEqual(updated["content"], "I work at Globex Labs.")
        mem_texts = [m["memory"] for m in updated["memories"]]
        self.assertTrue(any("Globex" in t for t in mem_texts))
        self.assertFalse(any("TypeScript" in t for t in mem_texts))

        # group without content on PATCH must raise 400
        with self.assertRaises(MemSlateError) as ctx:
            self.engine.update_document("u1", "conv_1", {"group": "eng"})
        self.assertEqual(ctx.exception.status_code, 400)

    def test_contradiction_supersession_and_lineage(self) -> None:
        t0 = datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 11, 15, 10, 0, tzinfo=timezone.utc)

        self.engine.add_document("u1", {"content": "I live in New York."}, now=t0)
        self.engine.add_document("u1", {"content": "I moved to San Francisco."}, now=t1)

        prof = self.engine.get_profile("u1", now=t1)
        static_texts = [e["memory"] for e in prof["static"]]
        self.assertTrue(any("San Francisco" in s for s in static_texts))
        self.assertFalse(any("New York" in s for s in static_texts))

        sf_id = prof["static"][0]["id"]
        lineage = self.engine.get_memory("u1", sf_id)
        self.assertEqual(len(lineage["history"]), 1)
        self.assertIn("New York", lineage["history"][0]["memory"])
        self.assertEqual(lineage["history"][0]["status"], "superseded")

    def test_temporal_auto_forgetting(self) -> None:
        t0 = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)
        self.engine.add_document("u1", {"content": "I have a physics exam tomorrow."}, now=t0)

        active_now = self.engine.get_profile("u1", now=t0 + timedelta(hours=6))
        self.assertEqual(len(active_now["dynamic"]), 1)
        self.assertTrue(active_now["dynamic"][0]["memory"].startswith("[2026-11-01]"))

        after_expiry = self.engine.get_profile("u1", now=t0 + timedelta(days=4))
        self.assertEqual(len(after_expiry["dynamic"]), 0)

        # include.forgotten=True still surfaces expired memories when explicitly requested
        res = self.engine.search(
            "u1",
            {"query": "physics exam", "searchMode": "memories", "threshold": 0.1, "include": {"forgotten": True}},
            now=t0 + timedelta(days=4),
        )
        self.assertEqual(res["count"], 1)
        self.assertEqual(res["results"][0]["status"], "expired")

    def test_superrag_mode_skips_memory_extraction(self) -> None:
        self.engine.add_document(
            "docs_ns",
            {
                "id": "manual_1",
                "content": "MemSlate stores indexed chunks in SQLite WAL mode with FTS5 BM25.",
                "taskType": "superrag",
            },
        )
        doc = self.engine.get_document("docs_ns", "manual_1", include=["chunks", "memories"])
        self.assertEqual(len(doc["memories"]), 0)
        self.assertEqual(len(doc["chunks"]), 1)

        chunks_search = self.engine.search(
            "docs_ns", {"query": "SQLite WAL FTS5", "searchMode": "chunks", "threshold": 0.1}
        )
        self.assertEqual(chunks_search["count"], 1)

    def test_profile_buckets_and_builtin_protection(self) -> None:
        self.engine.put_profile_buckets("u1", {"work": "Ongoing engineering tasks and employer details"})
        self.engine.add_document("u1", {"content": "I prefer dark mode. I am currently debugging rate limits."})

        prof = self.engine.get_profile("u1")
        self.assertIn("preferences", prof["buckets"])
        self.assertIn("work", prof["buckets"])
        self.assertGreaterEqual(len(prof["buckets"]["preferences"]), 1)

        # Built-in preferences bucket cannot be deleted (409)
        with self.assertRaises(MemSlateError) as ctx:
            self.engine.delete_profile_buckets("u1", ["preferences"])
        self.assertEqual(ctx.exception.status_code, 409)

        # Custom namespace bucket can be deleted cleanly
        after = self.engine.delete_profile_buckets("u1", ["work"])
        self.assertNotIn("work", after["buckets"])

    def test_semantic_forget_dry_run_and_commit(self) -> None:
        self.engine.add_document("u1", {"content": "I love matcha lattes. I also enjoy hiking in Kyoto."})
        preview = self.engine.forget_memories_semantic(
            "u1", {"query": "matcha lattes", "threshold": 0.2, "dryRun": True}
        )
        self.assertTrue(preview["dryRun"])
        self.assertGreaterEqual(preview["count"], 1)

        still_there = self.engine.list_resources("u1", "memories")
        self.assertEqual(still_there["pagination"]["total"], 2)

        committed = self.engine.forget_memories_semantic(
            "u1", {"query": "matcha lattes", "threshold": 0.2, "dryRun": False}
        )
        self.assertFalse(committed["dryRun"])
        remaining = self.engine.list_resources("u1", "memories")
        self.assertEqual(remaining["pagination"]["total"], 1)


class MemSlateRouterIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = MemSlateConfig(
            db_path=Path(self.tmpdir.name) / "router_test.db",
            api_key="test-token-123",
        )
        self.engine = MemSlateEngine(self.cfg)
        self.router = MemSlateRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()
        self.tmpdir.cleanup()

    def _call(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        auth: bool = True,
    ) -> tuple[int, dict]:
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer test-token-123"
        raw = json.dumps(body).encode("utf-8") if body is not None else b""
        return self.router.dispatch(method, path, headers, raw)

    def test_health_auth_v5_and_legacy_v3_v4_routes(self) -> None:
        # /health requires no auth
        code, health = self._call("GET", "/health", auth=False)
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")

        # Protected endpoints reject unauthenticated calls
        code, _ = self._call("GET", "/ns", auth=False)
        self.assertEqual(code, 401)

        # v5 Ingest rejects query params with 400
        code, _ = self._call("POST", "/ns/team_1/document?foo=bar", {"content": "hello"})
        self.assertEqual(code, 400)

        # Batch ingest returns accepted items first, then failed items
        code, batch = self._call(
            "POST",
            "/ns/team_1/document/batch",
            {
                "taskType": "memory",
                "documents": [
                    {"id": "bad_1", "content": ""},
                    {"id": "ok_1", "content": "Our backend uses Python and SQLite WAL."},
                ],
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(batch["count"], 1)
        self.assertEqual(batch["failed"], 1)
        self.assertEqual(batch["results"][0]["id"], "ok_1")
        self.assertEqual(batch["results"][1]["status"], "error")

        # v5 Hybrid search with source document inclusion
        code, search_res = self._call(
            "POST",
            "/ns/team_1/search",
            {"query": "Python SQLite WAL", "threshold": 0.1, "include": {"documents": True}},
        )
        self.assertEqual(code, 200)
        self.assertGreaterEqual(search_res["count"], 1)
        self.assertIn("document", search_res["results"][0])

        # Multipart file upload route
        boundary = "----MemSlateTestBoundary"
        multipart_body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="metadata"\r\n\r\n'
            '{"source":"notes"}\r\n'
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="memo.txt"\r\n'
            "Content-Type: text/plain\r\n\r\n"
            "I prefer pytest for testing Python backends.\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")
        f_code, f_res = self.router.dispatch(
            "POST",
            "/ns/team_1/document/file",
            {
                "Authorization": "Bearer test-token-123",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            multipart_body,
        )
        self.assertEqual(f_code, 200)
        self.assertEqual(f_res["status"], "done")

        # Legacy v3/v4 routes work seamlessly
        code, v3_add = self._call(
            "POST",
            "/v3/documents",
            {"content": "I prefer Neovim as my editor.", "containerTag": "legacy_user"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(v3_add["status"], "processed")

        code, v4_prof = self._call("POST", "/v4/profile", {"containerTag": "legacy_user", "q": "Neovim"})
        self.assertEqual(code, 200)
        self.assertIn("profile", v4_prof)
        self.assertIn("searchResults", v4_prof)


if __name__ == "__main__":
    unittest.main()
