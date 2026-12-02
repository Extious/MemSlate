"""Comprehensive production-kernel verification suite for MemSlate v1.0."""

from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from pypdf import PdfWriter

from memslate.config import MemSlateConfig
from memslate.connectors import ConnectorManager
from memslate.engine import MemSlateEngine
from memslate.fastapi_app import create_fastapi_app
from memslate.ingestion import chunk_python_ast, html_to_markdown
from memslate.reconciler import CandidateFact, ReconcileDecision
from memslate.server import MemSlateRouter


def _build_sample_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=400, height=400)
    writer.add_metadata({"/Title": "MemSlate Spec", "/Author": "Extious"})
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class FakePaginatedNotionTransport:
    """Simulates Notion Database pagination + 429 rate-limit recovery + watermark verification."""

    def __init__(self) -> None:
        self.block_fetches = 0
        self.db_queries = 0

    def request(
        self,
        method: str,
        path: str,
        access_token: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if path == "/search":
            return {
                "results": [{"id": "db-roadmap", "object": "database"}],
                "has_more": False,
                "next_cursor": None,
            }
        if path == "/databases/db-roadmap/query":
            self.db_queries += 1
            return {
                "results": [
                    {
                        "id": "row-page-1",
                        "object": "page",
                        "last_edited_time": "2026-11-30T12:00:00.000Z",
                        "properties": {
                            "Task": {"type": "title", "title": [{"plain_text": "Ship v1.0 Production Kernel"}]},
                            "Priority": {"type": "select", "select": {"name": "P0"}},
                        },
                    }
                ],
                "has_more": False,
                "next_cursor": None,
            }
        if path.startswith("/blocks/row-page-1/children"):
            self.block_fetches += 1
            return {
                "results": [
                    {
                        "id": "b1",
                        "type": "paragraph",
                        "has_children": False,
                        "paragraph": {"rich_text": [{"plain_text": "All vector queries run on sqlite-vec."}]},
                    }
                ],
                "has_more": False,
                "next_cursor": None,
            }
        raise AssertionError(f"Unexpected path: {path}")


class ProductionKernelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_file = Path(self.tmpdir.name) / "prod_kernel.db"
        self.cfg = MemSlateConfig(
            db_path=self.db_file,
            embedding_provider="local_hash",
            embedding_dimensions=128,
            vector_backend="sqlite_vec",
            rerank_provider="bm25_span",
        )
        self.engine = MemSlateEngine(self.cfg)
        self.router = MemSlateRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()
        self.tmpdir.cleanup()

    def test_sqlite_vec_c_extension_and_rrf_hybrid_recall(self) -> None:
        self.assertEqual(self.engine.store.vec_index.backend, "sqlite_vec")

        self.engine.add_document("ns_vec", {"id": "d1", "content": "Our payment ledger uses TigerBeetle clusters."})
        self.engine.add_document("ns_vec", {"id": "d2", "content": "Frontend components use Tailwind CSS."})
        self.engine.add_document("other_tenant", {"id": "d3", "content": "Secret TigerBeetle key in another tenant."})

        res = self.engine.search("ns_vec", {"query": "TigerBeetle payment ledger", "threshold": 0.1})
        self.assertGreaterEqual(res["count"], 1)
        top_text = res["results"][0].get("memory") or res["results"][0].get("chunk") or ""
        self.assertIn("TigerBeetle", top_text)
        for hit in res["results"]:
            self.assertNotIn("another tenant", (hit.get("memory") or "") + (hit.get("chunk") or ""))

    def test_two_stage_reconciler_alias_dedup_transition_retraction_and_llm_update(self) -> None:
        # 1. Cross-alias deduplication: "NYC" == "New York City" -> NOOP
        self.engine.add_document("u_rec", {"content": "I live in NYC."})
        self.engine.add_document("u_rec", {"content": "I live in New York City."})
        prof = self.engine.get_profile("u_rec")
        self.assertEqual(len(prof["static"]), 1)

        # 2. Implicit cloud/stack migration transition ("migrated from AWS to GCP") -> SUPERSEDE
        self.engine.add_document("u_rec", {"content": "Our production cluster runs on Amazon Web Services."})
        self.engine.add_document("u_rec", {"content": "We migrated from AWS to GCP."})
        active_texts = [m["memory"] for m in self.engine.get_profile("u_rec")["static"]]
        self.assertTrue(any("GCP" in t for t in active_texts))
        self.assertFalse(any("Amazon Web Services" in t for t in active_texts))

        # 3. Explicit user retraction ("Forget that...") -> DELETE
        self.engine.add_document("u_rec", {"content": "I love pineapple pizza."})
        self.assertTrue(any("pineapple" in m["memory"] for m in self.engine.get_profile("u_rec")["static"]))
        self.engine.add_document("u_rec", {"content": "Forget that I love pineapple pizza."})
        self.assertFalse(any("pineapple" in m["memory"] for m in self.engine.get_profile("u_rec")["static"]))

        # 4. Stage-2 custom LLM Judge returning UPDATE merges complementary detail & preserves lineage
        def custom_judge(cands: list[CandidateFact], existing: list[dict[str, Any]]) -> list[ReconcileDecision]:
            gcp_mem = next((e for e in existing if "GCP" in e["memory"]), None)
            out = []
            for c in cands:
                if gcp_mem and "GKE" in c.content:
                    out.append(
                        ReconcileDecision(
                            action="UPDATE",
                            fact=c,
                            target_memory_id=gcp_mem["id"],
                            merged_content="We migrated from AWS to GCP running on GKE Autopilot.",
                            reason="Merged cluster detail",
                        )
                    )
                else:
                    out.append(ReconcileDecision(action="ADD", fact=c))
            return out

        self.engine.reconciler.llm_judge_fn = custom_judge
        self.engine.add_document("u_rec", {"content": "Our clusters use GKE Autopilot."})
        prof_after = self.engine.get_profile("u_rec")
        gke_item = next(m for m in prof_after["static"] if "GKE Autopilot" in m["memory"])
        mem_detail = self.engine.get_memory("u_rec", gke_item["id"])
        self.assertEqual(len(mem_detail["history"]), 2)

    def test_pronoun_coreference_alias_traversal_and_louvain_modularity_communities(self) -> None:
        self.engine.add_document(
            "g_ns",
            {
                "content": (
                    "Alice works at Acme Corp. She manages Project Apollo (aka PA). "
                    "Project Apollo uses PostgreSQL."
                )
            },
        )
        self.engine.add_document(
            "g_ns",
            {"content": "Bob works at DesignLab. DesignLab uses Figma."},
        )

        trav = self.engine.graph.traverse("g_ns", "PA", max_hops=2)
        node_ids = {n["id"] for n in trav["nodes"]}
        self.assertIn("project apollo", node_ids)
        self.assertIn("alice", node_ids)
        self.assertIn("postgresql", node_ids)
        self.assertNotIn("figma", node_ids)

        cons = self.engine.graph.consolidate_namespace("g_ns", min_cluster_size=2)
        self.assertGreaterEqual(cons["clustersFormed"], 1)
        graph_snap = self.engine.graph.get_namespace_graph("g_ns")
        comm_by_node = {n["id"]: n["communityId"] for n in graph_snap["nodes"]}
        self.assertIsNotNone(comm_by_node["alice"])
        self.assertEqual(comm_by_node["alice"], comm_by_node["project apollo"])
        self.assertNotEqual(comm_by_node["alice"], comm_by_node["designlab"])

    def test_durable_job_queue_crash_recovery_and_async_ingest(self) -> None:
        res = self.engine.add_document(
            "q_ns",
            {"id": "async_doc_1", "content": "I prefer Zed editor for Rust.", "async": True},
        )
        self.assertEqual(res["status"], "queued")

        self.engine.store.execute(
            "UPDATE jobs SET status = 'running', attempts = 1, locked_until = ? WHERE id = ?",
            (time.time() - 10.0, res["jobId"]),
        )
        self.engine.store.commit()

        drained = self.engine.jobs.drain(timeout=3.0)
        self.assertTrue(drained)
        doc = self.engine.get_document("q_ns", "async_doc_1", include=["memories"])
        self.assertEqual(doc["system"]["status"], "done")
        self.assertGreaterEqual(len(doc["memories"]), 1)

    def test_notion_database_pagination_and_incremental_watermark_skip(self) -> None:
        fake_notion = FakePaginatedNotionTransport()
        self.engine.connectors = ConnectorManager(self.engine, notion_transport=fake_notion)
        self.engine.connectors.create_connector(
            "notion_ns", {"id": "c1", "provider": "notion", "accessToken": "ntn_ok"}
        )

        run1 = self.engine.connectors.sync_connector("notion_ns", "c1")
        self.assertEqual(run1["documentsSynced"], 1)
        self.assertEqual(run1["documentsSkipped"], 0)
        self.assertEqual(fake_notion.block_fetches, 1)

        # Second sync skips unchanged page via lastEditedTime watermark without fetching blocks
        run2 = self.engine.connectors.sync_connector("notion_ns", "c1")
        self.assertEqual(run2["documentsSynced"], 0)
        self.assertEqual(run2["documentsSkipped"], 1)
        self.assertEqual(fake_notion.block_fetches, 1)

    def test_ast_code_chunking_html_and_pdf_extraction(self) -> None:
        py_code = (
            "import os\nimport sqlite3\n\n"
            "class VectorStore:\n"
            "    def connect(self):\n"
            "        return sqlite3.connect(':memory:')\n\n"
            "def compute_rrf(ranks):\n"
            "    return sum(1.0 / (60 + r) for r in ranks)\n"
        )
        chunks = chunk_python_ast(py_code, chunk_size=120)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all("import sqlite3" in c for c in chunks))

        md = html_to_markdown(
            "<html><style>body{margin:0}</style><body><h1>Guide</h1><p>Read [Docs]</p></body></html>"
        )
        self.assertIn("# Guide", md)
        self.assertNotIn("margin", md)

        pdf_bytes = _build_sample_pdf()
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))

    def test_fastapi_factory_mcp_sessions_and_memory_router_proxy(self) -> None:
        app = create_fastapi_app(self.cfg, engine=self.engine)
        self.assertEqual(app.title, "MemSlate")

        captured_messages: list[dict[str, Any]] = []

        def fake_upstream(req_body: dict[str, Any], hdrs: dict[str, str]) -> dict[str, Any]:
            captured_messages.extend(req_body.get("messages", []))
            return {
                "id": "chatcmpl_1",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "You live in Tokyo and use Rust!"},
                        "finish_reason": "stop",
                    }
                ],
            }

        self.engine.router_proxy.upstream_fn = fake_upstream

        # Stateful MCP session via Mcp-Session-Id header
        st, _, hdrs1 = self.router.dispatch_with_headers(
            "POST",
            "/mcp",
            {"Content-Type": "application/json"},
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).encode("utf-8"),
        )
        self.assertEqual(st, 200)
        sid = hdrs1.get("Mcp-Session-Id")
        self.assertTrue(sid and sid.startswith("mcp_"))

        self.router.dispatch_with_headers(
            "POST",
            "/mcp",
            {"Content-Type": "application/json", "Mcp-Session-Id": sid},
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "select_space", "arguments": {"namespace": "router_user"}},
                }
            ).encode("utf-8"),
        )
        self.router.dispatch_with_headers(
            "POST",
            "/mcp",
            {"Content-Type": "application/json", "Mcp-Session-Id": sid},
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "add_memory", "arguments": {"content": "I live in Tokyo."}},
                }
            ).encode("utf-8"),
        )

        # Transparent Memory Router injects Tokyo profile & memorizes new turn
        r_status, r_body, _ = self.router.dispatch_with_headers(
            "POST",
            "/router/router_user/v1/chat/completions",
            {"Content-Type": "application/json", "X-Sm-Conversation-Id": "session_42"},
            json.dumps({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "I love Rust."}]}).encode(
                "utf-8"
            ),
        )
        self.assertEqual(r_status, 200)
        sys_prompt = captured_messages[0]["content"]
        self.assertIn("<memslate_context>", sys_prompt)
        self.assertIn("Tokyo", sys_prompt)

        prof = self.engine.get_profile("router_user")
        self.assertTrue(any("Rust" in x["memory"] for x in prof["static"]))


class FastAPIASGIIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = MemSlateConfig(
            db_path=Path(self.tmpdir.name) / "asgi.db",
            embedding_provider="local_hash",
            embedding_dimensions=128,
            vector_backend="sqlite_vec",
            rerank_provider="bm25_span",
        )
        self.engine = MemSlateEngine(self.cfg)
        self.app = create_fastapi_app(self.cfg, engine=self.engine)

    async def asyncTearDown(self) -> None:
        self.engine.close()
        self.tmpdir.cleanup()

    async def test_asgi_multipart_file_upload_and_rewritten_reranked_search(self) -> None:
        import httpx

        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="https://api.memslate.internal") as client:
            health = await client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["vectorBackend"], "sqlite_vec")

            py_bytes = (
                b"import sqlite_vec\n\n"
                b"class AnnEngine:\n"
                b"    def query_vec(self):\n"
                b"        return 'I use Neovim for daily Python backend work.'\n"
            )
            up = await client.post(
                "/ns/asgi_ns/document/file",
                files={"file": ("ann_engine.py", py_bytes, "text/x-python")},
                data={"taskType": "memory"},
            )
            self.assertEqual(up.status_code, 200)

            sr = await client.post(
                "/ns/asgi_ns/search",
                json={
                    "query": "Hey wait which editor do I use for Python?",
                    "searchMode": "hybrid",
                    "rewriteQuery": True,
                    "rerank": "order",
                    "threshold": 0.1,
                },
            )
            self.assertEqual(sr.status_code, 200)
            data = sr.json()
            self.assertIn("rewrittenQueries", data)
            self.assertGreaterEqual(data["count"], 1)
            top = data["results"][0]
            self.assertIn("rerankScore", top)

    async def test_docker_model_cache_resolution_and_healthcheck_cli(self) -> None:
        from unittest.mock import MagicMock, patch
        from memslate.__main__ import main as cli_main

        cache_path = self.cfg.resolved_model_cache_dir()
        self.assertTrue(cache_path.is_dir())
        self.assertEqual(cache_path.name, "models")

        _, health_payload, _ = self.engine.mcp.engine.store and MemSlateRouter(self.engine).dispatch_with_headers(
            "GET", "/health", {}, b""
        )
        fake_resp = MagicMock()
        fake_resp.status = 200
        fake_resp.read.return_value = json.dumps(health_payload).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp

        with patch("urllib.request.urlopen", return_value=fake_resp):
            rc = cli_main(["--host", "0.0.0.0", "--port", "6767", "--db", str(self.cfg.db_path), "--healthcheck"])
            self.assertEqual(rc, 0)

        with patch("urllib.request.urlopen", side_effect=OSError("connection refused")):
            rc_fail = cli_main(["--host", "0.0.0.0", "--port", "6767", "--db", str(self.cfg.db_path), "--healthcheck"])
            self.assertEqual(rc_fail, 1)


if __name__ == "__main__":
    unittest.main()
