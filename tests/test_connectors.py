"""Unit and integration tests for real-time Notion connector & signed webhooks."""

from __future__ import annotations

import hashlib
import hmac
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from memslate.config import MemSlateConfig
from memslate.connectors import ConnectorManager
from memslate.engine import MemSlateEngine
from memslate.server import MemSlateRouter


class FakeNotionTransport:
    """In-memory mock of Notion's /v1/search, /v1/pages, and /v1/blocks endpoints."""

    def __init__(self) -> None:
        self.pages: dict[str, dict[str, Any]] = {
            "page-roadmap-1": {
                "id": "page-roadmap-1",
                "object": "page",
                "url": "https://www.notion.so/page-roadmap-1",
                "last_edited_time": "2026-11-30T08:00:00.000Z",
                "properties": {
                    "Name": {
                        "type": "title",
                        "title": [{"plain_text": "MemSlate Architecture Roadmap"}],
                    },
                    "Status": {
                        "type": "status",
                        "status": {"name": "In Progress"},
                    },
                },
            }
        }
        self.blocks: dict[str, list[dict[str, Any]]] = {
            "page-roadmap-1": [
                {
                    "id": "blk-1",
                    "type": "heading_2",
                    "has_children": False,
                    "heading_2": {"rich_text": [{"plain_text": "Core Storage"}]},
                },
                {
                    "id": "blk-2",
                    "type": "paragraph",
                    "has_children": True,
                    "paragraph": {"rich_text": [{"plain_text": "I prefer SQLite WAL mode for local agents."}]},
                },
            ],
            "blk-2": [
                {
                    "id": "blk-2-child",
                    "type": "to_do",
                    "has_children": False,
                    "to_do": {
                        "checked": True,
                        "rich_text": [{"plain_text": "Enable FTS5 BM25 indexing"}],
                    },
                }
            ],
        }

    def request(
        self,
        method: str,
        path: str,
        access_token: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert access_token == "ntn_test_secret"
        clean = path.split("?")[0]
        if method == "POST" and clean == "/search":
            return {"results": list(self.pages.values()), "has_more": False, "next_cursor": None}
        if method == "GET" and clean.startswith("/pages/"):
            pid = clean.split("/pages/")[1]
            return self.pages[pid]
        if method == "GET" and clean.startswith("/blocks/") and clean.endswith("/children"):
            bid = clean.split("/blocks/")[1].split("/children")[0]
            return {"results": self.blocks.get(bid, []), "has_more": False, "next_cursor": None}
        raise AssertionError(f"Unexpected Notion API call: {method} {path}")


class NotionConnectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = MemSlateConfig(
            db_path=Path(self.tmpdir.name) / "notion_test.db",
            api_key="memslate-api-secret",
        )
        self.engine = MemSlateEngine(self.cfg)
        self.fake_notion = FakeNotionTransport()
        self.engine.connectors = ConnectorManager(self.engine, notion_transport=self.fake_notion)  # type: ignore[attr-defined]
        self.router = MemSlateRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()
        self.tmpdir.cleanup()

    def _api(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        raw = json.dumps(body).encode("utf-8") if body is not None else b""
        return self.router.dispatch(
            method,
            path,
            {"Authorization": "Bearer memslate-api-secret", "Content-Type": "application/json"},
            raw,
        )

    @staticmethod
    def _sign(raw_body: bytes, secret: str) -> str:
        digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
        return f"sha256={digest}"

    def test_notion_connector_pull_sync_and_realtime_webhook_lifecycle(self) -> None:
        # 1. Create Notion connector
        code, created = self._api(
            "POST",
            "/ns/team_alpha/connectors",
            {
                "id": "conn_notion_1",
                "provider": "notion",
                "account": "Alpha Team Notion",
                "accessToken": "ntn_test_secret",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(created["system"]["status"], "active")

        # 2. Manual pull sync fetches recursive blocks, properties, chunks, and memories
        code, sync_res = self._api("POST", "/ns/team_alpha/connectors/conn_notion_1/sync", {})
        self.assertEqual(code, 200)
        self.assertEqual(sync_res["documentsSynced"], 1)

        code, doc = self._api(
            "GET", "/ns/team_alpha/document/notion_pageroadmap1?include=chunks,memories"
        )
        self.assertEqual(code, 200)
        self.assertIn("MemSlate Architecture Roadmap", doc["content"])
        self.assertIn("Enable FTS5 BM25 indexing", doc["content"])
        self.assertGreaterEqual(len(doc["memories"]), 1)

        # 3. Recurring event before verification handshake returns 503
        premature = json.dumps({"id": "evt_0", "type": "page.content_updated"}).encode("utf-8")
        w_code, _ = self.router.dispatch(
            "POST",
            "/webhooks/notion/conn_notion_1",
            {"Content-Type": "application/json", "X-Notion-Signature": "sha256=deadbeef"},
            premature,
        )
        self.assertEqual(w_code, 503)

        # 4. Notion verification_token handshake (unauthenticated webhook ingress)
        handshake = json.dumps({"verification_token": "vtok_live_secret_99"}).encode("utf-8")
        w_code, w_body = self.router.dispatch(
            "POST",
            "/ns/team_alpha/connectors/conn_notion_1/webhook",
            {"Content-Type": "application/json"},
            handshake,
        )
        self.assertEqual(w_code, 200)
        self.assertTrue(w_body["verificationTokenStored"])

        # 5. Tampered signature is rejected with 401
        update_event = {
            "id": "evt_101",
            "type": "page.content_updated",
            "entity": {"id": "page-roadmap-1", "type": "page"},
        }
        raw_evt = json.dumps(update_event).encode("utf-8")
        bad_code, _ = self.router.dispatch(
            "POST",
            "/webhooks/notion/conn_notion_1",
            {"Content-Type": "application/json", "X-Notion-Signature": "sha256=0000"},
            raw_evt,
        )
        self.assertEqual(bad_code, 401)

        # 6. Valid signed webhook updates page content & memories in real time
        self.fake_notion.blocks["page-roadmap-1"].append(
            {
                "id": "blk-3",
                "type": "paragraph",
                "has_children": False,
                "paragraph": {"rich_text": [{"plain_text": "We migrated production to Tokyo region."}]},
            }
        )
        valid_sig = self._sign(raw_evt, "vtok_live_secret_99")
        ok_code, ok_body = self.router.dispatch(
            "POST",
            "/webhooks/notion/conn_notion_1",
            {"Content-Type": "application/json", "X-Notion-Signature": valid_sig},
            raw_evt,
        )
        self.assertEqual(ok_code, 200)
        self.assertEqual(ok_body["action"], "synced")

        # Duplicate replay of the same event ID is ignored idempotently
        dup_code, dup_body = self.router.dispatch(
            "POST",
            "/webhooks/notion/conn_notion_1",
            {"Content-Type": "application/json", "X-Notion-Signature": valid_sig},
            raw_evt,
        )
        self.assertEqual(dup_code, 200)
        self.assertTrue(dup_body["duplicate"])

        code, search_out = self._api(
            "POST",
            "/ns/team_alpha/search",
            {"query": "Tokyo region", "threshold": 0.1},
        )
        self.assertEqual(code, 200)
        self.assertGreaterEqual(search_out["count"], 1)

        # 7. Signed page.deleted webhook removes the synced document & memories
        del_evt = json.dumps(
            {
                "id": "evt_102",
                "type": "page.deleted",
                "entity": {"id": "page-roadmap-1", "type": "page"},
            }
        ).encode("utf-8")
        del_sig = self._sign(del_evt, "vtok_live_secret_99")
        d_code, d_body = self.router.dispatch(
            "POST",
            "/webhooks/notion/conn_notion_1",
            {"Content-Type": "application/json", "X-Notion-Signature": del_sig},
            del_evt,
        )
        self.assertEqual(d_code, 200)
        self.assertEqual(d_body["deletedDocuments"], 1)

        code, missing = self._api("GET", "/ns/team_alpha/document/notion_pageroadmap1")
        self.assertEqual(code, 404)


if __name__ == "__main__":
    unittest.main()
