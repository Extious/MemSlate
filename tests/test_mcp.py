"""Tests for MemSlate native Model Context Protocol (MCP) stdio and HTTP servers."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from memslate.config import MemSlateConfig
from memslate.engine import MemSlateEngine
from memslate.mcp_server import MemSlateMCPServer
from memslate.server import MemSlateRouter


class NativeMCPTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = MemSlateConfig(db_path=Path(self.tmpdir.name) / "mcp_test.db")
        self.engine = MemSlateEngine(self.cfg)
        self.router = MemSlateRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()
        self.tmpdir.cleanup()

    def _mcp_http(self, path: str, payload: dict | list) -> tuple[int, dict | list]:
        raw = json.dumps(payload).encode("utf-8")
        return self.router.dispatch("POST", path, {"Content-Type": "application/json"}, raw)

    def test_http_mcp_lifecycle_tools_prompts_and_resources(self) -> None:
        # 1. initialize
        code, init_resp = self._mcp_http(
            "/mcp",
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "memslate-mcp")

        # 2. notification returns 202
        n_code, _ = self._mcp_http("/mcp", {"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertEqual(n_code, 202)

        # 3. tools/list
        _, tools_resp = self._mcp_http("/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertTrue({"add_memory", "search_memory", "recall", "context", "memory_graph"}.issubset(tool_names))

        # 4. tools/call add_memory & search_memory on namespace-scoped /ns/{ns}/mcp
        _, save_resp = self._mcp_http(
            "/ns/cursor_space/mcp",
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "add_memory",
                    "arguments": {"content": "Bob works at Globex Corp. I prefer uv for Python packaging."},
                },
            },
        )
        self.assertFalse(save_resp["result"]["isError"])

        _, recall_resp = self._mcp_http(
            "/ns/cursor_space/mcp",
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "recall", "arguments": {"query": "Python packaging"}},
            },
        )
        recall_data = json.loads(recall_resp["result"]["content"][0]["text"])
        self.assertGreaterEqual(len(recall_data["results"]), 1)

        # 5. prompts/get ('context') & resources/read ('memslate://cursor_space/graph')
        _, prompt_resp = self._mcp_http(
            "/ns/cursor_space/mcp",
            {"jsonrpc": "2.0", "id": 5, "method": "prompts/get", "params": {"name": "context"}},
        )
        prompt_text = prompt_resp["result"]["messages"][0]["content"]["text"]
        self.assertIn("uv", prompt_text)

        _, res_read = self._mcp_http(
            "/mcp",
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "resources/read",
                "params": {"uri": "memslate://cursor_space/graph"},
            },
        )
        graph_json = json.loads(res_read["result"]["contents"][0]["text"])
        self.assertGreaterEqual(graph_json["stats"]["entityCount"], 2)

    def test_stdio_stream_server(self) -> None:
        mcp = MemSlateMCPServer(self.engine, default_namespace="stdio_user")
        requests = [
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "memory", "arguments": {"content": "I love SQLite FTS5."}},
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "tools/call",
                    "params": {"name": "context", "arguments": {}},
                }
            ),
        ]
        in_buf = io.StringIO("\n".join(requests) + "\n")
        out_buf = io.StringIO()
        mcp.serve_stdio(in_stream=in_buf, out_stream=out_buf)

        lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["id"], 10)
        self.assertIn("SQLite FTS5", lines[2]["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
