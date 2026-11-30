"""Native Model Context Protocol (MCP) Server for MemSlate (Stdio + Streamable HTTP JSON-RPC 2.0)."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

from memslate import __version__
from memslate.config import MemSlateConfig
from memslate.engine import MemSlateEngine, MemSlateError

SUPPORTED_PROTOCOL_VERSION = "2024-11-05"


class MemSlateMCPServer:
    """Zero-dependency MCP JSON-RPC 2.0 dispatcher supporting tools, prompts, and resources."""

    def __init__(self, engine: MemSlateEngine, default_namespace: str = "default") -> None:
        self.engine = engine
        self.active_namespace = self.engine.validate_namespace(default_namespace)

    # ------------------------------------------------------------------
    # JSON-RPC 2.0 Envelope Handling
    # ------------------------------------------------------------------
    def handle_payload(
        self,
        payload: dict[str, Any] | list[Any],
        namespace_override: str | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        if isinstance(payload, list):
            responses = []
            for item in payload:
                if isinstance(item, dict):
                    res = self._dispatch_single(item, namespace_override=namespace_override)
                    if res is not None:
                        responses.append(res)
            return responses if responses else None
        if isinstance(payload, dict):
            return self._dispatch_single(payload, namespace_override=namespace_override)
        return self._error(None, -32600, "Invalid JSON-RPC request")

    def _dispatch_single(
        self,
        msg: dict[str, Any],
        namespace_override: str | None = None,
    ) -> dict[str, Any] | None:
        req_id = msg.get("id")
        is_notification = "id" not in msg
        method = str(msg.get("method") or "")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if not method:
            return None if is_notification else self._error(req_id, -32600, "Missing 'method'")

        # Notifications (e.g. notifications/initialized) produce no response object
        if is_notification or method.startswith("notifications/"):
            return None

        try:
            result = self._invoke_method(method, params, namespace_override=namespace_override)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except KeyError as exc:
            return self._error(req_id, -32601, f"Method or item not found: {exc}")
        except MemSlateError as exc:
            return self._error(req_id, -32602, exc.message)
        except Exception as exc:
            return self._error(req_id, -32603, str(exc))

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    # ------------------------------------------------------------------
    # MCP Core Methods
    # ------------------------------------------------------------------
    def _invoke_method(
        self,
        method: str,
        params: dict[str, Any],
        namespace_override: str | None = None,
    ) -> dict[str, Any]:
        if method == "initialize":
            client_proto = str(params.get("protocolVersion") or SUPPORTED_PROTOCOL_VERSION)
            return {
                "protocolVersion": client_proto,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "prompts": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                },
                "serverInfo": {
                    "name": "memslate-mcp",
                    "version": __version__,
                },
                "instructions": (
                    "Use get_profile / context at conversation start to load user preferences and active work. "
                    "Use search_memory / recall before answering context-dependent questions, and add_memory / "
                    "memory when the user shares durable preferences, facts, or decisions."
                ),
            }

        if method == "ping":
            return {}

        if method == "tools/list":
            return {"tools": self._tool_definitions()}

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            return self._call_tool(tool_name, args, namespace_override=namespace_override)

        if method == "prompts/list":
            return {
                "prompts": [
                    {
                        "name": "context",
                        "description": "Inject user static preferences and recent dynamic context for the active space.",
                        "arguments": [
                            {
                                "name": "namespace",
                                "description": "Optional namespace/space override",
                                "required": False,
                            }
                        ],
                    }
                ]
            }

        if method == "prompts/get":
            pname = str(params.get("name") or "")
            if pname != "context":
                raise KeyError(pname)
            p_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            ns = self._resolve_ns(p_args, namespace_override)
            prof = self.engine.get_profile(ns)
            formatted = self._format_profile_markdown(ns, prof)
            return {
                "description": f"MemSlate profile context for namespace '{ns}'",
                "messages": [
                    {
                        "role": "user",
                        "content": {"type": "text", "text": formatted},
                    }
                ],
            }

        if method == "resources/list":
            ns_list = self.engine.list_namespaces()["namespaces"]
            ns_names = [x["namespace"] for x in ns_list] or [self.active_namespace]
            resources = []
            for n in ns_names:
                resources.append(
                    {
                        "uri": f"memslate://{n}/profile",
                        "name": f"Profile ({n})",
                        "mimeType": "application/json",
                        "description": f"Maintained user profile and buckets for namespace '{n}'",
                    }
                )
                resources.append(
                    {
                        "uri": f"memslate://{n}/graph",
                        "name": f"Knowledge Graph ({n})",
                        "mimeType": "application/json",
                        "description": f"Entity-relationship graph for namespace '{n}'",
                    }
                )
            return {"resources": resources}

        if method == "resources/read":
            uri = str(params.get("uri") or "")
            if not uri.startswith("memslate://"):
                raise MemSlateError(f"Unsupported resource URI: {uri}", 400)
            body_part = uri[len("memslate://") :]
            parts = [p for p in body_part.split("/") if p]
            if len(parts) != 2:
                raise MemSlateError(f"Invalid MemSlate resource URI: {uri}", 400)
            ns, kind = parts[0], parts[1]
            if kind == "profile":
                data = self.engine.get_profile(ns)
            elif kind == "graph":
                data = self.engine.graph.get_namespace_graph(ns)
            else:
                raise KeyError(uri)
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(data, ensure_ascii=False, indent=2),
                    }
                ]
            }

        raise KeyError(method)

    def _resolve_ns(self, args: dict[str, Any], namespace_override: str | None) -> str:
        raw = args.get("namespace") or args.get("containerTag") or namespace_override or self.active_namespace
        return self.engine.validate_namespace(str(raw))

    # ------------------------------------------------------------------
    # Tool Definitions & Execution
    # ------------------------------------------------------------------
    @staticmethod
    def _tool_definitions() -> list[dict[str, Any]]:
        return [
            {
                "name": "add_memory",
                "description": "Save durable information/facts to MemSlate (or forget when action='forget').",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "Fact, note, or conversation snippet to remember"},
                        "namespace": {"type": "string", "description": "Optional space/namespace override"},
                        "id": {"type": "string", "description": "Optional stable document ID for conversation append"},
                        "action": {"type": "string", "enum": ["save", "forget"], "default": "save"},
                    },
                    "required": ["content"],
                },
            },
            {
                "name": "memory",
                "description": "Alias for add_memory — save or forget user facts and project context.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "namespace": {"type": "string"},
                        "action": {"type": "string", "enum": ["save", "forget"], "default": "save"},
                    },
                    "required": ["content"],
                },
            },
            {
                "name": "search_memory",
                "description": "Hybrid semantic + BM25 recall over stored memories and source chunks.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Natural-language search query"},
                        "namespace": {"type": "string", "description": "Optional space/namespace override"},
                        "searchMode": {"type": "string", "enum": ["hybrid", "memories", "chunks"], "default": "hybrid"},
                        "limit": {"type": "integer", "default": 8},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "recall",
                "description": "Search relevant memories and include a concise user profile summary.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "namespace": {"type": "string"},
                        "limit": {"type": "integer", "default": 8},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "get_profile",
                "description": "Fetch maintained static preferences, recent dynamic activity, and profile buckets.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "namespace": {"type": "string"},
                    },
                },
            },
            {
                "name": "context",
                "description": "Return formatted Markdown user profile context for conversation initialization.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "namespace": {"type": "string"},
                    },
                },
            },
            {
                "name": "forget_memory",
                "description": "Forget outdated memories by exact IDs or semantic query.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "ids": {"type": "array", "items": {"type": "string"}},
                        "query": {"type": "string"},
                        "dryRun": {"type": "boolean", "default": False},
                        "namespace": {"type": "string"},
                    },
                },
            },
            {
                "name": "memory_graph",
                "description": "Inspect the namespace entity-relationship graph or run multi-hop traversal from an entity.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "entity": {"type": "string", "description": "Optional seed entity for multi-hop BFS"},
                        "maxHops": {"type": "integer", "default": 2},
                        "namespace": {"type": "string"},
                    },
                },
            },
            {
                "name": "list_spaces",
                "description": "List all available namespaces/spaces with document and memory counts.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "select_space",
                "description": "Switch the active default namespace/space for subsequent MCP tool calls.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"namespace": {"type": "string"}},
                    "required": ["namespace"],
                },
            },
        ]

    def _call_tool(
        self,
        name: str,
        args: dict[str, Any],
        namespace_override: str | None = None,
    ) -> dict[str, Any]:
        ns = self._resolve_ns(args, namespace_override)

        if name in ("add_memory", "memory"):
            action = str(args.get("action") or "save").lower()
            content = str(args.get("content") or "").strip()
            if action == "forget":
                out = self.engine.forget_memories_semantic(ns, {"query": content, "threshold": 0.25})
                return self._text_result(out)
            doc_payload: dict[str, Any] = {"content": content, "dreaming": "instant"}
            if args.get("id"):
                doc_payload["id"] = str(args["id"])
            res = self.engine.add_document(ns, doc_payload)
            return self._text_result(res)

        if name == "search_memory":
            res = self.engine.search(
                ns,
                {
                    "query": str(args.get("query") or ""),
                    "searchMode": str(args.get("searchMode") or "hybrid"),
                    "limit": int(args.get("limit", 8)),
                    "threshold": float(args.get("threshold", 0.15)),
                    "rewriteQuery": bool(args.get("rewriteQuery", True)),
                    "rerank": str(args.get("rerank") or "order"),
                    "include": {"related": True},
                },
            )
            return self._text_result(res)

        if name == "recall":
            sr = self.engine.search(
                ns,
                {
                    "query": str(args.get("query") or ""),
                    "searchMode": "hybrid",
                    "limit": int(args.get("limit", 8)),
                    "threshold": 0.15,
                    "include": {"related": True},
                },
            )
            prof = self.engine.get_profile(ns)
            return self._text_result({"namespace": ns, "profile": prof, "results": sr["results"]})

        if name == "get_profile":
            return self._text_result(self.engine.get_profile(ns))

        if name == "context":
            prof = self.engine.get_profile(ns)
            return {"content": [{"type": "text", "text": self._format_profile_markdown(ns, prof)}], "isError": False}

        if name == "forget_memory":
            if args.get("ids"):
                res = self.engine.forget_memories_by_ids(ns, list(args["ids"]))
            else:
                res = self.engine.forget_memories_semantic(
                    ns,
                    {
                        "query": str(args.get("query") or ""),
                        "dryRun": bool(args.get("dryRun", False)),
                        "threshold": float(args.get("threshold", 0.25)),
                    },
                )
            return self._text_result(res)

        if name == "memory_graph":
            entity = str(args.get("entity") or "").strip()
            if entity:
                res = self.engine.graph.traverse(ns, entity, max_hops=int(args.get("maxHops", 2)))
            else:
                res = self.engine.graph.get_namespace_graph(ns)
            return self._text_result(res)

        if name == "list_spaces":
            out = self.engine.list_namespaces()
            out["activeSpace"] = self.active_namespace
            return self._text_result(out)

        if name == "select_space":
            target = self.engine.ensure_namespace(str(args.get("namespace") or ""))
            self.active_namespace = target
            return self._text_result({"activeSpace": self.active_namespace})

        return {
            "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
            "isError": True,
        }

    @staticmethod
    def _text_result(data: Any) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
            "isError": False,
        }

    @staticmethod
    def _format_profile_markdown(namespace: str, prof: dict[str, Any]) -> str:
        lines = [f"# MemSlate Context (Space: {namespace})"]
        static_items = prof.get("static") or []
        dynamic_items = prof.get("dynamic") or []
        if static_items:
            lines.append("\n## Stable Facts & Preferences")
            lines.extend(f"- {item['memory']}" for item in static_items)
        if dynamic_items:
            lines.append("\n## Recent Context & Ongoing Work")
            lines.extend(f"- {item['memory']}" for item in dynamic_items)
        if not static_items and not dynamic_items:
            lines.append("\n(No stored memories in this space yet.)")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Stdio Stream Loop (Claude Code / Cursor / Claude Desktop / Codex)
    # ------------------------------------------------------------------
    def serve_stdio(
        self,
        in_stream: io.TextIOBase | None = None,
        out_stream: io.TextIOBase | None = None,
    ) -> None:
        reader = in_stream or sys.stdin
        writer = out_stream or sys.stdout
        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                err = self._error(None, -32700, "Parse error")
                writer.write(json.dumps(err, ensure_ascii=False) + "\n")
                writer.flush()
                continue

            resp = self.handle_payload(msg)
            if resp is not None:
                writer.write(json.dumps(resp, ensure_ascii=False) + "\n")
                writer.flush()


def main(argv: list[str] | None = None) -> int:
    cfg = MemSlateConfig.from_env()
    parser = argparse.ArgumentParser(
        prog="memslate-mcp",
        description="MemSlate Native MCP Server (stdio JSON-RPC 2.0)",
    )
    parser.add_argument("--db", default=str(cfg.resolved_db_path()), help="Path to SQLite database file")
    parser.add_argument("--namespace", default="default", help="Initial active namespace/space")
    args = parser.parse_args(argv)

    cfg.db_path = Path(args.db)
    engine = MemSlateEngine(cfg)
    mcp = MemSlateMCPServer(engine, default_namespace=args.namespace)
    try:
        mcp.serve_stdio()
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
