"""Native Model Context Protocol (MCP) Server: Stdio + Streamable HTTP Sessions + SSE."""

from __future__ import annotations

import argparse
import io
import json
import queue
import secrets
import sys
import threading
from pathlib import Path
from typing import Any

from memslate.config import MemSlateConfig

SUPPORTED_PROTOCOL_VERSION = "2025-03-26"


class MCPSessionState:
    """Tracks per-session active namespace and SSE outbound event queue for MCP Streamable HTTP/SSE."""

    def __init__(self, session_id: str, namespace: str) -> None:
        self.session_id = session_id
        self.active_namespace = namespace
        self.events: "queue.Queue[str | None]" = queue.Queue()


class MemSlateMCPServer:
    """Production MCP JSON-RPC 2.0 server supporting stdio, Streamable HTTP sessions, and SSE."""

    def __init__(self, engine: Any, default_namespace: str = "default") -> None:
        self.engine = engine
        self.active_namespace = self.engine.validate_namespace(default_namespace)
        self._sessions: dict[str, MCPSessionState] = {}
        self._session_lock = threading.Lock()

    def create_or_get_session(
        self,
        session_id: str | None = None,
        namespace: str | None = None,
    ) -> MCPSessionState:
        ns = self.engine.validate_namespace(namespace or self.active_namespace)
        with self._session_lock:
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]
            sid = session_id or f"mcp_{secrets.token_urlsafe(16)}"
            sess = MCPSessionState(sid, ns)
            self._sessions[sid] = sess
            return sess

    def close_session(self, session_id: str) -> bool:
        with self._session_lock:
            sess = self._sessions.pop(session_id, None)
        if sess is not None:
            sess.events.put(None)
            return True
        return False

    def handle_payload(
        self,
        payload: dict[str, Any] | list[Any],
        namespace_override: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        sess = self._sessions.get(session_id) if session_id else None
        if isinstance(payload, list):
            responses = []
            for item in payload:
                if isinstance(item, dict):
                    res = self._dispatch_single(item, namespace_override=namespace_override, session=sess)
                    if res is not None:
                        responses.append(res)
            out = responses if responses else None
        elif isinstance(payload, dict):
            out = self._dispatch_single(payload, namespace_override=namespace_override, session=sess)
        else:
            out = self._error(None, -32600, "Invalid JSON-RPC request")

        if sess is not None and out is not None:
            sess.events.put(json.dumps(out, ensure_ascii=False))
        return out

    def _dispatch_single(
        self,
        msg: dict[str, Any],
        namespace_override: str | None = None,
        session: MCPSessionState | None = None,
    ) -> dict[str, Any] | None:
        from memslate.engine import MemSlateError

        req_id = msg.get("id")
        is_notification = "id" not in msg
        method = str(msg.get("method") or "")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if not method:
            return None if is_notification else self._error(req_id, -32600, "Missing 'method'")

        if is_notification or method.startswith("notifications/"):
            return None

        try:
            result = self._invoke_method(method, params, namespace_override=namespace_override, session=session)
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

    def _invoke_method(
        self,
        method: str,
        params: dict[str, Any],
        namespace_override: str | None = None,
        session: MCPSessionState | None = None,
    ) -> dict[str, Any]:
        from memslate import __version__
        from memslate.engine import MemSlateError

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
            return self._call_tool(tool_name, args, namespace_override=namespace_override, session=session)

        if method == "prompts/list":
            return {
                "prompts": [
                    {
                        "name": "context",
                        "description": "Inject user static preferences and recent dynamic context for the active space.",
                        "arguments": [
                            {"name": "namespace", "description": "Optional namespace/space override", "required": False}
                        ],
                    }
                ]
            }

        if method == "prompts/get":
            pname = str(params.get("name") or "")
            if pname != "context":
                raise KeyError(pname)
            p_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            ns = self._resolve_ns(p_args, namespace_override, session)
            prof = self.engine.get_profile(ns)
            return {
                "description": f"MemSlate profile context for namespace '{ns}'",
                "messages": [{"role": "user", "content": {"type": "text", "text": self._format_profile_markdown(ns, prof)}}],
            }

        if method == "resources/list":
            ns_list = self.engine.list_namespaces()["namespaces"]
            default_ns = session.active_namespace if session else self.active_namespace
            ns_names = [x["namespace"] for x in ns_list] or [default_ns]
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
            parts = [p for p in uri[len("memslate://") :].split("/") if p]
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

    def _resolve_ns(
        self,
        args: dict[str, Any],
        namespace_override: str | None,
        session: MCPSessionState | None = None,
    ) -> str:
        fallback = session.active_namespace if session else self.active_namespace
        raw = args.get("namespace") or args.get("containerTag") or namespace_override or fallback
        return self.engine.validate_namespace(str(raw))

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
                "description": "Hybrid RRF (sqlite-vec ANN + FTS5 BM25) recall over stored memories and source chunks.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "namespace": {"type": "string"},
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
                "inputSchema": {"type": "object", "properties": {"namespace": {"type": "string"}}},
            },
            {
                "name": "context",
                "description": "Return formatted Markdown user profile context for conversation initialization.",
                "inputSchema": {"type": "object", "properties": {"namespace": {"type": "string"}}},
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
                "description": "Inspect the namespace entity-relationship graph or run alias-resolved multi-hop BFS.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "entity": {"type": "string"},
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
        session: MCPSessionState | None = None,
    ) -> dict[str, Any]:
        ns = self._resolve_ns(args, namespace_override, session)

        if name in ("add_memory", "memory"):
            action = str(args.get("action") or "save").lower()
            content = str(args.get("content") or "").strip()
            if action == "forget":
                return self._text_result(self.engine.forget_memories_semantic(ns, {"query": content, "threshold": 0.25}))
            doc_payload: dict[str, Any] = {"content": content, "dreaming": "instant"}
            if args.get("id"):
                doc_payload["id"] = str(args["id"])
            return self._text_result(self.engine.add_document(ns, doc_payload))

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
            res = (
                self.engine.graph.traverse(ns, entity, max_hops=int(args.get("maxHops", 2)))
                if entity
                else self.engine.graph.get_namespace_graph(ns)
            )
            return self._text_result(res)

        if name == "list_spaces":
            out = self.engine.list_namespaces()
            out["activeSpace"] = session.active_namespace if session else self.active_namespace
            return self._text_result(out)

        if name == "select_space":
            target = self.engine.ensure_namespace(str(args.get("namespace") or ""))
            if session is not None:
                session.active_namespace = target
            else:
                self.active_namespace = target
            return self._text_result({"activeSpace": target})

        return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}

    @staticmethod
    def _text_result(data: Any) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}], "isError": False}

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


def _serve_remote_http_bridge(
    endpoint_url: str,
    api_key: str = "",
    in_stream: io.TextIOBase | None = None,
    out_stream: io.TextIOBase | None = None,
) -> int:
    import urllib.request

    reader = in_stream or sys.stdin
    writer = out_stream or sys.stdout
    session_id: str | None = None

    for raw_line in reader:
        line = raw_line.strip()
        if not line:
            continue
        hdrs = {"Content-Type": "application/json"}
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        if session_id:
            hdrs["Mcp-Session-Id"] = session_id

        req = urllib.request.Request(endpoint_url, data=line.encode("utf-8"), headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
                if sid:
                    session_id = sid
                if resp.status == 202:
                    continue
                body_text = resp.read().decode("utf-8", errors="replace").strip()
                if body_text:
                    writer.write(body_text + "\n")
                    writer.flush()
        except Exception as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": str(exc)}}
            writer.write(json.dumps(err, ensure_ascii=False) + "\n")
            writer.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    from memslate.engine import MemSlateEngine

    cfg = MemSlateConfig.from_env()
    parser = argparse.ArgumentParser(prog="memslate-mcp", description="MemSlate Native MCP Server (stdio / HTTP bridge)")
    parser.add_argument("--db", default=str(cfg.resolved_db_path()), help="Path to SQLite database file")
    parser.add_argument("--namespace", default="default", help="Initial active namespace/space")
    parser.add_argument(
        "--url",
        default="",
        help="Optional running MemSlate container base URL (e.g. https://memory.example.com) to bridge over HTTP",
    )
    parser.add_argument("--api-key", default=cfg.api_key, help="Optional API key when bridging via --url")
    args = parser.parse_args(argv)

    if args.url.strip():
        base = args.url.strip().rstrip("/")
        mcp_url = base if base.endswith("/mcp") else f"{base}/ns/{args.namespace}/mcp"
        return _serve_remote_http_bridge(mcp_url, api_key=args.api_key)

    cfg.db_path = Path(args.db)
    # Disable duplicate background job worker when attached via `docker exec -i memslate memslate-mcp`
    cfg.enable_worker = False
    engine = MemSlateEngine(cfg)
    mcp = MemSlateMCPServer(engine, default_namespace=args.namespace)
    try:
        mcp.serve_stdio()
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
