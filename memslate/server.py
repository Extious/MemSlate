"""Production HTTP router & multi-threaded fallback server supporting v5, MCP, Notion, PDF/AST & Memory Router."""

from __future__ import annotations

import email
import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from memslate import __version__
from memslate.config import MemSlateConfig
from memslate.engine import MemSlateEngine, MemSlateError
from memslate.ingestion import extract_file_payload


def _parse_multipart(content_type: str, raw_body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, str, bytes]]]:
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = email.message_from_bytes(header_bytes + raw_body)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, str, bytes]] = {}
    if not msg.is_multipart():
        return fields, files

    for part in msg.iter_parts() if hasattr(msg, "iter_parts") else msg.get_payload():
        disp = part.get("Content-Disposition", "")
        if "form-data" not in disp:
            continue
        name = part.get_param("name", header="content-disposition")
        filename = part.get_param("filename", header="content-disposition")
        payload = part.get_payload(decode=True) or b""
        if not name:
            continue
        if filename is not None:
            ctype = part.get_content_type() or "application/octet-stream"
            files[str(name)] = (str(filename), ctype, payload)
        else:
            fields[str(name)] = payload.decode("utf-8", errors="replace")
    return fields, files


class MemSlateRouter:
    """Framework-agnostic router shared by FastAPI ASGI server and ThreadingHTTPServer."""

    def __init__(self, engine: MemSlateEngine) -> None:
        self.engine = engine

    def dispatch(
        self,
        method: str,
        raw_path: str,
        headers: dict[str, str],
        raw_body: bytes,
    ) -> tuple[int, dict[str, Any]]:
        status, payload, _ = self.dispatch_with_headers(method, raw_path, headers, raw_body)
        return status, payload

    def dispatch_with_headers(
        self,
        method: str,
        raw_path: str,
        headers: dict[str, str],
        raw_body: bytes,
    ) -> tuple[int, Any, dict[str, str]]:
        parsed = urllib.parse.urlsplit(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query_params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        segments = [urllib.parse.unquote(s) for s in path.strip("/").split("/") if s]

        if method.upper() == "GET" and path == "/health":
            return (
                200,
                {
                    "status": "ok",
                    "engine": "memslate",
                    "version": __version__,
                    "fts5": self.engine.store.has_fts5,
                    "vectorBackend": self.engine.store.vec_index.backend,
                    "embeddingProvider": self.engine.embedder.provider,
                    "embeddingDimensions": self.engine.embedder.dimensions,
                },
                {},
            )

        # Public OAuth callback & Notion HMAC-signed webhook ingress
        if method.upper() == "GET" and segments == ["oauth", "notion", "callback"]:
            try:
                code = query_params.get("code", [""])[0]
                state = query_params.get("state", [""])[0]
                return 200, self.engine.connectors.complete_oauth_callback(code, state), {}
            except MemSlateError as exc:
                return exc.status_code, {"error": exc.message, "code": exc.code}, {}

        if method.upper() == "POST":
            if len(segments) == 3 and segments[:2] == ["webhooks", "notion"]:
                try:
                    async_q = query_params.get("async", ["false"])[0].lower() == "true"
                    st, body = self.engine.connectors.handle_notion_webhook(
                        segments[2], headers, raw_body, async_enqueue=async_q
                    )
                    return st, body, {}
                except MemSlateError as exc:
                    return exc.status_code, {"error": exc.message, "code": exc.code}, {}
                except json.JSONDecodeError:
                    return 400, {"error": "Invalid JSON webhook body", "code": "invalid_json"}, {}

            if len(segments) == 5 and segments[0] == "ns" and segments[2] == "connectors" and segments[4] == "webhook":
                try:
                    async_q = query_params.get("async", ["false"])[0].lower() == "true"
                    st, body = self.engine.connectors.handle_notion_webhook(
                        segments[3], headers, raw_body, namespace=segments[1], async_enqueue=async_q
                    )
                    return st, body, {}
                except MemSlateError as exc:
                    return exc.status_code, {"error": exc.message, "code": exc.code}, {}
                except json.JSONDecodeError:
                    return 400, {"error": "Invalid JSON webhook body", "code": "invalid_json"}, {}

        # Optional Bearer / X-Supermemory-Api-Key / X-Memslate-Api-Key auth check
        expected_key = self.engine.config.api_key
        if expected_key:
            auth_header = headers.get("authorization") or headers.get("Authorization") or ""
            x_key = headers.get("x-supermemory-api-key") or headers.get("x-memslate-api-key") or ""
            token = x_key.strip() or (auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else "")
            if token != expected_key:
                return 401, {"error": "Unauthorized", "code": "unauthorized"}, {}

        try:
            return self._route(method.upper(), path, segments, parsed.query, query_params, headers, raw_body)
        except MemSlateError as exc:
            return exc.status_code, {"error": exc.message, "code": exc.code}, {}
        except json.JSONDecodeError:
            return 400, {"error": "Invalid JSON request body", "code": "invalid_json"}, {}

    def _json_body(self, raw_body: bytes) -> dict[str, Any]:
        if not raw_body or not raw_body.strip():
            return {}
        data = json.loads(raw_body.decode("utf-8"))
        if not isinstance(data, dict):
            raise MemSlateError("Request body must be a JSON object", status_code=400)
        return data

    def _route(
        self,
        method: str,
        path: str,
        segments: list[str],
        raw_query: str,
        query_params: dict[str, list[str]],
        headers: dict[str, str],
        raw_body: bytes,
    ) -> tuple[int, Any, dict[str, str]]:
        # --------------------------------------------------------------
        # Native MCP Streamable HTTP JSON-RPC 2.0 + Session Management
        # --------------------------------------------------------------
        if segments == ["mcp"] or (len(segments) == 3 and segments[0] == "ns" and segments[2] == "mcp"):
            ns_override = segments[1] if len(segments) == 3 else None
            req_sid = headers.get("mcp-session-id") or headers.get("Mcp-Session-Id")
            if method == "DELETE" and req_sid:
                closed = self.engine.mcp.close_session(req_sid)
                return (200 if closed else 404), {"closed": closed}, {}
            if method == "POST":
                sess = self.engine.mcp.create_or_get_session(req_sid, namespace=ns_override)
                rpc_payload = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
                rpc_resp = self.engine.mcp.handle_payload(
                    rpc_payload, namespace_override=ns_override, session_id=sess.session_id
                )
                resp_hdrs = {"Mcp-Session-Id": sess.session_id}
                if rpc_resp is None:
                    return 202, {"acknowledged": True}, resp_hdrs
                return 200, rpc_resp, resp_hdrs

        # --------------------------------------------------------------
        # Transparent OpenAI-Compatible Memory Router (/router/{ns}/v1/chat/completions)
        # --------------------------------------------------------------
        if len(segments) == 4 and segments[0] == "router" and segments[2:] == ["v1", "chat"] or (
            len(segments) == 5 and segments[0] == "router" and segments[2:] == ["v1", "chat", "completions"]
        ):
            if method == "POST":
                ns = segments[1]
                conv_id = headers.get("x-sm-conversation-id") or headers.get("X-Sm-Conversation-Id")
                async_mem = headers.get("x-memslate-async", "").lower() in ("1", "true")
                out = self.engine.router_proxy.chat_completions(
                    ns,
                    self._json_body(raw_body),
                    headers,
                    conversation_id=conv_id,
                    async_memorize=async_mem,
                )
                return 200, out, {}

        # --------------------------------------------------------------
        # Global v5 Routes
        # --------------------------------------------------------------
        if segments in (["namespaces"], ["ns"]) and method == "GET":
            return 200, self.engine.list_namespaces(), {}

        if segments == ["connectors"] and method == "GET":
            return 200, self.engine.connectors.list_connectors(), {}

        if segments == ["jobs"] and method == "GET":
            return 200, {"jobs": self.engine.jobs.stats()}, {}

        if segments in (["organization", "settings"], ["v3", "settings"]):
            if method == "GET":
                return 200, self.engine.get_org_settings(), {}
            if method == "PATCH":
                return 200, self.engine.update_org_settings(self._json_body(raw_body)), {}

        # --------------------------------------------------------------
        # Namespace-Scoped v5 Routes (/ns/{namespace}/*)
        # --------------------------------------------------------------
        if len(segments) >= 2 and segments[0] == "ns":
            ns = segments[1]
            tail = segments[2:]

            if tail in ([], ["settings"]):
                if method == "GET":
                    return 200, self.engine.get_namespace_settings(ns), {}
                if method == "PATCH":
                    return 200, self.engine.update_namespace_settings(ns, self._json_body(raw_body)), {}
                if method == "DELETE" and tail == []:
                    body = self._json_body(raw_body)
                    return 200, self.engine.delete_namespace(ns, move_to=body.get("moveTo")), {}

            if tail == ["jobs"] and method == "GET":
                return 200, {"namespace": ns, "jobs": self.engine.jobs.stats(ns)}, {}

            if tail == ["connectors"]:
                if method == "POST":
                    return 200, self.engine.connectors.create_connector(ns, self._json_body(raw_body)), {}
                if method == "GET":
                    return 200, self.engine.connectors.list_connectors(ns), {}

            if len(tail) == 2 and tail[0] == "connectors":
                conn_id = tail[1]
                if method == "GET":
                    inc_raw = query_params.get("include", [])
                    includes = [p.strip() for item in inc_raw for p in item.split(",") if p.strip()]
                    return 200, self.engine.connectors.get_connector(ns, conn_id, include=includes), {}
                if method == "PATCH":
                    return 200, self.engine.connectors.update_connector(ns, conn_id, self._json_body(raw_body)), {}
                if method == "DELETE":
                    body = self._json_body(raw_body)
                    del_docs = bool(body.get("deleteDocuments", True))
                    return 200, self.engine.connectors.delete_connector(ns, conn_id, delete_documents=del_docs), {}

            if len(tail) == 3 and tail[0] == "connectors" and tail[2] == "sync" and method == "POST":
                body = self._json_body(raw_body)
                return (
                    200,
                    self.engine.connectors.sync_connector(
                        ns,
                        tail[1],
                        trigger_type="manual",
                        target_page_ids=body.get("pageIds"),
                        force_full=bool(body.get("forceFull", False)),
                    ),
                    {},
                )

            if tail == ["document"]:
                if method == "POST":
                    if raw_query:
                        raise MemSlateError("Ingest routes do not accept query parameters", status_code=400)
                    return 200, self.engine.add_document(ns, self._json_body(raw_body)), {}
                if method == "DELETE":
                    body = self._json_body(raw_body)
                    return (
                        200,
                        self.engine.delete_documents(ns, ids=body.get("ids", []), force=bool(body.get("force", True))),
                        {},
                    )

            if tail == ["document", "batch"] and method == "POST":
                if raw_query:
                    raise MemSlateError("Ingest routes do not accept query parameters", status_code=400)
                return 200, self.engine.batch_add_documents(ns, self._json_body(raw_body)), {}

            if tail == ["document", "file"] and method == "POST":
                if raw_query:
                    raise MemSlateError("Ingest routes do not accept query parameters", status_code=400)
                ctype = headers.get("content-type") or headers.get("Content-Type") or ""
                fields, files = _parse_multipart(ctype, raw_body)
                if "file" not in files:
                    raise MemSlateError("Multipart field 'file' is required", status_code=400)
                fname, mime, fbytes = files["file"]
                effective_mime = fields.get("mimeType") or mime
                extracted_text, auto_meta = extract_file_payload(fbytes, file_name=fname, mime_type=effective_mime)
                user_meta = json.loads(fields["metadata"]) if fields.get("metadata") else {}
                merged_meta = {**auto_meta, **user_meta}

                doc_payload: dict[str, Any] = {
                    "content": extracted_text,
                    "fileName": fname,
                    "mimeType": effective_mime,
                    "supportingContext": fields.get("supportingContext"),
                    "date": fields.get("date"),
                    "group": fields.get("group"),
                    "taskType": fields.get("taskType", "memory"),
                    "dreaming": fields.get("dreaming", "dynamic"),
                    "metadata": merged_meta,
                }
                if fields.get("id"):
                    doc_payload["id"] = fields["id"]
                return 200, self.engine.add_document(ns, doc_payload), {}

            if len(tail) == 2 and tail[0] == "document":
                doc_id = tail[1]
                if method == "GET":
                    inc_raw = query_params.get("include", [])
                    includes = [p.strip() for item in inc_raw for p in item.split(",") if p.strip()]
                    return 200, self.engine.get_document(ns, doc_id, include=includes), {}
                if method == "PATCH":
                    return 200, self.engine.update_document(ns, doc_id, self._json_body(raw_body)), {}
                if method == "DELETE":
                    return 200, self.engine.delete_documents(ns, [doc_id], force=True), {}

            if len(tail) == 2 and tail[0] == "memories" and tail[1] != "semantic" and method == "GET":
                return 200, self.engine.get_memory(ns, tail[1]), {}

            if tail == ["memories"] and method == "DELETE":
                body = self._json_body(raw_body)
                return 200, self.engine.forget_memories_by_ids(ns, body.get("ids", [])), {}

            if tail == ["memories", "semantic"] and method == "DELETE":
                return 200, self.engine.forget_memories_semantic(ns, self._json_body(raw_body)), {}

            if len(tail) == 2 and tail[0] == "list" and method == "POST":
                page = int(query_params.get("page", ["1"])[0])
                limit = int(query_params.get("limit", ["50"])[0])
                sort = query_params.get("sort", ["createdAt"])[0]
                order = query_params.get("order", ["desc"])[0]
                return (
                    200,
                    self.engine.list_resources(
                        ns, tail[1], page=page, limit=limit, sort=sort, order=order, body=self._json_body(raw_body)
                    ),
                    {},
                )

            if tail == ["search"] and method == "POST":
                if raw_query:
                    raise MemSlateError("v5 search accepts options in JSON body only", status_code=400)
                return 200, self.engine.search(ns, self._json_body(raw_body)), {}

            if tail == ["profile"] and method == "POST":
                return 200, self.engine.get_profile(ns, self._json_body(raw_body)), {}

            if tail == ["graph"] and method == "GET":
                inc_sup = query_params.get("includeSuperseded", ["false"])[0].lower() == "true"
                return 200, self.engine.graph.get_namespace_graph(ns, include_superseded=inc_sup), {}

            if tail == ["graph", "traverse"] and method == "POST":
                body = self._json_body(raw_body)
                entity = str(body.get("entity") or "").strip()
                if not entity:
                    raise MemSlateError("'entity' is required for graph traversal", status_code=400)
                return (
                    200,
                    self.engine.graph.traverse(
                        ns,
                        seed_entity=entity,
                        max_hops=int(body.get("maxHops", 2)),
                        include_superseded=bool(body.get("includeSuperseded", False)),
                    ),
                    {},
                )

            if tail == ["dream"] and method == "POST":
                body = self._json_body(raw_body)
                return (
                    200,
                    self.engine.graph.consolidate_namespace(
                        ns,
                        min_cluster_size=int(body.get("minClusterSize", 2)),
                        similarity_threshold=float(body.get("similarityThreshold", 0.30)),
                    ),
                    {},
                )

            if tail == ["profile", "buckets"]:
                if method == "GET":
                    return 200, self.engine.get_profile_buckets(ns), {}
                if method == "PUT":
                    body = self._json_body(raw_body)
                    return 200, self.engine.put_profile_buckets(ns, body.get("buckets", {})), {}
                if method == "DELETE":
                    body = self._json_body(raw_body)
                    return 200, self.engine.delete_profile_buckets(ns, body.get("buckets", [])), {}

        # --------------------------------------------------------------
        # Legacy v3 / v4 Compatibility Routes
        # --------------------------------------------------------------
        if segments == ["v3", "documents"] and method == "POST":
            body = self._json_body(raw_body)
            ns = str(body.get("containerTag") or "default")
            res = self.engine.add_document(ns, body)
            return 200, {"id": res["id"], "status": "processed", "message": "Document added successfully"}, {}

        if segments == ["v3", "documents", "batch"] and method == "POST":
            body = self._json_body(raw_body)
            ns = str(body.get("containerTag") or "default")
            return 200, self.engine.batch_add_documents(ns, body), {}

        if segments == ["v3", "documents", "list"] and method == "POST":
            body = self._json_body(raw_body)
            ns = str(body.get("containerTag") or "default")
            return (
                200,
                self.engine.list_resources(
                    ns,
                    "documents",
                    page=int(body.get("page", 1)),
                    limit=int(body.get("limit", 50)),
                    body={"include": {"content": True}},
                ),
                {},
            )

        if segments == ["v3", "documents", "bulk"] and method == "DELETE":
            body = self._json_body(raw_body)
            ns = str(body.get("containerTag") or "default")
            return 200, self.engine.delete_documents(ns, body.get("ids", []), force=True), {}

        if len(segments) == 3 and segments[:2] == ["v3", "documents"]:
            doc_id = segments[2]
            ns = query_params.get("containerTag", ["default"])[0]
            if method == "GET":
                return 200, self.engine.get_document(ns, doc_id, include=["chunks", "memories"]), {}
            if method == "PATCH":
                body = self._json_body(raw_body)
                ns = str(body.get("containerTag") or ns)
                return 200, self.engine.update_document(ns, doc_id, body), {}
            if method == "DELETE":
                return 200, self.engine.delete_documents(ns, [doc_id], force=True), {}

        if segments in (["v3", "search"], ["v4", "search"]) and method == "POST":
            body = self._json_body(raw_body)
            ns = str(body.get("containerTag") or "default")
            q = str(body.get("q") or body.get("query") or "")
            mode = (
                "memories"
                if segments[0] == "v4" and "searchMode" not in body
                else str(body.get("searchMode") or "chunks")
            )
            if mode == "documents":
                mode = "chunks"
            res = self.engine.search(
                ns,
                {
                    "query": q,
                    "searchMode": mode,
                    "limit": int(body.get("limit", 10)),
                    "threshold": float(body.get("minScore", body.get("threshold", 0.3))),
                },
            )
            mapped = [
                {
                    "id": item["id"],
                    "content": item.get("chunk") or item.get("memory") or "",
                    "score": item["score"],
                    "containerTag": ns,
                    "metadata": item["metadata"],
                    "createdAt": item["createdAt"],
                }
                for item in res["results"]
            ]
            return 200, {"results": mapped, "count": len(mapped)}, {}

        if segments == ["v4", "profile"] and method == "POST":
            body = self._json_body(raw_body)
            ns = str(body.get("containerTag") or "default")
            prof = self.engine.get_profile(ns)
            out: dict[str, Any] = {
                "profile": {
                    "static": [e["memory"] for e in prof["static"]],
                    "dynamic": [e["memory"] for e in prof["dynamic"]],
                }
            }
            if body.get("q"):
                sr = self.engine.search(ns, {"query": str(body["q"]), "searchMode": "hybrid"})
                out["searchResults"] = sr["results"]
            return 200, out, {}

        if segments == ["v4", "memories"] and method == "DELETE":
            body = self._json_body(raw_body)
            ns = str(body.get("containerTag") or "default")
            return 200, self.engine.forget_memories_by_ids(ns, body.get("ids", [])), {}

        return 404, {"error": f"Route {method} {path} not found", "code": "not_found"}, {}


def create_http_server(
    config: MemSlateConfig | None = None,
    engine: MemSlateEngine | None = None,
) -> ThreadingHTTPServer:
    cfg = config or (engine.config if engine else MemSlateConfig.from_env())
    eng = engine or MemSlateEngine(cfg)
    router = MemSlateRouter(eng)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _handle(self) -> None:
            if self.command == "OPTIONS":
                self.send_response(204)
                self._send_cors()
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            hdrs = {k: v for k, v in self.headers.items()}
            status, payload, extra_hdrs = router.dispatch_with_headers(self.command, self.path, hdrs, raw_body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")

            self.send_response(status)
            self._send_cors()
            for hk, hv in extra_hdrs.items():
                self.send_header(hk, hv)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Authorization, Content-Type, Mcp-Session-Id, X-Supermemory-Api-Key, X-Memslate-Api-Key, X-Notion-Signature, X-Upstream-Api-Key",
            )

        def do_GET(self) -> None:  # noqa: N802
            self._handle()

        def do_POST(self) -> None:  # noqa: N802
            self._handle()

        def do_PUT(self) -> None:  # noqa: N802
            self._handle()

        def do_PATCH(self) -> None:  # noqa: N802
            self._handle()

        def do_DELETE(self) -> None:  # noqa: N802
            self._handle()

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._handle()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    server.engine = eng  # type: ignore[attr-defined]
    return server
