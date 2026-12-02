"""Industrial Notion connector: OAuth 2.0 flow, Database pagination, 429 backoff, watermarking & signed webhooks."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import random
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from memslate.engine import MemSlateEngine

try:
    import httpx

    HAS_HTTPX = True
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]
    HAS_HTTPX = False

NOTION_API_VERSION = "2022-06-28"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def verify_notion_signature(raw_body: bytes, signature_header: str | None, verification_token: str) -> bool:
    """Verify Notion's `X-Notion-Signature: sha256=<hex>` HMAC-SHA256 signature over raw bytes."""
    if not signature_header or not verification_token:
        return False
    sig = signature_header.strip()
    if sig.startswith("sha256="):
        sig = sig[7:]
    expected = hmac.new(
        verification_token.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected.lower(), sig.lower())


def extract_rich_text(rich_text_list: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in rich_text_list or []:
        text = item.get("plain_text")
        if text is None and isinstance(item.get("text"), dict):
            text = item["text"].get("content", "")
        if not text:
            continue
        annotations = item.get("annotations") or {}
        href = item.get("href")
        if annotations.get("code"):
            text = f"`{text}`"
        if annotations.get("bold"):
            text = f"**{text}**"
        if href:
            text = f"[{text}]({href})"
        parts.append(text)
    return "".join(parts)


def extract_page_title(page_obj: dict[str, Any]) -> str:
    if isinstance(page_obj.get("title"), list):
        db_title = extract_rich_text(page_obj["title"]).strip()
        if db_title:
            return db_title

    props = page_obj.get("properties") or {}
    for prop in props.values():
        if isinstance(prop, dict) and prop.get("type") == "title":
            title_val = extract_rich_text(prop.get("title") or []).strip()
            if title_val:
                return title_val
    return f"Notion Page {page_obj.get('id', '')}"


def format_page_properties(page_obj: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    props = page_obj.get("properties") or {}
    for name, prop in props.items():
        if not isinstance(prop, dict):
            continue
        ptype = prop.get("type")
        if ptype == "title":
            continue
        val_str = ""
        if ptype == "rich_text":
            val_str = extract_rich_text(prop.get("rich_text") or [])
        elif ptype == "select" and isinstance(prop.get("select"), dict):
            val_str = str(prop["select"].get("name") or "")
        elif ptype == "multi_select" and isinstance(prop.get("multi_select"), list):
            val_str = ", ".join(str(opt.get("name", "")) for opt in prop["multi_select"] if opt.get("name"))
        elif ptype == "status" and isinstance(prop.get("status"), dict):
            val_str = str(prop["status"].get("name") or "")
        elif ptype in ("number", "url", "email", "phone_number"):
            raw = prop.get(ptype)
            val_str = "" if raw is None else str(raw)
        elif ptype == "checkbox":
            val_str = "true" if prop.get("checkbox") else "false"
        elif ptype == "date" and isinstance(prop.get("date"), dict):
            start = prop["date"].get("start") or ""
            end = prop["date"].get("end")
            val_str = f"{start} -> {end}" if end else start
        elif ptype == "people" and isinstance(prop.get("people"), list):
            val_str = ", ".join(str(p.get("name") or p.get("id", "")) for p in prop["people"])
        if val_str.strip():
            lines.append(f"- {name}: {val_str.strip()}")
    return lines


def render_block_to_markdown(block: dict[str, Any], indent: int = 0) -> str:
    btype = str(block.get("type") or "")
    data = block.get(btype) if isinstance(block.get(btype), dict) else {}
    prefix = "  " * indent
    line = ""

    if btype == "paragraph":
        line = extract_rich_text(data.get("rich_text") or [])
    elif btype in ("heading_1", "heading_2", "heading_3"):
        hashes = "#" * int(btype[-1])
        line = f"{hashes} {extract_rich_text(data.get('rich_text') or [])}".strip()
    elif btype == "bulleted_list_item":
        line = f"{prefix}- {extract_rich_text(data.get('rich_text') or [])}"
    elif btype == "numbered_list_item":
        line = f"{prefix}1. {extract_rich_text(data.get('rich_text') or [])}"
    elif btype == "to_do":
        mark = "x" if data.get("checked") else " "
        line = f"{prefix}- [{mark}] {extract_rich_text(data.get('rich_text') or [])}"
    elif btype in ("quote", "callout"):
        line = f"{prefix}> {extract_rich_text(data.get('rich_text') or [])}"
    elif btype == "toggle":
        line = f"{prefix}- {extract_rich_text(data.get('rich_text') or [])}"
    elif btype == "code":
        lang = data.get("language") or ""
        code_body = extract_rich_text(data.get("rich_text") or [])
        line = f"```{lang}\n{code_body}\n```"
    elif btype == "table_row":
        cells = [extract_rich_text(cell) for cell in (data.get("cells") or [])]
        line = "| " + " | ".join(cells) + " |"
    elif btype == "child_page":
        line = f"{prefix}- [Subpage] {data.get('title', '')}"

    parts = [line] if line.strip() else []
    for child in block.get("_children") or []:
        child_md = render_block_to_markdown(child, indent=indent + 1)
        if child_md.strip():
            parts.append(child_md)
    return "\n".join(parts)


class NotionTransport(Protocol):
    def request(
        self,
        method: str,
        path: str,
        access_token: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...


class ResilientNotionTransport:
    """
    Production Notion HTTP client with connection pooling, `429 Retry-After` header parsing,
    and jittered exponential backoff for `429` and transient `5xx` errors.
    """

    def __init__(
        self,
        base_url: str = "https://api.notion.com/v1",
        max_retries: int = 5,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max(1, int(max_retries))
        self._sleep = sleep_fn
        self._client = httpx.Client(timeout=30.0) if HAS_HTTPX else None

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def request(
        self,
        method: str,
        path: str,
        access_token: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from memslate.engine import MemSlateError

        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Notion-Version": NOTION_API_VERSION,
            "Content-Type": "application/json",
        }

        for attempt in range(self.max_retries):
            if self._client is not None:
                resp = self._client.request(method.upper(), url, json=body, headers=headers)
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt == self.max_retries - 1:
                        raise MemSlateError(
                            f"Notion API exhausted retries ({resp.status_code}): {resp.text[:250]}",
                            status_code=502,
                            code="notion_rate_limited" if resp.status_code == 429 else "notion_upstream_error",
                        )
                    retry_hdr = resp.headers.get("Retry-After")
                    wait_s = float(retry_hdr) if retry_hdr else (0.5 * (2 ** attempt) + random.uniform(0.0, 0.2))
                    self._sleep(min(30.0, wait_s))
                    continue
                if resp.status_code >= 400:
                    raise MemSlateError(
                        f"Notion API error ({resp.status_code}): {resp.text[:250]}",
                        status_code=400,
                        code="notion_api_error",
                    )
                return resp.json()

            data = json.dumps(body).encode("utf-8") if body is not None else None
            req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
            try:
                with urllib.request.urlopen(req, timeout=30) as u_resp:
                    return json.loads(u_resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                if (err.code == 429 or err.code >= 500) and attempt < self.max_retries - 1:
                    retry_hdr = err.headers.get("Retry-After") if err.headers else None
                    wait_s = float(retry_hdr) if retry_hdr else (0.5 * (2 ** attempt))
                    self._sleep(min(30.0, wait_s))
                    continue
                detail = err.read().decode("utf-8", errors="replace")
                raise MemSlateError(f"Notion API error ({err.code}): {detail[:250]}", status_code=400) from err

        return {}

    def exchange_oauth_code(
        self,
        client_id: str,
        client_secret: str,
        code: str,
        redirect_uri: str,
    ) -> dict[str, Any]:
        from memslate.engine import MemSlateError

        url = f"{self.base_url}/oauth/token"
        basic = base64.b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii")
        headers = {
            "Authorization": f"Basic {basic}",
            "Content-Type": "application/json",
            "Notion-Version": NOTION_API_VERSION,
        }
        payload = {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri}
        if self._client is not None:
            resp = self._client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                raise MemSlateError(f"Notion OAuth exchange failed ({resp.status_code}): {resp.text[:250]}", 400)
            return resp.json()
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as u_resp:
            return json.loads(u_resp.read().decode("utf-8"))


class ConnectorManager:
    """Manages Notion OAuth & token connectors, Database/Page incremental sync, and signed webhooks."""

    def __init__(
        self,
        engine: "MemSlateEngine",
        notion_transport: NotionTransport | None = None,
    ) -> None:
        self.engine = engine
        self.store = engine.store
        self.transport: Any = notion_transport or ResilientNotionTransport()
        self._sync_lock = threading.Lock()

        if hasattr(self.engine, "jobs"):
            self.engine.jobs.register_handler("notion_sync", self._handle_queued_sync)

    def _handle_queued_sync(self, namespace: str, payload: dict[str, Any]) -> None:
        self.sync_connector(
            namespace,
            connector_id=str(payload["connectorId"]),
            trigger_type=str(payload.get("triggerType") or "webhook"),
            target_page_ids=payload.get("targetPageIds"),
            force_full=bool(payload.get("forceFull", False)),
        )

    # ------------------------------------------------------------------
    # CRUD & OAuth 2.0 Authorization Flow
    # ------------------------------------------------------------------
    def create_connector(self, namespace: str, payload: dict[str, Any]) -> dict[str, Any]:
        from memslate.engine import MemSlateError

        ns = self.engine.ensure_namespace(namespace)
        provider = str(payload.get("provider") or "notion").lower()
        if provider != "notion":
            raise MemSlateError(f"Unsupported connector provider '{provider}'. Supported: 'notion'", 400)

        access_token = str(payload.get("accessToken") or "").strip() or None
        verification_token = str(payload.get("verificationToken") or "").strip() or None
        account = str(payload.get("account") or "Notion Workspace").strip()
        config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
        for extra_key in ("pageIds", "databaseIds", "documentLimit", "taskType", "group", "redirectUri"):
            if extra_key in payload and extra_key not in config:
                config[extra_key] = payload[extra_key]

        status = "active" if access_token else "pending_authorization"
        oauth_state = None if access_token else f"nst_{secrets.token_urlsafe(18)}"
        conn_id = str(payload.get("id") or f"conn_{uuid.uuid4().hex[:16]}")
        ts = _utc_iso()

        self.store.execute(
            """
            INSERT INTO connectors (
                id, namespace, provider, account, access_token, verification_token,
                oauth_state, cursor_watermark, config_json, status, syncing, last_synced_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, 0, NULL, ?, ?)
            """,
            (
                conn_id,
                ns,
                provider,
                account,
                access_token,
                verification_token,
                oauth_state,
                json.dumps(config),
                status,
                ts,
                ts,
            ),
        )
        self.store.commit()

        result = self.get_connector(ns, conn_id)
        if not access_token:
            client_id = payload.get("clientId") or self.engine.config.notion_client_id
            redirect_uri = config.get("redirectUri") or self.engine.config.notion_redirect_uri
            if client_id and redirect_uri:
                q = urllib.parse.urlencode(
                    {
                        "client_id": client_id,
                        "response_type": "code",
                        "owner": "user",
                        "redirect_uri": redirect_uri,
                        "state": oauth_state,
                    }
                )
                result["authorization"] = {
                    "url": f"https://api.notion.com/v1/oauth/authorize?{q}",
                    "state": oauth_state,
                }

        if payload.get("syncImmediately") and access_token:
            result["initialSync"] = self.sync_connector(ns, conn_id, trigger_type="initial")
        return result

    def complete_oauth_callback(self, code: str, state: str) -> dict[str, Any]:
        from memslate.engine import MemSlateError

        row = self.store.execute("SELECT * FROM connectors WHERE oauth_state = ?", (state,)).fetchone()
        if row is None:
            raise MemSlateError("Invalid or expired OAuth state parameter", status_code=400, code="invalid_oauth_state")

        cfg = json.loads(row["config_json"] or "{}")
        client_id = self.engine.config.notion_client_id
        client_secret = self.engine.config.notion_client_secret
        redirect_uri = cfg.get("redirectUri") or self.engine.config.notion_redirect_uri
        if not (client_id and client_secret and redirect_uri):
            raise MemSlateError("Notion OAuth credentials are not configured on server", status_code=400)

        token_data = self.transport.exchange_oauth_code(client_id, client_secret, code, redirect_uri)
        access_token = str(token_data.get("access_token") or "")
        workspace_name = str(token_data.get("workspace_name") or row["account"])
        ts = _utc_iso()

        self.store.execute(
            """
            UPDATE connectors
            SET access_token = ?, account = ?, oauth_state = NULL, status = 'active', updated_at = ?
            WHERE id = ?
            """,
            (access_token, workspace_name, ts, row["id"]),
        )
        self.store.commit()
        return self.get_connector(str(row["namespace"]), str(row["id"]))

    def list_connectors(self, namespace: str | None = None) -> dict[str, Any]:
        if namespace is not None:
            ns = self.engine.validate_namespace(namespace)
            rows = self.store.execute(
                "SELECT * FROM connectors WHERE namespace = ? AND status != 'pending_authorization' ORDER BY created_at DESC",
                (ns,),
            ).fetchall()
        else:
            rows = self.store.execute(
                "SELECT * FROM connectors WHERE status != 'pending_authorization' ORDER BY created_at DESC"
            ).fetchall()
        items = [self._format_connector_row(r, include_syncs=False) for r in rows]
        return {"connectors": items, "count": len(items)}

    def get_connector(
        self,
        namespace: str,
        connector_id: str,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        from memslate.engine import MemSlateError

        ns = self.engine.validate_namespace(namespace)
        row = self.store.execute(
            "SELECT * FROM connectors WHERE namespace = ? AND id = ?",
            (ns, connector_id),
        ).fetchone()
        if row is None:
            raise MemSlateError(f"Connector '{connector_id}' not found", status_code=404, code="not_found")
        inc = set(include or [])
        return self._format_connector_row(row, include_syncs=("syncs" in inc))

    def update_connector(self, namespace: str, connector_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        from memslate.engine import MemSlateError

        ns = self.engine.validate_namespace(namespace)
        row = self.store.execute(
            "SELECT * FROM connectors WHERE namespace = ? AND id = ?",
            (ns, connector_id),
        ).fetchone()
        if row is None:
            raise MemSlateError(f"Connector '{connector_id}' not found", status_code=404, code="not_found")

        access_token = payload.get("accessToken", row["access_token"])
        verification_token = payload.get("verificationToken", row["verification_token"])
        account = payload.get("account", row["account"])
        cfg = json.loads(row["config_json"] or "{}")
        if isinstance(payload.get("config"), dict):
            cfg.update(payload["config"])

        status = str(payload.get("status") or ("active" if access_token else row["status"]))
        ts = _utc_iso()
        self.store.execute(
            """
            UPDATE connectors
            SET account = ?, access_token = ?, verification_token = ?, config_json = ?,
                status = ?, updated_at = ?
            WHERE namespace = ? AND id = ?
            """,
            (account, access_token, verification_token, json.dumps(cfg), status, ts, ns, connector_id),
        )
        self.store.commit()
        return self.get_connector(ns, connector_id, include=["syncs"])

    def delete_connector(
        self,
        namespace: str,
        connector_id: str,
        delete_documents: bool = True,
    ) -> dict[str, Any]:
        from memslate.engine import MemSlateError

        ns = self.engine.validate_namespace(namespace)
        row = self.store.execute(
            "SELECT id FROM connectors WHERE namespace = ? AND id = ?",
            (ns, connector_id),
        ).fetchone()
        if row is None:
            raise MemSlateError(f"Connector '{connector_id}' not found", status_code=404, code="not_found")

        removed_docs = 0
        if delete_documents:
            doc_rows = self.store.execute(
                "SELECT id, metadata_json FROM documents WHERE namespace = ?",
                (ns,),
            ).fetchall()
            target_ids = [
                str(dr["id"])
                for dr in doc_rows
                if json.loads(dr["metadata_json"] or "{}").get("connectorId") == connector_id
            ]
            if target_ids:
                removed_docs = self.engine.delete_documents(ns, target_ids, force=True)["count"]

        self.store.execute("DELETE FROM webhook_events WHERE connector_id = ?", (connector_id,))
        self.store.execute("DELETE FROM connector_sync_runs WHERE connector_id = ?", (connector_id,))
        self.store.execute("DELETE FROM connectors WHERE namespace = ? AND id = ?", (ns, connector_id))
        self.store.commit()
        return {"deleted": True, "id": connector_id, "deletedDocuments": removed_docs}

    # ------------------------------------------------------------------
    # Pages + Databases Paginated Sync with Incremental Watermarking
    # ------------------------------------------------------------------
    def sync_connector(
        self,
        namespace: str,
        connector_id: str,
        trigger_type: str = "manual",
        target_page_ids: list[str] | None = None,
        force_full: bool = False,
    ) -> dict[str, Any]:
        from memslate.engine import MemSlateError

        ns = self.engine.validate_namespace(namespace)
        with self._sync_lock:
            row = self.store.execute(
                "SELECT * FROM connectors WHERE namespace = ? AND id = ?",
                (ns, connector_id),
            ).fetchone()
            if row is None:
                raise MemSlateError(f"Connector '{connector_id}' not found", status_code=404, code="not_found")
            if int(row["syncing"]) == 1:
                raise MemSlateError(
                    f"Sync already running for connector '{connector_id}'",
                    status_code=409,
                    code="sync_in_progress",
                )
            access_token = str(row["access_token"] or "").strip()
            if not access_token:
                raise MemSlateError("Connector has no Notion accessToken configured", status_code=400)

            self.store.execute("UPDATE connectors SET syncing = 1 WHERE id = ?", (connector_id,))
            self.store.commit()

        run_id = f"sync_{uuid.uuid4().hex[:14]}"
        started_at = _utc_iso()
        self.store.execute(
            """
            INSERT INTO connector_sync_runs
            (id, connector_id, namespace, trigger_type, status, documents_synced, documents_skipped, documents_deleted, started_at)
            VALUES (?, ?, ?, ?, 'running', 0, 0, 0, ?)
            """,
            (run_id, connector_id, ns, trigger_type, started_at),
        )
        self.store.commit()

        cfg = json.loads(row["config_json"] or "{}")
        doc_limit = int(cfg.get("documentLimit", 500))
        task_type = str(cfg.get("taskType") or "memory")
        group_name = cfg.get("group")
        synced_count = 0
        skipped_count = 0
        deleted_count = 0
        err_msg: str | None = None
        newest_watermark = str(row["cursor_watermark"] or "")

        try:
            pages_to_sync = self._collect_notion_pages(access_token, cfg, target_page_ids, doc_limit)

            for page_obj in pages_to_sync[:doc_limit]:
                raw_pid = str(page_obj.get("id") or "").replace("-", "")
                if not raw_pid:
                    continue
                doc_id = f"notion_{raw_pid}"
                if page_obj.get("archived") or page_obj.get("in_trash"):
                    deleted_count += self.engine.delete_documents(ns, [doc_id], force=True)["count"]
                    continue

                last_edited = str(page_obj.get("last_edited_time") or "")
                if last_edited > newest_watermark:
                    newest_watermark = last_edited

                existing_doc = self.store.execute(
                    "SELECT id, metadata_json FROM documents WHERE namespace = ? AND id = ?",
                    (ns, doc_id),
                ).fetchone()

                # Incremental watermarking: skip unchanged pages unless force_full or explicit webhook target
                if existing_doc is not None and not force_full and not target_page_ids and last_edited:
                    prev_meta = json.loads(existing_doc["metadata_json"] or "{}")
                    if prev_meta.get("lastEditedTime") == last_edited:
                        skipped_count += 1
                        continue

                markdown_body = self._fetch_page_markdown(page_obj, access_token)
                if not markdown_body.strip():
                    continue
                title = extract_page_title(page_obj)
                meta = {
                    "source": "notion",
                    "connectorId": connector_id,
                    "notionPageId": page_obj.get("id"),
                    "title": title,
                    "url": page_obj.get("url"),
                    "lastEditedTime": last_edited,
                }
                if existing_doc is not None:
                    self.engine.update_document(
                        ns,
                        doc_id,
                        {
                            "content": markdown_body,
                            "metadata": meta,
                            "date": last_edited,
                            "taskType": task_type,
                            "group": group_name,
                        },
                    )
                else:
                    self.engine.add_document(
                        ns,
                        {
                            "id": doc_id,
                            "content": markdown_body,
                            "metadata": meta,
                            "date": last_edited,
                            "taskType": task_type,
                            "group": group_name,
                            "dreaming": "instant",
                        },
                    )
                synced_count += 1
        except Exception as exc:
            from memslate.engine import MemSlateError

            err_msg = exc.message if isinstance(exc, MemSlateError) else str(exc)
            raise
        finally:
            finished_at = _utc_iso()
            run_status = "failed" if err_msg else "done"
            self.store.execute(
                """
                UPDATE connector_sync_runs
                SET status = ?, documents_synced = ?, documents_skipped = ?, documents_deleted = ?, error = ?, finished_at = ?
                WHERE id = ?
                """,
                (run_status, synced_count, skipped_count, deleted_count, err_msg, finished_at, run_id),
            )
            self.store.execute(
                """
                UPDATE connectors
                SET syncing = 0,
                    cursor_watermark = CASE WHEN ? = 'done' AND ? != '' THEN ? ELSE cursor_watermark END,
                    last_synced_at = CASE WHEN ? = 'done' THEN ? ELSE last_synced_at END,
                    updated_at = ?
                WHERE id = ?
                """,
                (run_status, newest_watermark, newest_watermark, run_status, finished_at, finished_at, connector_id),
            )
            self.store.commit()

        return {
            "runId": run_id,
            "connectorId": connector_id,
            "status": "done",
            "documentsSynced": synced_count,
            "documentsSkipped": skipped_count,
            "documentsDeleted": deleted_count,
            "startedAt": started_at,
            "finishedAt": finished_at,
        }

    def _collect_notion_pages(
        self,
        access_token: str,
        cfg: dict[str, Any],
        target_page_ids: list[str] | None,
        doc_limit: int,
    ) -> list[dict[str, Any]]:
        seen_ids: set[str] = set()
        pages: list[dict[str, Any]] = []

        def _add_page(p: dict[str, Any]) -> None:
            pid = str(p.get("id") or "")
            if pid and pid not in seen_ids:
                seen_ids.add(pid)
                pages.append(p)

        if target_page_ids:
            for pid in target_page_ids[:doc_limit]:
                _add_page(self.transport.request("GET", f"/pages/{pid}", access_token))
            return pages

        if isinstance(cfg.get("pageIds"), list) and cfg["pageIds"]:
            for pid in cfg["pageIds"][:doc_limit]:
                _add_page(self.transport.request("GET", f"/pages/{pid}", access_token))

        if isinstance(cfg.get("databaseIds"), list) and cfg["databaseIds"]:
            for db_id in cfg["databaseIds"]:
                for row_page in self._query_database_pages(str(db_id), access_token, doc_limit - len(pages)):
                    _add_page(row_page)

        if pages:
            return pages

        # Workspace-wide discovery: search pages AND databases
        cursor: str | None = None
        while len(pages) < doc_limit:
            body: dict[str, Any] = {
                "page_size": min(100, doc_limit - len(pages)),
                "sort": {"direction": "descending", "timestamp": "last_edited_time"},
            }
            if cursor:
                body["start_cursor"] = cursor
            res = self.transport.request("POST", "/search", access_token, body)
            for item in res.get("results") or []:
                obj_type = item.get("object")
                if obj_type == "page":
                    _add_page(item)
                elif obj_type == "database" and item.get("id"):
                    for db_row in self._query_database_pages(
                        str(item["id"]), access_token, doc_limit - len(pages)
                    ):
                        _add_page(db_row)
                if len(pages) >= doc_limit:
                    break
            if not res.get("has_more") or not res.get("next_cursor"):
                break
            cursor = str(res["next_cursor"])

        return pages

    def _query_database_pages(self, database_id: str, access_token: str, limit: int) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        rows: list[dict[str, Any]] = []
        cursor: str | None = None
        while len(rows) < limit:
            q_body: dict[str, Any] = {"page_size": min(100, limit - len(rows))}
            if cursor:
                q_body["start_cursor"] = cursor
            res = self.transport.request("POST", f"/databases/{database_id}/query", access_token, q_body)
            rows.extend(res.get("results") or [])
            if not res.get("has_more") or not res.get("next_cursor"):
                break
            cursor = str(res["next_cursor"])
        return rows

    def _fetch_page_markdown(self, page_obj: dict[str, Any], access_token: str, max_depth: int = 3) -> str:
        page_id = str(page_obj.get("id") or "")
        title = extract_page_title(page_obj)
        prop_lines = format_page_properties(page_obj)
        blocks = self._fetch_blocks_recursive(page_id, access_token, depth=0, max_depth=max_depth)

        sections = [f"# {title}"]
        if prop_lines:
            sections.append("\n".join(prop_lines))
        block_texts = [render_block_to_markdown(b) for b in blocks]
        non_empty_blocks = [bt for bt in block_texts if bt.strip()]
        if non_empty_blocks:
            sections.append("\n\n".join(non_empty_blocks))
        return "\n\n".join(sections).strip()

    def _fetch_blocks_recursive(
        self,
        block_id: str,
        access_token: str,
        depth: int,
        max_depth: int,
    ) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            query = "?page_size=100" + (f"&start_cursor={urllib.parse.quote(cursor)}" if cursor else "")
            res = self.transport.request("GET", f"/blocks/{block_id}/children{query}", access_token)
            batch = res.get("results") or []
            for blk in batch:
                if blk.get("has_children") and depth < max_depth and blk.get("type") != "child_page":
                    blk["_children"] = self._fetch_blocks_recursive(
                        str(blk["id"]),
                        access_token,
                        depth=depth + 1,
                        max_depth=max_depth,
                    )
                blocks.append(blk)
            if not res.get("has_more") or not res.get("next_cursor"):
                break
            cursor = str(res["next_cursor"])
        return blocks

    # ------------------------------------------------------------------
    # Signed Real-Time Notion Webhook Handler (Sync or Durable Queue)
    # ------------------------------------------------------------------
    def handle_notion_webhook(
        self,
        connector_id: str,
        headers: dict[str, str],
        raw_body: bytes,
        namespace: str | None = None,
        async_enqueue: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        from memslate.engine import MemSlateError

        if namespace:
            ns = self.engine.validate_namespace(namespace)
            row = self.store.execute(
                "SELECT * FROM connectors WHERE namespace = ? AND id = ?",
                (ns, connector_id),
            ).fetchone()
        else:
            row = self.store.execute("SELECT * FROM connectors WHERE id = ?", (connector_id,)).fetchone()

        if row is None:
            raise MemSlateError(f"Connector '{connector_id}' not found", status_code=404, code="not_found")

        ns = str(row["namespace"])
        payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        if not isinstance(payload, dict):
            raise MemSlateError("Webhook payload must be a JSON object", status_code=400)

        if "verification_token" in payload and "type" not in payload:
            v_token = str(payload["verification_token"]).strip()
            if not v_token:
                raise MemSlateError("Empty verification_token", status_code=400)
            ts = _utc_iso()
            self.store.execute(
                "UPDATE connectors SET verification_token = ?, updated_at = ? WHERE id = ?",
                (v_token, ts, connector_id),
            )
            self.store.commit()
            return 200, {
                "acknowledged": True,
                "mode": "verification_handshake",
                "connectorId": connector_id,
                "verificationTokenStored": True,
            }

        stored_vtoken = row["verification_token"]
        if not stored_vtoken:
            return 503, {
                "error": "Connector verification_token is not configured yet",
                "code": "verification_pending",
            }

        sig_header = next(
            (v for k, v in headers.items() if k.lower() == "x-notion-signature"),
            None,
        )
        if not verify_notion_signature(raw_body, sig_header, str(stored_vtoken)):
            return 401, {"error": "Invalid X-Notion-Signature", "code": "invalid_signature"}

        event_id = str(payload.get("id") or f"evt_{hashlib.sha256(raw_body).hexdigest()[:20]}")
        dup = self.store.execute("SELECT event_id FROM webhook_events WHERE event_id = ?", (event_id,)).fetchone()
        if dup is not None:
            return 200, {"acknowledged": True, "duplicate": True, "eventId": event_id}

        event_type = str(payload.get("type") or "unknown")
        entity = payload.get("entity") if isinstance(payload.get("entity"), dict) else {}
        data_obj = payload.get("data") if isinstance(payload.get("data"), dict) else {}
        entity_id = str(entity.get("id") or data_obj.get("page_id") or payload.get("page_id") or "")
        entity_type = str(entity.get("type") or "page")

        ts = _utc_iso()
        self.store.execute(
            "INSERT INTO webhook_events (event_id, connector_id, event_type, entity_id, received_at) VALUES (?, ?, ?, ?, ?)",
            (event_id, connector_id, event_type, entity_id, ts),
        )
        self.store.commit()

        delete_events = {"page.deleted", "page.moved_to_trash", "data_source.deleted"}
        if event_type in delete_events and entity_id:
            clean_id = entity_id.replace("-", "")
            del_res = self.engine.delete_documents(ns, [f"notion_{clean_id}"], force=True)
            return 200, {
                "acknowledged": True,
                "eventId": event_id,
                "action": "deleted",
                "deletedDocuments": del_res["count"],
            }

        if entity_id and entity_type in ("page", "comment", "database"):
            target_page_id = str(data_obj.get("parent", {}).get("id") if entity_type == "comment" else entity_id)
            if async_enqueue and hasattr(self.engine, "jobs"):
                job_id = self.engine.jobs.enqueue(
                    ns,
                    "notion_sync",
                    {
                        "connectorId": connector_id,
                        "triggerType": f"webhook:{event_type}",
                        "targetPageIds": [target_page_id] if entity_type != "database" else None,
                    },
                    target_id=connector_id,
                )
                return 200, {"acknowledged": True, "eventId": event_id, "action": "queued", "jobId": job_id}

            sync_out = self.sync_connector(
                ns,
                connector_id,
                trigger_type=f"webhook:{event_type}",
                target_page_ids=[target_page_id] if entity_type != "database" else None,
            )
            return 200, {"acknowledged": True, "eventId": event_id, "action": "synced", "sync": sync_out}

        return 200, {"acknowledged": True, "eventId": event_id, "action": "ignored", "eventType": event_type}

    def _format_connector_row(self, row: Any, include_syncs: bool = False) -> dict[str, Any]:
        conn_id = str(row["id"])
        ns = str(row["namespace"])
        doc_rows = self.store.execute("SELECT metadata_json FROM documents WHERE namespace = ?", (ns,)).fetchall()
        doc_count = sum(
            1 for r in doc_rows if json.loads(r["metadata_json"] or "{}").get("connectorId") == conn_id
        )
        latest_run_row = self.store.execute(
            "SELECT * FROM connector_sync_runs WHERE connector_id = ? ORDER BY started_at DESC LIMIT 1",
            (conn_id,),
        ).fetchone()
        out: dict[str, Any] = {
            "id": conn_id,
            "namespace": ns,
            "provider": row["provider"],
            "account": row["account"],
            "config": json.loads(row["config_json"] or "{}"),
            "documentCount": doc_count,
            "cursorWatermark": row["cursor_watermark"],
            "hasAccessToken": bool(row["access_token"]),
            "hasVerificationToken": bool(row["verification_token"]),
            "verificationToken": row["verification_token"],
            "webhookPath": f"/ns/{ns}/connectors/{conn_id}/webhook",
            "system": {
                "status": "syncing" if int(row["syncing"]) == 1 else row["status"],
                "lastSyncedAt": row["last_synced_at"],
            },
            "latestRun": self._format_run_row(latest_run_row) if latest_run_row else None,
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }
        if include_syncs:
            runs = self.store.execute(
                "SELECT * FROM connector_sync_runs WHERE connector_id = ? ORDER BY started_at DESC LIMIT 25",
                (conn_id,),
            ).fetchall()
            out["syncs"] = [self._format_run_row(r) for r in runs]
        return out

    @staticmethod
    def _format_run_row(row: Any) -> dict[str, Any]:
        return {
            "id": row["id"],
            "triggerType": row["trigger_type"],
            "documentsSynced": int(row["documents_synced"]),
            "documentsSkipped": int(row["documents_skipped"]),
            "documentsDeleted": int(row["documents_deleted"]),
            "error": row["error"],
            "system": {"status": row["status"]},
            "startedAt": row["started_at"],
            "finishedAt": row["finished_at"],
        }
