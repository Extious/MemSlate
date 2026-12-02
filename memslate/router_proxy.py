"""Transparent OpenAI-compatible Memory Router (`/router/{namespace}/v1/chat/completions`)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Callable, Iterator

if TYPE_CHECKING:
    from memslate.engine import MemSlateEngine

try:
    import httpx

    HAS_HTTPX = True
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]
    HAS_HTTPX = False


class MemoryRouterProxy:
    """
    Intercepts OpenAI-compatible `/v1/chat/completions` requests:
    1. Extracts latest user message and retrieves user profile + hybrid RRF memories from `namespace`.
    2. Injects structured `<memslate_context>` into the system message transparently.
    3. Forwards to upstream OpenAI-compatible provider (or custom injected upstream handler).
    4. Captures the exchange into MemSlate (synchronously or via DurableJobQueue) so the agent learns continuously.
    """

    def __init__(
        self,
        engine: "MemSlateEngine",
        upstream_fn: Callable[[dict[str, Any], dict[str, str]], dict[str, Any]] | None = None,
    ) -> None:
        self.engine = engine
        self.upstream_fn = upstream_fn
        self._http = httpx.Client(timeout=60.0) if HAS_HTTPX else None

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    def build_augmented_request(
        self,
        namespace: str,
        body: dict[str, Any],
        recall_limit: int = 6,
    ) -> tuple[dict[str, Any], str, dict[str, Any]]:
        ns = self.engine.ensure_namespace(namespace)
        messages = list(body.get("messages") or [])
        last_user_msg = ""
        for m in reversed(messages):
            if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                last_user_msg = m["content"].strip()
                break

        prof = self.engine.get_profile(ns)
        recalled: list[dict[str, Any]] = []
        if last_user_msg:
            sr = self.engine.search(
                ns,
                {
                    "query": last_user_msg,
                    "searchMode": "hybrid",
                    "limit": recall_limit,
                    "threshold": 0.15,
                    "rewriteQuery": True,
                    "rerank": "order",
                },
            )
            recalled = sr.get("results", [])

        ctx_block = self._render_context_block(prof, recalled)
        augmented_messages = list(messages)
        if ctx_block:
            if augmented_messages and augmented_messages[0].get("role") == "system":
                orig_sys = str(augmented_messages[0].get("content") or "")
                augmented_messages[0] = {"role": "system", "content": f"{orig_sys}\n\n{ctx_block}".strip()}
            else:
                augmented_messages.insert(0, {"role": "system", "content": ctx_block})

        augmented_body = dict(body)
        augmented_body["messages"] = augmented_messages
        meta_stats = {
            "staticCount": len(prof.get("static", [])),
            "dynamicCount": len(prof.get("dynamic", [])),
            "recalledCount": len(recalled),
        }
        return augmented_body, last_user_msg, meta_stats

    @staticmethod
    def _render_context_block(prof: dict[str, Any], recalled: list[dict[str, Any]]) -> str:
        sections: list[str] = []
        static_list = [x["memory"] for x in (prof.get("static") or [])[:12]]
        dynamic_list = [x["memory"] for x in (prof.get("dynamic") or [])[:8]]
        hit_list = [str(r.get("memory") or r.get("chunk") or "") for r in recalled if (r.get("memory") or r.get("chunk"))]

        if static_list:
            sections.append("User Profile:\n" + "\n".join(f"- {s}" for s in static_list))
        if dynamic_list:
            sections.append("Recent Context:\n" + "\n".join(f"- {d}" for d in dynamic_list))
        if hit_list:
            sections.append("Relevant Memories & Docs:\n" + "\n".join(f"- {h}" for h in hit_list))

        if not sections:
            return ""
        return "<memslate_context>\n" + "\n\n".join(sections) + "\n</memslate_context>"

    def chat_completions(
        self,
        namespace: str,
        body: dict[str, Any],
        headers: dict[str, str],
        conversation_id: str | None = None,
        async_memorize: bool = False,
    ) -> dict[str, Any]:
        from memslate.engine import MemSlateError

        ns = self.engine.ensure_namespace(namespace)
        augmented_body, last_user_msg, ctx_stats = self.build_augmented_request(ns, body)

        upstream_key = (
            headers.get("x-upstream-api-key")
            or headers.get("X-Upstream-Api-Key")
            or self._extract_bearer(headers)
            or self.engine.config.llm_api_key
        )
        upstream_base = (
            headers.get("x-upstream-base-url")
            or headers.get("X-Upstream-Base-Url")
            or self.engine.config.llm_base_url
        ).rstrip("/")

        if self.upstream_fn is not None:
            response_data = self.upstream_fn(augmented_body, headers)
        else:
            if not upstream_key:
                raise MemSlateError(
                    "Upstream LLM API key missing (pass X-Upstream-Api-Key or configure MEMSLATE_LLM_API_KEY)",
                    status_code=400,
                )
            if self._http is None:
                raise MemSlateError("httpx is required for upstream Memory Router forwarding", status_code=500)
            resp = self._http.post(
                f"{upstream_base}/chat/completions",
                json=augmented_body,
                headers={"Authorization": f"Bearer {upstream_key}", "Content-Type": "application/json"},
            )
            if resp.status_code >= 400:
                raise MemSlateError(f"Upstream LLM error ({resp.status_code}): {resp.text[:300]}", resp.status_code)
            response_data = resp.json()

        assistant_reply = ""
        choices = response_data.get("choices") or []
        if choices and isinstance(choices[0].get("message"), dict):
            assistant_reply = str(choices[0]["message"].get("content") or "").strip()

        if last_user_msg:
            turn_text = last_user_msg if not assistant_reply else f"User: {last_user_msg}\nAssistant: {assistant_reply}"
            doc_payload: dict[str, Any] = {
                "content": turn_text,
                "taskType": "memory",
                "dreaming": "instant",
                "metadata": {"source": "memory_router"},
            }
            if conversation_id:
                doc_payload["id"] = f"conv_{conversation_id}"

            if async_memorize:
                self.engine.jobs.enqueue(ns, "ingest_document", doc_payload, target_id=doc_payload.get("id"))
            else:
                self.engine.add_document(ns, doc_payload)

        out = dict(response_data)
        out["memslate"] = ctx_stats
        return out

    def stream_chat_completions(
        self,
        namespace: str,
        body: dict[str, Any],
        headers: dict[str, str],
        conversation_id: str | None = None,
    ) -> Iterator[bytes]:
        from memslate.engine import MemSlateError

        ns = self.engine.ensure_namespace(namespace)
        augmented_body, last_user_msg, _ = self.build_augmented_request(ns, body)
        augmented_body["stream"] = True

        upstream_key = (
            headers.get("x-upstream-api-key")
            or headers.get("X-Upstream-Api-Key")
            or self._extract_bearer(headers)
            or self.engine.config.llm_api_key
        )
        upstream_base = (
            headers.get("x-upstream-base-url")
            or headers.get("X-Upstream-Base-Url")
            or self.engine.config.llm_base_url
        ).rstrip("/")

        if self._http is None or not upstream_key:
            raise MemSlateError("Upstream API key and httpx are required for streaming Memory Router", 400)

        collected_tokens: list[str] = []
        with self._http.stream(
            "POST",
            f"{upstream_base}/chat/completions",
            json=augmented_body,
            headers={"Authorization": f"Bearer {upstream_key}", "Content-Type": "application/json"},
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    try:
                        chunk_obj = json.loads(line[6:])
                        delta = chunk_obj.get("choices", [{}])[0].get("delta", {}).get("content")
                        if delta:
                            collected_tokens.append(str(delta))
                    except Exception:
                        pass
                yield (line + "\n\n").encode("utf-8")

        if last_user_msg:
            full_reply = "".join(collected_tokens).strip()
            turn_text = f"User: {last_user_msg}\nAssistant: {full_reply}" if full_reply else last_user_msg
            doc_payload: dict[str, Any] = {"content": turn_text, "metadata": {"source": "memory_router"}}
            if conversation_id:
                doc_payload["id"] = f"conv_{conversation_id}"
            self.engine.jobs.enqueue(ns, "ingest_document", doc_payload, target_id=doc_payload.get("id"))

    @staticmethod
    def _extract_bearer(headers: dict[str, str]) -> str:
        auth = headers.get("Authorization") or headers.get("authorization") or ""
        return auth[7:].strip() if auth.lower().startswith("bearer ") else ""
