"""Production Query Rewriter & Neural Cross-Encoder Reranker (`fastembed` ONNX + `/v1/rerank` + IDF/span)."""

from __future__ import annotations

import collections
import json
import math
import random
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from memslate.config import MemSlateConfig

try:
    import httpx

    HAS_HTTPX = True
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]
    HAS_HTTPX = False

try:
    from fastembed.rerank.cross_encoder import TextCrossEncoder  # type: ignore[import-untyped]

    HAS_CROSS_ENCODER = True
except ImportError:  # pragma: no cover
    TextCrossEncoder = None
    HAS_CROSS_ENCODER = False

_CROSS_ENCODER_LOCK = threading.Lock()
_CROSS_ENCODER_CACHE: dict[str, Any] = {}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+")

_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
    "can",
    "could",
    "would",
    "please",
    "tell",
    "me",
    "remind",
    "about",
    "what",
    "where",
    "when",
    "who",
    "which",
    "how",
    "wait",
    "hey",
    "in",
    "on",
    "of",
    "to",
    "for",
}

_SYNONYM_EXPANSIONS: dict[str, list[str]] = {
    "live": ["live", "moved", "reside", "city", "location"],
    "lives": ["live", "moved", "reside", "city", "location"],
    "where": ["live", "moved", "location", "works"],
    "home": ["live", "moved", "city", "residence"],
    "city": ["live", "moved", "San Francisco", "New York", "Seattle"],
    "work": ["work", "works", "employer", "company", "role"],
    "job": ["work", "works", "role", "employer"],
    "company": ["works at", "employer", "corp"],
    "editor": ["editor", "IDE", "prefer", "use", "Neovim", "Cursor", "VS Code"],
    "ide": ["IDE", "editor", "prefer", "use"],
    "database": ["database", "PostgreSQL", "SQLite", "Redis", "uses"],
    "db": ["database", "PostgreSQL", "SQLite", "uses"],
    "cloud": ["AWS", "GCP", "Google Cloud", "Amazon Web Services", "migrated"],
    "住": ["住在", "搬到", "定居", "城市"],
    "工作": ["工作", "任职", "公司", "负责"],
    "编辑器": ["编辑器", "习惯用", "偏好", "IDE"],
}

_CN_NOISE_RE = re.compile(r"^(?:请问|帮我查一下|能告诉我|你还记得|我想知道|查询一下)")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        if "\u4e00" <= raw[0] <= "\u9fff":
            tokens.extend(list(raw))
            for i in range(len(raw) - 1):
                tokens.append(raw[i : i + 2])
        else:
            tokens.append(raw)
    return tokens


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class QueryRewriter:
    """Rewrites conversational queries into denoised & synonym-expanded retrieval sub-queries."""

    def __init__(
        self,
        config: MemSlateConfig,
        llm_transport: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.config = config
        self.llm_transport = llm_transport
        self._http = httpx.Client(timeout=20.0) if HAS_HTTPX else None

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    def rewrite(self, query: str) -> list[str]:
        raw = (query or "").strip()
        if not raw:
            return []

        if self.llm_transport is not None:
            custom = [q.strip() for q in self.llm_transport(raw) if q.strip()]
            if custom:
                return list(dict.fromkeys([raw, *custom]))[:4]

        if self.config.llm_provider.lower() in ("auto", "openai") and self.config.llm_api_key:
            try:
                llm_queries = self._rewrite_via_llm(raw)
                if llm_queries:
                    return list(dict.fromkeys([raw, *llm_queries]))[:4]
            except Exception:
                pass

        return self._rewrite_syntactic(raw)

    def _rewrite_syntactic(self, query: str) -> list[str]:
        variants: list[str] = [query]
        cleaned_cn = _CN_NOISE_RE.sub("", query).rstrip("？?。！! ")
        if cleaned_cn and cleaned_cn != query:
            variants.append(cleaned_cn)

        words = re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+", cleaned_cn or query)
        core_terms = [w for w in words if w.lower() not in _STOPWORDS]
        if core_terms:
            denoised = " ".join(core_terms)
            if denoised.lower() != query.lower():
                variants.append(denoised)

        expanded_terms: list[str] = []
        for w in core_terms:
            wl = w.lower()
            if wl in _SYNONYM_EXPANSIONS:
                expanded_terms.extend(_SYNONYM_EXPANSIONS[wl][:3])
        if expanded_terms:
            expansion_query = " ".join(dict.fromkeys([*core_terms, *expanded_terms]))
            variants.append(expansion_query)

        deduped: list[str] = []
        seen: set[str] = set()
        for v in variants:
            key = v.strip().lower()
            if key and key not in seen:
                seen.add(key)
                deduped.append(v.strip())
        return deduped[:4]

    def _rewrite_via_llm(self, query: str) -> list[str]:
        url = self.config.llm_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Rewrite the user's conversational search query into 1 to 3 concise keyword/semantic "
                        "queries optimized for hybrid memory & RAG retrieval. Return JSON: {'queries': ['...']}."
                    ),
                },
                {"role": "user", "content": query},
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.config.llm_api_key}"}
        if self._http is not None:
            resp = self._http.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            body = resp.json()
        else:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=20) as u_resp:
                body = json.loads(u_resp.read().decode("utf-8"))
        parsed = json.loads(body["choices"][0]["message"]["content"])
        return [str(q).strip() for q in parsed.get("queries", []) if str(q).strip()]


class RerankerService:
    """
    Production Cross-Encoder Reranker:
    - `fastembed`: Local ONNX `TextCrossEncoder` (e.g. `Xenova/ms-marco-MiniLM-L-6-v2`)
    - `rerank_api`: Standard `/v1/rerank` HTTP API (Jina / Cohere / vLLM / TEI / BGE) with backoff
    - `bm25_span`: Deterministic IDF + bigram + window-span cross-scorer
    """

    def __init__(
        self,
        config: MemSlateConfig,
        rerank_transport: Callable[[str, list[str]], list[float]] | None = None,
    ) -> None:
        self.config = config
        self.rerank_transport = rerank_transport
        self.provider = self._resolve_provider(config.rerank_provider)
        self._http = httpx.Client(timeout=25.0) if HAS_HTTPX else None

    def _resolve_provider(self, raw: str) -> str:
        p = (raw or "auto").lower()
        if p == "auto":
            if self.config.rerank_api_key:
                return "rerank_api"
            return "bm25_span"
        if p == "local":
            return "bm25_span"
        return p

    def _get_onnx_cross_encoder(self) -> Any:
        model_name = self.config.rerank_model or "Xenova/ms-marco-MiniLM-L-6-v2"
        with _CROSS_ENCODER_LOCK:
            if model_name not in _CROSS_ENCODER_CACHE:
                baked = Path("/opt/memslate/models")
                vol_cache = str(self.config.resolved_model_cache_dir())
                for cdir in ([str(baked), vol_cache] if baked.is_dir() else [vol_cache]):
                    try:
                        _CROSS_ENCODER_CACHE[model_name] = TextCrossEncoder(
                            model_name=model_name, cache_dir=cdir, local_files_only=True
                        )
                        return _CROSS_ENCODER_CACHE[model_name]
                    except Exception:
                        continue
                _CROSS_ENCODER_CACHE[model_name] = TextCrossEncoder(model_name=model_name, cache_dir=vol_cache)
            return _CROSS_ENCODER_CACHE[model_name]

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        mode: str = "order",
    ) -> list[dict[str, Any]]:
        if not candidates or mode == "none":
            return candidates

        texts = [str(c.get("memory") or c.get("chunk") or "") for c in candidates]
        cross_scores = self._compute_cross_scores(query, texts)

        for cand, c_score in zip(candidates, cross_scores):
            base = float(cand.get("score", 0.0))
            blended = min(1.0, 0.65 * c_score + 0.35 * base)
            cand["rerankScore"] = round(c_score, 4)
            cand["score"] = round(blended, 4)

        if mode == "aggregate":
            doc_counts: dict[str, int] = collections.Counter(
                str(c.get("documentId") or "") for c in candidates if c.get("documentId")
            )
            doc_peak: dict[str, float] = collections.defaultdict(float)
            for c in candidates:
                did = str(c.get("documentId") or "")
                if did:
                    doc_peak[did] = max(doc_peak[did], float(c["score"]))

            for c in candidates:
                did = str(c.get("documentId") or "")
                if did and doc_counts[did] > 1:
                    support_bonus = min(0.12, 0.04 * (doc_counts[did] - 1))
                    agg_score = 0.75 * float(c["score"]) + 0.25 * doc_peak[did] + support_bonus
                    c["score"] = round(min(1.0, agg_score), 4)

        candidates.sort(key=lambda item: (item["score"], item.get("createdAt", "")), reverse=True)
        return candidates

    def _compute_cross_scores(self, query: str, documents: list[str]) -> list[float]:
        if self.rerank_transport is not None:
            return [max(0.0, min(1.0, float(s))) for s in self.rerank_transport(query, documents)]

        if self.provider == "fastembed" and HAS_CROSS_ENCODER:
            encoder = self._get_onnx_cross_encoder()
            raw_logits = list(encoder.rerank(query, documents))
            return [_sigmoid(float(x)) for x in raw_logits]

        if self.provider in ("rerank_api", "cohere", "jina", "vllm") and self.config.rerank_base_url:
            return self._score_via_rerank_api(query, documents)

        return self._score_local_proximity_idf(query, documents)

    def _score_via_rerank_api(self, query: str, documents: list[str]) -> list[float]:
        url = self.config.rerank_base_url.rstrip("/") + "/rerank"
        payload = {
            "model": self.config.rerank_model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
        }
        headers = {"Content-Type": "application/json"}
        if self.config.rerank_api_key:
            headers["Authorization"] = f"Bearer {self.config.rerank_api_key}"

        body: dict[str, Any] = {}
        for attempt in range(4):
            if self._http is not None:
                resp = self._http.post(url, json=payload, headers=headers)
                if resp.status_code == 429 or resp.status_code >= 500:
                    time.sleep(0.4 * (2 ** attempt) + random.uniform(0.0, 0.15))
                    continue
                resp.raise_for_status()
                body = resp.json()
                break
            else:
                req = urllib.request.Request(
                    url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
                )
                with urllib.request.urlopen(req, timeout=25) as u_resp:
                    body = json.loads(u_resp.read().decode("utf-8"))
                break

        scores = [0.0] * len(documents)
        for item in body.get("results", []):
            idx = int(item["index"])
            raw_s = float(item.get("relevance_score", item.get("score", 0.0)))
            norm_s = raw_s if 0.0 <= raw_s <= 1.0 else _sigmoid(raw_s)
            if 0 <= idx < len(scores):
                scores[idx] = norm_s
        return scores

    @staticmethod
    def _score_local_proximity_idf(query: str, documents: list[str]) -> list[float]:
        q_tokens = [t for t in tokenize(query) if t not in _STOPWORDS] or tokenize(query)
        if not q_tokens:
            return [0.0 for _ in documents]

        doc_tokens_list = [tokenize(d) for d in documents]
        n_docs = len(documents)

        idf: dict[str, float] = {}
        for qt in set(q_tokens):
            df = sum(1 for dt in doc_tokens_list if qt in dt)
            idf[qt] = math.log(1.0 + (n_docs + 1.0) / (df + 1.0))

        total_q_idf = sum(idf[t] for t in set(q_tokens)) or 1.0
        q_bigrams = {(q_tokens[i], q_tokens[i + 1]) for i in range(len(q_tokens) - 1)}
        q_lower = query.strip().lower()

        scores: list[float] = []
        for raw_doc, d_tokens in zip(documents, doc_tokens_list):
            if not d_tokens:
                scores.append(0.0)
                continue

            d_set = set(d_tokens)
            matched_idf = sum(idf[t] for t in set(q_tokens) if t in d_set)
            idf_cov = matched_idf / total_q_idf

            bigram_score = 0.0
            if q_bigrams and len(d_tokens) >= 2:
                d_bigrams = {(d_tokens[i], d_tokens[i + 1]) for i in range(len(d_tokens) - 1)}
                bigram_score = len(q_bigrams & d_bigrams) / len(q_bigrams)

            positions = [idx for idx, tok in enumerate(d_tokens) if tok in set(q_tokens)]
            span_score = 0.0
            if len(positions) >= 2:
                span_width = positions[-1] - positions[0] + 1
                ideal = len(set(q_tokens))
                span_score = min(1.0, ideal / max(ideal, span_width))
            elif len(positions) == 1:
                span_score = 0.5

            exact_substr = 0.15 if q_lower and q_lower in raw_doc.lower() else 0.0
            final = min(1.0, 0.50 * idf_cov + 0.25 * bigram_score + 0.25 * span_score + exact_substr)
            scores.append(final)

        return scores
