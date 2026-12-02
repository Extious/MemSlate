"""Production neural embedding service: local ONNX (`fastembed`) + pooled OpenAI `httpx` with retry."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from memslate.config import MemSlateConfig
from memslate.vector_index import pack_f32, unpack_f32

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import httpx

    HAS_HTTPX = True
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]
    HAS_HTTPX = False

try:
    from fastembed import TextEmbedding  # type: ignore[import-untyped]

    HAS_FASTEMBED = True
except ImportError:  # pragma: no cover
    TextEmbedding = None
    HAS_FASTEMBED = False

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")

# Thread-safe process-wide ONNX model singleton cache so multiple engine instances share weights
_FASTEMBED_LOCK = threading.Lock()
_FASTEMBED_CACHE: dict[str, Any] = {}


def pack_vector(vec: Sequence[float]) -> bytes:
    return pack_f32(vec)


def unpack_vector(blob: bytes) -> list[float]:
    return unpack_f32(blob)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    if HAS_NUMPY:
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom <= 1e-12:
            return 0.0
        return float(np.clip(np.dot(va, vb) / denom, 0.0, 1.0))
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _l2_normalize(vec: list[float]) -> list[float]:
    if HAS_NUMPY:
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        return arr.tolist()
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 1e-12 else vec


class EmbeddingService:
    """
    Production embedding pipeline:
    1. `fastembed` ONNX Runtime local neural embeddings (default when `fastembed` is installed)
    2. `openai` pooled `httpx` client with batching & `429`/`5xx` exponential backoff
    3. `local_hash` deterministic L2 projection for fast air-gapped unit tests
    """

    def __init__(self, config: MemSlateConfig) -> None:
        self.config = config
        self.provider = self._resolve_provider(config.embedding_provider)
        self.dimensions = max(32, int(config.embedding_dimensions))
        self._http_client: Any = None
        if self.provider == "fastembed":
            try:
                model = self._get_fastembed_model()
                probe = list(model.embed(["dimension probe"]))[0]
                self.dimensions = len(probe)
            except Exception:
                if (config.embedding_provider or "auto").lower() == "auto":
                    self.provider = "local_hash"
                else:
                    raise

    def _resolve_provider(self, raw: str) -> str:
        p = (raw or "auto").lower()
        if p == "auto":
            if self.config.embedding_api_key:
                return "openai"
            if HAS_FASTEMBED:
                return "fastembed"
            return "local_hash"
        if p == "local":
            return "local_hash"
        return p

    def _get_fastembed_model(self) -> Any:
        model_name = self.config.embedding_model or "BAAI/bge-small-en-v1.5"
        with _FASTEMBED_LOCK:
            if model_name not in _FASTEMBED_CACHE:
                cache_candidates = []
                baked = Path("/opt/memslate/models")
                if baked.is_dir():
                    cache_candidates.append(str(baked))
                vol_cache = str(self.config.resolved_model_cache_dir())
                if vol_cache not in cache_candidates:
                    cache_candidates.append(vol_cache)

                for cdir in cache_candidates:
                    try:
                        _FASTEMBED_CACHE[model_name] = TextEmbedding(
                            model_name=model_name, cache_dir=cdir, local_files_only=True
                        )
                        return _FASTEMBED_CACHE[model_name]
                    except Exception:
                        continue

                if (self.config.embedding_provider or "auto").lower() == "auto":
                    hf_url = os.environ.get("HF_ENDPOINT", "https://huggingface.co").strip() or "https://huggingface.co"
                    req = urllib.request.Request(hf_url, method="HEAD")
                    with urllib.request.urlopen(req, timeout=2.0):
                        pass
                _FASTEMBED_CACHE[model_name] = TextEmbedding(model_name=model_name, cache_dir=vol_cache)
            return _FASTEMBED_CACHE[model_name]

    def close(self) -> None:
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [t if t.strip() else " " for t in texts]
        if self.provider == "fastembed" and HAS_FASTEMBED:
            model = self._get_fastembed_model()
            raw_vecs = list(model.embed(cleaned, batch_size=min(64, len(cleaned))))
            return [_l2_normalize(v.tolist() if hasattr(v, "tolist") else list(v)) for v in raw_vecs]

        if self.provider == "openai" and self.config.embedding_base_url:
            return self._embed_openai_batched(cleaned)

        return [self._embed_local_hash(t) for t in cleaned]

    def embed_one(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def _embed_openai_batched(self, texts: list[str]) -> list[list[float]]:
        batch_size = max(1, int(self.config.embedding_batch_size))
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            all_vectors.extend(self._embed_openai_chunk_with_retry(chunk))
        return all_vectors

    def _embed_openai_chunk_with_retry(self, batch: list[str]) -> list[list[float]]:
        url = self.config.embedding_base_url.rstrip("/") + "/embeddings"
        payload: dict[str, Any] = {
            "model": self.config.embedding_model,
            "input": batch,
        }
        if self.config.embedding_dimensions > 0 and "text-embedding-3" in self.config.embedding_model:
            payload["dimensions"] = self.config.embedding_dimensions

        headers = {"Content-Type": "application/json"}
        if self.config.embedding_api_key:
            headers["Authorization"] = f"Bearer {self.config.embedding_api_key}"

        max_retries = 4
        for attempt in range(max_retries):
            try:
                if HAS_HTTPX:
                    if self._http_client is None:
                        self._http_client = httpx.Client(timeout=30.0)
                    resp = self._http_client.post(url, json=payload, headers=headers)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        retry_after = float(resp.headers.get("Retry-After", 0) or (0.5 * (2 ** attempt)))
                        time.sleep(min(15.0, retry_after + random.uniform(0.0, 0.2)))
                        continue
                    resp.raise_for_status()
                    body = resp.json()
                else:
                    req = urllib.request.Request(
                        url,
                        data=json.dumps(payload).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=30) as u_resp:
                        body = json.loads(u_resp.read().decode("utf-8"))

                items = sorted(body.get("data", []), key=lambda item: item.get("index", 0))
                vecs = [_l2_normalize([float(x) for x in item["embedding"]]) for item in items]
                if vecs:
                    self.dimensions = len(vecs[0])
                return vecs
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(0.5 * (2 ** attempt) + random.uniform(0.0, 0.2))
        return []

    def _embed_local_hash(self, text: str) -> list[float]:
        dims = self.dimensions
        vec = [0.0] * dims
        normalized = (text or "").lower().strip()
        if not normalized:
            return vec

        tokens = _TOKEN_RE.findall(normalized)
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.5))
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i:i + 3]}", 0.6))
        for i in range(len(tokens) - 1):
            features.append((f"bg:{tokens[i]}_{tokens[i + 1]}", 1.1))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dims
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        return _l2_normalize(vec)
