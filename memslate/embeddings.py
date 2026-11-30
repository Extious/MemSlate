"""Pluggable embedding providers (OpenAI-compatible HTTP + zero-dependency local L2 vectors)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import urllib.request
from typing import Sequence

from memslate.config import MemSlateConfig

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def pack_vector(vec: Sequence[float]) -> bytes:
    """Serialize float vector into compact little-endian float32 bytes."""
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    """Deserialize little-endian float32 bytes into a Python float list."""
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity in [0.0, 1.0] for L2-normalized or arbitrary vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    raw = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    return max(0.0, min(1.0, raw))


class EmbeddingService:
    """Generates dense float embeddings using either local feature hashing or an OpenAI-compatible API."""

    def __init__(self, config: MemSlateConfig) -> None:
        self.config = config
        self.dimensions = max(32, config.embedding_dimensions)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.config.embedding_provider.lower() == "openai" and self.config.embedding_base_url:
            return self._embed_openai(texts)
        return [self._embed_local(t) for t in texts]

    def embed_one(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def _embed_local(self, text: str) -> list[float]:
        """Deterministic signed feature-hashing over words, bigrams, and character 3-grams (CJK + Latin)."""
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

        # Project into positive-friendly unit sphere so related texts yield smooth cosine scores
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            vec = [v / norm for v in vec]
        return vec

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        url = self.config.embedding_base_url.rstrip("/") + "/embeddings"
        payload: dict[str, object] = {
            "model": self.config.embedding_model,
            "input": texts,
        }
        if self.config.embedding_dimensions > 0:
            payload["dimensions"] = self.config.embedding_dimensions

        headers = {"Content-Type": "application/json"}
        if self.config.embedding_api_key:
            headers["Authorization"] = f"Bearer {self.config.embedding_api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        items = sorted(body.get("data", []), key=lambda item: item.get("index", 0))
        return [list(map(float, item["embedding"])) for item in items]
