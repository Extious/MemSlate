"""Atomic fact extraction, contradiction supersession keys, expiry parsing, and chunking."""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from memslate.config import MemSlateConfig


@dataclass
class ExtractedFact:
    """Structured memory extracted from conversation or document text."""

    content: str
    category: str = "static"  # "static" (durable traits/preferences) | "dynamic" (current work/events)
    subject: str = "user"
    predicate: str = ""  # Non-empty predicate enables deterministic contradiction supersession
    object_value: str = ""
    buckets: list[str] = field(default_factory=list)
    expires_at: str | None = None


_SENTENCE_SPLIT_RE = re.compile(r"(?:[\n\r]+|(?<=[.!?。！？；;])\s+)")

# Heuristic patterns for offline / zero-API-key fact extraction & contradiction resolution
_PREDICATE_PATTERNS: list[tuple[re.Pattern[str], str, str, list[str]]] = [
    # Location / residence supersession (e.g. "I live in NYC" -> "I moved to SF")
    (
        re.compile(
            r"\b(?:i|user)\s+(?:just\s+)?(?:live|lives|reside|resides|moved|relocated)\s+(?:in|to)\s+([^.,;!\n]+)",
            re.IGNORECASE,
        ),
        "location",
        "static",
        ["preferences"],
    ),
    (
        re.compile(r"(?:我|用户)(?:现在|目前|刚)?(?:住在|定居在|搬到了|搬去)\s*([^，。；！\n]+)"),
        "location",
        "static",
        ["preferences"],
    ),
    # Role / employer
    (
        re.compile(
            r"\b(?:i\s+am|i'm|user\s+is|i\s+work\s+as)\s+(?:a|an)\s+([^.,;!\n]+)",
            re.IGNORECASE,
        ),
        "role",
        "static",
        ["work"],
    ),
    (
        re.compile(
            r"\b(?:i|user)\s+(?:work|works)\s+(?:at|for)\s+([^.,;!\n]+)",
            re.IGNORECASE,
        ),
        "employer",
        "static",
        ["work"],
    ),
    # Editor / IDE / OS / Theme single-slot preferences
    (
        re.compile(
            r"\b(?:i|user)\s+(?:switched\s+to|use|uses|prefer|prefers)\s+(dark\s+mode|light\s+mode)\b",
            re.IGNORECASE,
        ),
        "ui_theme",
        "static",
        ["preferences"],
    ),
    (
        re.compile(
            r"\b(?:my|user's)\s+primary\s+(?:language|editor|ide|database)\s+is\s+([^.,;!\n]+)",
            re.IGNORECASE,
        ),
        "primary_tool",
        "static",
        ["preferences", "work"],
    ),
    # General preferences (non-exclusive predicate="" unless narrowed)
    (
        re.compile(
            r"\b(?:i|user)\s+(?:love|loves|like|likes|prefer|prefers|hate|hates|dislike|dislikes|always\s+use)\s+([^.,;!\n]+)",
            re.IGNORECASE,
        ),
        "",
        "static",
        ["preferences"],
    ),
    (
        re.compile(r"(?:我|用户)(?:喜欢|偏好|习惯用|不喜欢|讨厌)\s*([^，。；！\n]+)"),
        "",
        "static",
        ["preferences"],
    ),
    # Dynamic / ongoing tasks
    (
        re.compile(
            r"\b(?:i\s+am|i'm|user\s+is|currently|working\s+on|debugging|building|migrating)\s+([^.,;!\n]+)",
            re.IGNORECASE,
        ),
        "",
        "dynamic",
        ["work"],
    ),
    (
        re.compile(r"(?:我|用户)?(?:正在|目前在|最近在)\s*([^，。；！\n]+)"),
        "",
        "dynamic",
        ["work"],
    ),
]

_TEMPORAL_EXPIRY_PATTERNS: list[tuple[re.Pattern[str], timedelta]] = [
    (re.compile(r"\b(?:tomorrow|明天)\b", re.IGNORECASE), timedelta(days=2)),
    (re.compile(r"\b(?:tonight|today|今晚|今天)\b", re.IGNORECASE), timedelta(days=1)),
    (re.compile(r"\b(?:this\s+week|本周|这周)\b", re.IGNORECASE), timedelta(days=7)),
    (re.compile(r"\bin\s+(\d+)\s+hours?\b", re.IGNORECASE), timedelta(hours=1)),
    (re.compile(r"\bin\s+(\d+)\s+days?\b", re.IGNORECASE), timedelta(days=1)),
]


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[str]:
    """Split source text into overlapping semantic/paragraph chunks without blocking on huge single lines."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            step = max(1, chunk_size - chunk_overlap)
            for start in range(0, len(para), step):
                piece = para[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                if start + chunk_size >= len(para):
                    break
        elif not current:
            current = para
        elif len(current) + 2 + len(para) <= chunk_size:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current)
            tail = current[-chunk_overlap:] if chunk_overlap > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail else para

    if current:
        chunks.append(current)
    return chunks


class ExtractionService:
    """Extracts atomic facts, profile buckets, contradiction keys, and temporal expiry."""

    def __init__(self, config: MemSlateConfig) -> None:
        self.config = config

    def extract_facts(
        self,
        content: str,
        supporting_context: str | None = None,
        reference_time: datetime | None = None,
        available_buckets: dict[str, str] | None = None,
    ) -> list[ExtractedFact]:
        now = reference_time or datetime.now(timezone.utc)
        buckets_map = available_buckets or {"preferences": "User preferences and habits"}

        if self.config.llm_provider.lower() == "openai" and self.config.llm_api_key:
            try:
                return self._extract_via_llm(content, supporting_context, now, buckets_map)
            except Exception:
                # Gracefully degrade to deterministic extraction if external endpoint fails
                pass

        return self._extract_heuristic(content, now, buckets_map)

    def _detect_expiry(self, sentence: str, now: datetime) -> str | None:
        for pat, base_delta in _TEMPORAL_EXPIRY_PATTERNS:
            m = pat.search(sentence)
            if m:
                if m.groups():
                    qty = max(1, int(m.group(1)))
                    exp = now + base_delta * qty
                else:
                    exp = now + base_delta
                return exp.isoformat()
        return None

    def _extract_heuristic(
        self,
        content: str,
        now: datetime,
        buckets_map: dict[str, str],
    ) -> list[ExtractedFact]:
        raw_parts = [s.strip(" -*\t") for s in _SENTENCE_SPLIT_RE.split(content or "") if s.strip(" -*\t")]
        facts: list[ExtractedFact] = []
        seen: set[str] = set()

        for sentence in raw_parts:
            if len(sentence) < 3:
                continue
            expires_at = self._detect_expiry(sentence, now)
            matched = False

            for pat, predicate, category, candidate_buckets in _PREDICATE_PATTERNS:
                m = pat.search(sentence)
                if m:
                    obj_val = m.group(1).strip()
                    effective_cat = "dynamic" if expires_at else category
                    matched_buckets = [b for b in candidate_buckets if b in buckets_map]
                    if "preferences" in buckets_map and (
                        "prefer" in sentence.lower()
                        or "love" in sentence.lower()
                        or "like" in sentence.lower()
                        or "喜欢" in sentence
                        or "偏好" in sentence
                    ):
                        if "preferences" not in matched_buckets:
                            matched_buckets.append("preferences")

                    norm_key = sentence.lower()
                    if norm_key not in seen:
                        seen.add(norm_key)
                        facts.append(
                            ExtractedFact(
                                content=sentence,
                                category=effective_cat,
                                subject="user",
                                predicate=predicate,
                                object_value=obj_val,
                                buckets=matched_buckets,
                                expires_at=expires_at,
                            )
                        )
                    matched = True
                    break

            if not matched and len(sentence) <= 300:
                norm_key = sentence.lower()
                if norm_key not in seen:
                    seen.add(norm_key)
                    cat = "dynamic" if expires_at else "static"
                    matched_buckets: list[str] = []
                    for b_name, b_desc in buckets_map.items():
                        keywords = [w.lower() for w in re.findall(r"[a-zA-Z]{4,}", f"{b_name} {b_desc}")]
                        if any(kw in norm_key for kw in keywords):
                            matched_buckets.append(b_name)
                    facts.append(
                        ExtractedFact(
                            content=sentence,
                            category=cat,
                            subject="user",
                            predicate="",
                            object_value="",
                            buckets=matched_buckets,
                            expires_at=expires_at,
                        )
                    )

        return facts

    def _extract_via_llm(
        self,
        content: str,
        supporting_context: str | None,
        now: datetime,
        buckets_map: dict[str, str],
    ) -> list[ExtractedFact]:
        url = self.config.llm_base_url.rstrip("/") + "/chat/completions"
        system_prompt = (
            "Extract concise, self-contained atomic facts from the input. "
            "Return JSON with key 'facts' containing a list of objects with keys: "
            "'content' (string), 'category' ('static' or 'dynamic'), "
            "'subject' (e.g. 'user'), 'predicate' (canonical single-value slot like 'location', "
            "'employer', 'role', 'ui_theme' if exclusive, else ''), "
            "'object_value' (string), 'buckets' (subset of provided bucket names), "
            "and 'expires_at' (ISO-8601 UTC timestamp if temporary, else null). "
            f"Current UTC time: {now.isoformat()}. Available buckets: {json.dumps(buckets_map)}."
        )
        user_msg = content if not supporting_context else f"Context: {supporting_context}\n\nContent:\n{content}"
        payload: dict[str, Any] = {
            "model": self.config.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.llm_api_key}",
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw_content = data["choices"][0]["message"]["content"]
        parsed = json.loads(raw_content)
        results: list[ExtractedFact] = []
        for item in parsed.get("facts", []):
            fact_text = str(item.get("content", "")).strip()
            if not fact_text:
                continue
            results.append(
                ExtractedFact(
                    content=fact_text,
                    category="dynamic" if item.get("category") == "dynamic" else "static",
                    subject=str(item.get("subject") or "user"),
                    predicate=str(item.get("predicate") or ""),
                    object_value=str(item.get("object_value") or ""),
                    buckets=[b for b in item.get("buckets", []) if b in buckets_map],
                    expires_at=item.get("expires_at") or None,
                )
            )
        return results
