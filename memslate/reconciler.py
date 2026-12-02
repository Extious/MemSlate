"""Two-stage LLM + neural semantic Memory Reconciler (ADD/UPDATE/SUPERSEDE/DELETE/NOOP) & Entity Disambiguator."""

from __future__ import annotations

import json
import random
import re
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Callable

from memslate.embeddings import cosine_similarity

if TYPE_CHECKING:
    from memslate.engine import MemSlateEngine

try:
    import httpx

    HAS_HTTPX = True
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]
    HAS_HTTPX = False


# Canonical cross-alias dictionary (augmented dynamically via `entity_aliases` SQLite table)
BUILTIN_ENTITY_ALIASES: dict[str, str] = {
    "nyc": "new york",
    "new york city": "new york",
    "manhattan": "new york",
    "sf": "san francisco",
    "san fran": "san francisco",
    "bay area": "san francisco",
    "la": "los angeles",
    "hk": "hong kong",
    "hksar": "hong kong",
    "魔都": "上海",
    "帝都": "北京",
    "鹏城": "深圳",
    "羊城": "广州",
    "pg": "postgresql",
    "postgres": "postgresql",
    "psql": "postgresql",
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "golang": "go",
    "vscode": "vs code",
    "visual studio code": "vs code",
    "aws": "amazon web services",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
}


@dataclass
class CandidateFact:
    content: str
    category: str = "static"
    subject: str = "user"
    predicate: str = ""
    object_value: str = ""
    old_object_value: str = ""  # Populated on explicit "migrated from X to Y" / "switched from X to Y"
    is_retraction: bool = False  # Populated on "forget that..." / "no longer..."
    buckets: list[str] = field(default_factory=list)
    expires_at: str | None = None
    aliases: dict[str, str] = field(default_factory=dict)


@dataclass
class ReconcileDecision:
    action: str  # "ADD" | "UPDATE" | "SUPERSEDE" | "DELETE" | "NOOP"
    fact: CandidateFact
    target_memory_id: str | None = None
    merged_content: str | None = None
    reason: str = ""


_SENTENCE_SPLIT_RE = re.compile(r"(?:[\n\r]+|(?<=[.!?。！？；;])\s+)")
_ALIAS_DEF_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,3})\s*\("
    r"(?i:also\s+known\s+as|aka|abbr\.?|简称)\s*([A-Za-z0-9_\u4e00-\u9fff-]{2,20})\)"
)
_PRONOUN_START_RE = re.compile(r"^(He|She|They)\b")
_NAMED_SUBJ_RE = re.compile(r"^([A-Z][a-zA-Z0-9_-]+(?:\s+[A-Z][a-zA-Z0-9_-]+){0,2})\s+(?:works|lives|moved|leads|manages|joined|uses|reports)\b")

_TRANSITION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # "migrated/switched/moved from OLD to NEW"
    (
        re.compile(
            r"\b(?:migrated|switched|moved|transitioned|relocated)\s+(?:off|from)\s+"
            r"([A-Za-z0-9_.\s-]{2,35}?)\s+(?:onto|to|into)\s+([^.,;!\n]+)",
            re.IGNORECASE,
        ),
        "stack_or_location",
    ),
    (
        re.compile(r"从\s*([^，。；\s]{1,20})\s*(?:迁移到|切换到|换成了|搬到了)\s*([^，。；！\n]+)"),
        "stack_or_location",
    ),
]

_RETRACTION_RE = re.compile(
    r"^(?:forget\s+that|delete\s+memory\s+that|i\s+no\s+longer|we\s+no\s+longer|stopped\s+using|不再使用|忘记|删除关于)\s+(.+)",
    re.IGNORECASE,
)

_SLOT_PATTERNS: list[tuple[re.Pattern[str], str, str, list[str]]] = [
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
    (
        re.compile(r"\b(?:i\s+am|i'm|user\s+is|i\s+work\s+as)\s+(?:a|an)\s+([^.,;!\n]+)", re.IGNORECASE),
        "role",
        "static",
        ["work"],
    ),
    (
        re.compile(r"\b(?:i|user)\s+(?:work|works)\s+(?:at|for)\s+([^.,;!\n]+)", re.IGNORECASE),
        "employer",
        "static",
        ["work"],
    ),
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
        re.compile(r"\b(?:my|user's)\s+primary\s+(?:language|editor|ide|database)\s+is\s+([^.,;!\n]+)", re.IGNORECASE),
        "primary_tool",
        "static",
        ["preferences", "work"],
    ),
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
    (
        re.compile(
            r"\b(?:currently|working\s+on|debugging|building|migrating|preparing)\s+([^.,;!\n]+)",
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


class EntityResolver:
    """Resolves entity aliases (`NYC` -> `new york`, `PG` -> `postgresql`) and persists custom namespace aliases."""

    def __init__(self, engine: "MemSlateEngine") -> None:
        self.engine = engine

    @staticmethod
    def normalize(raw: str) -> str:
        return re.sub(r"\s+", " ", (raw or "").strip(" .,;:\"'()[]")).lower()

    def register_alias(self, namespace: str, alias: str, canonical: str, ts: str) -> None:
        a_norm = self.normalize(alias)
        c_norm = self.normalize(canonical)
        if not a_norm or not c_norm or a_norm == c_norm:
            return
        c_norm = BUILTIN_ENTITY_ALIASES.get(c_norm, c_norm)
        self.engine.store.execute(
            """
            INSERT INTO entity_aliases (namespace, alias_norm, canonical_name, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(namespace, alias_norm) DO UPDATE SET canonical_name = excluded.canonical_name
            """,
            (namespace, a_norm, c_norm, ts),
        )

    def resolve(self, namespace: str, raw_name: str) -> str:
        norm = self.normalize(raw_name)
        if not norm:
            return ""
        if norm in BUILTIN_ENTITY_ALIASES:
            return BUILTIN_ENTITY_ALIASES[norm]
        row = self.engine.store.execute(
            "SELECT canonical_name FROM entity_aliases WHERE namespace = ? AND alias_norm = ?",
            (namespace, norm),
        ).fetchone()
        if row is not None:
            return str(row["canonical_name"])
        return norm


class MemoryReconciler:
    """
    Production Two-Stage Memory Reconciler:
    Stage 1: Extract atomic candidate facts, temporal expiry, pronoun coreference, and entity aliases.
    Stage 2: Retrieve Top-K semantically related active memories and judge ADD / UPDATE / SUPERSEDE / DELETE / NOOP.
    """

    def __init__(
        self,
        engine: "MemSlateEngine",
        llm_judge_fn: Callable[[list[CandidateFact], list[dict[str, Any]]], list[ReconcileDecision]] | None = None,
    ) -> None:
        self.engine = engine
        self.config = engine.config
        self.resolver = EntityResolver(engine)
        self.llm_judge_fn = llm_judge_fn
        self._http_client: Any = None

    def close(self) -> None:
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None

    # ------------------------------------------------------------------
    # Stage 1: Candidate Extraction + Pronoun Coreference + Alias Learning
    # ------------------------------------------------------------------
    def extract_candidates(
        self,
        namespace: str,
        content: str,
        supporting_context: str | None = None,
        reference_time: datetime | None = None,
        available_buckets: dict[str, str] | None = None,
    ) -> list[CandidateFact]:
        now = reference_time or datetime.now(timezone.utc)
        buckets_map = available_buckets or {"preferences": "User preferences"}
        ts = now.isoformat()

        # Harvest explicit inline alias definitions e.g. "Project Apollo (aka PA)"
        for m in _ALIAS_DEF_RE.finditer(content or ""):
            full_name, short_alias = m.group(1).strip(), m.group(2).strip()
            self.resolver.register_alias(namespace, short_alias, full_name, ts)

        provider = self.config.llm_provider.lower()
        if provider in ("auto", "openai") and self.config.llm_api_key:
            try:
                llm_facts = self._extract_stage1_llm(namespace, content, supporting_context, now, buckets_map)
                if llm_facts:
                    return llm_facts
            except Exception:
                if provider == "openai":
                    pass

        return self._extract_stage1_syntactic(namespace, content, now, buckets_map)

    def _detect_expiry(self, sentence: str, now: datetime) -> str | None:
        for pat, base_delta in _TEMPORAL_EXPIRY_PATTERNS:
            m = pat.search(sentence)
            if m:
                qty = max(1, int(m.group(1))) if m.groups() else 1
                return (now + base_delta * qty).isoformat()
        return None

    def _extract_stage1_syntactic(
        self,
        namespace: str,
        content: str,
        now: datetime,
        buckets_map: dict[str, str],
    ) -> list[CandidateFact]:
        raw_parts = [s.strip(" -*\t") for s in _SENTENCE_SPLIT_RE.split(content or "") if s.strip(" -*\t")]
        candidates: list[CandidateFact] = []
        seen: set[str] = set()
        last_named_subject: str | None = None

        for sentence in raw_parts:
            if len(sentence) < 3:
                continue

            # Pronoun coreference resolution ("Alice works at Acme. She lives in NYC." -> "Alice lives in NYC.")
            if last_named_subject and _PRONOUN_START_RE.match(sentence):
                sentence = _PRONOUN_START_RE.sub(last_named_subject, sentence, count=1)
            else:
                subj_match = _NAMED_SUBJ_RE.match(sentence)
                if subj_match and subj_match.group(1).lower() not in ("he", "she", "they", "i", "we", "user"):
                    last_named_subject = subj_match.group(1)

            norm_key = sentence.lower()
            if norm_key in seen:
                continue
            seen.add(norm_key)

            expires_at = self._detect_expiry(sentence, now)

            # 1. Explicit retraction / forget intent
            ret_match = _RETRACTION_RE.match(sentence)
            if ret_match:
                target_phrase = ret_match.group(1).strip(" .。!")
                candidates.append(
                    CandidateFact(
                        content=target_phrase,
                        category="static",
                        is_retraction=True,
                    )
                )
                continue

            # 2. Explicit migration / switch transition ("migrated from AWS to GCP")
            trans_matched = False
            for t_pat, t_pred in _TRANSITION_PATTERNS:
                tm = t_pat.search(sentence)
                if tm:
                    old_val = self.resolver.resolve(namespace, tm.group(1))
                    new_val = self.resolver.resolve(namespace, tm.group(2))
                    candidates.append(
                        CandidateFact(
                            content=sentence,
                            category="static",
                            subject="user",
                            predicate=t_pred,
                            object_value=new_val,
                            old_object_value=old_val,
                            buckets=[b for b in ("preferences", "work") if b in buckets_map],
                            expires_at=expires_at,
                        )
                    )
                    trans_matched = True
                    break
            if trans_matched:
                continue

            # 3. Structured slot & preference patterns
            slot_matched = False
            for pat, pred, cat, cand_buckets in _SLOT_PATTERNS:
                sm = pat.search(sentence)
                if sm:
                    raw_obj = sm.group(1).strip()
                    canon_obj = self.resolver.resolve(namespace, raw_obj)
                    matched_buckets = [b for b in cand_buckets if b in buckets_map]
                    if "preferences" in buckets_map and any(
                        w in norm_key for w in ("prefer", "love", "like", "喜欢", "偏好")
                    ):
                        if "preferences" not in matched_buckets:
                            matched_buckets.append("preferences")
                    candidates.append(
                        CandidateFact(
                            content=sentence,
                            category="dynamic" if expires_at else cat,
                            subject="user",
                            predicate=pred,
                            object_value=canon_obj,
                            buckets=matched_buckets,
                            expires_at=expires_at,
                        )
                    )
                    slot_matched = True
                    break

            if not slot_matched and len(sentence) <= 350:
                matched_buckets = []
                for b_name, b_desc in buckets_map.items():
                    kws = [w.lower() for w in re.findall(r"[a-zA-Z]{4,}", f"{b_name} {b_desc}")]
                    if any(kw in norm_key for kw in kws):
                        matched_buckets.append(b_name)
                candidates.append(
                    CandidateFact(
                        content=sentence,
                        category="dynamic" if expires_at else "static",
                        subject=self.resolver.resolve(namespace, last_named_subject) if last_named_subject else "user",
                        buckets=matched_buckets,
                        expires_at=expires_at,
                    )
                )

        return candidates

    # ------------------------------------------------------------------
    # Stage 2: Top-K Semantic Recall + Reconciliation Judge
    # ------------------------------------------------------------------
    def reconcile(
        self,
        namespace: str,
        candidates: list[CandidateFact],
        group_name: str | None = None,
    ) -> list[ReconcileDecision]:
        if not candidates:
            return []

        # Gather Top-K semantically related active memories across all candidates
        existing_pool: dict[str, dict[str, Any]] = {}
        cand_vecs = self.engine.embedder.embed_many([c.content for c in candidates])

        all_active = self.engine.store.execute(
            """
            SELECT id, content, category, subject, predicate, object_value, embedding
            FROM memories
            WHERE namespace = ? AND status = 'active' AND id NOT LIKE 'aggregated_%'
              AND COALESCE(group_name, '') = COALESCE(?, '')
            """,
            (namespace, group_name),
        ).fetchall()

        fallback_pairs = [(str(r["id"]), bytes(r["embedding"])) for r in all_active]
        row_by_id = {str(r["id"]): r for r in all_active}

        for c_obj, c_vec in zip(candidates, cand_vecs):
            knn = self.engine.store.vec_index.search_knn(
                namespace,
                c_vec,
                item_type="memory",
                top_k=self.config.reconcile_top_k,
                fallback_rows=fallback_pairs,
            )
            for mid, sim in knn:
                if mid in row_by_id:
                    r = row_by_id[mid]
                    existing_pool[mid] = {
                        "id": mid,
                        "memory": str(r["content"]),
                        "category": str(r["category"]),
                        "subject": str(r["subject"]),
                        "predicate": str(r["predicate"]),
                        "object_value": str(r["object_value"]),
                        "vec": c_vec,
                        "row_emb": bytes(r["embedding"]),
                    }
            # Also pull any active memory sharing the same (subject, predicate) slot
            if c_obj.predicate:
                for r in all_active:
                    if str(r["subject"]) == c_obj.subject and str(r["predicate"]) == c_obj.predicate:
                        mid = str(r["id"])
                        existing_pool.setdefault(
                            mid,
                            {
                                "id": mid,
                                "memory": str(r["content"]),
                                "category": str(r["category"]),
                                "subject": str(r["subject"]),
                                "predicate": str(r["predicate"]),
                                "object_value": str(r["object_value"]),
                                "row_emb": bytes(r["embedding"]),
                            },
                        )

            # Pull active memories referenced by explicit transitions ("migrated from AWS to GCP") or retractions
            if c_obj.old_object_value or c_obj.is_retraction:
                target_canon = (
                    c_obj.old_object_value.lower()
                    if c_obj.old_object_value
                    else self.resolver.resolve(namespace, c_obj.content).lower()
                )
                alias_terms = {target_canon} if target_canon else set()
                for a_k, a_v in BUILTIN_ENTITY_ALIASES.items():
                    if a_v == target_canon and len(a_k) >= 2:
                        alias_terms.add(a_k)
                if target_canon:
                    alias_rows = self.engine.store.execute(
                        "SELECT alias_norm FROM entity_aliases WHERE namespace = ? AND canonical_name = ?",
                        (namespace, target_canon),
                    ).fetchall()
                    for ar in alias_rows:
                        alias_terms.add(str(ar["alias_norm"]).lower())

                for r in all_active:
                    r_text = str(r["content"]).lower()
                    r_obj = self.resolver.resolve(namespace, str(r["object_value"])).lower()
                    if (r_obj and r_obj in alias_terms) or any(term and term in r_text for term in alias_terms):
                        mid = str(r["id"])
                        existing_pool.setdefault(
                            mid,
                            {
                                "id": mid,
                                "memory": str(r["content"]),
                                "category": str(r["category"]),
                                "subject": str(r["subject"]),
                                "predicate": str(r["predicate"]),
                                "object_value": str(r["object_value"]),
                                "row_emb": bytes(r["embedding"]),
                            },
                        )

        existing_list = list(existing_pool.values())

        # Allow injected LLM/custom judge (or live OpenAI judge when API key configured)
        if self.llm_judge_fn is not None:
            return self.llm_judge_fn(candidates, existing_list)

        provider = self.config.llm_provider.lower()
        if provider in ("auto", "openai") and self.config.llm_api_key and existing_list:
            try:
                return self._judge_via_llm(candidates, existing_list)
            except Exception:
                pass

        return self._judge_semantic_and_graph(namespace, candidates, cand_vecs, existing_list)

    def _judge_semantic_and_graph(
        self,
        namespace: str,
        candidates: list[CandidateFact],
        cand_vecs: list[list[float]],
        existing_list: list[dict[str, Any]],
    ) -> list[ReconcileDecision]:
        from memslate.embeddings import unpack_vector

        decisions: list[ReconcileDecision] = []
        for cand, c_vec in zip(candidates, cand_vecs):
            # Case A: Retraction / DELETE ("Forget that I use Jenkins" / "I no longer eat dairy")
            if cand.is_retraction:
                best_id = None
                best_sim = 0.0
                cand_norm = self.resolver.resolve(namespace, cand.content)
                for ex in existing_list:
                    sim = cosine_similarity(c_vec, unpack_vector(ex["row_emb"]))
                    if cand_norm in ex["memory"].lower():
                        sim = max(sim, 0.85)
                    if sim > best_sim:
                        best_sim = sim
                        best_id = ex["id"]
                if best_id and best_sim >= 0.40:
                    decisions.append(
                        ReconcileDecision(
                            action="DELETE",
                            fact=cand,
                            target_memory_id=best_id,
                            reason="Explicit user retraction/forgetting",
                        )
                    )
                else:
                    decisions.append(ReconcileDecision(action="NOOP", fact=cand, reason="Nothing matched retraction"))
                continue

            # Case B: Explicit transition ("We migrated off AWS onto GCP")
            if cand.old_object_value:
                old_canon = cand.old_object_value.lower()
                matched_old_id = None
                for ex in existing_list:
                    ex_text_lower = ex["memory"].lower()
                    ex_obj_canon = self.resolver.resolve(namespace, ex.get("object_value", ""))
                    if (
                        old_canon in ex_text_lower
                        or ex_obj_canon == old_canon
                        or any(
                            alias in ex_text_lower
                            for alias, canon in BUILTIN_ENTITY_ALIASES.items()
                            if canon == old_canon and len(alias) >= 2
                        )
                    ):
                        matched_old_id = ex["id"]
                        break
                if matched_old_id:
                    decisions.append(
                        ReconcileDecision(
                            action="SUPERSEDE",
                            fact=cand,
                            target_memory_id=matched_old_id,
                            reason=f"Transitioned from '{cand.old_object_value}' to '{cand.object_value}'",
                        )
                    )
                    continue

            # Case C: Slot-level or high-similarity semantic comparison
            best_ex: dict[str, Any] | None = None
            best_sim = 0.0
            slot_conflict_ex: dict[str, Any] | None = None

            for ex in existing_list:
                sim = cosine_similarity(c_vec, unpack_vector(ex["row_emb"]))
                if sim > best_sim:
                    best_sim = sim
                    best_ex = ex

                if cand.predicate and ex["predicate"] == cand.predicate and ex["subject"] == cand.subject:
                    ex_obj_canon = self.resolver.resolve(namespace, ex["object_value"])
                    cand_obj_canon = self.resolver.resolve(namespace, cand.object_value)
                    if ex_obj_canon == cand_obj_canon:
                        # Alias-equivalent duplicate! E.g. "I live in NYC" vs "I live in New York City"
                        best_ex = ex
                        best_sim = 1.0
                        break
                    else:
                        slot_conflict_ex = ex

            if best_ex is not None and best_sim >= 0.93:
                decisions.append(
                    ReconcileDecision(
                        action="NOOP",
                        fact=cand,
                        target_memory_id=best_ex["id"],
                        reason="Semantically equivalent memory already active",
                    )
                )
            elif slot_conflict_ex is not None:
                decisions.append(
                    ReconcileDecision(
                        action="SUPERSEDE",
                        fact=cand,
                        target_memory_id=slot_conflict_ex["id"],
                        reason=f"Updated exclusive slot '{cand.predicate}'",
                    )
                )
            else:
                decisions.append(ReconcileDecision(action="ADD", fact=cand, reason="Novel fact"))

        return decisions

    # ------------------------------------------------------------------
    # Live OpenAI-Compatible Stage 1 & Stage 2 Calls (with retry)
    # ------------------------------------------------------------------
    def _post_chat_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        url = self.config.llm_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config.llm_model,
            "messages": messages,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.llm_api_key}",
        }
        for attempt in range(3):
            try:
                if HAS_HTTPX:
                    if self._http_client is None:
                        self._http_client = httpx.Client(timeout=40.0)
                    resp = self._http_client.post(url, json=payload, headers=headers)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        time.sleep(0.5 * (2 ** attempt) + random.uniform(0, 0.2))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                else:
                    req = urllib.request.Request(
                        url,
                        data=json.dumps(payload).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=40) as u_resp:
                        data = json.loads(u_resp.read().decode("utf-8"))
                return json.loads(data["choices"][0]["message"]["content"])
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.5 * (2 ** attempt))
        return {}

    def _extract_stage1_llm(
        self,
        namespace: str,
        content: str,
        supporting_context: str | None,
        now: datetime,
        buckets_map: dict[str, str],
    ) -> list[CandidateFact]:
        sys_prompt = (
            "Extract atomic, self-contained facts (resolving pronouns to explicit entity names). "
            "Return JSON {'facts': [{'content': str, 'category': 'static'|'dynamic', 'subject': str, "
            "'predicate': str, 'object_value': str, 'old_object_value': str, 'is_retraction': bool, "
            "'buckets': [str], 'expires_at': str|null, 'aliases': {alias: canonical}}]}. "
            f"Current UTC: {now.isoformat()}. Buckets: {json.dumps(buckets_map)}."
        )
        user_msg = content if not supporting_context else f"Context: {supporting_context}\n\nInput:\n{content}"
        parsed = self._post_chat_json(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}]
        )
        out: list[CandidateFact] = []
        ts = now.isoformat()
        for item in parsed.get("facts", []):
            txt = str(item.get("content") or "").strip()
            if not txt:
                continue
            aliases = item.get("aliases") if isinstance(item.get("aliases"), dict) else {}
            for a_k, a_v in aliases.items():
                self.resolver.register_alias(namespace, str(a_k), str(a_v), ts)
            out.append(
                CandidateFact(
                    content=txt,
                    category="dynamic" if item.get("category") == "dynamic" else "static",
                    subject=self.resolver.resolve(namespace, str(item.get("subject") or "user")),
                    predicate=str(item.get("predicate") or ""),
                    object_value=self.resolver.resolve(namespace, str(item.get("object_value") or "")),
                    old_object_value=self.resolver.resolve(namespace, str(item.get("old_object_value") or "")),
                    is_retraction=bool(item.get("is_retraction", False)),
                    buckets=[b for b in (item.get("buckets") or []) if b in buckets_map],
                    expires_at=item.get("expires_at") or None,
                    aliases=aliases,
                )
            )
        return out

    def _judge_via_llm(
        self,
        candidates: list[CandidateFact],
        existing_list: list[dict[str, Any]],
    ) -> list[ReconcileDecision]:
        existing_slim = [{"id": e["id"], "memory": e["memory"]} for e in existing_list]
        cand_slim = [{"index": idx, "content": c.content, "is_retraction": c.is_retraction} for idx, c in enumerate(candidates)]
        sys_prompt = (
            "You are a Memory Reconciliation Judge. Compare new candidate facts against existing active memories. "
            "For each candidate index, output one action:\n"
            "- 'ADD': genuinely new fact\n"
            "- 'NOOP': already captured by an existing memory (set target_memory_id)\n"
            "- 'SUPERSEDE': contradicts or updates an outdated existing memory (set target_memory_id)\n"
            "- 'UPDATE': merges complementary detail into an existing memory (set target_memory_id and merged_content)\n"
            "- 'DELETE': user retracted an existing memory (set target_memory_id)\n"
            "Return JSON: {'decisions': [{'index': int, 'action': str, 'target_memory_id': str|null, "
            "'merged_content': str|null, 'reason': str}]}."
        )
        parsed = self._post_chat_json(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps({"existing": existing_slim, "candidates": cand_slim})},
            ]
        )
        by_idx = {int(d["index"]): d for d in parsed.get("decisions", []) if "index" in d}
        decisions: list[ReconcileDecision] = []
        valid_ids = {e["id"] for e in existing_list}
        for idx, cand in enumerate(candidates):
            d = by_idx.get(idx)
            if not d:
                decisions.append(ReconcileDecision(action="ADD", fact=cand))
                continue
            act = str(d.get("action") or "ADD").upper()
            if act not in ("ADD", "UPDATE", "SUPERSEDE", "DELETE", "NOOP"):
                act = "ADD"
            tid = d.get("target_memory_id")
            if tid not in valid_ids:
                tid = None
                if act in ("UPDATE", "SUPERSEDE", "DELETE"):
                    act = "ADD" if not cand.is_retraction else "NOOP"
            decisions.append(
                ReconcileDecision(
                    action=act,
                    fact=cand,
                    target_memory_id=tid,
                    merged_content=d.get("merged_content"),
                    reason=str(d.get("reason") or ""),
                )
            )
        return decisions
