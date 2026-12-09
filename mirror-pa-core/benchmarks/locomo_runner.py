"""Anti-Hype LoCoMo (10 dialogues, 1,986 QA) Benchmark Runner for mirror-pa-core.

Features:
- Zero third-party dependencies (Python 3.10+ stdlib only).
- Downloads & parses official `snap-research/locomo` (`data/locomo10.json`) including
  `blip_caption` photo annotations, multi-ID evidence strings, and session timestamps.
- Head-to-head apples-to-apples comparison: `mirror-pa-core` vs `Pure-RAG` baseline
  (exact same turn formatting, `top_k`, embedding model, answer prompt, and judge).
- 5-stage funnel attribution:
    Stage 1: Ingest & Consolidation (time, DB size, item counts)
    Stage 2: Retrieval Evidence Recall (`any_hit@K`, `full_recall@K`, `mrr`, latency p50/p95)
    Stage 3: Gate / Context Preservation (did `rendered_context` keep retrieved evidence?)
    Stage 4: End-to-End QA (`token_f1`, `exact_match`, `llm_judge_acc`, `adversarial_abstention`)
    Stage 5: Failure Attribution (`missed_all_evidence`, `partial_evidence_only`, `gate_dropped`, `reasoning_error`, `adv_hallucination`)
- Persistent SQLite checkpoint/cache (`benchmarks/cache/locomo_cache.db`) for zero-waste resume.

Usage:
  # 1) Offline / zero-API retrieval funnel on full 10 dialogues (1,986 QAs):
  PYTHONPATH=src python3 -m benchmarks.locomo_runner --mode retrieval --top-k 8

  # 2) Retrieval funnel with real Embedding (e.g. DashScope text-embedding-v4):
  MEMORY_EMBEDDING_API_KEY=... PYTHONPATH=src python3 -m benchmarks.locomo_runner --mode retrieval --top-k 8 --use-embedding

  # 3) Full End-to-End QA + LLM-as-a-Judge (with checkpoint resume):
  MEMORY_LLM_API_KEY=... MEMORY_LLM_BASE_URL=... MEMORY_LLM_MODEL=... \
  MEMORY_EMBEDDING_API_KEY=... \
  PYTHONPATH=src python3 -m benchmarks.locomo_runner --mode full --top-k 8 --use-embedding --consolidate offline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import string
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

# Allow running both as `python -m benchmarks.locomo_runner` and directly
PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "src"))

from agent_memory.component import MemoryComponent, MemoryHub  # noqa: E402
from agent_memory.providers import EmbeddingClient, EmbeddingConfig, LLMClient, LLMConfig  # noqa: E402
from agent_memory.store import (  # noqa: E402
    _normalize_f32,
    _ngram_counter,
    _sparse_cosine,
    _unit_dot,
    tokenize_for_fts,
)

LOCOMO_OFFICIAL_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"

CATEGORY_NAMES: dict[int, str] = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}

ABSTENTION_CUES = (
    "not mentioned",
    "no information",
    "cannot be determined",
    "can't be determined",
    "not provided",
    "not stated",
    "not specified",
    "unknown",
    "does not mention",
    "doesn't mention",
    "did not mention",
    "didn't mention",
    "no record",
    "unanswerable",
    "未提及",
    "没有提到",
    "无法确定",
    "无相关信息",
)


# ── Data Models & Official LoCoMo Parser ──

@dataclass
class LoCoMoTurn:
    dia_id: str
    session_idx: int
    session_date_raw: str
    timestamp: datetime
    speaker: str
    text: str
    formatted: str


@dataclass
class LoCoMoQA:
    qa_idx: int
    category: int
    category_name: str
    question: str
    answer: str
    adversarial_answer: str
    evidence_ids: list[str]


@dataclass
class LoCoMoConversation:
    sample_id: str
    conv_idx: int
    turns: list[LoCoMoTurn]
    qas: list[LoCoMoQA]
    eval_now: datetime


def parse_evidence_ids(raw_evidence: Any) -> list[str]:
    """Extract canonical dialog IDs like 'D1:3' even when semicolon/space concatenated."""
    if not raw_evidence:
        return []
    items = raw_evidence if isinstance(raw_evidence, list) else [str(raw_evidence)]
    seen: set[str] = set()
    out: list[str] = []
    for entry in items:
        for m in re.findall(r"D\d+:\d+", str(entry)):
            if m not in seen:
                seen.add(m)
                out.append(m)
    return out


def parse_locomo_datetime(raw: str, fallback: datetime) -> datetime:
    """Parse LoCoMo session timestamps like '1:56 pm on 8 May, 2023' into UTC datetime."""
    s = re.sub(r"\s+", " ", (raw or "").strip())
    if not s:
        return fallback
    # Normalize lowercase am/pm and optional comma
    s_norm = re.sub(r"\b(am|pm)\b", lambda m: m.group(1).upper(), s, flags=re.IGNORECASE)
    formats = (
        "%I:%M %p on %d %B, %Y",
        "%I:%M %p on %d %b, %Y",
        "%I:%M %p on %d %B %Y",
        "%I:%M %p on %B %d, %Y",
        "%H:%M on %d %B, %Y",
        "%d %B, %Y",
        "%Y-%m-%d",
    )
    for fmt in formats:
        try:
            return datetime.strptime(s_norm, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return fallback


def ensure_locomo_dataset(data_path: Path) -> Path:
    if data_path.is_file() and data_path.stat().st_size > 0:
        return data_path
    data_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(LOCOMO_OFFICIAL_URL, headers={"User-Agent": "mirror-pa-core-bench/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        blob = resp.read()
    tmp = data_path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, data_path)
    return data_path


def load_locomo(data_path: Path) -> list[LoCoMoConversation]:
    raw_list = json.loads(data_path.read_text(encoding="utf-8"))
    convs: list[LoCoMoConversation] = []
    for c_idx, item in enumerate(raw_list):
        sample_id = str(item.get("sample_id") or f"conv_{c_idx}")
        c_dict = item["conversation"]
        session_nums = sorted(
            int(m.group(1))
            for k in c_dict
            if (m := re.fullmatch(r"session_(\d+)", k)) is not None
        )
        turns: list[LoCoMoTurn] = []
        last_ts = datetime(2023, 5, 1, 12, 0, tzinfo=timezone.utc)
        for s_num in session_nums:
            raw_dt = str(c_dict.get(f"session_{s_num}_date_time") or "")
            base_ts = parse_locomo_datetime(raw_dt, fallback=last_ts + timedelta(days=3))
            last_ts = base_ts
            for t_idx, turn in enumerate(c_dict[f"session_{s_num}"]):
                dia_id = str(turn.get("dia_id") or f"D{s_num}:{t_idx + 1}")
                speaker = str(turn.get("speaker") or "Speaker").strip()
                text = str(turn.get("text") or "").strip()
                caption = str(turn.get("blip_caption") or "").strip()
                formatted = f"{speaker}: {text}" + (f" [Photo: {caption}]" if caption else "")
                turns.append(
                    LoCoMoTurn(
                        dia_id=dia_id,
                        session_idx=s_num,
                        session_date_raw=raw_dt,
                        timestamp=base_ts + timedelta(seconds=t_idx * 30),
                        speaker=speaker,
                        text=text,
                        formatted=formatted,
                    )
                )

        qas: list[LoCoMoQA] = []
        for q_idx, q in enumerate(item.get("qa") or []):
            cat = int(q["category"])
            qas.append(
                LoCoMoQA(
                    qa_idx=q_idx,
                    category=cat,
                    category_name=CATEGORY_NAMES.get(cat, f"cat_{cat}"),
                    question=str(q.get("question") or "").strip(),
                    answer=str(q.get("answer") or "").strip(),
                    adversarial_answer=str(q.get("adversarial_answer") or "").strip(),
                    evidence_ids=parse_evidence_ids(q.get("evidence")),
                )
            )
        eval_now = (turns[-1].timestamp + timedelta(days=1)) if turns else last_ts
        convs.append(LoCoMoConversation(sample_id=sample_id, conv_idx=c_idx, turns=turns, qas=qas, eval_now=eval_now))
    return convs


# ── Official-style Token F1 & Exact Match Normalization ──

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(s: str) -> str:
    s = str(s).lower().translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def token_f1_score(prediction: str, ground_truth: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(ground_truth).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return 2.0 * prec * rec / (prec + rec)


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def is_abstention(answer: str) -> bool:
    low = (answer or "").strip().lower()
    if not low:
        return True
    return any(cue in low for cue in ABSTENTION_CUES)


# ── Persistent SQLite Cache (Embeddings + LLM Answers + Judge Verdicts) ──

class BenchmarkCache:
    """Thread-safe zero-waste SQLite checkpoint & cache for embeddings, QA answers, and judge verdicts."""

    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA busy_timeout=10000;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS emb_cache (
                sig TEXT NOT NULL,
                text_type TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                vec_json TEXT NOT NULL,
                PRIMARY KEY (sig, text_type, text_hash)
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS qa_cache (
                cache_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vault_cache (
                vault_key TEXT PRIMARY KEY,
                jsonl_dump TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get_embedding(self, sig: str, text_type: str, text: str) -> Optional[list[float]]:
        with self.lock:
            row = self.conn.execute(
                "SELECT vec_json FROM emb_cache WHERE sig = ? AND text_type = ? AND text_hash = ?",
                (sig, text_type, self._hash(text)),
            ).fetchone()
            return json.loads(row[0]) if row else None

    def put_embeddings(self, sig: str, text_type: str, pairs: list[tuple[str, list[float]]]) -> None:
        with self.lock:
            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO emb_cache (sig, text_type, text_hash, vec_json) VALUES (?, ?, ?, ?)",
                    [(sig, text_type, self._hash(t), json.dumps(v)) for t, v in pairs],
                )

    def get_qa(self, key: str) -> Optional[dict]:
        with self.lock:
            row = self.conn.execute("SELECT payload_json FROM qa_cache WHERE cache_key = ?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def get_qa_by_suffix(self, suffix: str) -> Optional[dict]:
        with self.lock:
            row = self.conn.execute(
                "SELECT payload_json FROM qa_cache WHERE cache_key LIKE ? LIMIT 1",
                (f"%{suffix}",),
            ).fetchone()
            return json.loads(row[0]) if row else None

    def put_qa(self, key: str, payload: dict) -> None:
        with self.lock:
            with self.conn:
                self.conn.execute(
                    "INSERT OR REPLACE INTO qa_cache (cache_key, payload_json, created_at) VALUES (?, ?, ?)",
                    (key, json.dumps(payload, ensure_ascii=False), datetime.now(timezone.utc).isoformat()),
                )

    def get_vault(self, key: str) -> Optional[str]:
        with self.lock:
            row = self.conn.execute("SELECT jsonl_dump FROM vault_cache WHERE vault_key = ?", (key,)).fetchone()
            return str(row[0]) if row else None

    def put_vault(self, key: str, jsonl_dump: str) -> None:
        with self.lock:
            with self.conn:
                self.conn.execute(
                    "INSERT OR REPLACE INTO vault_cache (vault_key, jsonl_dump, created_at) VALUES (?, ?, ?)",
                    (key, jsonl_dump, datetime.now(timezone.utc).isoformat()),
                )


class CachedEmbedder:
    """Thread-safe EmbeddingClient wrapper with SQLite disk cache + parallel batched pre-warming."""

    def __init__(self, client: EmbeddingClient, cache: BenchmarkCache, *, max_workers: int = 4, max_text_chars: int = 0):
        self.client = client
        self.cache = cache
        self.sig = client.signature()
        self.max_workers = max(1, min(max_workers, 6))
        self.max_text_chars = max(0, int(max_text_chars))
        self.lock = threading.Lock()
        self.api_calls = 0
        self.cache_hits = 0

    def _norm(self, text: str) -> str:
        s = text.strip() or " "
        return s[: self.max_text_chars] if (self.max_text_chars and len(s) > self.max_text_chars) else s

    def embed_batch(self, texts: list[str], *, text_type: str = "document", batch_size: int = 10) -> list[list[float]]:
        if not texts:
            return []
        results: list[Optional[list[float]]] = [None] * len(texts)
        missing_by_text: dict[str, list[int]] = {}
        hits = 0
        for i, raw_t in enumerate(texts):
            t = self._norm(raw_t)
            hit = self.cache.get_embedding(self.sig, text_type, t)
            if hit is not None:
                results[i] = hit
                hits += 1
            else:
                missing_by_text.setdefault(t, []).append(i)
        if hits:
            with self.lock:
                self.cache_hits += hits

        if missing_by_text:
            unique_missing = list(missing_by_text.keys())
            chunks = [unique_missing[i : i + batch_size] for i in range(0, len(unique_missing), batch_size)]

            def _run_chunk(chunk: list[str]) -> list[tuple[str, list[float]]]:
                last_err: Optional[Exception] = None
                for attempt in range(3):
                    try:
                        vecs = self.client.embed_batch(chunk, text_type=text_type)
                        return list(zip(chunk, vecs))
                    except Exception as exc:
                        last_err = exc
                        time.sleep(1.0 * (attempt + 1))
                raise RuntimeError(f"Embedding batch failed: {last_err}")

            fetched: list[tuple[str, list[float]]] = []
            if len(chunks) == 1 or self.max_workers <= 1:
                for ch in chunks:
                    fetched.extend(_run_chunk(ch))
            else:
                with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                    futs = [pool.submit(_run_chunk, ch) for ch in chunks]
                    for fut in as_completed(futs):
                        fetched.extend(fut.result())

            with self.lock:
                self.api_calls += len(chunks)
            self.cache.put_embeddings(self.sig, text_type, fetched)
            for txt, vec in fetched:
                for idx in missing_by_text[txt]:
                    results[idx] = vec
        return [r for r in results if r is not None]

    def __call__(self, text: str, *, text_type: str = "document") -> list[float]:
        return self.embed_batch([text], text_type=text_type)[0]


# ── Pure-RAG Baseline (Apples-to-Apples Control) ──

class PureRAGBaseline:
    """Plain flat retrieval baseline (FTS5 + sparse/dense cosine, NO consolidation, NO gate, NO temporal logic)."""

    def __init__(self, db_path: Path, *, embedder: Optional[CachedEmbedder] = None):
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.embedder = embedder
        self.conn.execute(
            """
            CREATE TABLE docs (
                doc_id TEXT PRIMARY KEY,
                date_str TEXT NOT NULL,
                text TEXT NOT NULL,
                fts_tokens TEXT NOT NULL
            );
            """
        )
        self.conn.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(doc_id UNINDEXED, fts_tokens);")
        self.vecs: dict[str, Any] = {}
        self.docs: dict[str, tuple[str, str]] = {}

    def close(self) -> None:
        self.conn.close()

    def index_turns(self, turns: list[LoCoMoTurn]) -> None:
        if self.embedder:
            vecs = self.embedder.embed_batch([t.formatted for t in turns], text_type="document")
            for t, v in zip(turns, vecs):
                self.vecs[t.dia_id] = _normalize_f32(v)
        with self.conn:
            for t in turns:
                toks = tokenize_for_fts(t.formatted)
                date_str = t.timestamp.strftime("%Y-%m-%d")
                self.docs[t.dia_id] = (date_str, t.formatted)
                self.conn.execute(
                    "INSERT OR REPLACE INTO docs (doc_id, date_str, text, fts_tokens) VALUES (?, ?, ?, ?)",
                    (t.dia_id, date_str, t.formatted, toks),
                )
                self.conn.execute("INSERT INTO docs_fts (doc_id, fts_tokens) VALUES (?, ?)", (t.dia_id, toks))

    def search(self, query: str, *, top_k: int = 8) -> tuple[list[tuple[str, float, str, str]], str]:
        q_toks = [t for t in tokenize_for_fts(query).split() if len(t) >= 2]
        fts_scores: dict[str, float] = {}
        if q_toks:
            expr = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in q_toks[:16])
            try:
                rows = self.conn.execute(
                    "SELECT doc_id, bm25(docs_fts) AS rank FROM docs_fts WHERE docs_fts MATCH ? ORDER BY rank ASC LIMIT ?",
                    (expr, max(60, top_k * 8)),
                ).fetchall()
                pos_ranks = [(r["doc_id"], max(0.0, -float(r["rank"]))) for r in rows]
                max_bm = max((sc for _, sc in pos_ranks), default=0.0)
                if max_bm > 1e-9:
                    for did, sc in pos_ranks:
                        fts_scores[did] = sc / max_bm
                else:
                    for idx, (did, _) in enumerate(pos_ranks):
                        fts_scores[did] = 1.0 / (idx + 1.5)
            except sqlite3.OperationalError:
                pass

        q_vec = _ngram_counter(query)
        q_dense = _normalize_f32(self.embedder(query, text_type="query")) if self.embedder else None
        scored: list[tuple[str, float, str, str]] = []
        for doc_id, (date_str, text) in self.docs.items():
            sem = _sparse_cosine(q_vec, _ngram_counter(text))
            fts = fts_scores.get(doc_id, 0.0)
            if q_dense is not None and doc_id in self.vecs:
                raw_cos = _unit_dot(q_dense, self.vecs[doc_id])
                dense = 0.0 if raw_cos <= 0.30 else min(1.0, (raw_cos - 0.30) / 0.70)
                score = 0.65 * dense + 0.25 * fts + 0.10 * sem
            else:
                score = 0.55 * fts + 0.45 * sem
            if score > 0.01:
                scored.append((doc_id, round(score, 4), date_str, text))
        scored.sort(key=lambda x: x[1], reverse=True)
        hits = scored[:top_k]
        lines = ["### Retrieved Conversation Excerpts (Pure-RAG Baseline)"]
        for doc_id, sc, dstr, txt in hits:
            lines.append(f"- [{dstr}] ({doc_id}, score={sc}) {txt}")
        return hits, "\n".join(lines)


# ── LLM Answer & Judge Prompts (Identical across mirror-pa-core & Pure-RAG) ──

QA_SYSTEM_PROMPT = (
    "You are answering factual questions about a multi-session conversation using ONLY the provided memory context.\n"
    "Rules:\n"
    "1. Give a concise, direct answer (a few words or one short sentence).\n"
    "2. Resolve relative dates (like 'yesterday', 'last week') using the exact `[YYYY-MM-DD]` timestamps on each excerpt.\n"
    "3. If the provided memory context does NOT contain enough information to answer the question (or asks about something that never happened), reply exactly: Not mentioned."
)

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, strict benchmark judge for long-term memory QA.\n"
    "Compare the Model Answer against the Ground Truth Answer for the given Question.\n"
    "Rules:\n"
    "- Mark CORRECT if the model answer conveys the same core fact/date/entity as the ground truth (minor phrasing or date-format differences like 'May 7, 2023' vs '7 May 2023' are acceptable).\n"
    "- Mark WRONG if the model answer misses key facts, states the wrong date/entity, contradicts the ground truth, or says 'Not mentioned' when the ground truth is an actual fact.\n"
    "Reply ONLY with valid JSON: {\"verdict\": \"CORRECT\" | \"WRONG\", \"reason\": \"short phrase\"}."
)


def call_llm_with_retry(llm: LLMClient, messages: list[dict[str, str]], *, max_tokens: int = 160, retries: int = 3) -> str:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            return llm.chat_completion(messages, max_tokens=max_tokens, temperature=0.0)
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {retries} retries: {last_err}")


def answer_and_judge(
    llm: LLMClient,
    cache: BenchmarkCache,
    *,
    run_sig: str,
    system_name: str,
    sample_id: str,
    qa: LoCoMoQA,
    context: str,
) -> tuple[dict[str, Any], bool]:
    ctx_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()[:16]
    ckey = f"{run_sig}|{system_name}|{sample_id}|{qa.qa_idx}|{ctx_hash}"
    cached = cache.get_qa(ckey)
    if cached is None and system_name == "pure_rag":
        llm_part = next((p for p in run_sig.split("|") if p.startswith("llm=")), "")
        if llm_part:
            cached = cache.get_qa_by_suffix(f"|{llm_part}|pure_rag|{sample_id}|{qa.qa_idx}|{ctx_hash}")
    if cached is not None:
        return cached, True

    ans_msgs = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": f"Memory Context:\n{context}\n\nQuestion: {qa.question}\nAnswer:"},
    ]
    prediction = call_llm_with_retry(llm, ans_msgs, max_tokens=1024).strip()

    if qa.category == 5:
        abstained = is_abstention(prediction)
        verdict = "CORRECT" if abstained else "WRONG"
        reason = "properly abstained on adversarial question" if abstained else "hallucinated on adversarial question"
        f1 = 1.0 if abstained else 0.0
        em = 1.0 if abstained else 0.0
    else:
        f1 = round(token_f1_score(prediction, qa.answer), 4)
        em = round(exact_match_score(prediction, qa.answer), 4)
        judge_msgs = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Question: {qa.question}\n"
                    f"Ground Truth Answer: {qa.answer}\n"
                    f"Model Answer: {prediction}\n"
                    f"JSON verdict:"
                ),
            },
        ]
        raw_j = call_llm_with_retry(llm, judge_msgs, max_tokens=512).strip()
        verdict = "WRONG"
        reason = raw_j[:120]
        m = re.search(r"\{.*\}", raw_j, re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
                v = str(parsed.get("verdict") or "").upper()
                if v in ("CORRECT", "WRONG"):
                    verdict = v
                    reason = str(parsed.get("reason") or "")[:120]
            except Exception:
                pass
        elif "CORRECT" in raw_j.upper() and "WRONG" not in raw_j.upper():
            verdict = "CORRECT"

    out = {
        "prediction": prediction,
        "token_f1": f1,
        "exact_match": em,
        "judge_verdict": verdict,
        "judge_correct": 1.0 if verdict == "CORRECT" else 0.0,
        "judge_reason": reason,
    }
    cache.put_qa(ckey, out)
    return out, False


# ── Core Evaluation Engine ──

def compute_retrieval_metrics(retrieved_ids: list[str], gold_ids: list[str], rendered_context: str) -> dict[str, Any]:
    if not gold_ids:
        return {
            "any_hit": 0.0,
            "full_recall": 0.0,
            "mrr": 0.0,
            "preserved_any": 0.0,
            "preserved_full": 0.0,
            "gate_dropped": False,
        }
    ret_set = set(retrieved_ids)
    gold_set = set(gold_ids)
    matched = ret_set & gold_set
    any_hit = 1.0 if matched else 0.0
    full_recall = len(matched) / len(gold_set)

    mrr = 0.0
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in gold_set:
            mrr = 1.0 / rank
            break

    # Stage 3: did the retrieved evidence survive Gate & context rendering?
    preserved = {gid for gid in matched if gid in rendered_context}
    preserved_any = 1.0 if preserved else 0.0
    preserved_full = len(preserved) / len(gold_set)
    gate_dropped = bool(matched and len(preserved) < len(matched))
    return {
        "any_hit": any_hit,
        "full_recall": round(full_recall, 4),
        "mrr": round(mrr, 4),
        "preserved_any": preserved_any,
        "preserved_full": round(preserved_full, 4),
        "gate_dropped": gate_dropped,
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return round(s[idx], 2)


def aggregate_records(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"count": 0}
        out: dict[str, Any] = {
            "count": n,
            "any_hit_rate": round(sum(r["any_hit"] for r in sub) / n, 4),
            "full_recall": round(sum(r["full_recall"] for r in sub) / n, 4),
            "mrr": round(sum(r["mrr"] for r in sub) / n, 4),
            "context_preserved_full": round(sum(r["preserved_full"] for r in sub) / n, 4),
            "gate_drop_count": sum(1 for r in sub if r["gate_dropped"]),
            "avg_excerpts": round(sum(r.get("excerpts_count", 0) for r in sub) / n, 2),
            "avg_context_chars": round(sum(r.get("context_chars", 0) for r in sub) / n, 1),
            "latency_p50_ms": _percentile([r["latency_ms"] for r in sub], 0.50),
            "latency_p95_ms": _percentile([r["latency_ms"] for r in sub], 0.95),
        }
        if mode == "full":
            out["token_f1"] = round(sum(r.get("token_f1", 0.0) for r in sub) / n, 4)
            out["exact_match"] = round(sum(r.get("exact_match", 0.0) for r in sub) / n, 4)
            out["judge_acc"] = round(sum(r.get("judge_correct", 0.0) for r in sub) / n, 4)
        return out

    by_cat: dict[str, Any] = {}
    for cat_id in sorted(CATEGORY_NAMES):
        cname = CATEGORY_NAMES[cat_id]
        by_cat[cname] = _agg([r for r in records if r["category"] == cat_id])

    non_adv = [r for r in records if r["category"] != 5]
    failures = Counter(r["failure_bucket"] for r in records if r.get("failure_bucket"))
    return {
        "overall_non_adv": _agg(non_adv),
        "overall_all": _agg(records),
        "by_category": by_cat,
        "failure_attribution": dict(failures),
    }


def classify_failure(rec: dict[str, Any], mode: str) -> str:
    if mode == "full":
        if rec.get("judge_correct", 0.0) >= 1.0:
            return ""
        if rec["category"] == 5:
            return "adversarial_hallucination"
        if rec["any_hit"] == 0.0:
            return "missed_all_evidence"
        if rec["gate_dropped"]:
            return "gate_dropped_evidence"
        if rec["full_recall"] < 1.0:
            return "partial_evidence_only"
        return "llm_reasoning_error"
    else:
        if rec["category"] == 5:
            return ""
        if rec["any_hit"] == 0.0:
            return "missed_all_evidence"
        if rec["gate_dropped"]:
            return "gate_dropped_evidence"
        if rec["full_recall"] < 1.0:
            return "partial_evidence_only"
        return ""


def _mcnemar_exact_p(pa_only: int, rag_only: int) -> float:
    n = pa_only + rag_only
    if n == 0:
        return 1.0
    k = min(pa_only, rag_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def compute_paired_significance(
    pa_records: list[dict[str, Any]],
    rag_records: list[dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    """Compute exact two-sided McNemar contingency tables between mirror-pa-core and Pure-RAG."""
    metric_key = "judge_correct" if mode == "full" else "any_hit"

    def _pair_stats(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        both_ok = pa_only = rag_only = both_no = 0
        for p_rec, r_rec in pairs:
            p_ok = float(p_rec.get(metric_key, 0.0)) >= 1.0
            r_ok = float(r_rec.get(metric_key, 0.0)) >= 1.0
            if p_ok and r_ok:
                both_ok += 1
            elif p_ok and not r_ok:
                pa_only += 1
            elif not p_ok and r_ok:
                rag_only += 1
            else:
                both_no += 1
        n = both_ok + pa_only + rag_only + both_no
        return {
            "n": n,
            "metric": metric_key,
            "both_ok": both_ok,
            "pa_only": pa_only,
            "rag_only": rag_only,
            "both_no": both_no,
            "delta": round((pa_only - rag_only) / n, 4) if n else 0.0,
            "mcnemar_p": _mcnemar_exact_p(pa_only, rag_only),
        }

    paired = list(zip(pa_records, rag_records))
    out: dict[str, Any] = {
        "overall_all": _pair_stats(paired),
        "overall_non_adv": _pair_stats([(p, r) for p, r in paired if p["category"] != 5]),
        "by_category": {},
    }
    for cat_id in sorted(CATEGORY_NAMES):
        cname = CATEGORY_NAMES[cat_id]
        sub = [(p, r) for p, r in paired if p["category"] == cat_id]
        if sub:
            out["by_category"][cname] = _pair_stats(sub)
    return out


def _detect_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(PKG_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def render_markdown_report(report: dict[str, Any]) -> str:
    meta = report["meta"]
    mode = meta["mode"]
    pa = report["systems"]["mirror_pa_core"]
    rag = report["systems"]["pure_rag"]

    lines = [
        f"# LoCoMo Benchmark Report — `mirror-pa-core` vs `Pure-RAG`",
        "",
        f"- **Date**: `{meta['timestamp']}`",
        f"- **Mode**: `{mode}` | **PA Top-K**: `{meta['top_k']}` | **RAG Top-K**: `{meta.get('rag_top_k', meta['top_k'])}` | **Consolidation**: `{meta['consolidate']}`",
        f"- **Scope**: `{meta['conversations_evaluated']}` conversations, `{meta['turns_ingested']}` turns, `{meta['qas_evaluated']}` QAs",
        f"- **Embedding**: `{meta['embedding_sig']}` | **LLM**: `{meta['llm_model']}`",
        "",
        "## 1. Head-to-Head Summary (Non-Adversarial QAs: Cat 1–4)",
        "",
    ]

    pa_o = pa["overall_non_adv"]
    rg_o = rag["overall_non_adv"]
    if mode == "full":
        lines.extend([
            "| System | Any-Ev Hit@K | Full-Ev Recall@K | MRR | Gate Preserved | Token F1 | Judge Acc | Adv Abstention | p50 / p95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **mirror-pa-core** | {pa_o['any_hit_rate']:.1%} | {pa_o['full_recall']:.1%} | {pa_o['mrr']:.3f} | {pa_o['context_preserved_full']:.1%} | {pa_o['token_f1']:.3f} | **{pa_o['judge_acc']:.1%}** | {pa['by_category']['adversarial'].get('judge_acc', 0.0):.1%} | {pa_o['latency_p50_ms']} / {pa_o['latency_p95_ms']} |",
            f"| **Pure-RAG baseline** | {rg_o['any_hit_rate']:.1%} | {rg_o['full_recall']:.1%} | {rg_o['mrr']:.3f} | {rg_o['context_preserved_full']:.1%} | {rg_o['token_f1']:.3f} | **{rg_o['judge_acc']:.1%}** | {rag['by_category']['adversarial'].get('judge_acc', 0.0):.1%} | {rg_o['latency_p50_ms']} / {rg_o['latency_p95_ms']} |",
        ])
    else:
        lines.extend([
            "| System | Any-Ev Hit@K | Full-Ev Recall@K | MRR | Context Preserved | Avg Excerpts | Avg Context Chars | p50 / p95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **mirror-pa-core** | **{pa_o['any_hit_rate']:.1%}** | **{pa_o['full_recall']:.1%}** | {pa_o['mrr']:.3f} | {pa_o['context_preserved_full']:.1%} | {pa_o['avg_excerpts']} | {pa_o['avg_context_chars']} | {pa_o['latency_p50_ms']} / {pa_o['latency_p95_ms']} |",
            f"| **Pure-RAG baseline** | **{rg_o['any_hit_rate']:.1%}** | **{rg_o['full_recall']:.1%}** | {rg_o['mrr']:.3f} | {rg_o['context_preserved_full']:.1%} | {rg_o['avg_excerpts']} | {rg_o['avg_context_chars']} | {rg_o['latency_p50_ms']} / {rg_o['latency_p95_ms']} |",
        ])

    lines.extend([
        "",
        "## 2. Per-Category Breakdown (`mirror-pa-core` vs `Pure-RAG`)",
        "",
        "| Category | N | PA Any-Hit | RAG Any-Hit | PA Full-Recall | RAG Full-Recall | PA MRR | RAG MRR |" + (" PA Judge | RAG Judge |" if mode == "full" else ""),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |" + (" :---: | :---: |" if mode == "full" else ""),
    ])
    for cname in ("single_hop", "temporal", "multi_hop", "open_domain", "adversarial"):
        p_c = pa["by_category"].get(cname, {})
        r_c = rag["by_category"].get(cname, {})
        if not p_c.get("count"):
            continue
        row = (
            f"| `{cname}` | {p_c['count']} "
            f"| {p_c['any_hit_rate']:.1%} | {r_c['any_hit_rate']:.1%} "
            f"| {p_c['full_recall']:.1%} | {r_c['full_recall']:.1%} "
            f"| {p_c['mrr']:.3f} | {r_c['mrr']:.3f} |"
        )
        if mode == "full":
            row += f" {p_c.get('judge_acc', 0.0):.1%} | {r_c.get('judge_acc', 0.0):.1%} |"
        lines.append(row)

    lines.extend([
        "",
        "## 3. Paired Significance (Exact Two-Sided McNemar Test)",
        "",
        "| Slice | N | Both OK | PA Only | RAG Only | Both Wrong | Delta | Exact p-value |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    sig = report.get("paired_significance") or {}
    for label, row in [
        ("overall_all", sig.get("overall_all")),
        ("overall_non_adv", sig.get("overall_non_adv")),
        *[(c, (sig.get("by_category") or {}).get(c)) for c in ("single_hop", "temporal", "multi_hop", "open_domain", "adversarial")],
    ]:
        if row and row.get("n"):
            lines.append(
                f"| `{label}` | {row['n']} | {row['both_ok']} | {row['pa_only']} | {row['rag_only']} "
                f"| {row['both_no']} | {row['delta']:+.1%} | {row['mcnemar_p']:.4f} |"
            )

    lines.extend([
        "",
        "## 4. Funnel Failure Attribution (`mirror-pa-core`)",
        "",
    ])
    for bucket, cnt in sorted(pa["failure_attribution"].items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{bucket}`: **{cnt}**")
    if not pa["failure_attribution"]:
        lines.append("- None")

    lines.extend([
        "",
        "## 5. Storage & Ingest Telemetry",
        "",
        f"- Ingest wall time (`mirror-pa-core`): **{report['telemetry']['pa_ingest_sec']}s**",
        f"- Consolidation wall time: **{report['telemetry']['pa_consolidate_sec']}s** | Active structured items: **{report['telemetry'].get('pa_active_items_total', 0)}**",
        f"- Total SQLite DB size across evaluated spaces: **{report['telemetry']['pa_total_db_mb']} MB**",
        f"- Embedding API batches / cache hits: **{report['telemetry']['emb_api_calls']} / {report['telemetry']['emb_cache_hits']}**",
        "",
    ])
    return "\n".join(lines)


def run_locomo_benchmark(
    *,
    data_path: Path,
    cache_path: Path,
    report_dir: Path,
    mode: str = "retrieval",
    top_k: int = 8,
    rag_top_k: Optional[int] = None,
    consolidate: str = "none",
    use_embedding: bool = False,
    workers: int = 8,
    progress: bool = True,
    limit_convs: Optional[int] = None,
    limit_qas: Optional[int] = None,
    tag: str = "",
    llm_client_override: Optional[LLMClient] = None,
    embedding_client_override: Optional[EmbeddingClient] = None,
) -> dict[str, Any]:
    ensure_locomo_dataset(data_path)
    convs = load_locomo(data_path)
    if limit_convs is not None:
        convs = convs[:limit_convs]

    workers = max(1, int(workers))
    cache = BenchmarkCache(cache_path)
    cached_emb: Optional[CachedEmbedder] = None
    emb_sig = "offline-fts5-only"
    if use_embedding or embedding_client_override is not None:
        emb_client = embedding_client_override or EmbeddingClient(EmbeddingConfig.from_env())
        if not emb_client.is_active():
            raise RuntimeError(
                "--use-embedding requires MEMORY_EMBEDDING_API_KEY (or DASHSCOPE_API_KEY) to be set in environment."
            )
        cached_emb = CachedEmbedder(emb_client, cache, max_workers=min(workers, 4))
        emb_sig = cached_emb.sig

    llm_client: Optional[LLMClient] = llm_client_override
    llm_model = "none"
    llm_model_public = "none"
    if mode == "full" or consolidate == "online":
        if llm_client is None:
            llm_cfg = LLMConfig.from_env()
            llm_client = LLMClient(llm_cfg)
            if llm_client.resolved_mode() == "offline":
                raise RuntimeError(
                    f"--mode {mode} / --consolidate {consolidate} requires MEMORY_LLM_API_KEY (or OPENAI_API_KEY / OPENCODE_API_KEY)."
                )
            llm_model = f"{llm_cfg.model}@{llm_cfg.base_url}"
            llm_model_public = llm_cfg.model
            preflight = llm_client.test_connection()
            if not preflight.get("ok"):
                raise RuntimeError(
                    f"LLM preflight check failed for {llm_model_public}: {preflight.get('error')}\n"
                    f"Aborting immediately so you do not waste time on a broken endpoint/model."
                )
        else:
            llm_model = f"{llm_client.config.model}@{llm_client.config.base_url}"
            llm_model_public = llm_client.config.model

    eff_rag_k = rag_top_k if rag_top_k is not None else top_k
    run_sig = f"locomo|k={top_k}|rk={eff_rag_k}|cons={consolidate}|emb={emb_sig}|llm={llm_model}"
    tmp_work = Path(tempfile.mkdtemp(prefix="locomo_eval_"))
    pa_records: list[dict[str, Any]] = []
    rag_records: list[dict[str, Any]] = []
    # Pending LLM jobs: (system_name, record_ref, sample_id, qa_obj, context_str)
    llm_jobs: list[tuple[str, dict[str, Any], str, LoCoMoQA, str]] = []
    pa_ingest_sec = 0.0
    pa_cons_sec = 0.0
    pa_total_db_mb = 0.0
    pa_active_items_total = 0
    qa_cache_hits = 0
    qa_errors = 0
    turns_total = 0

    def _log(msg: str) -> None:
        if progress:
            print(msg, file=sys.stderr, flush=True)

    try:
        # Phase 0: Cross-conversation parallel consolidation (each dialogue isolated, chronological within dialogue)
        if consolidate in ("offline", "online"):
            uncached_convs: list[tuple[LoCoMoConversation, str]] = []
            for conv in convs:
                vkey = f"vault|{conv.sample_id}|cons={consolidate}|llm={llm_model if consolidate == 'online' else 'none'}|turns={len(conv.turns)}"
                if cache.get_vault(vkey) is None:
                    uncached_convs.append((conv, vkey))
            if uncached_convs:
                if cached_emb is not None:
                    cached_emb.embed_batch(
                        [t.formatted for c, _ in uncached_convs for t in c.turns],
                        text_type="document",
                    )
                cons_workers = min(workers, len(uncached_convs), 8)
                _log(
                    f"[LoCoMo] Phase 0: Consolidating {len(uncached_convs)}/{len(convs)} uncached conversations "
                    f"({consolidate}) across {cons_workers} parallel workers..."
                )
                t_cons_phase = time.perf_counter()

                def _consolidate_one(conv_obj: LoCoMoConversation, vkey: str) -> tuple[str, float, int, int]:
                    tc0 = time.perf_counter()
                    iso_llm = llm_client if consolidate == "online" else LLMClient(LLMConfig(mode="offline"))
                    sp_iso = MemoryComponent(
                        tmp_work / "cons_prep" / conv_obj.sample_id,
                        namespace=conv_obj.sample_id,
                        profile="general",
                        llm_client=iso_llm,
                        embedder=cached_emb,
                        embedding_sig=cached_emb.sig if cached_emb is not None else "",
                    )
                    try:
                        for t in conv_obj.turns:
                            sp_iso.observe(
                                t.formatted,
                                role="user",
                                session_id=f"s{t.session_idx}",
                                now=t.timestamp,
                                chunk_id=t.dia_id,
                            )
                        cres = sp_iso.consolidate(now=conv_obj.eval_now)
                        active_n = sp_iso.status(now=conv_obj.eval_now)["active_items"]
                        cache.put_vault(vkey, sp_iso.export_jsonl())
                        return conv_obj.sample_id, time.perf_counter() - tc0, cres["batches_processed"], active_n
                    finally:
                        sp_iso.close()

                done_c = 0
                if cons_workers <= 1:
                    for c_obj, vk in uncached_convs:
                        sid, dt_c, batches_n, active_n = _consolidate_one(c_obj, vk)
                        done_c += 1
                        _log(
                            f"[LoCoMo] Consolidated {sid} ({done_c}/{len(uncached_convs)}) in {dt_c:.1f}s "
                            f"(batches={batches_n}, active_items={active_n})"
                        )
                else:
                    with ThreadPoolExecutor(max_workers=cons_workers) as pool:
                        futs = [pool.submit(_consolidate_one, c_obj, vk) for c_obj, vk in uncached_convs]
                        for fut in as_completed(futs):
                            sid, dt_c, batches_n, active_n = fut.result()
                            done_c += 1
                            elapsed_c = time.perf_counter() - t_cons_phase
                            _log(
                                f"[LoCoMo] Consolidated {sid} ({done_c}/{len(uncached_convs)}) in {dt_c:.1f}s "
                                f"(batches={batches_n}, active_items={active_n}, phase_elapsed={elapsed_c:.1f}s)"
                            )
                pa_cons_sec = time.perf_counter() - t_cons_phase

        hub = MemoryHub(
            tmp_work / "pa_hub",
            default_profile="general",
            llm_client=llm_client if consolidate == "online" else LLMClient(LLMConfig(mode="offline")),
            embedding_client=None,
        )
        try:
            for idx_c, conv in enumerate(convs, start=1):
                turns_total += len(conv.turns)
                qas = conv.qas[:limit_qas] if limit_qas is not None else conv.qas
                sp = hub.space(conv.sample_id, profile="general")
                if cached_emb is not None:
                    sp.store.embedder = cached_emb
                    sp.store.embedding_sig = cached_emb.sig
                    # Pre-warm BOTH turns (document) AND questions (query) in parallel batches!
                    cached_emb.embed_batch([t.formatted for t in conv.turns], text_type="document")
                    cached_emb.embed_batch([qa.question for qa in qas], text_type="query")

                vault_cache_key = f"vault|{conv.sample_id}|cons={consolidate}|llm={llm_model if consolidate == 'online' else 'none'}|turns={len(conv.turns)}"
                cached_jsonl = cache.get_vault(vault_cache_key) if consolidate in ("offline", "online") else None
                if cached_jsonl is not None:
                    t0 = time.perf_counter()
                    sp.import_jsonl(cached_jsonl)
                    pa_ingest_sec += time.perf_counter() - t0
                    _log(f"[LoCoMo] Restored cached consolidated vault for {conv.sample_id} ({sp.status(now=conv.eval_now)['active_items']} active items)")
                else:
                    t0 = time.perf_counter()
                    for t in conv.turns:
                        sp.observe(
                            t.formatted,
                            role="user",
                            session_id=f"s{t.session_idx}",
                            now=t.timestamp,
                            chunk_id=t.dia_id,
                        )
                    pa_ingest_sec += time.perf_counter() - t0

                    if consolidate in ("offline", "online"):
                        _log(f"[LoCoMo] Consolidating {conv.sample_id} ({consolidate}, {len(conv.turns)} turns)...")
                        tc = time.perf_counter()
                        cons_res = sp.consolidate(now=conv.eval_now)
                        dt_c = time.perf_counter() - tc
                        pa_cons_sec += dt_c
                        cache.put_vault(vault_cache_key, sp.export_jsonl())
                        _log(
                            f"[LoCoMo] Consolidated {conv.sample_id} in {dt_c:.1f}s "
                            f"(batches={cons_res['batches_processed']}, active_items={sp.status(now=conv.eval_now)['active_items']})"
                        )

                sp_st = sp.status(now=conv.eval_now)
                pa_total_db_mb += sp_st["sqlite_db_mb"]
                pa_active_items_total += sp_st["active_items"]

                # Pure-RAG baseline over identical turns
                rag = PureRAGBaseline(tmp_work / f"rag_{conv.sample_id}.db", embedder=cached_emb)
                rag.index_turns(conv.turns)

                for qa in qas:
                    # 1) mirror-pa-core
                    tq = time.perf_counter()
                    pkt = sp.recall(qa.question, now=conv.eval_now, top_k=top_k)
                    pa_lat = (time.perf_counter() - tq) * 1000.0
                    pa_ids = [ex["chunk_id"] for ex in pkt.raw_excerpts]
                    pa_m = compute_retrieval_metrics(pa_ids, qa.evidence_ids, pkt.rendered_context)
                    pa_rec: dict[str, Any] = {
                        "sample_id": conv.sample_id,
                        "qa_idx": qa.qa_idx,
                        "category": qa.category,
                        "category_name": qa.category_name,
                        "question": qa.question,
                        "gold_evidence": qa.evidence_ids,
                        "retrieved_ids": pa_ids,
                        "excerpts_count": len(pa_ids),
                        "context_chars": len(pkt.rendered_context),
                        "latency_ms": round(pa_lat, 2),
                        **pa_m,
                    }
                    pa_records.append(pa_rec)
                    if mode == "full" and llm_client is not None:
                        llm_jobs.append(("mirror_pa_core", pa_rec, conv.sample_id, qa, pkt.rendered_context))
                    else:
                        pa_rec["failure_bucket"] = classify_failure(pa_rec, mode)

                    # 2) Pure-RAG baseline
                    tr = time.perf_counter()
                    rag_hits, rag_ctx = rag.search(qa.question, top_k=eff_rag_k)
                    rag_lat = (time.perf_counter() - tr) * 1000.0
                    rag_ids = [h[0] for h in rag_hits]
                    rag_m = compute_retrieval_metrics(rag_ids, qa.evidence_ids, rag_ctx)
                    rag_rec: dict[str, Any] = {
                        "sample_id": conv.sample_id,
                        "qa_idx": qa.qa_idx,
                        "category": qa.category,
                        "category_name": qa.category_name,
                        "question": qa.question,
                        "gold_evidence": qa.evidence_ids,
                        "retrieved_ids": rag_ids,
                        "excerpts_count": len(rag_ids),
                        "context_chars": len(rag_ctx),
                        "latency_ms": round(rag_lat, 2),
                        **rag_m,
                    }
                    rag_records.append(rag_rec)
                    if mode == "full" and llm_client is not None:
                        llm_jobs.append(("pure_rag", rag_rec, conv.sample_id, qa, rag_ctx))
                    else:
                        rag_rec["failure_bucket"] = classify_failure(rag_rec, mode)

                rag.close()
                _log(f"[LoCoMo] Retrieval {idx_c}/{len(convs)} ({conv.sample_id}): {len(conv.turns)} turns, {len(qas)} QAs")

            # Phase 2: Concurrent LLM Answering + Judge Scoring with live progress & ETA
            if mode == "full" and llm_client is not None and llm_jobs:
                total_jobs = len(llm_jobs)
                done_jobs = 0
                t_llm_start = time.perf_counter()
                _log(f"[LoCoMo] Starting QA + Judge phase: {total_jobs} jobs across {workers} workers...")

                def _exec_job(job: tuple[str, dict[str, Any], str, LoCoMoQA, str]) -> tuple[dict[str, Any], dict[str, Any], bool, Optional[str]]:
                    sys_name, rec, sid, qa_obj, ctx = job
                    try:
                        qa_out, hit = answer_and_judge(
                            llm_client,
                            cache,
                            run_sig=run_sig,
                            system_name=sys_name,
                            sample_id=sid,
                            qa=qa_obj,
                            context=ctx,
                        )
                        return rec, qa_out, hit, None
                    except Exception as exc:
                        return rec, {
                            "prediction": "",
                            "token_f1": 0.0,
                            "exact_match": 0.0,
                            "judge_verdict": "ERROR",
                            "judge_correct": 0.0,
                            "judge_reason": f"API_ERROR: {str(exc)[:140]}",
                        }, False, str(exc)

                step_report = max(1, min(50, total_jobs // 10 or 1))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [pool.submit(_exec_job, j) for j in llm_jobs]
                    for fut in as_completed(futs):
                        rec, qa_out, hit, err = fut.result()
                        rec.update(qa_out)
                        rec["failure_bucket"] = "api_error" if err else classify_failure(rec, mode)
                        done_jobs += 1
                        if hit:
                            qa_cache_hits += 1
                        if err:
                            qa_errors += 1
                            if qa_errors <= 3:
                                _log(f"[LoCoMo] ERROR #{qa_errors}: {err}")
                        if done_jobs % step_report == 0 or done_jobs == total_jobs:
                            elapsed = time.perf_counter() - t_llm_start
                            rate = done_jobs / max(elapsed, 1e-6)
                            eta = (total_jobs - done_jobs) / max(rate, 1e-6)
                            _log(
                                f"[LoCoMo] QA+Judge {done_jobs}/{total_jobs} ({100.0 * done_jobs / total_jobs:.1f}%) "
                                f"| elapsed {elapsed:.1f}s | ETA {eta:.0f}s | cache_hits={qa_cache_hits} | errors={qa_errors}"
                            )
        finally:
            hub.close()
    finally:
        cache.close()
        shutil.rmtree(tmp_work, ignore_errors=True)

    # Sample up to 20 missed cases for concrete failure inspection
    missed_samples = [
        {
            "sample_id": r["sample_id"],
            "category": r["category_name"],
            "question": r["question"],
            "gold_evidence": r["gold_evidence"],
            "retrieved_ids": r["retrieved_ids"][:5],
            "failure_bucket": r["failure_bucket"],
        }
        for r in pa_records
        if r["failure_bucket"]
    ][:20]

    per_qa_paired = [
        {
            "sample_id": p["sample_id"],
            "qa_idx": p["qa_idx"],
            "category": p["category_name"],
            "pa_any_hit": p["any_hit"],
            "rag_any_hit": r["any_hit"],
            "pa_full_recall": p["full_recall"],
            "rag_full_recall": r["full_recall"],
            **(
                {
                    "pa_judge": p.get("judge_correct", 0.0),
                    "rag_judge": r.get("judge_correct", 0.0),
                    "pa_f1": p.get("token_f1", 0.0),
                    "rag_f1": r.get("token_f1", 0.0),
                }
                if mode == "full"
                else {}
            ),
        }
        for p, r in zip(pa_records, rag_records)
    ]

    report = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": _detect_git_commit(),
            "python_version": sys.version.split()[0],
            "qa_prompt_sha256": hashlib.sha256(QA_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16],
            "judge_prompt_sha256": hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16],
            "mode": mode,
            "top_k": top_k,
            "rag_top_k": eff_rag_k,
            "consolidate": consolidate,
            "embedding_sig": emb_sig,
            "llm_model": llm_model_public,
            "conversations_evaluated": len(convs),
            "turns_ingested": turns_total,
            "qas_evaluated": len(pa_records),
        },
        "telemetry": {
            "pa_ingest_sec": round(pa_ingest_sec, 2),
            "pa_consolidate_sec": round(pa_cons_sec, 2),
            "pa_total_db_mb": round(pa_total_db_mb, 3),
            "pa_active_items_total": pa_active_items_total,
            "emb_api_calls": cached_emb.api_calls if cached_emb else 0,
            "emb_cache_hits": cached_emb.cache_hits if cached_emb else 0,
            "qa_cache_hits": qa_cache_hits,
            "qa_errors": qa_errors,
            "workers": workers,
        },
        "systems": {
            "mirror_pa_core": aggregate_records(pa_records, mode),
            "pure_rag": aggregate_records(rag_records, mode),
        },
        "paired_significance": compute_paired_significance(pa_records, rag_records, mode),
        "failure_samples": missed_samples,
        "per_qa_paired": per_qa_paired,
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    slug = tag or f"{mode}_k{top_k}_{consolidate}_{'emb' if use_embedding else 'fts'}"
    json_path = report_dir / f"locomo_{slug}.json"
    md_path = report_dir / f"locomo_{slug}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")
    report["_paths"] = {"json": str(json_path), "markdown": str(md_path)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Anti-Hype LoCoMo Benchmark Runner for mirror-pa-core")
    parser.add_argument("--data-path", default=str(PKG_ROOT / "benchmarks" / "data" / "locomo10.json"))
    parser.add_argument("--cache-path", default=str(PKG_ROOT / "benchmarks" / "cache" / "locomo_cache.db"))
    parser.add_argument("--report-dir", default=str(PKG_ROOT / "benchmarks" / "reports"))
    parser.add_argument("--mode", choices=("retrieval", "full"), default="retrieval")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--rag-top-k", type=int, default=None, help="Override Pure-RAG top_k (e.g. for same-budget comparison)")
    parser.add_argument("--consolidate", choices=("none", "offline", "online"), default="none")
    parser.add_argument("--use-embedding", action="store_true")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent worker threads for LLM/Embedding calls")
    parser.add_argument("--quiet", action="store_true", help="Suppress stderr progress logs")
    parser.add_argument("--limit-convs", type=int, default=None)
    parser.add_argument("--limit-qas", type=int, default=None)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    rep = run_locomo_benchmark(
        data_path=Path(args.data_path),
        cache_path=Path(args.cache_path),
        report_dir=Path(args.report_dir),
        mode=args.mode,
        top_k=args.top_k,
        rag_top_k=args.rag_top_k,
        consolidate=args.consolidate,
        use_embedding=args.use_embedding,
        workers=args.workers,
        progress=not args.quiet,
        limit_convs=args.limit_convs,
        limit_qas=args.limit_qas,
        tag=args.tag,
    )
    print(render_markdown_report(rep))
    print(f"\nSaved JSON report: {rep['_paths']['json']}")
    print(f"Saved Markdown report: {rep['_paths']['markdown']}")


if __name__ == "__main__":
    main()
