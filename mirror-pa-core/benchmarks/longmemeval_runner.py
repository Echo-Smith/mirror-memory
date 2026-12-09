"""Anti-Hype LongMemEval-S (500 QAs, 6 categories + abstention) Benchmark Runner for mirror-pa-core.

Features:
- Zero third-party dependencies (Python 3.10+ stdlib only).
- Parses official `xiaowu0162/longmemeval-cleaned` (`longmemeval_s_cleaned.json`) chronologically by
  `haystack_dates`, preserving `role="user"|"assistant"` cleanly.
- Head-to-head apples-to-apples comparison: `mirror-pa-core` vs same-budget `Pure-RAG` baseline.
- Official LongMemEval metrics:
    * Session Any-Hit@K, Session Full-Recall@K, Session MRR (against `answer_session_ids`)
    * Turn Answer-Hit@K (against turns with `has_answer=True`)
    * Category-aware LLM-as-a-Judge (`knowledge-update`, `temporal-reasoning`,
      `single-session-preference`, `single-session-user`, `single-session-assistant`,
      `multi-session`, and `_abs` abstention accuracy)
    * Exact two-sided McNemar significance + per-QA paired records + privacy-safe reporting.
- Reuses thread-safe SQLite checkpoint/cache (`benchmarks/cache/longmemeval_cache.db`) across
  embeddings, consolidated vaults, and `Pure-RAG` cross-mode answers.
- Supports both `--stratified N` (deterministic seed=42 stratified sample across all 6 types)
  and full 500-QA evaluation.

Usage:
  # 1) Zero-API offline retrieval funnel on ALL 500 QAs:
  PYTHONPATH=src python3 -m benchmarks.longmemeval_runner --mode retrieval --top-k 8 --rag-top-k 15 --tag full500_fts

  # 2) Stratified 100-QA end-to-end pilot with real Embedding + LLM:
  MEMORY_LLM_BASE_URL=... MEMORY_LLM_MODEL=... MEMORY_LLM_API_KEY=... MEMORY_EMBEDDING_API_KEY=... \
  PYTHONPATH=src python3 -m benchmarks.longmemeval_runner --mode full --stratified 100 --top-k 8 --rag-top-k 15 --use-embedding --consolidate none --workers 8 --tag strat100_l1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "src"))
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from agent_memory.component import MemoryComponent, MemoryHub  # noqa: E402
from agent_memory.providers import EmbeddingClient, EmbeddingConfig, LLMClient, LLMConfig  # noqa: E402
from agent_memory.store import (  # noqa: E402
    _normalize_f32,
    _ngram_counter,
    _sparse_cosine,
    _unit_dot,
    tokenize_for_fts,
)
from benchmarks.locomo_runner import (  # noqa: E402
    BenchmarkCache,
    CachedEmbedder,
    _detect_git_commit,
    _mcnemar_exact_p,
    _percentile,
    call_llm_with_retry,
    exact_match_score,
    is_abstention,
    token_f1_score,
)

LONGMEMEVAL_OFFICIAL_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
)

LME_CATEGORIES: tuple[str, ...] = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "knowledge-update",
    "temporal-reasoning",
    "multi-session",
)


# ── Data Models & Official LongMemEval-S Loader ──

@dataclass
class LMETurn:
    chunk_id: str
    session_id: str
    role: str
    timestamp: datetime
    date_str: str
    raw_content: str
    embed_text: str
    has_answer: bool


@dataclass
class LMEQuestion:
    question_id: str
    question_type: str
    is_abstention_q: bool
    question: str
    answer: str
    question_date: datetime
    question_date_raw: str
    answer_session_ids: list[str]
    answer_chunk_ids: list[str]
    turns: list[LMETurn]


def parse_lme_datetime(raw: str, fallback: datetime) -> datetime:
    """Parse LongMemEval timestamps like '2023/05/20 (Sat) 02:21' into UTC datetime."""
    s = re.sub(r"\s*\([A-Za-z]{3,9}\)\s*", " ", (raw or "").strip())
    s = re.sub(r"\s+", " ", s).strip()
    for fmt in ("%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M", "%Y/%m/%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return fallback


def ensure_longmemeval_dataset(data_path: Path) -> Path:
    if data_path.is_file() and data_path.stat().st_size > 0:
        return data_path
    data_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(LONGMEMEVAL_OFFICIAL_URL, headers={"User-Agent": "mirror-pa-core-bench/0.1"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        blob = resp.read()
    tmp = data_path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, data_path)
    return data_path


def load_longmemeval(data_path: Path, *, max_embed_chars: int = 2400) -> list[LMEQuestion]:
    raw_rows = json.loads(data_path.read_text(encoding="utf-8"))
    out: list[LMEQuestion] = []
    for row in raw_rows:
        qid = str(row["question_id"])
        qtype = str(row["question_type"])
        is_abs = qid.endswith("_abs")
        q_raw_date = str(row.get("question_date") or "")
        q_dt = parse_lme_datetime(q_raw_date, datetime(2023, 6, 1, 12, 0, tzinfo=timezone.utc))
        sids = list(row.get("haystack_session_ids") or [])
        sdates = list(row.get("haystack_dates") or [])
        sessions = list(row.get("haystack_sessions") or [])

        # Pair and sort sessions chronologically so knowledge-update order is accurate
        triples: list[tuple[datetime, int, str, list[dict[str, Any]]]] = []
        base_fallback = datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc)
        for idx, (sid, sdate, turns_raw) in enumerate(zip(sids, sdates, sessions)):
            sdt = parse_lme_datetime(str(sdate), base_fallback + timedelta(days=idx))
            triples.append((sdt, idx, str(sid), turns_raw))
        triples.sort(key=lambda x: (x[0], x[1]))

        turns: list[LMETurn] = []
        answer_chunk_ids: list[str] = []
        for sdt, _, sid, turns_raw in triples:
            dstr = sdt.strftime("%Y-%m-%d")
            for t_idx, t in enumerate(turns_raw):
                role = "assistant" if t.get("role") == "assistant" else "user"
                content = str(t.get("content") or "").strip()
                if not content:
                    continue
                cid = f"{sid}__t{t_idx}"
                has_ans = bool(t.get("has_answer"))
                if has_ans:
                    answer_chunk_ids.append(cid)
                emb_txt = content if len(content) <= max_embed_chars else content[:max_embed_chars]
                turns.append(
                    LMETurn(
                        chunk_id=cid,
                        session_id=sid,
                        role=role,
                        timestamp=sdt + timedelta(seconds=t_idx * 15),
                        date_str=dstr,
                        raw_content=content,
                        embed_text=emb_txt,
                        has_answer=has_ans,
                    )
                )

        out.append(
            LMEQuestion(
                question_id=qid,
                question_type=qtype,
                is_abstention_q=is_abs,
                question=str(row.get("question") or "").strip(),
                answer=str(row.get("answer") or "").strip(),
                question_date=q_dt,
                question_date_raw=q_raw_date,
                answer_session_ids=[str(x) for x in (row.get("answer_session_ids") or [])],
                answer_chunk_ids=answer_chunk_ids,
                turns=turns,
            )
        )
    return out


def select_stratified(questions: list[LMEQuestion], target_n: int, *, seed: int = 42) -> list[LMEQuestion]:
    """Deterministic stratified sample preserving exact proportions across all 6 question types."""
    if target_n <= 0 or target_n >= len(questions):
        return list(questions)
    by_type: dict[str, list[LMEQuestion]] = defaultdict(list)
    for q in questions:
        by_type[q.question_type].append(q)
    rng = random.Random(seed)
    selected: list[LMEQuestion] = []
    ratio = target_n / len(questions)
    for qtype in sorted(by_type):
        group = by_type[qtype]
        k = max(1, min(len(group), round(len(group) * ratio)))
        selected.extend(rng.sample(group, k))
    # Preserve deterministic ordering by question_id
    selected.sort(key=lambda x: (x.question_type, x.question_id))
    return selected


# ── Pure-RAG Baseline for LongMemEval-S (Exact Same Turns & Date Tags) ──

class LMEPureRAGBaseline:
    """Flat FTS5 + dense cosine baseline over identical turns (no neighbor window, no consolidation, no gate)."""

    def __init__(self, db_path: Path, *, embedder: Optional[CachedEmbedder] = None):
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.embedder = embedder
        self.conn.execute(
            "CREATE TABLE docs (doc_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, date_str TEXT NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL, fts_tokens TEXT NOT NULL);"
        )
        self.conn.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(doc_id UNINDEXED, fts_tokens);")
        self.vecs: dict[str, Any] = {}
        self.docs: dict[str, tuple[str, str, str, str]] = {}

    def close(self) -> None:
        self.conn.close()

    def index_turns(self, turns: list[LMETurn]) -> None:
        if self.embedder:
            vecs = self.embedder.embed_batch([t.embed_text for t in turns], text_type="document")
            for t, v in zip(turns, vecs):
                self.vecs[t.chunk_id] = _normalize_f32(v)
        with self.conn:
            for t in turns:
                toks = tokenize_for_fts(t.raw_content)
                self.docs[t.chunk_id] = (t.session_id, t.date_str, t.role, t.raw_content)
                self.conn.execute(
                    "INSERT OR REPLACE INTO docs (doc_id, session_id, date_str, role, text, fts_tokens) VALUES (?, ?, ?, ?, ?, ?)",
                    (t.chunk_id, t.session_id, t.date_str, t.role, t.raw_content, toks),
                )
                self.conn.execute("INSERT INTO docs_fts (doc_id, fts_tokens) VALUES (?, ?)", (t.chunk_id, toks))

    def search(self, query: str, *, top_k: int = 15, now_iso: str = "") -> tuple[list[tuple[str, str, float, str, str, str]], str]:
        q_toks = [t for t in tokenize_for_fts(query).split() if len(t) >= 2]
        fts_scores: dict[str, float] = {}
        if q_toks:
            expr = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in q_toks[:24])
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
        scored: list[tuple[str, str, float, str, str, str]] = []
        for doc_id, (sid, dstr, role, text) in self.docs.items():
            sem = _sparse_cosine(q_vec, _ngram_counter(text))
            fts = fts_scores.get(doc_id, 0.0)
            if q_dense is not None and doc_id in self.vecs:
                raw_cos = _unit_dot(q_dense, self.vecs[doc_id])
                dense = 0.0 if raw_cos <= 0.30 else min(1.0, (raw_cos - 0.30) / 0.70)
                score = 0.65 * dense + 0.25 * fts + 0.10 * sem
            else:
                score = 0.55 * fts + 0.45 * sem
            if score > 0.01:
                scored.append((doc_id, sid, round(score, 4), dstr, role, text))
        scored.sort(key=lambda x: x[2], reverse=True)
        hits = scored[:top_k]
        lines = [f"### Current Time: {now_iso}", "### Retrieved Excerpts (Pure-RAG Baseline)"]
        for doc_id, _sid, sc, dstr, role, txt in hits:
            rtag = " [assistant]" if role == "assistant" else " [user]"
            snippet = txt if len(txt) <= 1800 else (txt[:1800] + "...")
            lines.append(f"- [{dstr}] ({doc_id}, score={sc}{rtag}) {snippet}")
        return hits, "\n".join(lines)


# ── Official LongMemEval-S Answer & Task-Specific Judge Prompts ──

LME_QA_SYSTEM_PROMPT = (
    "You are a personal AI assistant answering the user's question based ONLY on the provided conversation memory context.\n"
    "Rules:\n"
    "1. Give a concise, direct, accurate answer grounded strictly in the provided context.\n"
    "2. Pay close attention to `[YYYY-MM-DD]` timestamps and the Current Time: if a fact/plan/number was updated in a later session, use the LATEST updated value.\n"
    "3. For temporal questions, calculate dates/durations accurately using the timestamps.\n"
    "4. If the provided memory context does NOT contain sufficient information to answer the question, reply exactly: Not mentioned."
)


def build_lme_judge_prompt(q: LMEQuestion) -> str:
    if q.is_abstention_q:
        return (
            "You are an impartial benchmark judge for an UNANSWERABLE (abstention) memory question.\n"
            "The conversation history does NOT contain the answer.\n"
            "Mark CORRECT ONLY if the Model Answer abstains / states that the information was not mentioned or is unknown.\n"
            "Mark WRONG if the Model Answer invents or guesses an answer.\n"
            'Reply ONLY with valid JSON: {"verdict": "CORRECT" | "WRONG", "reason": "short phrase"}.'
        )
    if q.question_type == "knowledge-update":
        return (
            "You are an impartial benchmark judge for a KNOWLEDGE-UPDATE memory question.\n"
            "The user's state/fact changed over time; the Ground Truth reflects the LATEST updated fact.\n"
            "Mark CORRECT if the Model Answer states the latest updated fact (even if it also briefly notes the previous value).\n"
            "Mark WRONG if it only gives the outdated value, misses the update, or says 'Not mentioned'.\n"
            'Reply ONLY with valid JSON: {"verdict": "CORRECT" | "WRONG", "reason": "short phrase"}.'
        )
    if q.question_type == "temporal-reasoning":
        return (
            "You are an impartial benchmark judge for a TEMPORAL-REASONING memory question.\n"
            "Compare the Model Answer against the Ground Truth Answer. Equivalent date/duration formats are acceptable; "
            "minor off-by-one-day rounding on counts (e.g., '10 days' vs '11 days' when counting inclusive/exclusive) is acceptable ONLY if clearly derived from the right dates.\n"
            'Reply ONLY with valid JSON: {"verdict": "CORRECT" | "WRONG", "reason": "short phrase"}.'
        )
    if q.question_type == "single-session-preference":
        return (
            "You are an impartial benchmark judge for a PERSONAL-PREFERENCE memory question.\n"
            "The Ground Truth describes the criteria/preference the personalized response should follow.\n"
            "Mark CORRECT if the Model Answer clearly recalls and incorporates the user's stated preference/constraint.\n"
            "Mark WRONG if it ignores the preference or says 'Not mentioned'.\n"
            'Reply ONLY with valid JSON: {"verdict": "CORRECT" | "WRONG", "reason": "short phrase"}.'
        )
    return (
        "You are an impartial, strict benchmark judge for long-term memory QA.\n"
        "Compare the Model Answer against the Ground Truth Answer for the given Question.\n"
        "Mark CORRECT if the Model Answer contains all core facts/entities/counts from the Ground Truth (minor paraphrasing is fine).\n"
        "Mark WRONG if it misses key items, gives wrong details, contradicts the Ground Truth, or says 'Not mentioned'.\n"
        'Reply ONLY with valid JSON: {"verdict": "CORRECT" | "WRONG", "reason": "short phrase"}.'
    )


def lme_answer_and_judge(
    llm: LLMClient,
    cache: BenchmarkCache,
    *,
    run_sig: str,
    system_name: str,
    q: LMEQuestion,
    context: str,
) -> tuple[dict[str, Any], bool]:
    ctx_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()[:16]
    ckey = f"{run_sig}|{system_name}|{q.question_id}|{ctx_hash}"
    cached = cache.get_qa(ckey)
    if cached is None and system_name == "pure_rag":
        llm_part = next((p for p in run_sig.split("|") if p.startswith("llm=")), "")
        if llm_part:
            cached = cache.get_qa_by_suffix(f"|{llm_part}|pure_rag|{q.question_id}|{ctx_hash}")
    if cached is not None:
        return cached, True

    ans_msgs = [
        {"role": "system", "content": LME_QA_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Current Date: {q.question_date.strftime('%Y-%m-%d %H:%M')} ({q.question_date_raw})\n"
                f"Memory Context:\n{context}\n\n"
                f"User Question: {q.question}\nAnswer:"
            ),
        },
    ]
    prediction = call_llm_with_retry(llm, ans_msgs, max_tokens=1024).strip()

    if q.is_abstention_q:
        abstained = is_abstention(prediction)
        verdict = "CORRECT" if abstained else "WRONG"
        reason = "properly abstained" if abstained else "hallucinated on unanswerable question"
        f1 = 1.0 if abstained else 0.0
        em = 1.0 if abstained else 0.0
    else:
        f1 = round(token_f1_score(prediction, q.answer), 4)
        em = round(exact_match_score(prediction, q.answer), 4)
        judge_msgs = [
            {"role": "system", "content": build_lme_judge_prompt(q)},
            {
                "role": "user",
                "content": (
                    f"Question Date: {q.question_date_raw}\n"
                    f"Question: {q.question}\n"
                    f"Ground Truth Answer: {q.answer}\n"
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


# ── Metrics, Paired Significance & Report Rendering ──

def compute_lme_retrieval_metrics(
    retrieved_chunk_ids: list[str],
    retrieved_session_ids: list[str],
    q: LMEQuestion,
    rendered_context: str,
) -> dict[str, Any]:
    gold_s = set(q.answer_session_ids)
    ret_s = set(retrieved_session_ids)
    matched_s = ret_s & gold_s
    sess_any_hit = 1.0 if (matched_s and gold_s) else 0.0
    sess_full_recall = (len(matched_s) / len(gold_s)) if gold_s else 0.0

    mrr = 0.0
    seen_s: set[str] = set()
    rank = 0
    for sid in retrieved_session_ids:
        if sid in seen_s:
            continue
        seen_s.add(sid)
        rank += 1
        if sid in gold_s:
            mrr = 1.0 / rank
            break

    gold_c = set(q.answer_chunk_ids)
    ret_c = set(retrieved_chunk_ids)
    matched_c = ret_c & gold_c
    turn_any_hit = 1.0 if (matched_c and gold_c) else 0.0
    turn_full_recall = (len(matched_c) / len(gold_c)) if gold_c else 0.0

    preserved_c = {cid for cid in matched_c if cid in rendered_context}
    gate_dropped = bool(matched_c and len(preserved_c) < len(matched_c))
    return {
        "sess_any_hit": sess_any_hit,
        "sess_full_recall": round(sess_full_recall, 4),
        "sess_mrr": round(mrr, 4),
        "turn_any_hit": turn_any_hit,
        "turn_full_recall": round(turn_full_recall, 4),
        "gate_dropped": gate_dropped,
    }


def classify_lme_failure(rec: dict[str, Any], mode: str) -> str:
    if mode == "full":
        if rec.get("judge_correct", 0.0) >= 1.0:
            return ""
        if rec["is_abstention"]:
            return "abstention_hallucination"
        if rec["sess_any_hit"] == 0.0:
            return "missed_all_sessions"
        if rec["gate_dropped"]:
            return "gate_dropped_evidence"
        if rec["sess_full_recall"] < 1.0:
            return "partial_sessions_only"
        return "llm_reasoning_error"
    if rec["is_abstention"]:
        return ""
    if rec["sess_any_hit"] == 0.0:
        return "missed_all_sessions"
    if rec["gate_dropped"]:
        return "gate_dropped_evidence"
    if rec["sess_full_recall"] < 1.0:
        return "partial_sessions_only"
    return ""


def aggregate_lme_records(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"count": 0}
        out: dict[str, Any] = {
            "count": n,
            "sess_any_hit": round(sum(r["sess_any_hit"] for r in sub) / n, 4),
            "sess_full_recall": round(sum(r["sess_full_recall"] for r in sub) / n, 4),
            "sess_mrr": round(sum(r["sess_mrr"] for r in sub) / n, 4),
            "turn_any_hit": round(sum(r["turn_any_hit"] for r in sub) / n, 4),
            "avg_excerpts": round(sum(r.get("excerpts_count", 0) for r in sub) / n, 2),
            "avg_context_chars": round(sum(r.get("context_chars", 0) for r in sub) / n, 1),
            "latency_p50_ms": _percentile([r["latency_ms"] for r in sub], 0.50),
            "latency_p95_ms": _percentile([r["latency_ms"] for r in sub], 0.95),
        }
        if mode == "full":
            out["token_f1"] = round(sum(r.get("token_f1", 0.0) for r in sub) / n, 4)
            out["judge_acc"] = round(sum(r.get("judge_correct", 0.0) for r in sub) / n, 4)
        return out

    by_type = {qt: _agg([r for r in records if r["question_type"] == qt]) for qt in LME_CATEGORIES}
    abs_sub = [r for r in records if r["is_abstention"]]
    non_abs = [r for r in records if not r["is_abstention"]]
    failures = Counter(r["failure_bucket"] for r in records if r.get("failure_bucket"))
    return {
        "overall_all": _agg(records),
        "overall_non_abs": _agg(non_abs),
        "abstention": _agg(abs_sub),
        "by_type": by_type,
        "failure_attribution": dict(failures),
    }


def compute_lme_paired_significance(
    pa_records: list[dict[str, Any]],
    rag_records: list[dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    metric_key = "judge_correct" if mode == "full" else "sess_any_hit"

    def _stats(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        tt = tf = ft = ff = 0
        for p, r in pairs:
            p_ok = float(p.get(metric_key, 0.0)) >= 1.0
            r_ok = float(r.get(metric_key, 0.0)) >= 1.0
            if p_ok and r_ok:
                tt += 1
            elif p_ok and not r_ok:
                tf += 1
            elif not p_ok and r_ok:
                ft += 1
            else:
                ff += 1
        n = tt + tf + ft + ff
        return {
            "n": n,
            "metric": metric_key,
            "both_ok": tt,
            "pa_only": tf,
            "rag_only": ft,
            "both_no": ff,
            "delta": round((tf - ft) / n, 4) if n else 0.0,
            "mcnemar_p": _mcnemar_exact_p(tf, ft),
        }

    paired = list(zip(pa_records, rag_records))
    return {
        "overall_all": _stats(paired),
        "overall_non_abs": _stats([(p, r) for p, r in paired if not p["is_abstention"]]),
        "abstention": _stats([(p, r) for p, r in paired if p["is_abstention"]]),
        "by_type": {qt: _stats([(p, r) for p, r in paired if p["question_type"] == qt]) for qt in LME_CATEGORIES},
    }


def render_lme_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    mode = meta["mode"]
    pa = report["systems"]["mirror_pa_core"]
    rag = report["systems"]["pure_rag"]
    pa_all = pa["overall_all"]
    rg_all = rag["overall_all"]
    pa_na = pa["overall_non_abs"]
    rg_na = rag["overall_non_abs"]

    lines = [
        "# LongMemEval-S Benchmark Report — `mirror-pa-core` vs `Pure-RAG`",
        "",
        f"- **Date**: `{meta['timestamp']}` | **Git**: `{meta['git_commit']}`",
        f"- **Mode**: `{mode}` | **PA Top-K**: `{meta['top_k']}` | **RAG Top-K**: `{meta['rag_top_k']}` | **Consolidation**: `{meta['consolidate']}`",
        f"- **Scope**: `{meta['qas_evaluated']}` QAs (non-abs={pa_na['count']}, abs={pa['abstention']['count']}), `{meta['turns_ingested']}` turns",
        f"- **Embedding**: `{meta['embedding_sig']}` | **LLM**: `{meta['llm_model']}`",
        "",
        "## 1. Head-to-Head Summary",
        "",
    ]
    if mode == "full":
        lines.extend([
            "| System | Sess Any-Hit (Non-Abs) | Sess Full-Recall | Turn Any-Hit | Sess MRR | **Overall Judge Acc** | Non-Abs Judge | Abs Acc | Avg Chunks | p50 / p95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **mirror-pa-core** | {pa_na['sess_any_hit']:.1%} | {pa_na['sess_full_recall']:.1%} | {pa_na['turn_any_hit']:.1%} | {pa_na['sess_mrr']:.3f} | **{pa_all['judge_acc']:.1%}** | {pa_na['judge_acc']:.1%} | {pa['abstention'].get('judge_acc', 0.0):.1%} | {pa_all['avg_excerpts']} | {pa_all['latency_p50_ms']} / {pa_all['latency_p95_ms']} |",
            f"| **Pure-RAG baseline** | {rg_na['sess_any_hit']:.1%} | {rg_na['sess_full_recall']:.1%} | {rg_na['turn_any_hit']:.1%} | {rg_na['sess_mrr']:.3f} | **{rg_all['judge_acc']:.1%}** | {rg_na['judge_acc']:.1%} | {rag['abstention'].get('judge_acc', 0.0):.1%} | {rg_all['avg_excerpts']} | {rg_all['latency_p50_ms']} / {rg_all['latency_p95_ms']} |",
        ])
    else:
        lines.extend([
            "| System | Sess Any-Hit (Non-Abs) | Sess Full-Recall | Turn Any-Hit | Sess MRR | Avg Excerpts | Avg Context Chars | p50 / p95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **mirror-pa-core** | **{pa_na['sess_any_hit']:.1%}** | **{pa_na['sess_full_recall']:.1%}** | **{pa_na['turn_any_hit']:.1%}** | {pa_na['sess_mrr']:.3f} | {pa_na['avg_excerpts']} | {pa_na['avg_context_chars']} | {pa_na['latency_p50_ms']} / {pa_na['latency_p95_ms']} |",
            f"| **Pure-RAG baseline** | **{rg_na['sess_any_hit']:.1%}** | **{rg_na['sess_full_recall']:.1%}** | **{rg_na['turn_any_hit']:.1%}** | {rg_na['sess_mrr']:.3f} | {rg_na['avg_excerpts']} | {rg_na['avg_context_chars']} | {rg_na['latency_p50_ms']} / {rg_na['latency_p95_ms']} |",
        ])

    lines.extend([
        "",
        "## 2. Per-Question-Type Breakdown",
        "",
        "| Question Type | N | PA Sess-Hit | RAG Sess-Hit | PA Full-Sess | RAG Full-Sess | PA Turn-Hit | RAG Turn-Hit |" + (" PA Judge | RAG Judge |" if mode == "full" else ""),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |" + (" :---: | :---: |" if mode == "full" else ""),
    ])
    for qt in LME_CATEGORIES:
        p_t = pa["by_type"].get(qt, {})
        r_t = rag["by_type"].get(qt, {})
        if not p_t.get("count"):
            continue
        row = (
            f"| `{qt}` | {p_t['count']} "
            f"| {p_t['sess_any_hit']:.1%} | {r_t['sess_any_hit']:.1%} "
            f"| {p_t['sess_full_recall']:.1%} | {r_t['sess_full_recall']:.1%} "
            f"| {p_t['turn_any_hit']:.1%} | {r_t['turn_any_hit']:.1%} |"
        )
        if mode == "full":
            row += f" {p_t.get('judge_acc', 0.0):.1%} | {r_t.get('judge_acc', 0.0):.1%} |"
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
        ("overall_non_abs", sig.get("overall_non_abs")),
        ("abstention", sig.get("abstention")),
        *[(qt, (sig.get("by_type") or {}).get(qt)) for qt in LME_CATEGORIES],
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

    tel = report["telemetry"]
    lines.extend([
        "",
        "## 5. Telemetry",
        "",
        f"- Ingest wall time: **{tel['pa_ingest_sec']}s** | Consolidation wall time: **{tel['pa_consolidate_sec']}s** | Active structured items: **{tel['pa_active_items_total']}**",
        f"- Embedding API batches / cache hits: **{tel['emb_api_calls']} / {tel['emb_cache_hits']}** | QA cache hits: **{tel['qa_cache_hits']}** | QA errors: **{tel['qa_errors']}**",
        "",
    ])
    return "\n".join(lines)


# ── Main LongMemEval-S Runner ──

def run_longmemeval_benchmark(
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
    stratified: Optional[int] = None,
    limit_qas: Optional[int] = None,
    seed: int = 42,
    progress: bool = True,
    tag: str = "",
    llm_client_override: Optional[LLMClient] = None,
    embedding_client_override: Optional[EmbeddingClient] = None,
) -> dict[str, Any]:
    ensure_longmemeval_dataset(data_path)
    questions = load_longmemeval(data_path)
    if stratified is not None:
        questions = select_stratified(questions, stratified, seed=seed)
    elif limit_qas is not None:
        questions = questions[:limit_qas]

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
        cached_emb = CachedEmbedder(emb_client, cache, max_workers=min(workers, 4), max_text_chars=2400)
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
    run_sig = f"lme|k={top_k}|rk={eff_rag_k}|cons={consolidate}|emb={emb_sig}|llm={llm_model}"
    tmp_work = Path(tempfile.mkdtemp(prefix="lme_eval_"))
    pa_records: list[dict[str, Any]] = []
    rag_records: list[dict[str, Any]] = []
    llm_jobs: list[tuple[str, dict[str, Any], LMEQuestion, str]] = []
    pa_ingest_sec = 0.0
    pa_cons_sec = 0.0
    pa_active_items_total = 0
    qa_cache_hits = 0
    qa_errors = 0
    turns_total = sum(len(q.turns) for q in questions)

    def _log(msg: str) -> None:
        if progress:
            print(msg, file=sys.stderr, flush=True)

    try:
        # Pre-warm unique embeddings across ALL selected questions once (content-addressed dedup!)
        if cached_emb is not None:
            uniq_docs = list(dict.fromkeys(t.embed_text for q in questions for t in q.turns))
            uniq_qs = list(dict.fromkeys(q.question for q in questions))
            _log(f"[LongMemEval] Pre-warming embeddings: {len(uniq_docs)} unique turns + {len(uniq_qs)} questions...")
            cached_emb.embed_batch(uniq_docs, text_type="document")
            cached_emb.embed_batch(uniq_qs, text_type="query")
            _log(f"[LongMemEval] Embeddings ready (api_batches={cached_emb.api_calls}, cache_hits={cached_emb.cache_hits})")

        # Phase 0: Cross-question parallel consolidation when enabled (cached per question vault)
        if consolidate in ("offline", "online"):
            uncached_qs: list[tuple[LMEQuestion, str]] = []
            for q in questions:
                vkey = f"lme_vault|{q.question_id}|cons={consolidate}|llm={llm_model if consolidate == 'online' else 'none'}|turns={len(q.turns)}"
                if cache.get_vault(vkey) is None:
                    uncached_qs.append((q, vkey))
            if uncached_qs:
                cons_workers = min(workers, len(uncached_qs), 8)
                _log(
                    f"[LongMemEval] Phase 0: Consolidating {len(uncached_qs)}/{len(questions)} uncached QAs "
                    f"({consolidate}) across {cons_workers} workers..."
                )
                t_c0 = time.perf_counter()

                def _cons_one(q_obj: LMEQuestion, vkey: str) -> tuple[str, float, int]:
                    tc = time.perf_counter()
                    iso_llm = llm_client if consolidate == "online" else LLMClient(LLMConfig(mode="offline"))
                    sp_iso = MemoryComponent(
                        tmp_work / "cons_prep" / q_obj.question_id,
                        namespace=q_obj.question_id,
                        profile="general",
                        llm_client=iso_llm,
                        embedder=cached_emb,
                        embedding_sig=cached_emb.sig if cached_emb is not None else "",
                    )
                    try:
                        for t in q_obj.turns:
                            sp_iso.observe(
                                t.raw_content,
                                role=t.role,
                                session_id=t.session_id,
                                now=t.timestamp,
                                chunk_id=t.chunk_id,
                            )
                        sp_iso.consolidate(now=q_obj.question_date)
                        active_n = sp_iso.status(now=q_obj.question_date)["active_items"]
                        cache.put_vault(vkey, sp_iso.export_jsonl())
                        return q_obj.question_id, time.perf_counter() - tc, active_n
                    finally:
                        sp_iso.close()

                done_c = 0
                with ThreadPoolExecutor(max_workers=cons_workers) as pool:
                    futs = [pool.submit(_cons_one, qo, vk) for qo, vk in uncached_qs]
                    for fut in as_completed(futs):
                        qid_done, dt_c, active_n = fut.result()
                        done_c += 1
                        if done_c % max(1, min(10, len(uncached_qs) // 5 or 1)) == 0 or done_c == len(uncached_qs):
                            _log(
                                f"[LongMemEval] Consolidated {done_c}/{len(uncached_qs)} ({qid_done}, "
                                f"{dt_c:.1f}s, active_items={active_n})"
                            )
                pa_cons_sec = time.perf_counter() - t_c0

        # Phase 1: Per-question isolated retrieval for both mirror-pa-core and Pure-RAG
        t_p1 = time.perf_counter()
        step_p1 = max(1, min(50, len(questions) // 10 or 1))
        for idx_q, q in enumerate(questions, start=1):
            q_dir = tmp_work / f"q_{idx_q}_{q.question_id}"
            sp = MemoryComponent(
                q_dir / "pa",
                namespace=q.question_id,
                profile="general",
                llm_client=LLMClient(LLMConfig(mode="offline")),
                embedder=cached_emb,
                embedding_sig=cached_emb.sig if cached_emb is not None else "",
            )
            rag = LMEPureRAGBaseline(q_dir / "rag.db", embedder=cached_emb)
            try:
                vkey = f"lme_vault|{q.question_id}|cons={consolidate}|llm={llm_model if consolidate == 'online' else 'none'}|turns={len(q.turns)}"
                cached_jsonl = cache.get_vault(vkey) if consolidate in ("offline", "online") else None
                t0 = time.perf_counter()
                if cached_jsonl is not None:
                    sp.import_jsonl(cached_jsonl)
                else:
                    for t in q.turns:
                        sp.observe(
                            t.raw_content,
                            role=t.role,
                            session_id=t.session_id,
                            now=t.timestamp,
                            chunk_id=t.chunk_id,
                        )
                pa_ingest_sec += time.perf_counter() - t0
                pa_active_items_total += sp.status(now=q.question_date)["active_items"]

                rag.index_turns(q.turns)

                # 1) mirror-pa-core recall
                tq = time.perf_counter()
                pkt = sp.recall(q.question, now=q.question_date, top_k=top_k)
                pa_lat = (time.perf_counter() - tq) * 1000.0
                pa_cids = [ex["chunk_id"] for ex in pkt.raw_excerpts]
                pa_sids = [str(ex.get("session_id") or ex["chunk_id"].split("__t")[0]) for ex in pkt.raw_excerpts]
                pa_m = compute_lme_retrieval_metrics(pa_cids, pa_sids, q, pkt.rendered_context)
                pa_rec: dict[str, Any] = {
                    "question_id": q.question_id,
                    "question_type": q.question_type,
                    "is_abstention": q.is_abstention_q,
                    "question": q.question,
                    "answer_session_ids": q.answer_session_ids,
                    "retrieved_session_ids": list(dict.fromkeys(pa_sids)),
                    "excerpts_count": len(pa_cids),
                    "context_chars": len(pkt.rendered_context),
                    "latency_ms": round(pa_lat, 2),
                    **pa_m,
                }
                pa_records.append(pa_rec)
                if mode == "full" and llm_client is not None:
                    llm_jobs.append(("mirror_pa_core", pa_rec, q, pkt.rendered_context))
                else:
                    pa_rec["failure_bucket"] = classify_lme_failure(pa_rec, mode)

                # 2) Pure-RAG baseline
                tr = time.perf_counter()
                rag_hits, rag_ctx = rag.search(q.question, top_k=eff_rag_k, now_iso=q.question_date.isoformat())
                rag_lat = (time.perf_counter() - tr) * 1000.0
                rag_cids = [h[0] for h in rag_hits]
                rag_sids = [h[1] for h in rag_hits]
                rag_m = compute_lme_retrieval_metrics(rag_cids, rag_sids, q, rag_ctx)
                rag_rec: dict[str, Any] = {
                    "question_id": q.question_id,
                    "question_type": q.question_type,
                    "is_abstention": q.is_abstention_q,
                    "question": q.question,
                    "answer_session_ids": q.answer_session_ids,
                    "retrieved_session_ids": list(dict.fromkeys(rag_sids)),
                    "excerpts_count": len(rag_cids),
                    "context_chars": len(rag_ctx),
                    "latency_ms": round(rag_lat, 2),
                    **rag_m,
                }
                rag_records.append(rag_rec)
                if mode == "full" and llm_client is not None:
                    llm_jobs.append(("pure_rag", rag_rec, q, rag_ctx))
                else:
                    rag_rec["failure_bucket"] = classify_lme_failure(rag_rec, mode)
            finally:
                sp.close()
                rag.close()
                shutil.rmtree(q_dir, ignore_errors=True)

            if idx_q % step_p1 == 0 or idx_q == len(questions):
                _log(f"[LongMemEval] Retrieval {idx_q}/{len(questions)} ({time.perf_counter() - t_p1:.1f}s)")

        # Phase 2: Concurrent LLM QA + Task-Specific Judge
        if mode == "full" and llm_client is not None and llm_jobs:
            total_jobs = len(llm_jobs)
            done_jobs = 0
            t_llm = time.perf_counter()
            _log(f"[LongMemEval] Starting QA + Judge phase: {total_jobs} jobs across {workers} workers...")

            def _exec(job: tuple[str, dict[str, Any], LMEQuestion, str]) -> tuple[dict[str, Any], dict[str, Any], bool, Optional[str]]:
                sys_name, rec, q_obj, ctx = job
                try:
                    qa_out, hit = lme_answer_and_judge(
                        llm_client,
                        cache,
                        run_sig=run_sig,
                        system_name=sys_name,
                        q=q_obj,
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

            step_j = max(1, min(50, total_jobs // 10 or 1))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_exec, j) for j in llm_jobs]
                for fut in as_completed(futs):
                    rec, qa_out, hit, err = fut.result()
                    rec.update(qa_out)
                    rec["failure_bucket"] = "api_error" if err else classify_lme_failure(rec, mode)
                    done_jobs += 1
                    if hit:
                        qa_cache_hits += 1
                    if err:
                        qa_errors += 1
                        if qa_errors <= 3:
                            _log(f"[LongMemEval] ERROR #{qa_errors}: {err}")
                    if done_jobs % step_j == 0 or done_jobs == total_jobs:
                        el = time.perf_counter() - t_llm
                        eta = (total_jobs - done_jobs) / max(done_jobs / max(el, 1e-6), 1e-6)
                        _log(
                            f"[LongMemEval] QA+Judge {done_jobs}/{total_jobs} ({100.0 * done_jobs / total_jobs:.1f}%) "
                            f"| elapsed {el:.1f}s | ETA {eta:.0f}s | cache_hits={qa_cache_hits} | errors={qa_errors}"
                        )
    finally:
        cache.close()
        shutil.rmtree(tmp_work, ignore_errors=True)

    per_qa_paired = [
        {
            "question_id": p["question_id"],
            "question_type": p["question_type"],
            "is_abstention": p["is_abstention"],
            "pa_sess_hit": p["sess_any_hit"],
            "rag_sess_hit": r["sess_any_hit"],
            "pa_turn_hit": p["turn_any_hit"],
            "rag_turn_hit": r["turn_any_hit"],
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
            "qa_prompt_sha256": hashlib.sha256(LME_QA_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16],
            "mode": mode,
            "top_k": top_k,
            "rag_top_k": eff_rag_k,
            "consolidate": consolidate,
            "embedding_sig": emb_sig,
            "llm_model": llm_model_public,
            "stratified": stratified,
            "seed": seed,
            "turns_ingested": turns_total,
            "qas_evaluated": len(pa_records),
        },
        "telemetry": {
            "pa_ingest_sec": round(pa_ingest_sec, 2),
            "pa_consolidate_sec": round(pa_cons_sec, 2),
            "pa_active_items_total": pa_active_items_total,
            "emb_api_calls": cached_emb.api_calls if cached_emb else 0,
            "emb_cache_hits": cached_emb.cache_hits if cached_emb else 0,
            "qa_cache_hits": qa_cache_hits,
            "qa_errors": qa_errors,
            "workers": workers,
        },
        "systems": {
            "mirror_pa_core": aggregate_lme_records(pa_records, mode),
            "pure_rag": aggregate_lme_records(rag_records, mode),
        },
        "paired_significance": compute_lme_paired_significance(pa_records, rag_records, mode),
        "failure_samples": [
            {
                "question_id": r["question_id"],
                "question_type": r["question_type"],
                "question": r["question"],
                "answer_session_ids": r["answer_session_ids"],
                "retrieved_session_ids": r["retrieved_session_ids"][:5],
                "failure_bucket": r["failure_bucket"],
            }
            for r in pa_records
            if r["failure_bucket"]
        ][:20],
        "per_qa_paired": per_qa_paired,
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    slug = tag or f"{mode}_k{top_k}_{consolidate}_{'emb' if use_embedding else 'fts'}"
    json_path = report_dir / f"longmemeval_{slug}.json"
    md_path = report_dir / f"longmemeval_{slug}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_lme_markdown(report), encoding="utf-8")
    report["_paths"] = {"json": str(json_path), "markdown": str(md_path)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Anti-Hype LongMemEval-S Benchmark Runner for mirror-pa-core")
    parser.add_argument("--data-path", default=str(PKG_ROOT / "benchmarks" / "data" / "longmemeval_s_cleaned.json"))
    parser.add_argument("--cache-path", default=str(PKG_ROOT / "benchmarks" / "cache" / "longmemeval_cache.db"))
    parser.add_argument("--report-dir", default=str(PKG_ROOT / "benchmarks" / "reports"))
    parser.add_argument("--mode", choices=("retrieval", "full"), default="retrieval")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--rag-top-k", type=int, default=None)
    parser.add_argument("--consolidate", choices=("none", "offline", "online"), default="none")
    parser.add_argument("--use-embedding", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stratified", type=int, default=None, help="Deterministic stratified sample size (e.g. 100)")
    parser.add_argument("--limit-qas", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    rep = run_longmemeval_benchmark(
        data_path=Path(args.data_path),
        cache_path=Path(args.cache_path),
        report_dir=Path(args.report_dir),
        mode=args.mode,
        top_k=args.top_k,
        rag_top_k=args.rag_top_k,
        consolidate=args.consolidate,
        use_embedding=args.use_embedding,
        workers=args.workers,
        stratified=args.stratified,
        limit_qas=args.limit_qas,
        seed=args.seed,
        progress=not args.quiet,
        tag=args.tag,
    )
    print(render_lme_markdown(rep))
    print(f"\nSaved JSON report: {rep['_paths']['json']}")
    print(f"Saved Markdown report: {rep['_paths']['markdown']}")


if __name__ == "__main__":
    main()
