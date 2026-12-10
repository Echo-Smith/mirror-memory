"""Token-Matched LongMemEval-S v2.1 Benchmark Runner (Lazy Cache + 2x2 Factorial + Bootstrap CI).

Evaluates mirror-pa-core v2.1 against strictly token-matched Pure-RAG@k baselines on LongMemEval-S
with 100% reuse of cached turn embeddings from `benchmarks/cache/longmemeval_cache.db` (zero RAM blowup
via lazy SQLite hash lookup, max_text_chars=2400 matching the official LongMemEval cache).

Arms:
  - rag_k15        (Pure-RAG@15 raw turns)
  - pa_l1          (PA Layer 1 only: default 12/14 + nb2, no L2)
  - l2_only_k15    (Layer 2 Top-15 semantic cards ONLY, zero raw turns)
  - pa_l2_k15      (PA Full with Query-Scoped L2 Top-15 + L1 raw turns)
  - rag_k25        (Pure-RAG@25 raw turns — matched/larger than pa_l2_k15 & pa_l2_k40)
  - pa_l2_k40      (PA Full with Query-Scoped L2 Top-40 + L1 raw turns)
  - rag_k45        (Pure-RAG@45 raw turns — >2x larger than pa_l2_k40)
  - Optional `--include-factorial`: rag_k15_l2_k40 (2x2 cell: Pure-RAG@15 + PA L2@40)

Usage:
  # 0-cost dry-run verifying exact character budgets & cache coverage:
  PYTHONPATH=src:. python3.12 -m benchmarks.token_matched_lme --dry-run --stratified 100

  # Live run (reuses 100% cached turn embeddings; resumable per-QA vault & QA checkpoints):
  LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1" \
  LLM_MODEL="qwen3.8-flash" \
  LLM_API_KEY="YOUR_KEY" \
  PYTHONPATH=src:. python3.12 -m benchmarks.token_matched_lme \
    --stratified 100 --consolidation-no-think --include-factorial --workers 6 --tag qwen3.8_v2_1_lme100
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PKG_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PKG_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from agent_memory.component import MemoryComponent
from agent_memory.providers import EmbeddingClient, EmbeddingConfig, LLMClient, LLMConfig
from benchmarks.locomo_runner import (
    BenchmarkCache,
    _detect_git_commit,
    call_llm_with_retry,
    exact_match_score,
    is_abstention,
    token_f1_score,
)
from benchmarks.longmemeval_runner import (
    LME_CATEGORIES,
    LME_QA_SYSTEM_PROMPT,
    LMEPureRAGBaseline,
    LMEQuestion,
    build_lme_judge_prompt,
    compute_lme_retrieval_metrics,
    load_longmemeval,
    select_stratified,
)
from benchmarks.token_matched_locomo import _exact_mcnemar, _percentile, _strip_raw_section


class LazyCacheEmbedder:
    """Memory-efficient SQLite-backed cache-first embedder (never loads entire GB cache into RAM)."""

    def __init__(
        self,
        primary_cache_db: Path,
        *,
        extra_cache_db: Optional[Path] = None,
        fallback_client: Optional[EmbeddingClient] = None,
        sig: str = "text-embedding-v4:1024",
        max_text_chars: int = 2400,
    ):
        self.sig = sig
        self.max_text_chars = max_text_chars
        self._fallback = fallback_client
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.api_calls = 0

        self._primary_conn = (
            sqlite3.connect(str(primary_cache_db), check_same_thread=False, timeout=30.0)
            if primary_cache_db.is_file()
            else None
        )
        self._extra_conn: Optional[sqlite3.Connection] = None
        if extra_cache_db is not None:
            extra_cache_db.parent.mkdir(parents=True, exist_ok=True)
            self._extra_conn = sqlite3.connect(str(extra_cache_db), check_same_thread=False, timeout=30.0)
            self._extra_conn.execute("PRAGMA journal_mode=WAL;")
            self._extra_conn.execute(
                "CREATE TABLE IF NOT EXISTS emb_cache ("
                "sig TEXT NOT NULL, text_type TEXT NOT NULL, text_hash TEXT NOT NULL, vec_json TEXT NOT NULL, "
                "PRIMARY KEY (sig, text_type, text_hash))"
            )
            self._extra_conn.commit()
        self._local_memo: dict[tuple[str, str], list[float]] = {}

    def close(self) -> None:
        with self._lock:
            if self._primary_conn is not None:
                self._primary_conn.close()
                self._primary_conn = None
            if self._extra_conn is not None:
                self._extra_conn.close()
                self._extra_conn = None

    def _norm(self, text: str) -> str:
        s = (text or "").strip() or " "
        return s[: self.max_text_chars] if (self.max_text_chars and len(s) > self.max_text_chars) else s

    @staticmethod
    def _h(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _lookup_db(self, text_type: str, th: str) -> Optional[list[float]]:
        types_to_try = [text_type] + [t for t in ("document", "query") if t != text_type]
        for conn in (self._primary_conn, self._extra_conn):
            if conn is None:
                continue
            for tt in types_to_try:
                try:
                    row = conn.execute(
                        "SELECT vec_json FROM emb_cache WHERE sig = ? AND text_type = ? AND text_hash = ?",
                        (self.sig, tt, th),
                    ).fetchone()
                    if row is not None:
                        return json.loads(row[0])
                except sqlite3.OperationalError:
                    continue
        return None

    def _persist_extra(self, rows: list[tuple[str, str, list[float]]]) -> None:
        if self._extra_conn is None or not rows:
            return
        with self._extra_conn:
            self._extra_conn.executemany(
                "INSERT OR REPLACE INTO emb_cache (sig, text_type, text_hash, vec_json) VALUES (?, ?, ?, ?)",
                [(self.sig, tt, th, json.dumps(v)) for tt, th, v in rows],
            )

    def __call__(self, text: str, text_type: str = "document") -> list[float]:
        norm_t = self._norm(text)
        th = self._h(norm_t)
        with self._lock:
            vec = self._local_memo.get((text_type, th))
            if vec is None:
                vec = self._lookup_db(text_type, th)
                if vec is not None:
                    if len(self._local_memo) > 8000:
                        self._local_memo.clear()
                    self._local_memo[(text_type, th)] = vec
            if vec is not None:
                self.hits += 1
                return vec

        if self._fallback is not None:
            vecs = self._fallback.embed_batch([norm_t], text_type=text_type)
            v = vecs[0] if vecs else []
            with self._lock:
                self.api_calls += 1
                if v:
                    self._local_memo[(text_type, th)] = v
                    self._persist_extra([(text_type, th, v)])
            return v

        with self._lock:
            self.misses += 1
        return []

    def embed_batch(self, texts: list[str], text_type: str = "document") -> list[list[float]]:
        out: list[Optional[list[float]]] = [None] * len(texts)
        missing_idx: list[int] = []
        norm_texts = [self._norm(t) for t in texts]
        hashes = [self._h(t) for t in norm_texts]

        with self._lock:
            for i, th in enumerate(hashes):
                v = self._local_memo.get((text_type, th))
                if v is None:
                    v = self._lookup_db(text_type, th)
                if v is not None:
                    out[i] = v
                    self.hits += 1
                else:
                    missing_idx.append(i)

        if missing_idx and self._fallback is not None:
            bs = 10
            to_persist: list[tuple[str, str, list[float]]] = []
            for start in range(0, len(missing_idx), bs):
                chunk_idxs = missing_idx[start : start + bs]
                chunk_texts = [norm_texts[i] for i in chunk_idxs]
                vecs = self._fallback.embed_batch(chunk_texts, text_type=text_type)
                with self._lock:
                    self.api_calls += 1
                for i, v in zip(chunk_idxs, vecs):
                    out[i] = v
                    to_persist.append((text_type, hashes[i], v))
            with self._lock:
                self._persist_extra(to_persist)
        elif missing_idx:
            with self._lock:
                self.misses += len(missing_idx)
        return [v if v is not None else [] for v in out]


def _paired_qa_stats(
    arm_a_rows: list[dict[str, Any]],
    arm_b_rows: list[dict[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired McNemar exact p + paired bootstrap 95% CI over independent LongMemEval QAs."""
    n = len(arm_a_rows)
    a_only = b_only = 0
    diffs: list[int] = []
    for ra, rb in zip(arm_a_rows, arm_b_rows):
        ca = int(ra["judge_correct"] >= 1.0)
        cb = int(rb["judge_correct"] >= 1.0)
        diffs.append(ca - cb)
        if ca == 1 and cb == 0:
            a_only += 1
        elif ca == 0 and cb == 1:
            b_only += 1

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boots.append(s / max(1, n))
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]

    return {
        "n": n,
        "qa_a_only": a_only,
        "qa_b_only": b_only,
        "qa_delta": round((a_only - b_only) / max(1, n), 4),
        "qa_mcnemar_p": _exact_mcnemar(a_only, b_only),
        "boot_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
    }


def _answer_and_judge_lme_arm(
    llm: LLMClient,
    cache: BenchmarkCache,
    *,
    model_sig: str,
    arm: str,
    q: LMEQuestion,
    context: str,
) -> tuple[dict[str, Any], bool, float]:
    ctx_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()[:16]
    ckey = f"tm_lme|{model_sig}|{arm}|{q.question_id}|{ctx_hash}"
    cached = cache.get_qa(ckey)
    if cached is not None:
        return cached, True, float(cached.get("ans_latency_ms", 0.0))

    t0 = time.perf_counter()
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
    ans_ms = round((time.perf_counter() - t0) * 1000.0, 1)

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

    res = {
        "prediction": prediction,
        "token_f1": f1,
        "exact_match": em,
        "judge_verdict": verdict,
        "judge_correct": 1.0 if verdict == "CORRECT" else 0.0,
        "judge_reason": reason,
        "ans_latency_ms": ans_ms,
        "pred_chars": len(prediction),
    }
    cache.put_qa(ckey, res)
    return res, False, ans_ms


def render_lme_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines = [
        "# Token-Matched LongMemEval-S v2.1 Truth Experiment",
        "",
        f"- **Date**: `{meta['timestamp']}` | **Git**: `{meta['git_commit']}`",
        f"- **Model**: `{meta['llm_model']}` | **Sample**: `{meta['total_qas']}` stratified QAs (`seed={meta['seed']}`)",
        f"- **Consolidation**: `v2.1` (`disable_thinking={meta['consolidation_disable_thinking']}`) | **Cache**: `emb_hits={meta['emb_hits']}`, `emb_misses={meta['emb_misses']}`, `qa_cache_hits={meta['qa_cache_hits']}`, `errors={meta['errors']}`",
        "",
        "## 1. Accuracy vs. Context Budget & End-to-End Latency (All Arms)",
        "",
        "| Arm | Avg Chars | ~Est Tok | Avg Pred | Recall p50/p95 (ms) | E2E Ans p50/p95 (ms) | **Judge Acc** | Sess-Hit | Turn-Hit | S-User | S-Asst | S-Pref | K-Upd | Temp | Multi | Abs |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in meta["arms"]:
        s = report["arms"][arm]
        bc = s["by_type"]
        lines.append(
            f"| `{arm}` | {s['avg_chars']:.0f} | {s['avg_chars']/4000:.2f}k | {s['avg_pred_chars']:.0f} "
            f"| {s['recall_p50_ms']:.1f} / {s['recall_p95_ms']:.1f} "
            f"| {s['ans_p50_ms']:.0f} / {s['ans_p95_ms']:.0f} "
            f"| **{s['judge_acc']:.1%}** | {s['sess_any_hit']:.1%} | {s['turn_any_hit']:.1%} "
            f"| {bc.get('single-session-user', 0):.1%} | {bc.get('single-session-assistant', 0):.1%} "
            f"| {bc.get('single-session-preference', 0):.1%} | {bc.get('knowledge-update', 0):.1%} "
            f"| {bc.get('temporal-reasoning', 0):.1%} | {bc.get('multi-session', 0):.1%} "
            f"| {s.get('abstention_acc', 0):.1%} |"
        )

    lines.extend([
        "",
        "## 2. Strictly Token-Matched & 2x2 Factorial Paired Comparisons (McNemar + Paired Bootstrap 95% CI)",
        "",
        "| Comparison (A vs B) | Budget Pair | QA Δ (b vs c) | Exact McNemar `p` | **Paired Boot 95% CI** |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    for name, st in report["paired_comparisons"].items():
        lo, hi = st["boot_95ci"]
        lines.append(
            f"| `{name}` | {st['budget_note']} | **{st['qa_delta']:+.1%}** ({st['qa_a_only']} vs {st['qa_b_only']}) "
            f"| `{st['qa_mcnemar_p']:.3e}` | `[{lo:+.1%}, {hi:+.1%}]` |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Token-Matched LongMemEval-S v2.1 Truth Experiment")
    parser.add_argument("--data", default=str(PKG_ROOT / "benchmarks" / "data" / "longmemeval_s_cleaned.json"))
    parser.add_argument("--lme-cache", default=str(PKG_ROOT / "benchmarks" / "cache" / "longmemeval_cache.db"))
    parser.add_argument("--tm-cache", default=str(PKG_ROOT / "benchmarks" / "cache" / "tm_lme_cache.db"))
    parser.add_argument("--report-dir", default=str(PKG_ROOT / "benchmarks" / "reports"))
    parser.add_argument("--stratified", type=int, default=100, help="Stratified QAs across all 6 types (0 = all 500)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--consolidation-no-think", action="store_true", help="Disable thinking ONLY for offline consolidation")
    parser.add_argument("--include-factorial", action="store_true", help="Include 2x2 cell rag_k15_l2_k40")
    parser.add_argument("--dry-run", action="store_true", help="0 API calls: verify retrieval budgets & cache hits")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    arms = [
        "rag_k15",
        "pa_l1",
        "l2_only_k15",
        "pa_l2_k15",
        "rag_k25",
        "pa_l2_k40",
        "rag_k45",
    ]
    if args.include_factorial:
        arms.append("rag_k15_l2_k40")

    all_qs = load_longmemeval(Path(args.data))
    questions = select_stratified(all_qs, args.stratified, seed=args.seed) if args.stratified > 0 else all_qs
    print(f"[TokenMatched-LME] Loaded {len(questions)} LongMemEval-S QAs | arms={len(arms)}", file=sys.stderr)

    llm_url = os.environ.get("LLM_BASE_URL") or os.environ.get("MEMORY_LLM_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model = os.environ.get("LLM_MODEL") or os.environ.get("MEMORY_LLM_MODEL") or ""
    llm_key = os.environ.get("LLM_API_KEY") or os.environ.get("MEMORY_LLM_API_KEY") or os.environ.get("DASHSCOPE_API_KEY") or ""
    llm: Optional[LLMClient] = None
    fallback_emb: Optional[EmbeddingClient] = None

    if not args.dry_run:
        if not llm_model or not llm_key:
            raise RuntimeError("Set LLM_MODEL and LLM_API_KEY to run live evaluation.")
        llm = LLMClient(LLMConfig(mode="openai", base_url=llm_url, api_key=llm_key, model=llm_model, temperature=0.0))
        pre = llm.test_connection()
        if not pre.get("ok"):
            raise RuntimeError(f"LLM preflight failed for {llm_model}: {pre.get('error')}")
        emb_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("MEMORY_EMBEDDING_API_KEY") or llm_key
        fallback_emb = EmbeddingClient(
            EmbeddingConfig(
                enabled=True,
                base_url="https://dashscope.aliyuncs.com/api/v1",
                api_key=emb_key,
                model="text-embedding-v4",
                dimensions=1024,
            )
        )

    embedder = LazyCacheEmbedder(
        Path(args.lme_cache),
        extra_cache_db=Path(args.tm_cache),
        fallback_client=fallback_emb,
        max_text_chars=2400,
    )

    # Phase 0: Resumable parallel v2.1 consolidation across all selected QAs
    vault_dumps: dict[str, str] = {}
    think_flag = 0 if args.consolidation_no_think else 1
    tm_cache = BenchmarkCache(Path(args.tm_cache))
    try:
        if not args.dry_run:
            assert llm is not None
            cons_llm = LLMClient(LLMConfig(mode="openai", base_url=llm_url, api_key=llm_key, model=llm_model, temperature=0.0))
            if args.consolidation_no_think:
                cons_llm.consolidation_extra_body = {"enable_thinking": False}  # type: ignore[attr-defined]
            uncached_qs: list[tuple[LMEQuestion, str]] = []
            for q in questions:
                vkey = f"lme_vault_v2_1|{q.question_id}|llm={llm_model}|think={think_flag}|turns={len(q.turns)}"
                hit = tm_cache.get_vault(vkey)
                if hit is not None:
                    vault_dumps[q.question_id] = hit
                else:
                    uncached_qs.append((q, vkey))
            if uncached_qs:
                print(
                    f"[TokenMatched-LME] Running v2.1 consolidation (think={think_flag}) on {len(uncached_qs)}/{len(questions)} QAs across {args.workers} workers...",
                    file=sys.stderr, flush=True,
                )
                t_c = time.perf_counter()
                done_c = 0

                def _cons_one(pair: tuple[LMEQuestion, str]) -> tuple[str, str, str, int, float]:
                    q_obj, vk = pair
                    tc0 = time.perf_counter()
                    with tempfile.TemporaryDirectory(prefix=f"tm_lme_v21_{q_obj.question_id[:8]}_") as ctd:
                        sp = MemoryComponent(
                            Path(ctd) / "ns",
                            namespace=q_obj.question_id,
                            profile="general",
                            embedder=embedder,
                            embedding_sig=embedder.sig,
                            llm_client=cons_llm,
                        )
                        try:
                            for t in q_obj.turns:
                                sp.observe(t.raw_content, role=t.role, session_id=t.session_id, now=t.timestamp, chunk_id=t.chunk_id)
                            sp.consolidate(now=q_obj.question_date)
                            act_n = sum(1 for it in sp.store.list_items() if it.status == "active")
                            dump = sp.export_jsonl()
                            return q_obj.question_id, vk, dump, act_n, round(time.perf_counter() - tc0, 1)
                        finally:
                            sp.close()

                with ThreadPoolExecutor(max_workers=min(args.workers, len(uncached_qs))) as pool:
                    futs = [pool.submit(_cons_one, p) for p in uncached_qs]
                    for fut in as_completed(futs):
                        qid, vk, dump, act_n, sec = fut.result()
                        tm_cache.put_vault(vk, dump)
                        vault_dumps[qid] = dump
                        done_c += 1
                        if done_c % 5 == 0 or done_c == len(uncached_qs):
                            print(
                                f"[TokenMatched-LME] Consolidated {done_c}/{len(uncached_qs)} ({qid}: {act_n} active in {sec}s | elapsed {time.perf_counter()-t_c:.0f}s | new_emb_calls={embedder.api_calls})",
                                file=sys.stderr, flush=True,
                            )

        # Phase 1: Build exact contexts locally for every (q, arm)
        contexts: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
        t_prep = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="tm_lme_ctx_") as td:
            td_path = Path(td)
            for idx, q in enumerate(questions):
                rag = LMEPureRAGBaseline(td_path / f"rag_{idx}.db", embedder=embedder)
                rag.index_turns(q.turns)

                pa_l1 = MemoryComponent(
                    td_path / f"l1_{idx}",
                    namespace=q.question_id,
                    profile="general",
                    embedder=embedder,
                    embedding_sig=embedder.sig,
                )
                for t in q.turns:
                    pa_l1.observe(t.raw_content, role=t.role, session_id=t.session_id, now=t.timestamp, chunk_id=t.chunk_id)

                pa_full: Optional[MemoryComponent] = None
                if q.question_id in vault_dumps:
                    pa_full = MemoryComponent(
                        td_path / f"full_{idx}",
                        namespace=q.question_id,
                        profile="general",
                        embedder=embedder,
                        embedding_sig=embedder.sig,
                    )
                    pa_full.import_jsonl(vault_dumps[q.question_id])

                try:
                    rag_map: dict[str, tuple[str, float, dict[str, Any]]] = {}
                    for arm_name, rk in [("rag_k15", 15), ("rag_k25", 25), ("rag_k45", 45)]:
                        t0 = time.perf_counter()
                        hits, ctx = rag.search(q.question, top_k=rk, now_iso=q.question_date.isoformat())
                        ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        rm = compute_lme_retrieval_metrics([h[0] for h in hits], [h[1] for h in hits], q, ctx)
                        rag_map[arm_name] = (ctx, ms, rm)
                        contexts[arm_name].append({"q": q, "context": ctx, "recall_ms": ms, "ret": rm})

                    t0 = time.perf_counter()
                    pkt_l1 = pa_l1.recall(q.question, now=q.question_date)
                    ms_l1 = round((time.perf_counter() - t0) * 1000.0, 2)
                    rm_l1 = compute_lme_retrieval_metrics(
                        [e["chunk_id"] for e in pkt_l1.raw_excerpts],
                        [e["session_id"] for e in pkt_l1.raw_excerpts],
                        q, pkt_l1.rendered_context,
                    )
                    contexts["pa_l1"].append({"q": q, "context": pkt_l1.rendered_context, "recall_ms": ms_l1, "ret": rm_l1})

                    src_full = pa_full if pa_full is not None else pa_l1
                    t0 = time.perf_counter()
                    pkt_15 = src_full.recall(q.question, now=q.question_date, max_surface_items=15)
                    ms_15 = round((time.perf_counter() - t0) * 1000.0, 2)
                    rm_15 = compute_lme_retrieval_metrics(
                        [e["chunk_id"] for e in pkt_15.raw_excerpts],
                        [e["session_id"] for e in pkt_15.raw_excerpts],
                        q, pkt_15.rendered_context,
                    )
                    contexts["pa_l2_k15"].append({"q": q, "context": pkt_15.rendered_context, "recall_ms": ms_15, "ret": rm_15})
                    ctx_l2_only = _strip_raw_section(pkt_15.rendered_context)
                    contexts["l2_only_k15"].append({"q": q, "context": ctx_l2_only, "recall_ms": ms_15, "ret": rm_15})

                    t0 = time.perf_counter()
                    pkt_40 = src_full.recall(q.question, now=q.question_date, max_surface_items=40)
                    ms_40 = round((time.perf_counter() - t0) * 1000.0, 2)
                    rm_40 = compute_lme_retrieval_metrics(
                        [e["chunk_id"] for e in pkt_40.raw_excerpts],
                        [e["session_id"] for e in pkt_40.raw_excerpts],
                        q, pkt_40.rendered_context,
                    )
                    contexts["pa_l2_k40"].append({"q": q, "context": pkt_40.rendered_context, "recall_ms": ms_40, "ret": rm_40})

                    if args.include_factorial:
                        r15_ctx, r15_ms, r15_rm = rag_map["rag_k15"]
                        ctx_fac = _strip_raw_section(pkt_40.rendered_context) + "\n\n" + r15_ctx
                        contexts["rag_k15_l2_k40"].append({"q": q, "context": ctx_fac, "recall_ms": round(r15_ms + ms_40, 2), "ret": r15_rm})
                finally:
                    rag.close()
                    pa_l1.close()
                    if pa_full is not None:
                        pa_full.close()

        print(
            f"[TokenMatched-LME] Built all contexts in {time.perf_counter()-t_prep:.1f}s | emb_hits={embedder.hits}, emb_misses={embedder.misses}",
            file=sys.stderr,
        )

        if args.dry_run:
            print("\n=== LONGMEMEVAL-S DRY-RUN EXACT PROMPT-CHARACTER BUDGETS (0 API CALLS) ===")
            print(f"{'Arm':16s} | {'N':>4s} | {'Avg Chars':>9s} | {'~Est Tok':>8s} | {'Sess-Hit':>8s} | {'Turn-Hit':>8s} | {'Recall p50/p95 ms':>17s}")
            print("-" * 88)
            for arm in arms:
                rows = contexts[arm]
                avg_c = sum(len(r["context"]) for r in rows) / max(1, len(rows))
                sh = sum(r["ret"]["sess_any_hit"] for r in rows) / max(1, len(rows))
                th = sum(r["ret"]["turn_any_hit"] for r in rows) / max(1, len(rows))
                p50 = _percentile([r["recall_ms"] for r in rows], 0.50)
                p95 = _percentile([r["recall_ms"] for r in rows], 0.95)
                print(f"{arm:16s} | {len(rows):4d} | {avg_c:9.1f} | {avg_c/4000:7.2f}k | {100*sh:7.1f}% | {100*th:7.1f}% | {p50:7.1f} / {p95:7.1f}")
            return

        # Phase 2: Live Answering & Judging
        assert llm is not None
        jobs: list[tuple[str, int, dict[str, Any]]] = []
        for arm in arms:
            for idx, rec in enumerate(contexts[arm]):
                jobs.append((arm, idx, rec))

        t_eval = time.perf_counter()
        done = cache_hits = errors = 0
        step = max(1, min(60, len(jobs) // 12 or 1))
        results: dict[str, list[dict[str, Any]]] = {arm: [{} for _ in contexts[arm]] for arm in arms}

        def _run_job(job: tuple[str, int, dict[str, Any]]) -> tuple[str, int, dict[str, Any], bool, bool]:
            arm, idx, rec = job
            q: LMEQuestion = rec["q"]
            try:
                res, hit, ans_ms = _answer_and_judge_lme_arm(
                    llm, tm_cache, model_sig=llm_model, arm=arm, q=q, context=rec["context"]
                )
                row = {
                    "question_id": q.question_id,
                    "question_type": q.question_type,
                    "is_abstention": q.is_abstention_q,
                    "context_chars": len(rec["context"]),
                    "recall_ms": rec["recall_ms"],
                    "ans_latency_ms": ans_ms,
                    **rec["ret"],
                    **res,
                }
                return arm, idx, row, hit, False
            except Exception as exc:
                row = {
                    "question_id": q.question_id,
                    "question_type": q.question_type,
                    "is_abstention": q.is_abstention_q,
                    "context_chars": len(rec["context"]),
                    "recall_ms": rec["recall_ms"],
                    "ans_latency_ms": 0.0,
                    **rec["ret"],
                    "prediction": "",
                    "token_f1": 0.0,
                    "exact_match": 0.0,
                    "judge_verdict": "ERROR",
                    "judge_correct": 0.0,
                    "judge_reason": f"api_error:{str(exc)[:80]}",
                    "pred_chars": 0,
                }
                return arm, idx, row, False, True

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(_run_job, j) for j in jobs]
            for fut in as_completed(futs):
                arm, idx, row, hit, err = fut.result()
                results[arm][idx] = row
                done += 1
                if hit:
                    cache_hits += 1
                if err:
                    errors += 1
                if done % step == 0 or done == len(jobs):
                    el = time.perf_counter() - t_eval
                    print(
                        f"[TokenMatched-LME] {done}/{len(jobs)} ({100.0*done/len(jobs):.1f}%) | {el:.1f}s | cache_hits={cache_hits} | errors={errors}",
                        file=sys.stderr, flush=True,
                    )

        arm_summaries: dict[str, Any] = {}
        for arm in arms:
            rows = results[arm]
            by_type: dict[str, list[float]] = defaultdict(list)
            abs_vals: list[float] = []
            for r in rows:
                by_type[r["question_type"]].append(r["judge_correct"])
                if r["is_abstention"]:
                    abs_vals.append(r["judge_correct"])
            arm_summaries[arm] = {
                "count": len(rows),
                "avg_chars": round(sum(r["context_chars"] for r in rows) / max(1, len(rows)), 1),
                "avg_pred_chars": round(sum(r["pred_chars"] for r in rows) / max(1, len(rows)), 1),
                "recall_p50_ms": _percentile([r["recall_ms"] for r in rows], 0.50),
                "recall_p95_ms": _percentile([r["recall_ms"] for r in rows], 0.95),
                "ans_p50_ms": _percentile([r["ans_latency_ms"] for r in rows if r["ans_latency_ms"] > 0], 0.50),
                "ans_p95_ms": _percentile([r["ans_latency_ms"] for r in rows if r["ans_latency_ms"] > 0], 0.95),
                "sess_any_hit": round(sum(r["sess_any_hit"] for r in rows) / max(1, len(rows)), 4),
                "turn_any_hit": round(sum(r["turn_any_hit"] for r in rows) / max(1, len(rows)), 4),
                "judge_acc": round(sum(r["judge_correct"] for r in rows) / max(1, len(rows)), 4),
                "token_f1": round(sum(r["token_f1"] for r in rows) / max(1, len(rows)), 4),
                "abstention_acc": round(sum(abs_vals) / max(1, len(abs_vals)), 4) if abs_vals else 0.0,
                "by_type": {qt: round(sum(by_type[qt]) / max(1, len(by_type[qt])), 4) for qt in LME_CATEGORIES if by_type[qt]},
            }

        def _pair_note(a: str, b: str, label: str = "") -> str:
            ca = arm_summaries[a]["avg_chars"] / 1000.0
            cb = arm_summaries[b]["avg_chars"] / 1000.0
            rel = "PA smaller" if ca <= cb else "PA larger"
            return f"{ca:.1f}k vs {cb:.1f}k chars ({label or rel})"

        pairs_spec = [
            ("pa_l1_vs_rag_k15", "pa_l1", "rag_k15", _pair_note("pa_l1", "rag_k15")),
            ("pa_l2_k15_vs_rag_k15", "pa_l2_k15", "rag_k15", _pair_note("pa_l2_k15", "rag_k15")),
            ("pa_l2_k15_vs_rag_k25", "pa_l2_k15", "rag_k25", _pair_note("pa_l2_k15", "rag_k25")),
            ("pa_l2_k40_vs_rag_k25", "pa_l2_k40", "rag_k25", _pair_note("pa_l2_k40", "rag_k25")),
            ("pa_l2_k40_vs_rag_k45", "pa_l2_k40", "rag_k45", _pair_note("pa_l2_k40", "rag_k45")),
            ("pa_l2_k15_vs_pa_l1", "pa_l2_k15", "pa_l1", "Bounded L2@15 vs L1 Only"),
            ("pa_l2_k40_vs_pa_l1", "pa_l2_k40", "pa_l1", "Bounded L2@40 vs L1 Only"),
        ]
        if args.include_factorial:
            pairs_spec.extend([
                ("rag_k15_l2_k40_vs_rag_k15", "rag_k15_l2_k40", "rag_k15", _pair_note("rag_k15_l2_k40", "rag_k15", "2x2: +L2@40 on Pure-RAG")),
                ("rag_k15_l2_k40_vs_rag_k25", "rag_k15_l2_k40", "rag_k25", _pair_note("rag_k15_l2_k40", "rag_k25")),
                ("pa_l2_k40_vs_rag_k15_l2_k40", "pa_l2_k40", "rag_k15_l2_k40", _pair_note("pa_l2_k40", "rag_k15_l2_k40", "2x2: PA-L1 vs RAG-L1 w/ L2@40")),
            ])

        paired_out: dict[str, Any] = {}
        for pname, a, b, note in pairs_spec:
            st = _paired_qa_stats(results[a], results[b], seed=args.seed)
            st["budget_note"] = note
            paired_out[pname] = st

        report = {
            "meta": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "git_commit": _detect_git_commit(),
                "llm_model": llm_model,
                "consolidation_disable_thinking": bool(args.consolidation_no_think),
                "total_qas": len(questions),
                "seed": args.seed,
                "arms": arms,
                "emb_hits": embedder.hits,
                "emb_misses": embedder.misses,
                "qa_cache_hits": cache_hits,
                "errors": errors,
            },
            "arms": arm_summaries,
            "paired_comparisons": paired_out,
        }

        rep_dir = Path(args.report_dir)
        rep_dir.mkdir(parents=True, exist_ok=True)
        slug = args.tag or re.sub(r"[^A-Za-z0-9_-]+", "_", llm_model)
        jp = rep_dir / f"token_matched_lme_{slug}.json"
        mp = rep_dir / f"token_matched_lme_{slug}.md"
        jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        mp.write_text(render_lme_markdown(report), encoding="utf-8")
        print(render_lme_markdown(report))
        print(f"\nSaved JSON: {jp}\nSaved Markdown: {mp}")
    finally:
        tm_cache.close()
        embedder.close()


if __name__ == "__main__":
    main()
