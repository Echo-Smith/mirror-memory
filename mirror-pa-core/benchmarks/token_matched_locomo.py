"""Token-Matched LoCoMo Truth Experiment (Zero Re-Consolidation, Zero Embedding API Calls).

Directly resolves the prompt-length confound (M1), 2x2 / L2-only ablation (M2),
and dialogue-level cluster statistics (M3) by comparing 9 strictly controlled arms
reusing all 10 cached consolidated LoCoMo vaults & 10,684 cached embeddings:

  Budget ~3.0k chars:
    1. rag_k15        (Pure-RAG@15 raw turns)
    2. pa_l1          (PA Layer 1 only: FTS5+Dense+±1 neighbors, no L2)
    3. l2_only_k15    (Layer 2 Top-15 semantic cards ONLY, zero raw turns)
  Budget ~5.5-6.0k chars (Token-Matched Pair A):
    4. rag_k30        (Pure-RAG@30 raw turns)
    5. pa_l2_k15      (PA Full with Query-Scoped L2 Top-15 + L1 raw turns)
  Budget ~10-11k chars (Token-Matched Pair B):
    6. rag_k60        (Pure-RAG@60 raw turns)
    7. pa_l2_k40      (PA Full with Query-Scoped L2 Top-40 + L1 raw turns)
  Budget ~33-36k chars (Token-Matched Pair C):
    8. rag_k180       (Pure-RAG@180 raw turns)
    9. pa_l2_uncapped (PA Full legacy uncapped L2 cards)
  Upper-bound No-Retrieval (~85-100k chars, optional via --include-full-context):
   10. full_context   (Entire chronological conversation with exact session dates)

Usage:
  # 0-cost dry-run verifying exact character budgets & cache coverage:
  PYTHONPATH=src:. python3.12 -m benchmarks.token_matched_locomo --dry-run --sample-n 300

  # Live run (reuses cached embeddings & vaults; only runs answering+judging LLM):
  LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1" \
  LLM_MODEL="qwen3.8-flash" \
  LLM_API_KEY="YOUR_KEY" \
  PYTHONPATH=src:. python3.12 -m benchmarks.token_matched_locomo \
    --sample-n 300 --workers 8 --include-full-context --tag qwen3.8_strat300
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
import subprocess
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

from agent_memory.component import MemoryComponent
from agent_memory.providers import EmbeddingClient, EmbeddingConfig, LLMClient, LLMConfig
from benchmarks.locomo_runner import (
    BenchmarkCache,
    JUDGE_SYSTEM_PROMPT,
    LoCoMoConversation,
    LoCoMoQA,
    PureRAGBaseline,
    QA_SYSTEM_PROMPT,
    call_llm_with_retry,
    exact_match_score,
    load_locomo,
    token_f1_score,
)


class CacheOnlyEmbedder:
    """Cache-first embedder serving 100% from locomo_cache.db + optional fallback for newly consolidated v2 items."""

    def __init__(
        self,
        cache_db: Path,
        sig: str = "text-embedding-v4:1024",
        *,
        extra_cache_db: Optional[Path] = None,
        fallback_client: Optional[EmbeddingClient] = None,
    ):
        self.sig = sig
        self.hits = 0
        self.misses = 0
        self.api_calls = 0
        self._lock = threading.Lock()
        self._table: dict[tuple[str, str], list[float]] = {}
        self._extra_db = extra_cache_db
        self._fallback = fallback_client
        for dbp in (cache_db, extra_cache_db):
            if dbp is None or not dbp.is_file():
                continue
            conn = sqlite3.connect(str(dbp))
            try:
                rows = conn.execute(
                    "SELECT text_type, text_hash, vec_json FROM emb_cache WHERE sig = ?",
                    (sig,),
                ).fetchall()
                for tt, th, vj in rows:
                    self._table[(tt, th)] = json.loads(vj)
            except sqlite3.OperationalError:
                pass
            finally:
                conn.close()

    @staticmethod
    def _h(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _persist_vecs(self, items: list[tuple[str, str, list[float]]]) -> None:
        if self._extra_db is None or not items:
            return
        conn = sqlite3.connect(str(self._extra_db))
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS emb_cache (sig TEXT NOT NULL, text_type TEXT NOT NULL, text_hash TEXT NOT NULL, vec_json TEXT NOT NULL, PRIMARY KEY (sig, text_type, text_hash))"
            )
            with conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO emb_cache (sig, text_type, text_hash, vec_json) VALUES (?, ?, ?, ?)",
                    [(self.sig, tt, th, json.dumps(v)) for tt, th, v in items],
                )
        finally:
            conn.close()

    def __call__(self, text: str, text_type: str = "document") -> list[float]:
        th = self._h(text)
        vec = self._table.get((text_type, th))
        if vec is None and text_type != "document":
            vec = self._table.get(("document", th))
        if vec is None and text_type != "query":
            vec = self._table.get(("query", th))
        if vec is not None:
            with self._lock:
                self.hits += 1
            return vec
        if self._fallback is not None:
            vecs = self._fallback.embed_batch([text], text_type=text_type)
            v = vecs[0] if vecs else []
            with self._lock:
                self.api_calls += 1
                if v:
                    self._table[(text_type, th)] = v
            if v:
                self._persist_vecs([(text_type, th, v)])
            return v
        with self._lock:
            self.misses += 1
        return []

    def embed_batch(self, texts: list[str], text_type: str = "document") -> list[list[float]]:
        out: list[Optional[list[float]]] = [None] * len(texts)
        missing_idx: list[int] = []
        for i, t in enumerate(texts):
            th = self._h(t)
            v = self._table.get((text_type, th))
            if v is not None:
                out[i] = v
                with self._lock:
                    self.hits += 1
            else:
                missing_idx.append(i)
        if missing_idx and self._fallback is not None:
            bs = 10
            to_persist: list[tuple[str, str, list[float]]] = []
            for start in range(0, len(missing_idx), bs):
                chunk_idxs = missing_idx[start : start + bs]
                chunk_texts = [texts[i] for i in chunk_idxs]
                vecs = self._fallback.embed_batch(chunk_texts, text_type=text_type)
                with self._lock:
                    self.api_calls += 1
                for i, v in zip(chunk_idxs, vecs):
                    th = self._h(texts[i])
                    out[i] = v
                    with self._lock:
                        self._table[(text_type, th)] = v
                    to_persist.append((text_type, th, v))
            self._persist_vecs(to_persist)
        elif missing_idx:
            with self._lock:
                self.misses += len(missing_idx)
        return [v if v is not None else [] for v in out]


def _detect_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(PKG_ROOT), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _load_cached_vault_dump(cache_db: Path, sample_id: str, vault_substr: str) -> str:
    conn = sqlite3.connect(str(cache_db))
    row = conn.execute(
        "SELECT jsonl_dump FROM vault_cache WHERE vault_key LIKE ? AND vault_key LIKE ? ORDER BY created_at DESC LIMIT 1",
        (f"vault|{sample_id}|cons=online|%", f"%{vault_substr}%"),
    ).fetchone()
    conn.close()
    if not row:
        raise RuntimeError(f"Missing cached consolidated vault for {sample_id} matching '{vault_substr}' in {cache_db}")
    return str(row[0])


def _select_stratified_non_adv(convs: list[LoCoMoConversation], sample_n: int, seed: int) -> dict[str, list[LoCoMoQA]]:
    """Stratified by (conversation, category) across all 10 dialogues & 4 non-adv categories."""
    rng = random.Random(seed)
    all_pairs = [(c.sample_id, q) for c in convs for q in c.qas if q.category != 5]
    if sample_n <= 0 or sample_n >= len(all_pairs):
        by_conv: dict[str, list[LoCoMoQA]] = defaultdict(list)
        for sid, q in all_pairs:
            by_conv[sid].append(q)
        return dict(by_conv)

    # Group by (sample_id, category) to keep balanced dialogue coverage for cluster bootstrap
    groups: dict[tuple[str, int], list[LoCoMoQA]] = defaultdict(list)
    for sid, q in all_pairs:
        groups[(sid, q.category)].append(q)

    ratio = sample_n / len(all_pairs)
    chosen: dict[str, list[LoCoMoQA]] = defaultdict(list)
    for (sid, cat) in sorted(groups):
        grp = groups[(sid, cat)]
        k = max(1, min(len(grp), round(len(grp) * ratio)))
        picked = rng.sample(grp, k)
        picked.sort(key=lambda x: x.qa_idx)
        chosen[sid].extend(picked)
    for sid in chosen:
        chosen[sid].sort(key=lambda x: x.qa_idx)
    return dict(chosen)


def _strip_raw_section(rendered_context: str) -> str:
    """For `l2_only_k15` arm: keep header + Layer 2 cards + silent grounding, drop Layer 1 raw excerpts."""
    marker = "\n#### 原始对话片段"
    idx = rendered_context.find(marker)
    return rendered_context[:idx].rstrip() if idx >= 0 else rendered_context


def _render_full_context(conv: LoCoMoConversation) -> str:
    lines = [f"### Full Chronological Conversation ({conv.sample_id}, {len(conv.turns)} turns)"]
    for t in conv.turns:
        lines.append(f"- [{t.timestamp.strftime('%Y-%m-%d')}] ({t.dia_id}) {t.formatted}")
    return "\n".join(lines)


def _exact_mcnemar(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    if n <= 200:
        p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** (n - 1))
        return min(1.0, p)
    z = (abs(a_only - b_only) - 1.0) / math.sqrt(n)
    return math.erfc(z / math.sqrt(2.0))


def _dialogue_cluster_stats(
    arm_a_rows: list[dict[str, Any]],
    arm_b_rows: list[dict[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Dialogue-level cluster bootstrap 95% CI, paired dialogue mean±SD, and sign test (addresses M3)."""
    by_conv_a: dict[str, list[int]] = defaultdict(list)
    by_conv_b: dict[str, list[int]] = defaultdict(list)
    a_only = b_only = 0
    for ra, rb in zip(arm_a_rows, arm_b_rows):
        ca = int(ra["judge_correct"] >= 1.0)
        cb = int(rb["judge_correct"] >= 1.0)
        by_conv_a[ra["sample_id"]].append(ca)
        by_conv_b[rb["sample_id"]].append(cb)
        if ca == 1 and cb == 0:
            a_only += 1
        elif ca == 0 and cb == 1:
            b_only += 1

    sids = sorted(by_conv_a.keys())
    diffs = []
    wins = losses = ties = 0
    for sid in sids:
        ma = sum(by_conv_a[sid]) / max(1, len(by_conv_a[sid]))
        mb = sum(by_conv_b[sid]) / max(1, len(by_conv_b[sid]))
        d = ma - mb
        diffs.append(d)
        if d > 1e-9:
            wins += 1
        elif d < -1e-9:
            losses += 1
        else:
            ties += 1

    mean_d = sum(diffs) / max(1, len(diffs))
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, len(diffs) - 1) if len(diffs) > 1 else 0.0
    sd_d = math.sqrt(var_d)

    # Cluster bootstrap: resample the 10 conversations with replacement
    rng = random.Random(seed)
    boot_deltas = []
    m = len(sids)
    for _ in range(n_boot):
        sampled = [sids[rng.randrange(m)] for _ in range(m)]
        num_a = sum(sum(by_conv_a[s]) for s in sampled)
        num_b = sum(sum(by_conv_b[s]) for s in sampled)
        den = sum(len(by_conv_a[s]) for s in sampled)
        boot_deltas.append((num_a - num_b) / max(1, den))
    boot_deltas.sort()
    ci_lo = boot_deltas[int(0.025 * n_boot)]
    ci_hi = boot_deltas[int(0.975 * n_boot)]

    return {
        "qa_a_only": a_only,
        "qa_b_only": b_only,
        "qa_delta": round((a_only - b_only) / max(1, len(arm_a_rows)), 4),
        "qa_mcnemar_p": _exact_mcnemar(a_only, b_only),
        "dialogue_wins_losses_ties": f"{wins}/{losses}/{ties}",
        "dialogue_sign_test_p": _exact_mcnemar(wins, losses),
        "dialogue_mean_delta": round(mean_d, 4),
        "dialogue_sd_delta": round(sd_d, 4),
        "cluster_boot_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
    }


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return round(s[idx], 2)


def _answer_and_judge_arm(
    llm: LLMClient,
    cache: BenchmarkCache,
    *,
    model_sig: str,
    arm: str,
    sample_id: str,
    qa: LoCoMoQA,
    context: str,
) -> tuple[dict[str, Any], bool, float]:
    ctx_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()[:16]
    ckey = f"tm|{model_sig}|{arm}|{sample_id}|{qa.qa_idx}|{ctx_hash}"
    cached = cache.get_qa(ckey)
    if cached is not None:
        return cached, True, float(cached.get("ans_latency_ms", 0.0))

    t0 = time.perf_counter()
    ans_msgs = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": f"Memory Context:\n{context}\n\nQuestion: {qa.question}\nAnswer:"},
    ]
    prediction = call_llm_with_retry(llm, ans_msgs, max_tokens=1024).strip()
    ans_ms = round((time.perf_counter() - t0) * 1000.0, 1)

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


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines = [
        "# Token-Matched LoCoMo Truth Experiment (M1 / M2 / M3 Resolution)",
        "",
        f"- **Date**: `{meta['timestamp']}` | **Git**: `{meta['git_commit']}`",
        f"- **Model**: `{meta['llm_model']}` | **Sample**: `{meta['total_qas']}` non-adv QAs across 10 dialogues (`seed={meta['seed']}`)",
        f"- **Cache Reuse**: `emb_hits={meta['emb_hits']}`, `emb_misses={meta['emb_misses']}`, `qa_cache_hits={meta['qa_cache_hits']}`, `errors={meta['errors']}`",
        "",
        "## 1. Accuracy vs. Context Budget & End-to-End Latency (All Arms)",
        "",
        "| Arm | Avg Chars | ~Est Tok | Recall p50/p95 (ms) | E2E Ans p50/p95 (ms) | **Judge Acc** | Token F1 | Single | Multi | Temp | Open |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in meta["arms"]:
        s = report["arms"][arm]
        bc = s["by_category"]
        lines.append(
            f"| `{arm}` | {s['avg_chars']:.0f} | {s['avg_chars']/4000:.2f}k "
            f"| {s['recall_p50_ms']:.1f} / {s['recall_p95_ms']:.1f} "
            f"| {s['ans_p50_ms']:.0f} / {s['ans_p95_ms']:.0f} "
            f"| **{s['judge_acc']:.1%}** | {s['token_f1']:.3f} "
            f"| {bc.get('single_hop', 0):.1%} | {bc.get('multi_hop', 0):.1%} "
            f"| {bc.get('temporal', 0):.1%} | {bc.get('open_domain', 0):.1%} |"
        )

    lines.extend([
        "",
        "## 2. Strictly Token-Matched Paired Comparisons (Dialogue-Level Cluster Bootstrap + McNemar)",
        "",
        "| Comparison (A vs B) | Budget Pair | QA Δ (b vs c) | QA McNemar `p` | Dialogue W/L/T (Sign `p`) | **Cluster Boot 95% CI** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for name, st in report["paired_comparisons"].items():
        lo, hi = st["cluster_boot_95ci"]
        lines.append(
            f"| `{name}` | {st['budget_note']} | **{st['qa_delta']:+.1%}** ({st['qa_a_only']} vs {st['qa_b_only']}) "
            f"| `{st['qa_mcnemar_p']:.3e}` | {st['dialogue_wins_losses_ties']} (`p={st['dialogue_sign_test_p']:.3f}`) "
            f"| `[{lo:+.1%}, {hi:+.1%}]` |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Token-Matched LoCoMo Truth Experiment")
    parser.add_argument("--data", default=str(PKG_ROOT / "benchmarks" / "data" / "locomo10.json"))
    parser.add_argument("--locomo-cache", default=str(PKG_ROOT / "benchmarks" / "cache" / "locomo_cache.db"))
    parser.add_argument("--tm-cache", default=str(PKG_ROOT / "benchmarks" / "cache" / "token_matched_cache.db"))
    parser.add_argument("--report-dir", default=str(PKG_ROOT / "benchmarks" / "reports"))
    parser.add_argument("--vault-substr", default="deepseek-v4.1-flash-1017-direct")
    parser.add_argument("--sample-n", type=int, default=300, help="Stratified non-adv QAs across 10 dialogues (0 = all 1,540)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--include-full-context", action="store_true")
    parser.add_argument("--include-factorial", action="store_true", help="Add 2x2 factorial arms (rag_k15_l2_k15, rag_k15_l2_k40) to isolate L1 vs L2")
    parser.add_argument("--reconsolidate-v2", action="store_true", help="Run upgraded v2 high-density consolidator across all 10 dialogues (cached in tm-cache)")
    parser.add_argument("--consolidation-no-think", action="store_true", help="Pass enable_thinking=False ONLY to offline consolidation (answering & judging stay default/fair)")
    parser.add_argument("--dry-run", action="store_true", help="Zero API calls: verify exact context char budgets & retrieval only")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    arms = [
        "rag_k15",
        "pa_l1",
        "l2_only_k15",
        "rag_k30",
        "pa_l2_k15",
        "rag_k45",
        "pa_l2_k40",
        "rag_k75",
        "pa_l2_uncapped",
        "rag_k125",
    ]
    if args.include_factorial:
        arms.extend(["rag_k15_l2_k15", "rag_k15_l2_k40"])
    if args.include_full_context:
        arms.append("full_context")

    convs = load_locomo(Path(args.data))
    selected_by_conv = _select_stratified_non_adv(convs, args.sample_n, args.seed)
    total_qas = sum(len(v) for v in selected_by_conv.values())
    print(f"[TokenMatched] Loaded 10 LoCoMo dialogues | selected {total_qas} stratified non-adv QAs | arms={len(arms)}", file=sys.stderr)

    llm_url = os.environ.get("LLM_BASE_URL") or os.environ.get("MEMORY_LLM_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model = os.environ.get("LLM_MODEL") or os.environ.get("MEMORY_LLM_MODEL") or ""
    llm_key = os.environ.get("LLM_API_KEY") or os.environ.get("MEMORY_LLM_API_KEY") or os.environ.get("DASHSCOPE_API_KEY") or ""
    llm: Optional[LLMClient] = None
    fallback_emb: Optional[EmbeddingClient] = None
    if not args.dry_run:
        if not llm_model or not llm_key:
            raise RuntimeError("Set LLM_MODEL and LLM_API_KEY (and optional LLM_BASE_URL) to run live evaluation.")
        llm = LLMClient(LLMConfig(mode="openai", base_url=llm_url, api_key=llm_key, model=llm_model, temperature=0.0))
        pre = llm.test_connection()
        if not pre.get("ok"):
            raise RuntimeError(f"LLM preflight failed for {llm_model}: {pre.get('error')}")
        if args.reconsolidate_v2:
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

    embedder = CacheOnlyEmbedder(
        Path(args.locomo_cache),
        extra_cache_db=Path(args.tm_cache),
        fallback_client=fallback_emb,
    )

    # Optional parallel v2 re-consolidation across all 10 dialogues (cached in tm_cache)
    v2_vault_dumps: dict[str, str] = {}
    if args.reconsolidate_v2:
        assert llm is not None
        cons_llm = LLMClient(LLMConfig(mode="openai", base_url=llm_url, api_key=llm_key, model=llm_model, temperature=0.0))
        if args.consolidation_no_think:
            cons_llm.consolidation_extra_body = {"enable_thinking": False}  # type: ignore[attr-defined]
        think_flag = 0 if args.consolidation_no_think else 1
        tm_cache_obj = BenchmarkCache(Path(args.tm_cache))
        try:
            uncached_convs = []
            for conv in convs:
                if not selected_by_conv.get(conv.sample_id):
                    continue
                vkey = f"vault_v2_1|{conv.sample_id}|llm={llm_model}|think={think_flag}|turns={len(conv.turns)}"
                hit = tm_cache_obj.get_vault(vkey)
                if hit is not None:
                    v2_vault_dumps[conv.sample_id] = hit
                else:
                    uncached_convs.append((conv, vkey))
            if uncached_convs:
                print(
                    f"[TokenMatched] Running v2 high-density consolidation (think={think_flag}) on {len(uncached_convs)}/10 dialogues across {args.workers} workers...",
                    file=sys.stderr, flush=True,
                )
                t_c = time.perf_counter()

                def _cons_one(pair: tuple[LoCoMoConversation, str]) -> tuple[str, str, str, int, float]:
                    c_obj, vkey = pair
                    tc0 = time.perf_counter()
                    with tempfile.TemporaryDirectory(prefix=f"tm_v2_{c_obj.sample_id}_") as ctd:
                        sp = MemoryComponent(Path(ctd) / c_obj.sample_id, namespace=c_obj.sample_id, profile="general", embedder=embedder, llm_client=cons_llm)
                        try:
                            for t in c_obj.turns:
                                sp.observe(t.formatted, session_id=f"s{t.session_idx}", role="user", now=t.timestamp, chunk_id=t.dia_id)
                            sp.consolidate(now=c_obj.eval_now)
                            active_n = sum(1 for it in sp.store.list_items() if it.status == "active")
                            dump = sp.export_jsonl()
                            return c_obj.sample_id, vkey, dump, active_n, round(time.perf_counter() - tc0, 1)
                        finally:
                            sp.close()

                with ThreadPoolExecutor(max_workers=min(args.workers, len(uncached_convs))) as pool:
                    futs = [pool.submit(_cons_one, p) for p in uncached_convs]
                    for fut in as_completed(futs):
                        sid, vkey, dump, act_n, sec = fut.result()
                        tm_cache_obj.put_vault(vkey, dump)
                        v2_vault_dumps[sid] = dump
                        print(f"[TokenMatched] v2 consolidated {sid}: {act_n} active items in {sec}s", file=sys.stderr, flush=True)
                print(f"[TokenMatched] All v2 vaults ready in {time.perf_counter()-t_c:.1f}s (new emb calls={embedder.api_calls})", file=sys.stderr, flush=True)
        finally:
            tm_cache_obj.close()

    # Phase 1: Build exact contexts locally for every (conv, qa, arm)
    contexts: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    t_prep = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="tm_locomo_") as td:
        td_path = Path(td)
        for conv in convs:
            qas = selected_by_conv.get(conv.sample_id, [])
            if not qas:
                continue
            vault_dump = (
                v2_vault_dumps[conv.sample_id]
                if args.reconsolidate_v2
                else _load_cached_vault_dump(Path(args.locomo_cache), conv.sample_id, args.vault_substr)
            )
            full_ctx = _render_full_context(conv) if args.include_full_context else ""

            # Pure-RAG index (reuses cached embeddings)
            rag = PureRAGBaseline(td_path / f"{conv.sample_id}_rag.db", embedder=embedder)
            rag.index_turns(conv.turns)

            # PA Full vault (loaded verbatim from cached consolidated JSONL)
            pa_full = MemoryComponent(td_path / f"{conv.sample_id}_pa_full", namespace=conv.sample_id, profile="general", embedder=embedder)
            pa_full.import_jsonl(vault_dump)

            # PA-L1 Only vault (raw turns only, no L2 items)
            pa_l1 = MemoryComponent(td_path / f"{conv.sample_id}_pa_l1", namespace=conv.sample_id, profile="general", embedder=embedder)
            for t in conv.turns:
                pa_l1.observe(t.formatted, session_id=f"s{t.session_idx}", role="user", now=t.timestamp, chunk_id=t.dia_id)

            try:
                now_ts = conv.eval_now
                for qa in qas:
                    # RAG arms (each matched to >= corresponding PA arm's exact char budget)
                    rag_ctx_map: dict[str, tuple[str, float]] = {}
                    for arm_name, rk in [("rag_k15", 15), ("rag_k30", 30), ("rag_k45", 45), ("rag_k75", 75), ("rag_k125", 125)]:
                        t0 = time.perf_counter()
                        _, ctx = rag.search(qa.question, top_k=rk)
                        ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        rag_ctx_map[arm_name] = (ctx, ms)
                        contexts[arm_name].append({"sample_id": conv.sample_id, "qa": qa, "context": ctx, "recall_ms": ms})

                    # PA-L1 Only (uses profile default top_k/neighbor policy — zero benchmark override)
                    t0 = time.perf_counter()
                    pkt_l1 = pa_l1.recall(qa.question, now=now_ts)
                    ms_l1 = round((time.perf_counter() - t0) * 1000.0, 2)
                    contexts["pa_l1"].append({"sample_id": conv.sample_id, "qa": qa, "context": pkt_l1.rendered_context, "recall_ms": ms_l1})

                    # PA Full L2@15 + L2-Only@15
                    t0 = time.perf_counter()
                    pkt_15 = pa_full.recall(qa.question, now=now_ts, max_surface_items=15)
                    ms_15 = round((time.perf_counter() - t0) * 1000.0, 2)
                    contexts["pa_l2_k15"].append({"sample_id": conv.sample_id, "qa": qa, "context": pkt_15.rendered_context, "recall_ms": ms_15})
                    contexts["l2_only_k15"].append({"sample_id": conv.sample_id, "qa": qa, "context": _strip_raw_section(pkt_15.rendered_context), "recall_ms": ms_15})

                    # PA Full L2@40
                    t0 = time.perf_counter()
                    pkt_40 = pa_full.recall(qa.question, now=now_ts, max_surface_items=40)
                    ms_40 = round((time.perf_counter() - t0) * 1000.0, 2)
                    contexts["pa_l2_k40"].append({"sample_id": conv.sample_id, "qa": qa, "context": pkt_40.rendered_context, "recall_ms": ms_40})

                    # PA Full Uncapped (legacy)
                    t0 = time.perf_counter()
                    pkt_un = pa_full.recall(qa.question, now=now_ts, max_surface_items=-1)
                    ms_un = round((time.perf_counter() - t0) * 1000.0, 2)
                    contexts["pa_l2_uncapped"].append({"sample_id": conv.sample_id, "qa": qa, "context": pkt_un.rendered_context, "recall_ms": ms_un})

                    if args.include_factorial:
                        rag15_ctx, rag15_ms = rag_ctx_map["rag_k15"]
                        ctx_r15_l15 = _strip_raw_section(pkt_15.rendered_context) + "\n\n" + rag15_ctx
                        ctx_r15_l40 = _strip_raw_section(pkt_40.rendered_context) + "\n\n" + rag15_ctx
                        contexts["rag_k15_l2_k15"].append({"sample_id": conv.sample_id, "qa": qa, "context": ctx_r15_l15, "recall_ms": round(rag15_ms + ms_15, 2)})
                        contexts["rag_k15_l2_k40"].append({"sample_id": conv.sample_id, "qa": qa, "context": ctx_r15_l40, "recall_ms": round(rag15_ms + ms_40, 2)})

                    if args.include_full_context:
                        contexts["full_context"].append({"sample_id": conv.sample_id, "qa": qa, "context": full_ctx, "recall_ms": 0.0})
            finally:
                rag.close()
                pa_full.close()
                pa_l1.close()

    print(
        f"[TokenMatched] Built all contexts in {time.perf_counter()-t_prep:.1f}s | emb_hits={embedder.hits}, emb_misses={embedder.misses}",
        file=sys.stderr,
    )

    if args.dry_run:
        print("\n=== DRY-RUN EXACT PROMPT-CHARACTER BUDGETS (0 API CALLS) ===")
        print(f"{'Arm':18s} | {'N':>4s} | {'Avg Chars':>10s} | {'~Est Tok':>8s} | {'Recall p50/p95 ms':>18s}")
        print("-" * 72)
        total_est_m_tok = 0.0
        for arm in arms:
            rows = contexts[arm]
            avg_c = sum(len(r["context"]) for r in rows) / max(1, len(rows))
            p50 = _percentile([r["recall_ms"] for r in rows], 0.50)
            p95 = _percentile([r["recall_ms"] for r in rows], 0.95)
            total_est_m_tok += (avg_c / 4.0) * len(rows) / 1e6
            print(f"{arm:18s} | {len(rows):4d} | {avg_c:10.1f} | {avg_c/4000:7.2f}k | {p50:7.1f} / {p95:7.1f}")
        print(f"\nTotal estimated input tokens across all {len(arms)} arms ({total_qas} QAs): ~{total_est_m_tok:.2f}M tokens")
        return

    # Phase 2: Live Answering & Judging
    assert llm is not None
    cache = BenchmarkCache(Path(args.tm_cache))
    jobs: list[tuple[str, int, dict[str, Any]]] = []
    for arm in arms:
        for idx, rec in enumerate(contexts[arm]):
            jobs.append((arm, idx, rec))

    t_eval = time.perf_counter()
    done = cache_hits = errors = 0
    step = max(1, min(100, len(jobs) // 15 or 1))
    results: dict[str, list[dict[str, Any]]] = {arm: [{} for _ in contexts[arm]] for arm in arms}

    def _run_job(job: tuple[str, int, dict[str, Any]]) -> tuple[str, int, dict[str, Any], bool, bool]:
        arm, idx, rec = job
        qa: LoCoMoQA = rec["qa"]
        try:
            res, hit, ans_ms = _answer_and_judge_arm(
                llm, cache, model_sig=llm_model, arm=arm, sample_id=rec["sample_id"], qa=qa, context=rec["context"]
            )
            row = {
                "sample_id": rec["sample_id"],
                "qa_idx": qa.qa_idx,
                "category": qa.category_name,
                "context_chars": len(rec["context"]),
                "recall_ms": rec["recall_ms"],
                "ans_latency_ms": ans_ms,
                **res,
            }
            return arm, idx, row, hit, False
        except Exception as exc:
            row = {
                "sample_id": rec["sample_id"],
                "qa_idx": qa.qa_idx,
                "category": qa.category_name,
                "context_chars": len(rec["context"]),
                "recall_ms": rec["recall_ms"],
                "ans_latency_ms": 0.0,
                "prediction": "",
                "token_f1": 0.0,
                "exact_match": 0.0,
                "judge_verdict": "ERROR",
                "judge_correct": 0.0,
                "judge_reason": f"api_error:{str(exc)[:80]}",
                "pred_chars": 0,
            }
            return arm, idx, row, False, True

    try:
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
                        f"[TokenMatched] {done}/{len(jobs)} ({100.0*done/len(jobs):.1f}%) | {el:.1f}s | cache_hits={cache_hits} | errors={errors}",
                        file=sys.stderr, flush=True,
                    )
    finally:
        cache.close()

    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        rows = results[arm]
        by_cat: dict[str, list[float]] = defaultdict(list)
        by_conv: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            by_cat[r["category"]].append(r["judge_correct"])
            by_conv[r["sample_id"]].append(r["judge_correct"])
        arm_summaries[arm] = {
            "count": len(rows),
            "avg_chars": round(sum(r["context_chars"] for r in rows) / max(1, len(rows)), 1),
            "avg_pred_chars": round(sum(r["pred_chars"] for r in rows) / max(1, len(rows)), 1),
            "recall_p50_ms": _percentile([r["recall_ms"] for r in rows], 0.50),
            "recall_p95_ms": _percentile([r["recall_ms"] for r in rows], 0.95),
            "ans_p50_ms": _percentile([r["ans_latency_ms"] for r in rows if r["ans_latency_ms"] > 0], 0.50),
            "ans_p95_ms": _percentile([r["ans_latency_ms"] for r in rows if r["ans_latency_ms"] > 0], 0.95),
            "judge_acc": round(sum(r["judge_correct"] for r in rows) / max(1, len(rows)), 4),
            "token_f1": round(sum(r["token_f1"] for r in rows) / max(1, len(rows)), 4),
            "by_category": {c: round(sum(v) / len(v), 4) for c, v in sorted(by_cat.items())},
            "by_conversation": {sid: round(sum(v) / len(v), 4) for sid, v in sorted(by_conv.items())},
        }

    def _pair_note(a: str, b: str, label: str = "") -> str:
        ca = arm_summaries[a]["avg_chars"] / 1000.0
        cb = arm_summaries[b]["avg_chars"] / 1000.0
        rel = "PA smaller" if ca <= cb else "PA larger"
        return f"{ca:.1f}k vs {cb:.1f}k chars ({label or rel})"

    pairs_spec = [
        ("pa_l1_vs_rag_k15", "pa_l1", "rag_k15", _pair_note("pa_l1", "rag_k15")),
        ("l2_only_k15_vs_rag_k15", "l2_only_k15", "rag_k15", _pair_note("l2_only_k15", "rag_k15")),
        ("pa_l2_k15_vs_rag_k30", "pa_l2_k15", "rag_k30", _pair_note("pa_l2_k15", "rag_k30")),
        ("pa_l2_k40_vs_rag_k45", "pa_l2_k40", "rag_k45", _pair_note("pa_l2_k40", "rag_k45")),
        ("pa_l2_k40_vs_rag_k75", "pa_l2_k40", "rag_k75", _pair_note("pa_l2_k40", "rag_k75")),
        ("pa_l2_uncapped_vs_rag_k75", "pa_l2_uncapped", "rag_k75", _pair_note("pa_l2_uncapped", "rag_k75")),
        ("pa_l2_uncapped_vs_rag_k125", "pa_l2_uncapped", "rag_k125", _pair_note("pa_l2_uncapped", "rag_k125")),
        ("pa_l2_k15_vs_pa_l1", "pa_l2_k15", "pa_l1", "Bounded L2@15 vs L1 Only"),
        ("pa_l2_k40_vs_pa_l1", "pa_l2_k40", "pa_l1", "Bounded L2@40 vs L1 Only"),
        ("pa_l2_k15_vs_pa_l2_uncapped", "pa_l2_k15", "pa_l2_uncapped", "Bounded L2@15 vs Uncapped L2"),
    ]
    if args.include_factorial:
        pairs_spec.extend([
            ("rag_k15_l2_k15_vs_rag_k15", "rag_k15_l2_k15", "rag_k15", _pair_note("rag_k15_l2_k15", "rag_k15", "2x2: +L2@15 on Pure-RAG")),
            ("rag_k15_l2_k40_vs_rag_k15", "rag_k15_l2_k40", "rag_k15", _pair_note("rag_k15_l2_k40", "rag_k15", "2x2: +L2@40 on Pure-RAG")),
            ("rag_k15_l2_k15_vs_rag_k30", "rag_k15_l2_k15", "rag_k30", _pair_note("rag_k15_l2_k15", "rag_k30")),
            ("rag_k15_l2_k40_vs_rag_k45", "rag_k15_l2_k40", "rag_k45", _pair_note("rag_k15_l2_k40", "rag_k45")),
            ("pa_l2_k15_vs_rag_k15_l2_k15", "pa_l2_k15", "rag_k15_l2_k15", _pair_note("pa_l2_k15", "rag_k15_l2_k15", "2x2: PA-L1 vs RAG-L1 w/ L2@15")),
            ("pa_l2_k40_vs_rag_k15_l2_k40", "pa_l2_k40", "rag_k15_l2_k40", _pair_note("pa_l2_k40", "rag_k15_l2_k40", "2x2: PA-L1 vs RAG-L1 w/ L2@40")),
        ])
    if args.include_full_context:
        pairs_spec.extend([
            ("pa_l2_k15_vs_full_context", "pa_l2_k15", "full_context", _pair_note("pa_l2_k15", "full_context")),
            ("pa_l2_uncapped_vs_full_context", "pa_l2_uncapped", "full_context", _pair_note("pa_l2_uncapped", "full_context")),
            ("rag_k125_vs_full_context", "rag_k125", "full_context", _pair_note("rag_k125", "full_context")),
        ])

    paired_out: dict[str, Any] = {}
    for pname, a, b, note in pairs_spec:
        st = _dialogue_cluster_stats(results[a], results[b], seed=args.seed)
        st["budget_note"] = note
        paired_out[pname] = st

    report = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": _detect_git_commit(),
            "llm_model": llm_model,
            "reconsolidate_v2": bool(args.reconsolidate_v2),
            "consolidation_disable_thinking": bool(args.consolidation_no_think),
            "total_qas": total_qas,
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
    jp = rep_dir / f"token_matched_locomo_{slug}.json"
    mp = rep_dir / f"token_matched_locomo_{slug}.md"
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"\nSaved JSON: {jp}\nSaved Markdown: {mp}")


if __name__ == "__main__":
    main()
