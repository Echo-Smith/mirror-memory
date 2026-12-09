"""Cross-Model Independent Judge Audit (Self-Preference Bias & Cohen's Kappa Verification).

Reads already-cached model predictions from `locomo_cache.db` and `longmemeval_cache.db`
(ZERO re-retrieval or re-generation cost!) and re-evaluates all 3 ablation tiers
(`Pure-RAG@15`, `PA-L1 Only`, `PA Full L1+L2`) using an independent judge model family
(e.g., DashScope `qwen-plus`, OpenAI `gpt-4o-mini`, Claude, etc.).

Computes publication-grade metrics:
  - Inter-judge Raw Agreement (%) and Cohen's Kappa (κ)
  - Self-Preference Bias check: Δ_bias = (Orig - Indep)_PA - (Orig - Indep)_RAG
  - Re-judged 3-tier accuracy and exact two-sided McNemar p-values under the independent judge.

Usage (reusing your existing DashScope API key with qwen-plus — ~¥0.8, ~45 seconds):
  JUDGE_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1" \
  JUDGE_MODEL="qwen-plus" \
  JUDGE_API_KEY="你的DashScopeKey" \
  PYTHONPATH=src python3.12 -m benchmarks.cross_judge_audit --locomo-n 200 --workers 8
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
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "src"))
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from agent_memory.providers import LLMClient, LLMConfig  # noqa: E402
from benchmarks.locomo_runner import (  # noqa: E402
    BenchmarkCache,
    JUDGE_SYSTEM_PROMPT,
    _detect_git_commit,
    _mcnemar_exact_p,
    call_llm_with_retry,
    load_locomo,
)
from benchmarks.longmemeval_runner import (  # noqa: E402
    build_lme_judge_prompt,
    load_longmemeval,
    select_stratified,
)


def cohens_kappa(y1: list[int], y2: list[int]) -> tuple[float, float]:
    """Return (raw_agreement, cohens_kappa) for two binary verdict lists."""
    n = len(y1)
    if n == 0:
        return 0.0, 0.0
    a = sum(1 for u, v in zip(y1, y2) if u == 1 and v == 1)
    b = sum(1 for u, v in zip(y1, y2) if u == 1 and v == 0)
    c = sum(1 for u, v in zip(y1, y2) if u == 0 and v == 1)
    d = sum(1 for u, v in zip(y1, y2) if u == 0 and v == 0)
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return round(po, 4), 1.0
    return round(po, 4), round((po - pe) / (1.0 - pe), 4)


def _exact_mcnemar_sci(pa_only: int, rag_only: int) -> float:
    n = pa_only + rag_only
    if n == 0:
        return 1.0
    k = min(pa_only, rag_only)
    log2n = n * math.log(2.0)
    s = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2n) for i in range(k + 1))
    return min(1.0, 2.0 * s)


def _judge_one(
    judge_llm: LLMClient,
    cache: BenchmarkCache,
    *,
    judge_sig: str,
    sys_prompt: str,
    user_prompt: str,
    item_id: str,
) -> tuple[int, str, bool]:
    ph = hashlib.sha256((sys_prompt + "\n" + user_prompt).encode("utf-8")).hexdigest()[:16]
    ckey = f"xjudge|{judge_sig}|{item_id}|{ph}"
    hit = cache.get_qa(ckey)
    if hit is not None:
        return int(hit["correct"]), str(hit["reason"]), True

    raw = call_llm_with_retry(
        judge_llm,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
        max_tokens=512,
    ).strip()
    verdict = "WRONG"
    reason = raw[:120]
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            parsed = json.loads(m.group(0))
            v = str(parsed.get("verdict") or "").upper()
            if v in ("CORRECT", "WRONG"):
                verdict = v
                reason = str(parsed.get("reason") or "")[:120]
        except Exception:
            pass
    elif "CORRECT" in raw.upper() and "WRONG" not in raw.upper():
        verdict = "CORRECT"

    corr = 1 if verdict == "CORRECT" else 0
    cache.put_qa(ckey, {"correct": corr, "verdict": verdict, "reason": reason})
    return corr, reason, False


def _load_locomo_cached_predictions(
    data_path: Path,
    cache_db: Path,
    *,
    source_model_substr: str,
    sample_n: int,
    seed: int,
) -> list[dict[str, Any]]:
    convs = load_locomo(data_path)
    qa_lookup = {(c.sample_id, q.qa_idx): q for c in convs for q in c.qas if q.category != 5}

    conn = sqlite3.connect(str(cache_db))
    rows = conn.execute(
        "SELECT cache_key, payload_json FROM qa_cache WHERE cache_key LIKE ?",
        (f"%{source_model_substr}%",),
    ).fetchall()
    conn.close()

    by_qa: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for k, v in rows:
        parts = k.split("|")
        cons = next((p for p in parts if p.startswith("cons=")), "")
        sys_name, sid, qidx = parts[-4], parts[-3], int(parts[-2])
        if (sid, qidx) not in qa_lookup:
            continue
        payload = json.loads(v)
        if sys_name == "pure_rag":
            by_qa[(sid, qidx)]["pure_rag"] = payload
        elif sys_name == "mirror_pa_core" and cons == "cons=none":
            by_qa[(sid, qidx)]["pa_l1"] = payload
        elif sys_name == "mirror_pa_core" and cons == "cons=online":
            by_qa[(sid, qidx)]["pa_full"] = payload

    complete = [key for key, d in by_qa.items() if {"pure_rag", "pa_l1", "pa_full"}.issubset(d.keys())]
    by_cat: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for key in sorted(complete):
        by_cat[qa_lookup[key].category_name].append(key)

    rng = random.Random(seed)
    selected: list[tuple[str, int]] = []
    if sample_n <= 0 or sample_n >= len(complete):
        selected = sorted(complete)
    else:
        ratio = sample_n / len(complete)
        for cname in sorted(by_cat):
            grp = by_cat[cname]
            k = max(1, min(len(grp), round(len(grp) * ratio)))
            selected.extend(rng.sample(grp, k))
        selected.sort()

    items: list[dict[str, Any]] = []
    for sid, qidx in selected:
        qa = qa_lookup[(sid, qidx)]
        d = by_qa[(sid, qidx)]
        items.append({
            "dataset": "locomo",
            "id": f"{sid}#{qidx}",
            "category": qa.category_name,
            "question": qa.question,
            "answer": qa.answer,
            "sys_prompt": JUDGE_SYSTEM_PROMPT,
            "q_date_raw": "",
            "tiers": {
                tier: {
                    "prediction": d[tier]["prediction"],
                    "orig_correct": 1 if float(d[tier].get("judge_correct", 0.0)) >= 1.0 else 0,
                }
                for tier in ("pure_rag", "pa_l1", "pa_full")
            },
        })
    return items


def _load_lme_cached_predictions(
    data_path: Path,
    cache_db: Path,
    *,
    source_model_substr: str,
    stratified_n: int = 100,
    seed: int = 42,
) -> list[dict[str, Any]]:
    qs = select_stratified(load_longmemeval(data_path), stratified_n, seed=seed)
    q_lookup = {q.question_id: q for q in qs if not q.is_abstention_q}

    conn = sqlite3.connect(str(cache_db))
    rows = conn.execute(
        "SELECT cache_key, payload_json FROM qa_cache WHERE cache_key LIKE ?",
        (f"%{source_model_substr}%",),
    ).fetchall()
    conn.close()

    by_q: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for k, v in rows:
        parts = k.split("|")
        cons = next((p for p in parts if p.startswith("cons=")), "")
        sys_name, qid = parts[-3], parts[-2]
        if qid not in q_lookup:
            continue
        payload = json.loads(v)
        if sys_name == "pure_rag":
            by_q[qid]["pure_rag"] = payload
        elif sys_name == "mirror_pa_core" and cons == "cons=none":
            by_q[qid]["pa_l1"] = payload
        elif sys_name == "mirror_pa_core" and cons == "cons=online":
            by_q[qid]["pa_full"] = payload

    items: list[dict[str, Any]] = []
    for qid in sorted(by_q):
        d = by_q[qid]
        if not {"pure_rag", "pa_l1", "pa_full"}.issubset(d.keys()):
            continue
        q = q_lookup[qid]
        items.append({
            "dataset": "longmemeval_s",
            "id": qid,
            "category": q.question_type,
            "question": q.question,
            "answer": q.answer,
            "sys_prompt": build_lme_judge_prompt(q),
            "q_date_raw": q.question_date_raw,
            "tiers": {
                tier: {
                    "prediction": d[tier]["prediction"],
                    "orig_correct": 1 if float(d[tier].get("judge_correct", 0.0)) >= 1.0 else 0,
                }
                for tier in ("pure_rag", "pa_l1", "pa_full")
            },
        })
    return items


def _summarize_dataset(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"count": 0}
    orig_all, indep_all = [], []
    per_tier: dict[str, Any] = {}
    for tier in ("pure_rag", "pa_l1", "pa_full"):
        o = [it["tiers"][tier]["orig_correct"] for it in items]
        ind = [it["tiers"][tier]["indep_correct"] for it in items]
        orig_all.extend(o)
        indep_all.extend(ind)
        agree, kap = cohens_kappa(o, ind)
        per_tier[tier] = {
            "orig_acc": round(sum(o) / n, 4),
            "indep_acc": round(sum(ind) / n, 4),
            "orig_minus_indep": round((sum(o) - sum(ind)) / n, 4),
            "raw_agreement": agree,
            "cohens_kappa": kap,
        }

    overall_agree, overall_kappa = cohens_kappa(orig_all, indep_all)
    # Self-Preference Bias metric: does original judge favor PA more than RAG compared to independent judge?
    bias_pa_vs_rag = round(
        per_tier["pa_full"]["orig_minus_indep"] - per_tier["pure_rag"]["orig_minus_indep"], 4
    )

    def _pair(t_a: str, t_b: str) -> dict[str, Any]:
        ab = sum(1 for it in items if it["tiers"][t_a]["indep_correct"] == 1 and it["tiers"][t_b]["indep_correct"] == 0)
        ba = sum(1 for it in items if it["tiers"][t_a]["indep_correct"] == 0 and it["tiers"][t_b]["indep_correct"] == 1)
        return {
            "a_only": ab,
            "b_only": ba,
            "delta": round((ab - ba) / n, 4),
            "mcnemar_p": _exact_mcnemar_sci(ab, ba),
        }

    return {
        "count": n,
        "overall_raw_agreement": overall_agree,
        "overall_cohens_kappa": overall_kappa,
        "self_preference_bias_pa_minus_rag": bias_pa_vs_rag,
        "tiers": per_tier,
        "indep_paired": {
            "pa_full_vs_pure_rag": _pair("pa_full", "pure_rag"),
            "pa_full_vs_pa_l1": _pair("pa_full", "pa_l1"),
        },
    }


def render_cross_judge_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines = [
        "# Cross-Model Independent Judge Audit Report",
        "",
        f"- **Date**: `{meta['timestamp']}` | **Git**: `{meta['git_commit']}`",
        f"- **Original Answering & Judge Model**: `{meta['source_model']}`",
        f"- **Independent Audit Judge Model**: `{meta['judge_model']}`",
        f"- **Total Audited Verdicts**: `{meta['total_verdicts']}` (errors={meta['errors']}, cache_hits={meta['cache_hits']})",
        "",
    ]
    for ds_name, stats in report["datasets"].items():
        if not stats.get("count"):
            continue
        lines.extend([
            f"## Dataset: `{ds_name}` (N = {stats['count']} non-abstention/non-adversarial QAs × 3 tiers)",
            "",
            f"- **Inter-Judge Raw Agreement**: **{stats['overall_raw_agreement']:.1%}** | **Cohen's κ**: **{stats['overall_cohens_kappa']:.3f}**",
            f"- **Self-Preference Bias (`(Orig-Indep)_PA - (Orig-Indep)_RAG`)**: **{stats['self_preference_bias_pa_minus_rag']:+.1%}** (near 0% refutes self-preference bias)",
            "",
            "| Tier | Orig Judge Acc | **Indep Judge Acc** | Orig − Indep | Raw Agreement | Cohen's κ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for tier in ("pure_rag", "pa_l1", "pa_full"):
            t = stats["tiers"][tier]
            lines.append(
                f"| `{tier}` | {t['orig_acc']:.1%} | **{t['indep_acc']:.1%}** | {t['orig_minus_indep']:+.1%} "
                f"| {t['raw_agreement']:.1%} | {t['cohens_kappa']:.3f} |"
            )
        p_full = stats["indep_paired"]["pa_full_vs_pure_rag"]
        p_l2 = stats["indep_paired"]["pa_full_vs_pa_l1"]
        lines.extend([
            "",
            f"- **Under Independent Judge (`PA Full` vs `Pure-RAG@15`)**: **{p_full['delta']:+.1%}** ({p_full['a_only']} vs {p_full['b_only']}, exact McNemar `p = {p_full['mcnemar_p']:.3e}`)",
            f"- **Under Independent Judge (`PA Full` vs `PA-L1 Only` Layer-2 Ablation)**: **{p_l2['delta']:+.1%}** ({p_l2['a_only']} vs {p_l2['b_only']}, exact McNemar `p = {p_l2['mcnemar_p']:.3e}`)",
            "",
        ])
    return "\n".join(lines)


def run_cross_judge_audit(
    *,
    locomo_data: Path,
    locomo_cache: Path,
    lme_data: Path,
    lme_cache: Path,
    audit_cache_path: Path,
    report_dir: Path,
    source_model: str = "deepseek-v4.1-flash-1017-direct",
    locomo_n: int = 200,
    seed: int = 42,
    workers: int = 8,
    progress: bool = True,
    tag: str = "",
    judge_llm_override: Optional[LLMClient] = None,
) -> dict[str, Any]:
    if judge_llm_override is not None:
        judge_llm = judge_llm_override
        judge_model_public = judge_llm.config.model
    else:
        j_url = os.environ.get("JUDGE_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        j_model = os.environ.get("JUDGE_MODEL") or "qwen-plus"
        j_key = os.environ.get("JUDGE_API_KEY") or os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("MEMORY_EMBEDDING_API_KEY") or ""
        if not j_key.strip():
            raise RuntimeError("Set JUDGE_API_KEY (or DASHSCOPE_API_KEY) to run independent cross-model judge audit.")
        judge_llm = LLMClient(LLMConfig(mode="openai", base_url=j_url, api_key=j_key, model=j_model, temperature=0.0))
        judge_model_public = j_model
        pre = judge_llm.test_connection()
        if not pre.get("ok"):
            raise RuntimeError(f"Independent Judge preflight failed for {judge_model_public}: {pre.get('error')}")

    items_by_ds: dict[str, list[dict[str, Any]]] = {}
    if locomo_data.is_file() and locomo_cache.is_file() and locomo_n != 0:
        items_by_ds["locomo"] = _load_locomo_cached_predictions(
            locomo_data, locomo_cache, source_model_substr=source_model, sample_n=locomo_n, seed=seed
        )
    if lme_data.is_file() and lme_cache.is_file():
        items_by_ds["longmemeval_s"] = _load_lme_cached_predictions(
            lme_data, lme_cache, source_model_substr=source_model, stratified_n=100, seed=seed
        )

    jobs: list[tuple[dict[str, Any], str, str]] = []
    for ds_name, items in items_by_ds.items():
        for it in items:
            for tier in ("pure_rag", "pa_l1", "pa_full"):
                pred = it["tiers"][tier]["prediction"]
                if ds_name == "longmemeval_s":
                    up = (
                        f"Question Date: {it['q_date_raw']}\n"
                        f"Question: {it['question']}\n"
                        f"Ground Truth Answer: {it['answer']}\n"
                        f"Model Answer: {pred}\nJSON verdict:"
                    )
                else:
                    up = (
                        f"Question: {it['question']}\n"
                        f"Ground Truth Answer: {it['answer']}\n"
                        f"Model Answer: {pred}\nJSON verdict:"
                    )
                jobs.append((it, tier, up))

    cache = BenchmarkCache(audit_cache_path)
    errors = 0
    cache_hits = 0
    done = 0
    t0 = time.perf_counter()
    try:
        if progress:
            print(f"[CrossJudge] Auditing {len(jobs)} verdicts using independent judge '{judge_model_public}' ({workers} workers)...", file=sys.stderr, flush=True)

        def _run_one(j: tuple[dict[str, Any], str, str]) -> tuple[dict[str, Any], str, int, str, bool, Optional[str]]:
            it, tier, up = j
            try:
                corr, reason, hit = _judge_one(
                    judge_llm,
                    cache,
                    judge_sig=judge_model_public,
                    sys_prompt=it["sys_prompt"],
                    user_prompt=up,
                    item_id=f"{it['dataset']}|{it['id']}|{tier}",
                )
                return it, tier, corr, reason, hit, None
            except Exception as exc:
                return it, tier, 0, f"ERR: {str(exc)[:100]}", False, str(exc)

        step = max(1, min(50, len(jobs) // 10 or 1))
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_run_one, j) for j in jobs]
            for fut in as_completed(futs):
                it, tier, corr, reason, hit, err = fut.result()
                it["tiers"][tier]["indep_correct"] = corr
                it["tiers"][tier]["indep_reason"] = reason
                done += 1
                if hit:
                    cache_hits += 1
                if err:
                    errors += 1
                if progress and (done % step == 0 or done == len(jobs)):
                    el = time.perf_counter() - t0
                    print(f"[CrossJudge] {done}/{len(jobs)} ({100.0*done/max(1,len(jobs)):.1f}%) | {el:.1f}s | cache_hits={cache_hits} | errors={errors}", file=sys.stderr, flush=True)
    finally:
        cache.close()

    report = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": _detect_git_commit(),
            "source_model": source_model,
            "judge_model": judge_model_public,
            "locomo_n": locomo_n,
            "seed": seed,
            "total_verdicts": len(jobs),
            "cache_hits": cache_hits,
            "errors": errors,
        },
        "datasets": {ds: _summarize_dataset(items) for ds, items in items_by_ds.items()},
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    slug = tag or re.sub(r"[^A-Za-z0-9_-]+", "_", judge_model_public)
    jp = report_dir / f"cross_judge_{slug}.json"
    mp = report_dir / f"cross_judge_{slug}.md"
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(render_cross_judge_markdown(report), encoding="utf-8")
    report["_paths"] = {"json": str(jp), "markdown": str(mp)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Cross-Model Judge Audit (Cohen's Kappa & Bias Check)")
    parser.add_argument("--locomo-data", default=str(PKG_ROOT / "benchmarks" / "data" / "locomo10.json"))
    parser.add_argument("--locomo-cache", default=str(PKG_ROOT / "benchmarks" / "cache" / "locomo_cache.db"))
    parser.add_argument("--lme-data", default=str(PKG_ROOT / "benchmarks" / "data" / "longmemeval_s_cleaned.json"))
    parser.add_argument("--lme-cache", default=str(PKG_ROOT / "benchmarks" / "cache" / "longmemeval_cache.db"))
    parser.add_argument("--audit-cache", default=str(PKG_ROOT / "benchmarks" / "cache" / "cross_judge_cache.db"))
    parser.add_argument("--report-dir", default=str(PKG_ROOT / "benchmarks" / "reports"))
    parser.add_argument("--source-model", default="deepseek-v4.1-flash-1017-direct")
    parser.add_argument("--locomo-n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    rep = run_cross_judge_audit(
        locomo_data=Path(args.locomo_data),
        locomo_cache=Path(args.locomo_cache),
        lme_data=Path(args.lme_data),
        lme_cache=Path(args.lme_cache),
        audit_cache_path=Path(args.audit_cache),
        report_dir=Path(args.report_dir),
        source_model=args.source_model,
        locomo_n=args.locomo_n,
        seed=args.seed,
        workers=args.workers,
        tag=args.tag,
    )
    print(render_cross_judge_markdown(rep))
    print(f"\nSaved JSON: {rep['_paths']['json']}")
    print(f"Saved Markdown: {rep['_paths']['markdown']}")


if __name__ == "__main__":
    main()
