"""Profile-aware Offline Sleep-Time Consolidation Engine.

Features:
- Processes ALL unconsolidated user episodes chronologically (no 200-episode drop cap).
- Skips assistant turns during profile extraction (keeps them lossless in Layer 1 retrieval).
- Session-window batching when online LLM is enabled.
- Separates factual 3-way conflicts (correction / evolution / disputed) from emotional shifts (`affect_shift`).
- Evidence folding (`confirm`) + CAS optimistic revision locking.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Callable, Optional

from .affect import AFFECT_ZH_LABEL, affect_valence, detect_affect_tone, is_emotional_expression
from .models import Episode, MemoryItem
from .profiles import GENERAL_PROFILE, MemoryProfile
from .store import MemoryStore, _ngram_counter, _sparse_cosine
from .temporal import advance_item_temporal_state, ensure_tz, parse_fuzzy_time

LLMConsolidator = Callable[[Episode, list[MemoryItem]], list[MemoryItem]]

FILLER_PATTERNS = re.compile(
    r"^(哈+|呵+|嘻+|嘿+|嗯+|哦+|好+|行+|ok+|okk+|好的|收到|谢谢|晚安|早安|再见|拜拜|你好|嗨|hi|hello|thanks|thx|好久不见|哈哈.*|嗨[，, ]*你好.*)$",
    re.IGNORECASE,
)


def is_conversational_filler(text: str) -> bool:
    cleaned = re.sub(r"[\s，,。\.！!？?～~]+", "", text.strip())
    if len(cleaned) <= 3:
        return True
    return bool(FILLER_PATTERNS.match(text.strip()))


def _stable_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"


def _detect_subject(text: str) -> str:
    for kw, subj in [
        ("我妈", "person:mom"), ("妈妈", "person:mom"), ("我爸", "person:dad"),
        ("闺蜜", "person:best_friend"), ("同事", "person:colleague"),
        ("前任", "person:ex"), ("女朋友", "person:partner"), ("男朋友", "person:partner"),
        ("客户", "person:client"), ("老板", "person:manager"),
    ]:
        if kw in text:
            return subj
    return "user"


OBJECTIVE_FACT_TOPICS = frozenset({
    "diet_preference",
    "drink_preference",
    "residence",
    "financial",
    "tech_stack",
    "testing_convention",
    "deployment",
    "guardrail",
})


def _infer_topic_key(text: str, profile: MemoryProfile) -> Optional[str]:
    low = text.lower()
    if profile.name == "coding":
        if any(w in low for w in ("pytest", "unittest", "test", "单测", "测试框架")):
            return "testing_convention"
        if any(w in low for w in ("python", "node", "docker", "postgres", "sqlite", "redis", "rust", "go")):
            return "tech_stack"
        if any(w in low for w in ("deploy", "launchd", "ci/cd", "部署", "生产环境", "迁移")):
            return "deployment"
        if any(w in low for w in ("禁止", "不要修改", "never modify", "do not touch", "must not")):
            return "guardrail"
    if any(w in low for w in ("咖啡", "拿铁", "美式", "乌龙茶", "茶", "coffee", "tea")):
        return "drink_preference"
    if any(w in low for w in ("住在", "搬去", "搬到", "搬回", "搬家", "定居", "lives in", "moved to", "moved back")):
        return "residence"
    if any(w in low for w in ("吃辣", "能吃辣", "不吃辣", "甜食", "忌口", "素食", "海鲜", "饮食", "虾", "蟹", "过敏")):
        return "diet_preference"
    if any(w in low for w in ("房贷", "预批", "预算", "报价", "mortgage", "budget", "salary")):
        return "financial"
    if any(w in low for w in ("面试", "终面", "汇报", "出差", "看店", "铺子", "咖啡馆", "interview")):
        return "career_plan"
    if any(w in low for w in ("工作", "项目", "团队", "加班", "工位", "离职", "上班")):
        return "work_mood" if profile.enable_affect_awareness else "project_status"
    if any(w in low for w in ("失眠", "睡不着", "焦虑", "累")):
        return "sleep_mood"
    if any(w in low for w in ("分手", "前任", "那段感情")):
        return "past_relationship"
    return None


def _has_polarity_conflict(old_text: str, new_text: str) -> bool:
    pos = ("喜欢", "爱吃", "爱喝", "非常能", "特别能", "习惯", "一直都爱", "天天", "prefer", "always use")
    neg = ("讨厌", "不吃", "不喝", "不碰", "过敏", "不能吃", "一点都不", "从来不", "受不了", "反感", "never use", "avoid")
    old_pos = any(p in old_text.lower() for p in pos) and not any(n in old_text.lower() for n in neg)
    old_neg = any(n in old_text.lower() for n in neg)
    new_pos = any(p in new_text.lower() for p in pos) and not any(n in new_text.lower() for n in neg)
    new_neg = any(n in new_text.lower() for n in neg)
    return (old_pos and new_neg) or (old_neg and new_pos)


def rule_based_consolidate_episode(
    ep: Episode,
    existing: list[MemoryItem],
    profile: MemoryProfile = GENERAL_PROFILE,
) -> list[MemoryItem]:
    """Deterministic zero-API consolidator adapted to any MemoryProfile."""
    text = ep.raw_dialogue.strip()
    if is_conversational_filler(text):
        return []
    obs = ensure_tz(ep.ended_at)
    fuzzy = parse_fuzzy_time(text, obs)
    subject = _detect_subject(text)
    topic_key = _infer_topic_key(text, profile)
    produced: list[MemoryItem] = []
    silent_tracks = profile.silent_tracks()

    # 1) Hard boundary / guardrail / do-not-violate rule (never decays)
    boundary_cues = (
        "不想再提", "别再提", "不要再提", "别提", "绝对不要", "严禁", "禁止修改",
        "don't mention", "never bring up", "never modify", "do not touch", "must not",
    )
    if any(p in text.lower() for p in boundary_cues):
        return [
            MemoryItem(
                item_id=_stable_id("bnd", f"{topic_key or text[:24]}"),
                track=profile.boundary_track,
                category="hard_boundary",
                subject="user",
                content=f"硬约束/禁区：{text}",
                observed_at=obs,
                event_raw=fuzzy.raw_expression if fuzzy else None,
                event_earliest=fuzzy.earliest if fuzzy else None,
                event_latest=fuzzy.latest if fuzzy else None,
                event_precision=fuzzy.precision if fuzzy else "unknown",
                horizon="past_closed",
                status="active",
                half_life_days=None,
                heat_score=1.0,
                last_confirmed_at=obs,
                evidence_chunks=[ep.chunk_id],
                topic_key=topic_key or "boundary_general",
                metadata=dict(ep.metadata),
            )
        ]

    # 1b) Emotional expression & trajectory (when profile enables affect awareness) — NEVER factual `disputed`!
    if (
        profile.enable_affect_awareness
        and is_emotional_expression(text)
        and subject == "user"
        and topic_key not in OBJECTIVE_FACT_TOPICS
        and not (fuzzy and fuzzy.horizon_hint in ("upcoming", "recurring"))
    ):
        tone = detect_affect_tone(text)
        new_val = affect_valence(tone)
        new_zh = AFFECT_ZH_LABEL.get(tone, "波动")
        process_matches = [
            old for old in existing
            if old.status == "active"
            and old.track == profile.process_track
            and old.subject == "user"
            and (old.metadata or {}) == (ep.metadata or {})
            and (
                (topic_key and old.topic_key == topic_key)
                or _sparse_cosine(_ngram_counter(text), _ngram_counter(old.content)) >= 0.22
            )
        ]
        if process_matches:
            old = process_matches[0]
            old_tone = detect_affect_tone(old.content)
            old_val = affect_valence(old_tone)
            if ep.chunk_id not in old.evidence_chunks:
                old.evidence_chunks.append(ep.chunk_id)
            old.last_confirmed_at = obs
            old.heat_score = 1.0
            old.revision += 1
            if old_val != "neutral" and new_val != "neutral" and old_val != new_val:
                old_zh = AFFECT_ZH_LABEL.get(old_tone, "先前状态")
                old.half_life_days = max(old.half_life_days or 5.0, 14.0)
                old.content = f"{old.content} | 情绪变化弧线（非事实矛盾，{obs.strftime('%m-%d')}）：由[{old_zh}]转为[{new_zh}]（{text}）"
            else:
                if len(old.evidence_chunks) >= 2 and obs.date() != ensure_tz(old.observed_at).date():
                    old.half_life_days = max(old.half_life_days or 5.0, 18.0)
                old.content = f"{old.content} | 持续情绪轨迹（第{len(old.evidence_chunks)}次，{obs.strftime('%m-%d')} [{new_zh}]）：{text}"
            return [old]

        return [
            MemoryItem(
                item_id=_stable_id("mood", f"{ep.chunk_id}"),
                track=profile.process_track,
                category="transient_mood",
                subject="user",
                content=f"偶发情绪状态[{new_zh}]（勿固化为人格标签）：{text}",
                observed_at=obs,
                event_raw=fuzzy.raw_expression if fuzzy else None,
                event_earliest=fuzzy.earliest if fuzzy else obs,
                event_latest=fuzzy.latest if fuzzy else obs,
                event_precision=fuzzy.precision if fuzzy else "day",
                horizon=fuzzy.horizon_hint if fuzzy else "past_closed",
                recurrence=fuzzy.recurrence if fuzzy else None,
                status="active",
                half_life_days=profile.half_life_days.get("transient_mood", 5.0),
                heat_score=1.0,
                last_confirmed_at=obs,
                evidence_chunks=[ep.chunk_id],
                topic_key=topic_key,
                metadata=dict(ep.metadata),
            )
        ]

    # 2) Factual 3-way conflict handling
    low = text.lower()
    is_correction = any(p in low for p in ("说错了", "纠正一下", "其实我不是", "记错了", "actually i meant", "correction:"))
    is_evolution = any(
        p in low
        for p in ("戒", "改喝", "改为", "改用", "升级到", "不再", "搬去", "搬到", "搬回", "回到了", "换成", "stopped", "switched to", "migrated to", "moved back")
    )

    new_vec = _ngram_counter(text)
    same_topic_active = [
        old for old in existing
        if old.status == "active"
        and old.track not in silent_tracks
        and old.category not in ("transient_mood", "hard_boundary")
        and old.subject == subject
        and (old.metadata or {}) == (ep.metadata or {})
        and topic_key
        and old.topic_key == topic_key
    ]
    open_domain_clash = [
        old for old in existing
        if old.status == "active"
        and old.track not in silent_tracks
        and old.category not in ("transient_mood", "hard_boundary")
        and old.subject == subject
        and (old.metadata or {}) == (ep.metadata or {})
        and old not in same_topic_active
        and _has_polarity_conflict(old.content, text)
        and _sparse_cosine(new_vec, _ngram_counter(old.content)) >= 0.40
    ]
    disputed_targets = [
        old for old in same_topic_active
        if (
            any(p in text for p in ("说不清", "不确定", "好像又", "记不太清", "有点矛盾"))
            or _has_polarity_conflict(old.content, text)
        )
    ] + open_domain_clash
    is_disputed = (
        not is_correction
        and not is_evolution
        and bool(disputed_targets)
    )

    if is_correction and topic_key:
        for old in same_topic_active:
            old.status = "corrected"
            old.valid_to = obs
            old.revision += 1
            produced.append(old)
    elif is_evolution and topic_key:
        for old in same_topic_active:
            old.status = "superseded"
            old.valid_to = fuzzy.earliest if (fuzzy and fuzzy.earliest) else obs
            old.revision += 1
            produced.append(old)
    elif is_disputed:
        for old in disputed_targets:
            old.status = "disputed"
            old.revision += 1
            produced.append(old)
    else:
        # Evidence folding
        best_match: Optional[MemoryItem] = None
        best_sim = 0.0
        for old in existing:
            if old.status != "active" or old.subject != subject or old.category == "hard_boundary":
                continue
            if (old.metadata or {}) != (ep.metadata or {}):
                continue
            sim = _sparse_cosine(new_vec, _ngram_counter(old.content))
            threshold = 0.26 if (topic_key and old.topic_key == topic_key) else 0.52
            if sim >= threshold and sim > best_sim:
                best_sim = sim
                best_match = old
        if best_match is not None and not (fuzzy and fuzzy.horizon_hint == "upcoming"):
            if ep.chunk_id not in best_match.evidence_chunks:
                best_match.evidence_chunks.append(ep.chunk_id)
            best_match.last_confirmed_at = obs
            best_match.heat_score = 1.0
            best_match.revision += 1
            return [best_match]

    # 3) Prospective / upcoming / recurring event -> timeline track
    if fuzzy and fuzzy.horizon_hint in ("upcoming", "recurring"):
        cat = "short_loop" if fuzzy.horizon_hint == "upcoming" else "preference"
        produced.append(
            MemoryItem(
                item_id=_stable_id("tl", f"{ep.chunk_id}"),
                track=profile.timeline_track,
                category=cat,  # type: ignore[arg-type]
                subject=subject,
                content=text,
                observed_at=obs,
                event_raw=fuzzy.raw_expression,
                event_earliest=fuzzy.earliest,
                event_latest=fuzzy.latest,
                event_precision=fuzzy.precision,
                valid_from=fuzzy.earliest or obs,
                horizon=fuzzy.horizon_hint,
                follow_up_start=fuzzy.follow_up_start,
                sunset_at=fuzzy.sunset_at,
                recurrence=fuzzy.recurrence,
                status="active",
                half_life_days=profile.half_life_days.get(cat, 7.0),
                heat_score=1.0,
                last_confirmed_at=obs,
                evidence_chunks=[ep.chunk_id],
                topic_key=topic_key,
                metadata=dict(ep.metadata),
            )
        )
        return produced

    # 4) Third-party people / entities -> people track
    if subject != "user":
        produced.append(
            MemoryItem(
                item_id=_stable_id("ppl", f"{subject}:{ep.chunk_id}"),
                track=profile.people_track,
                category="core_identity",
                subject=subject,
                content=text,
                observed_at=obs,
                event_raw=fuzzy.raw_expression if fuzzy else None,
                event_earliest=fuzzy.earliest if fuzzy else None,
                event_latest=fuzzy.latest if fuzzy else None,
                event_precision=fuzzy.precision if fuzzy else "unknown",
                horizon="past_closed",
                status="active",
                half_life_days=profile.half_life_days.get("core_identity", 365.0),
                heat_score=1.0,
                last_confirmed_at=obs,
                evidence_chunks=[ep.chunk_id],
                topic_key=topic_key,
                metadata=dict(ep.metadata),
            )
        )
        return produced

    # 5) Default profile / facts / architecture track
    cat = "core_identity" if topic_key in ("residence", "tech_stack") else "preference"
    target_track = profile.timeline_track if (fuzzy and fuzzy.precision == "season") else profile.default_track
    produced.append(
        MemoryItem(
            item_id=_stable_id("mem", f"{topic_key or 'gen'}:{ep.chunk_id}"),
            track=target_track,
            category=cat,  # type: ignore[arg-type]
            subject="user",
            content=text,
            observed_at=obs,
            event_raw=fuzzy.raw_expression if fuzzy else None,
            event_earliest=fuzzy.earliest if fuzzy else None,
            event_latest=fuzzy.latest if fuzzy else None,
            event_precision=fuzzy.precision if fuzzy else "unknown",
            valid_from=fuzzy.earliest if (fuzzy and fuzzy.earliest) else obs,
            horizon="open_loop" if any(w in text for w in ("想开", "打算", "计划", "正在看", "plan to", "todo")) else "past_closed",
            status="disputed" if is_disputed else "active",
            half_life_days=profile.half_life_days.get(cat, 60.0),
            heat_score=1.0,
            last_confirmed_at=obs,
            evidence_chunks=[ep.chunk_id],
            topic_key=topic_key,
            metadata=dict(ep.metadata),
        )
    )
    return produced


def _group_session_batches(
    episodes: list[Episode],
    *,
    max_per_batch: int = 12,
    max_chars: int = 3600,
    max_gap_hours: float = 6.0,
) -> list[list[Episode]]:
    batches: list[list[Episode]] = []
    cur: list[Episode] = []
    cur_chars = 0
    for ep in episodes:
        ep_len = len(ep.raw_dialogue)
        can_join = (
            bool(cur)
            and ep.session_id == cur[-1].session_id
            and (ep.metadata or {}) == (cur[-1].metadata or {})
            and len(cur) < max_per_batch
            and (cur_chars + ep_len) <= max_chars
            and abs((ensure_tz(ep.started_at) - ensure_tz(cur[-1].ended_at)).total_seconds()) <= max_gap_hours * 3600
        )
        if can_join:
            cur.append(ep)
            cur_chars += ep_len
        else:
            if cur:
                batches.append(cur)
            cur = [ep]
            cur_chars = ep_len
    if cur:
        batches.append(cur)
    return batches


def run_sleep_consolidation(
    store: MemoryStore,
    now: datetime,
    *,
    profile: MemoryProfile = GENERAL_PROFILE,
    llm_consolidator: Optional[LLMConsolidator] = None,
) -> dict:
    """Execute one offline sleep-time consolidation cycle with CAS protection."""
    now = ensure_tz(now)
    episodes = store.list_episodes(limit=None, ascending=True)
    existing = store.list_items()
    processed_chunks = {cid for it in existing for cid in it.evidence_chunks}

    pending_user_eps: list[Episode] = []
    skipped_forgotten = 0
    for ep in episodes:
        if ep.role != "user":
            continue
        if ep.consolidated or ep.chunk_id in processed_chunks:
            continue
        if store.is_forgotten(ep.raw_dialogue):
            skipped_forgotten += 1
            store.mark_episodes_consolidated([ep.chunk_id])
            continue
        pending_user_eps.append(ep)

    new_items_count = 0
    folded_evidence_count = 0
    cas_conflicts = 0
    batches_run = 0
    use_batch_llm = llm_consolidator is not None and getattr(llm_consolidator, "is_online", lambda: True)()

    if use_batch_llm:
        for batch in _group_session_batches(pending_user_eps):
            batches_run += 1
            snapshot = store.list_items()
            rev_map = {it.item_id: it.revision for it in snapshot}
            ev_len_map = {it.item_id: len(it.evidence_chunks) for it in snapshot}
            if len(batch) == 1:
                batch_ep = batch[0]
            else:
                joined = "\n".join(
                    f"[{ensure_tz(e.started_at).strftime('%Y-%m-%d %H:%M')} | {e.chunk_id}] {e.raw_dialogue}"
                    for e in batch
                )
                batch_ep = Episode(
                    chunk_id=batch[-1].chunk_id,
                    session_id=batch[-1].session_id,
                    started_at=batch[0].started_at,
                    ended_at=batch[-1].ended_at,
                    timezone=batch[-1].timezone,
                    raw_dialogue=joined,
                    role="user",
                    metadata=dict(batch[-1].metadata),
                )
            batch_cids = [e.chunk_id for e in batch]
            batch_cid_set = set(batch_cids)
            candidates = llm_consolidator(batch_ep, snapshot)  # type: ignore[misc]
            for item in candidates:
                expected_rev = rev_map.get(item.item_id)
                if expected_rev is None and len(batch_cids) > 1:
                    # Only fall back to attaching batch_cids if consolidator did not pinpoint specific turn IDs
                    valid_specific = [c for c in item.evidence_chunks if c in batch_cid_set]
                    if not valid_specific:
                        item.evidence_chunks = list(batch_cids[:3])
                    else:
                        item.evidence_chunks = valid_specific
                if store.upsert_item(item, expected_revision=expected_rev):
                    if expected_rev is not None and len(item.evidence_chunks) > ev_len_map.get(item.item_id, 0):
                        folded_evidence_count += 1
                    else:
                        new_items_count += 1
                else:
                    if store.is_forgotten(item.content):
                        skipped_forgotten += 1
                    else:
                        cas_conflicts += 1
            store.mark_episodes_consolidated(batch_cids)
    else:
        for ep in pending_user_eps:
            batches_run += 1
            snapshot = store.list_items()
            rev_map = {it.item_id: it.revision for it in snapshot}
            ev_len_map = {it.item_id: len(it.evidence_chunks) for it in snapshot}
            candidates = rule_based_consolidate_episode(ep, snapshot, profile)
            for item in candidates:
                expected_rev = rev_map.get(item.item_id)
                if store.upsert_item(item, expected_revision=expected_rev):
                    if expected_rev is not None and len(item.evidence_chunks) > ev_len_map.get(item.item_id, 0):
                        folded_evidence_count += 1
                    else:
                        new_items_count += 1
                else:
                    if store.is_forgotten(item.content):
                        skipped_forgotten += 1
                    else:
                        cas_conflicts += 1
            store.mark_episodes_consolidated([ep.chunk_id])

    transitioned = 0
    for item in store.list_items():
        orig_rev = item.revision
        if advance_item_temporal_state(item, now):
            item.revision += 1
            if store.upsert_item(item, expected_revision=orig_rev):
                transitioned += 1

    vault_files = store.sync_markdown_vault()
    return {
        "now": now.isoformat(),
        "profile": profile.name,
        "batches_processed": batches_run,
        "new_or_updated_items": new_items_count,
        "folded_evidence": folded_evidence_count,
        "temporal_transitions": transitioned,
        "skipped_forgotten": skipped_forgotten,
        "cas_conflicts": cas_conflicts,
        "vault_files": {k: str(v) for k, v in vault_files.items()},
    }
