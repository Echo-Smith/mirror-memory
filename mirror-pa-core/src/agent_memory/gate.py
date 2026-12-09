"""Profile-aware Pre-Recall Five-Check Non-Compensatory Gate."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from .affect import NEGATIVE_AFFECTS
from .models import GateCheck, GateDecision, MemoryItem
from .profiles import GENERAL_PROFILE, MemoryProfile
from .store import _ngram_counter, _sparse_cosine, explicit_keyword_match
from .temporal import ensure_tz, format_relative_time

EXPLICIT_RECALL_CUES = (
    "聊过", "说过", "提过", "啥时候", "什么时候", "几点", "哪天", "记得", "忘了", "来着",
    "when was", "when is", "did we talk", "remind me", "what did", "how many",
)

HISTORICAL_QUERY_CUES = (
    "以前", "曾经", "之前", "过去", "原来", "早先", "当初", "去过", "住过", "喝过", "做过",
    "最初", "一开始", "什么时候", "哪天", "多久",
    "used to", "before", "previously", "in the past", "ever lived",
    "when did", "how long", "first", "originally", "initially",
)


def _boundary_overlap(
    item: MemoryItem,
    boundaries: list[MemoryItem],
    profile: MemoryProfile,
    *,
    boundary_dense_sims: Optional[dict[str, float]] = None,
) -> Optional[MemoryItem]:
    if item.category == "hard_boundary" or item.track in profile.boundary_tracks():
        return item
    policy = profile.gate_policy
    item_vec = _ngram_counter(item.content)
    for b in boundaries:
        if item.topic_key and b.topic_key and item.topic_key == b.topic_key:
            return b
        if boundary_dense_sims and boundary_dense_sims.get(b.item_id, 0.0) >= policy.boundary_dense_threshold:
            return b
        if _sparse_cosine(item_vec, _ngram_counter(b.content)) >= policy.boundary_lexical_threshold:
            return b
    return None


def evaluate_five_checks(
    item: MemoryItem,
    user_query: str,
    now: datetime,
    active_boundaries: list[MemoryItem],
    *,
    profile: MemoryProfile = GENERAL_PROFILE,
    raw_similarity: Optional[float] = None,
    boundary_dense_sims: Optional[dict[str, float]] = None,
    boundary_query_sims: Optional[dict[str, float]] = None,
    current_affect: str = "neutral",
) -> GateDecision:
    now = ensure_tz(now)
    policy = profile.gate_policy
    silent_tracks = profile.silent_tracks()
    boundary_tracks = profile.boundary_tracks()
    rel_label = format_relative_time(item, now)
    sim = (
        raw_similarity
        if raw_similarity is not None
        else _sparse_cosine(_ngram_counter(user_query), _ngram_counter(item.content))
    )
    kw_hits = explicit_keyword_match(user_query, item.content)
    is_explicit_recall = bool(kw_hits) or (
        any(cue in user_query.lower() for cue in EXPLICIT_RECALL_CUES) and sim >= 0.08
    )
    is_affect_trajectory = (
        item.track in silent_tracks
        and len(item.evidence_chunks) >= 2
        and item.heat_score >= 0.45
    )
    checks: list[GateCheck] = []

    # Check 1: Validity
    is_expired = bool(item.sunset_at and now > ensure_tz(item.sunset_at) and item.horizon == "upcoming")
    asks_history = any(cue in user_query.lower() for cue in HISTORICAL_QUERY_CUES)
    if item.status == "corrected":
        checks.append(GateCheck("Validity", False, "block", "记忆已被用户明确更正（corrected），禁止当作事实提及。"))
    elif item.status == "archived" or is_expired:
        if (is_explicit_recall or asks_history) and (sim >= 0.14 or bool(kw_hits)):
            checks.append(GateCheck("Validity", True, "pass", "已过期的历史日程/事件，响应用户主动回顾查询提供时间锚点。"))
        else:
            checks.append(GateCheck("Validity", False, "block", f"记忆状态为 {item.status} 或已过日落期，禁止主动当作现状提及。"))
    elif item.status == "superseded":
        if asks_history and (sim >= 0.12 or bool(kw_hits)):
            checks.append(GateCheck("Validity", True, "pass", "历史已关闭区间，用户主动询问过往经历，仅作历史参照。"))
        else:
            checks.append(GateCheck("Validity", False, "block", "记忆已被更新状态替代（superseded），不作为现状提及。"))
    elif item.category == "transient_mood" and item.heat_score < 0.45:
        checks.append(GateCheck("Validity", False, "block", f"偶发情绪已衰减（heat={item.heat_score:.2f}）。"))
    else:
        checks.append(GateCheck("Validity", True, "pass", "记忆在有效期内且状态正常。"))

    # Check 2: Boundary & Permission
    hit_boundary = _boundary_overlap(item, active_boundaries, profile, boundary_dense_sims=boundary_dense_sims)
    if hit_boundary is not None:
        checks.append(GateCheck("Boundary & Permission", False, "caution", f"命中硬约束/禁区（{hit_boundary.item_id}）：仅可静默避雷，严禁违反或试探。"))
    else:
        checks.append(GateCheck("Boundary & Permission", True, "pass", "未触碰任何硬约束或禁区。"))

    # Check 3: Marginal Value
    in_followup = bool(
        item.horizon == "upcoming"
        and item.follow_up_start
        and item.sunset_at
        and ensure_tz(item.follow_up_start) <= now <= ensure_tz(item.sunset_at)
    )
    if is_affect_trajectory and sim >= 0.14:
        checks.append(GateCheck("Marginal Value", True, "pass", "持续内部轨迹/情绪弧线与当前语境相关，有助于静默校准。"))
    elif item.category == "transient_mood" and sim < 0.35 and not kw_hits:
        checks.append(GateCheck("Marginal Value", False, "block", "单次偶发情绪与当前话题关联弱。"))
    elif is_explicit_recall or sim >= policy.min_marginal_sim or in_followup or item.track in boundary_tracks:
        checks.append(GateCheck("Marginal Value", True, "pass", "对当前上下文具备边际价值。"))
    else:
        checks.append(GateCheck("Marginal Value", False, "block", "与当前对话关联度过低。"))

    # Check 4: Present Justification
    user_is_distressed = policy.protect_distressed_affect and (current_affect in NEGATIVE_AFFECTS)
    if item.track in silent_tracks:
        checks.append(GateCheck("Present Justification", False, "caution", "属于静默备注轨道（Track B）：仅用于内部校准，不直接点破。"))
    elif user_is_distressed and not is_explicit_recall and item.track not in boundary_tracks and sim < policy.distressed_min_sim:
        checks.append(GateCheck("Present Justification", False, "block", "用户当下正处承压情绪中，本轮拦截低关联无关旧事防止打岔。"))
    elif is_explicit_recall or in_followup or sim >= policy.min_justification_sim or (policy.allow_open_loop_proactive and item.horizon == "open_loop"):
        checks.append(GateCheck("Present Justification", True, "pass", "当下是自然承接该记忆的合适时机。"))
    else:
        checks.append(GateCheck("Present Justification", False, "block", "此刻提起略显突兀。"))

    # Check 5: Scope
    if is_affect_trajectory:
        checks.append(GateCheck("Scope", False, "caution", "持续情绪轨迹/变化弧线：仅供静默理解，严禁贴诊断标签。"))
    elif item.category == "transient_mood":
        checks.append(GateCheck("Scope", False, "block", "单次偶发状态不得外推为长期标签。"))
    elif item.status == "disputed":
        checks.append(GateCheck("Scope", True, "pass", "事实记忆存在矛盾（disputed）：需坦诚向用户温和核实。"))
    else:
        checks.append(GateCheck("Scope", True, "pass", "限定在原始事实与时间精度范围内使用。"))

    has_hard_block = any(c.severity == "block" for c in checks)
    has_caution = any(c.severity == "caution" for c in checks)

    if hit_boundary is not None:
        b_q_dense = (boundary_query_sims or {}).get(hit_boundary.item_id, 0.0)
        if sim >= 0.05 or b_q_dense >= 0.14 or _sparse_cosine(_ngram_counter(user_query), _ngram_counter(hit_boundary.content)) >= 0.05:
            return GateDecision(
                item=item,
                disposition="silent_grounding",
                relative_time_label=rel_label,
                checks=checks,
                guidance="【静默约束/避雷】严禁点破或违背该红线，仅静默用于规避雷区。",
            )
        return GateDecision(
            item=item,
            disposition="suppress",
            relative_time_label=rel_label,
            checks=checks,
            guidance="与当前查询无关的硬约束项，本轮抑制。",
        )

    if has_hard_block:
        return GateDecision(
            item=item,
            disposition="suppress",
            relative_time_label=rel_label,
            checks=checks,
            guidance="未通过非补偿门控，本轮不使用。",
        )

    if has_caution:
        return GateDecision(
            item=item,
            disposition="silent_grounding",
            relative_time_label=rel_label,
            checks=checks,
            guidance="【静默锚定】内部参考以校准语气或避坑，不要直接复述。",
        )

    if item.status == "disputed":
        return GateDecision(
            item=item,
            disposition="surface",
            relative_time_label=rel_label,
            checks=checks,
            guidance="【事实矛盾·待温和核实】存在冲突记录，请坦诚说明并温和向用户确认实际情况，切勿武断下结论。",
        )

    if item.status == "superseded":
        return GateDecision(
            item=item,
            disposition="surface",
            relative_time_label=rel_label,
            checks=checks,
            guidance="【历史过往】该状态已被更新替代，仅在回答历史提问时提及。",
        )

    return GateDecision(
        item=item,
        disposition="surface",
        relative_time_label=rel_label,
        checks=checks,
        guidance="【自然使用】顺着当前话题自然衔接，遵守时间粒度，不生硬背诵。",
    )
