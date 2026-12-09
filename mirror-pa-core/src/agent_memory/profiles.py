"""Pluggable MemoryProfile presets & gate policies for universal agent domains.

Built-in presets:
  - "general"   : Universal AI assistant (facts, preferences, projects/timeline, constraints, internal notes)
  - "companion" : Personal companion AI (profile, people, timeline, hard boundaries, affect trajectory notes)
  - "coding"    : Developer / workspace agent (architecture, conventions, decisions, constraints, debug lessons)
  - Custom      : Callers can instantiate `MemoryProfile(...)` directly with custom tracks, half-lives, & policies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class TrackSpec:
    """Definition of one human-readable Markdown track inside a namespace vault."""

    key: str
    filename: str
    title: str
    description: str
    silent_only: bool = False   # Track B: never surfaced explicitly (e.g., internal process notes)
    is_boundary: bool = False   # Hard constraint / do-not-violate track (never decays)


@dataclass(frozen=True)
class GatePolicy:
    """Tunable pre-recall five-check gate parameters per domain profile."""

    min_marginal_sim: float = 0.10
    min_justification_sim: float = 0.12
    boundary_lexical_threshold: float = 0.25
    boundary_dense_threshold: float = 0.28
    protect_distressed_affect: bool = False
    distressed_min_sim: float = 0.24
    allow_open_loop_proactive: bool = True
    default_top_k: int = 10
    expanded_top_k: int = 12
    neighbor_window: int = 1
    neighbor_anchor_limit: int = 2
    max_surface_items: Optional[int] = 16
    max_silent_notes: Optional[int] = 8


@dataclass(frozen=True)
class MemoryProfile:
    """Complete behavioral profile controlling tracks, decay, consolidation, and gate tact."""

    name: str
    description: str
    tracks: tuple[TrackSpec, ...]
    default_track: str
    boundary_track: str
    process_track: str
    timeline_track: str
    people_track: str
    half_life_days: dict[str, Optional[float]] = field(default_factory=lambda: {
        "transient_mood": 5.0,
        "short_loop": 7.0,
        "preference": 60.0,
        "core_identity": 365.0,
        "hard_boundary": None,
    })
    gate_policy: GatePolicy = field(default_factory=GatePolicy)
    enable_affect_awareness: bool = False
    consolidation_domain_hint: str = ""
    reply_persona_hint: str = ""

    def track_map(self) -> dict[str, TrackSpec]:
        return {t.key: t for t in self.tracks}

    def track_keys(self) -> tuple[str, ...]:
        return tuple(t.key for t in self.tracks)

    def silent_tracks(self) -> frozenset[str]:
        return frozenset(t.key for t in self.tracks if t.silent_only)

    def boundary_tracks(self) -> frozenset[str]:
        return frozenset(t.key for t in self.tracks if t.is_boundary)


GENERAL_PROFILE = MemoryProfile(
    name="general",
    description="通用 AI 助手记忆配置（平衡事实、偏好、项目时间线、硬约束与内部备注）",
    tracks=(
        TrackSpec("facts", "facts.md", "# 核心事实与背景（Facts）", "> 用户/业务客观事实与长期偏好，公开透明可编辑。"),
        TrackSpec("people", "people.md", "# 联系人与协作角色（People & Entities）", "> 团队成员、家人、客户与外部实体上下文。"),
        TrackSpec("timeline", "timeline.md", "# 项目与日程时间线（Timeline & Tasks）", "> 即将到来的日程、里程碑、开放任务与历史阶段。"),
        TrackSpec("constraints", "constraints.md", "# 硬约束与禁区（Constraints & Boundaries）", "> 永不自动衰减的明确禁忌、合规或偏好红线。", is_boundary=True),
        TrackSpec("notes", "notes.md", "# 内部语境与状态备注（Internal Notes）", "> 仅供静默校准沟通风格与上下文，不直接生硬复述。", silent_only=True),
    ),
    default_track="facts",
    boundary_track="constraints",
    process_track="notes",
    timeline_track="timeline",
    people_track="people",
    gate_policy=GatePolicy(
        min_marginal_sim=0.09,
        min_justification_sim=0.10,
        protect_distressed_affect=False,
        default_top_k=12,
        expanded_top_k=14,
        neighbor_anchor_limit=2,
    ),
    enable_affect_awareness=False,
    consolidation_domain_hint=(
        "面向通用 AI 助手场景：高召回提炼所有具体客观事实、偏好、活动经历、日程时间、数值/金额更新、重要联系人与硬约束。"
        "topic_key 必须细粒度具体化（如 residence / job / pet:dog / hobby:pottery / event:charity_race / travel:seattle / tool_preference），"
        "严禁把互不相关的多件事都塞进同一个笼统键（如 schedule / activity / preference）。"
    ),
    reply_persona_hint="你是一个清晰、可靠、懂分寸的通用个人 AI 助手，善用记忆保持上下文连贯但绝不生硬背诵。",
)

COMPANION_PROFILE = MemoryProfile(
    name="companion",
    description="个人陪伴型 AI 记忆配置（强化情绪变化弧线、关系上下文、硬边界静默避雷与情绪承压防打岔）",
    tracks=(
        TrackSpec("profile", "profile.md", "# 个人公开档案（Track A · Profile）", "> 对用户完全透明，可直接编辑。"),
        TrackSpec("people", "people.md", "# 身边人物与关系（Track A · People）", "> 保留家人、朋友、同事等重要关系上下文。"),
        TrackSpec("timeline", "timeline.md", "# 时间线与前瞻挂念（Track A · Timeline & Horizon）", "> 包含近期倒计时、周期节律与历史阶段。"),
        TrackSpec("boundary", "boundaries.md", "# 硬边界与禁提清单（Track A · Hard Boundaries）", "> 永不自动衰减，仅由用户主动解除。", is_boundary=True),
        TrackSpec("process", "process_notes.md", "# 私密情绪与轨迹备注（Track B · Process Notes）", "> 仅供内部静默锚定校准语气与理解情绪弧线，严禁直接点破或贴标签。", silent_only=True),
    ),
    default_track="profile",
    boundary_track="boundary",
    process_track="process",
    timeline_track="timeline",
    people_track="people",
    gate_policy=GatePolicy(
        min_marginal_sim=0.10,
        min_justification_sim=0.12,
        protect_distressed_affect=True,
        distressed_min_sim=0.24,
        default_top_k=6,
        expanded_top_k=8,
    ),
    enable_affect_awareness=True,
    consolidation_domain_hint=(
        "面向个人陪伴场景：严格区分「事实冲突」与「情绪变化弧线（affect_shift）」，绝不把情绪起伏标成 disputed；"
        "单次情绪 5 天淡化，跨天反复压力折叠进 process 轨迹。"
        "常用 topic_key：drink_preference / residence / diet_preference / career_plan / work_mood / sleep_mood / past_relationship。"
    ),
    reply_persona_hint="你是一个温暖、克制、有分寸感的个人陪伴型 AI 助手，像懂分寸的老朋友，2-4 句自然交流。",
)

CODING_PROFILE = MemoryProfile(
    name="coding",
    description="开发与工程协作记忆配置（架构约定、技术决策、项目里程碑、红线约束与排错教训）",
    tracks=(
        TrackSpec("architecture", "architecture.md", "# 架构与环境事实（Architecture & Stack）", "> 代码库技术栈、环境路径、依赖与部署约定。"),
        TrackSpec("people", "team.md", "# 协作者与代码归属（Team & Owners）", "> 模块负责人、评审偏好与外部接口对接人。"),
        TrackSpec("timeline", "roadmap.md", "# 里程碑与发布计划（Roadmap & Tasks）", "> 排期、待办、版本节点与迭代状态。"),
        TrackSpec("constraints", "constraints.md", "# 工程红线与禁止项（Guardrails & Rules）", "> 永不衰减的工程禁区（如禁止修改的目录、强制规范、安全红线）。", is_boundary=True),
        TrackSpec("lessons", "debug_lessons.md", "# 排错教训与隐性坑点（Debug Lessons）", "> 历史踩坑与静默避坑参考。", silent_only=True),
    ),
    default_track="architecture",
    boundary_track="constraints",
    process_track="lessons",
    timeline_track="timeline",
    people_track="people",
    half_life_days={
        "transient_mood": 7.0,
        "short_loop": 14.0,
        "preference": 180.0,
        "core_identity": 730.0,
        "hard_boundary": None,
    },
    gate_policy=GatePolicy(
        min_marginal_sim=0.08,
        min_justification_sim=0.09,
        protect_distressed_affect=False,
        default_top_k=8,
        expanded_top_k=10,
    ),
    enable_affect_awareness=False,
    consolidation_domain_hint=(
        "面向软件工程与代码协作场景：优先提炼架构决策、命令/路径约定、依赖版本、编码偏好、排错根因与不可触碰的工程红线。"
        "常用 topic_key：tech_stack / runtime_env / coding_style / architecture_decision / deployment / guardrail / bug_lesson。"
    ),
    reply_persona_hint="你是一个精准、克制、工程导向的技术协作助手，严格遵守项目红线与历史架构决策。",
)

PROFILES: dict[str, MemoryProfile] = {
    "general": GENERAL_PROFILE,
    "companion": COMPANION_PROFILE,
    "coding": CODING_PROFILE,
}


def resolve_profile(profile: str | MemoryProfile) -> MemoryProfile:
    if isinstance(profile, MemoryProfile):
        return profile
    key = (profile or "general").strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown MemoryProfile '{profile}'. Available: {sorted(PROFILES.keys())}")
    return PROFILES[key]
