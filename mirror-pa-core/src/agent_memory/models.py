"""Core domain-agnostic data models for agent-memory-core."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Optional

CategoryType = Literal[
    "transient_mood",
    "short_loop",
    "preference",
    "core_identity",
    "hard_boundary",
]
HorizonType = Literal["past_closed", "open_loop", "upcoming", "recurring"]
StatusType = Literal["active", "superseded", "corrected", "disputed", "archived"]
PrecisionType = Literal[
    "exact_time", "day", "week", "month", "season", "year", "life_phase", "unknown"
]
GateDisposition = Literal["surface", "silent_grounding", "suppress"]

DEFAULT_HALF_LIFE_DAYS: dict[str, Optional[float]] = {
    "transient_mood": 5.0,
    "short_loop": 7.0,
    "preference": 60.0,
    "core_identity": 365.0,
    "hard_boundary": None,  # Never decays automatically
}


@dataclass
class FuzzyTime:
    """Preserves uncertain/fuzzy time expressions without fabricating single dates."""

    raw_expression: str
    earliest: Optional[datetime] = None
    latest: Optional[datetime] = None
    precision: PrecisionType = "unknown"
    horizon_hint: HorizonType = "past_closed"
    follow_up_start: Optional[datetime] = None
    sunset_at: Optional[datetime] = None
    recurrence: Optional[str] = None


@dataclass
class Episode:
    """Lossless conversational/event chunk anchored to wall-clock time."""

    chunk_id: str
    session_id: str
    started_at: datetime
    ended_at: datetime
    timezone: str
    raw_dialogue: str
    summary: str = ""
    affect_tone: str = "neutral"
    role: str = "user"
    consolidated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryItem:
    """Quad-temporal structured memory item synced to SQLite & human-readable Markdown."""

    item_id: str
    track: str
    category: CategoryType
    subject: str
    content: str
    observed_at: datetime
    event_raw: Optional[str] = None
    event_earliest: Optional[datetime] = None
    event_latest: Optional[datetime] = None
    event_precision: PrecisionType = "unknown"
    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None
    horizon: HorizonType = "past_closed"
    follow_up_start: Optional[datetime] = None
    sunset_at: Optional[datetime] = None
    recurrence: Optional[str] = None
    status: StatusType = "active"
    half_life_days: Optional[float] = 60.0
    heat_score: float = 1.0
    last_confirmed_at: Optional[datetime] = None
    evidence_chunks: list[str] = field(default_factory=list)
    topic_key: Optional[str] = None
    user_confirmed: bool = False
    revision: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GateCheck:
    name: str
    passed: bool
    severity: Literal["pass", "caution", "block"]
    reason: str


@dataclass
class GateDecision:
    item: MemoryItem
    disposition: GateDisposition
    relative_time_label: str
    checks: list[GateCheck]
    guidance: str
    relevance_score: float = 0.0


@dataclass
class RecallPacket:
    """Dual-channel recall output ready for any LLM prompt or structured API consumer."""

    namespace: str
    profile: str
    now_iso: str
    current_affect: str
    surface_memories: list[GateDecision]
    silent_grounding: list[GateDecision]
    suppressed: list[GateDecision]
    raw_excerpts: list[dict[str, Any]]
    active_boundaries: list[MemoryItem]
    rendered_context: str
