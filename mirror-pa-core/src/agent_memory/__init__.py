"""agent-memory-core: Universal, zero-dependency, temporal-first & policy-gated memory component."""
from __future__ import annotations

from .component import MemoryComponent, MemoryHub, sanitize_namespace, serialize_recall
from .models import Episode, FuzzyTime, GateCheck, GateDecision, MemoryItem, RecallPacket
from .profiles import (
    CODING_PROFILE,
    COMPANION_PROFILE,
    GENERAL_PROFILE,
    GatePolicy,
    MemoryProfile,
    PROFILES,
    TrackSpec,
    resolve_profile,
)
from .providers import EmbeddingClient, EmbeddingConfig, LLMClient, LLMConfig

__all__ = [
    "MemoryHub",
    "MemoryComponent",
    "MemoryProfile",
    "TrackSpec",
    "GatePolicy",
    "PROFILES",
    "GENERAL_PROFILE",
    "COMPANION_PROFILE",
    "CODING_PROFILE",
    "resolve_profile",
    "LLMConfig",
    "LLMClient",
    "EmbeddingConfig",
    "EmbeddingClient",
    "Episode",
    "MemoryItem",
    "FuzzyTime",
    "GateCheck",
    "GateDecision",
    "RecallPacket",
    "sanitize_namespace",
    "serialize_recall",
]

__version__ = "0.1.0"
