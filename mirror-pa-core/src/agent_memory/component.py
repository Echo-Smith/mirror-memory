"""Public Python SDK Facade: `MemoryComponent` (single namespace) & `MemoryHub` (multi-namespace manager).

Quickstart:
    from agent_memory import MemoryHub

    hub = MemoryHub("./memory_data")
    mem = hub.space("project_alpha", profile="coding")
    mem.observe("This repository uses pytest and never modifies migrations/ directly.")
    mem.consolidate()
    packet = mem.recall("How should I run tests?")
    print(packet.rendered_context)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .affect import AFFECT_ZH_LABEL, NEGATIVE_AFFECTS, detect_affect_tone
from .consolidation import LLMConsolidator, is_conversational_filler, run_sleep_consolidation
from .gate import evaluate_five_checks
from .models import Episode, GateDecision, MemoryItem, RecallPacket
from .profiles import MemoryProfile, PROFILES, resolve_profile
from .providers import EmbeddingClient, EmbeddingConfig, LLMClient, LLMConfig, save_providers_config
from .store import Embedder, MemoryStore, _ngram_counter, _sparse_cosine, explicit_keyword_match, tokenize_for_fts
from .temporal import advance_item_temporal_state, ensure_tz, format_relative_time

TZ_CN = timezone(timedelta(hours=8))
QueryExpander = Callable[[str], list[str]]

EXPANDED_TOPK_CUES = (
    "几次", "多少", "哪些", "全部", "所有", "清单", "一共", "分别", "列表", "上次帮我",
    "how many", "which", "list", "all", "remind me", "when did", "options", "alternatives",
)


def sanitize_namespace(ns: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", (ns or "default").strip()).strip("._")
    return clean[:64] or "default"


def _split_lossless_paragraphs(text: str, max_chars: int = 900) -> list[str]:
    s = text.strip()
    if len(s) <= max_chars:
        return [s] if s else []
    paras = [p.strip() for p in s.split("\n") if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    cur = 0
    for p in paras:
        if len(p) > max_chars:
            if buf:
                chunks.append("\n".join(buf))
                buf, cur = [], 0
            for i in range(0, len(p), max_chars):
                chunks.append(p[i : i + max_chars])
            continue
        if buf and cur + len(p) + 1 > max_chars:
            chunks.append("\n".join(buf))
            buf, cur = [], 0
        buf.append(p)
        cur += len(p) + 1
    if buf:
        chunks.append("\n".join(buf))
    return chunks


class MemoryComponent:
    """Universal, self-contained memory engine for a single isolated namespace."""

    def __init__(
        self,
        vault_dir: str | Path,
        *,
        namespace: str = "default",
        profile: str | MemoryProfile = "general",
        timezone_name: str = "Asia/Shanghai",
        llm_client: Optional[LLMClient] = None,
        embedding_client: Optional[EmbeddingClient] = None,
        embedder: Optional[Embedder] = None,
        embedding_sig: str = "",
        llm_consolidator: Optional[LLMConsolidator] = None,
        query_expander: Optional[QueryExpander] = None,
    ):
        self.namespace = sanitize_namespace(namespace)
        self.profile = resolve_profile(profile)
        self.timezone_name = timezone_name
        self.vault_dir = Path(vault_dir).resolve()
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.vault_dir / ".space_meta.json"
        self._save_space_meta()

        self.llm_client = llm_client
        self.embedding_client = embedding_client

        eff_embedder = embedder or (embedding_client.make_embedder() if embedding_client else None)
        eff_sig = embedding_sig or (embedding_client.signature() if (embedding_client and embedding_client.is_active()) else "")

        self.store = MemoryStore(
            self.vault_dir,
            profile=self.profile,
            embedder=eff_embedder,
            embedding_sig=eff_sig,
        )
        self.llm_consolidator = llm_consolidator or (
            llm_client.make_llm_consolidator(self.profile) if llm_client else None
        )
        self.query_expander = query_expander or (
            llm_client.make_query_expander() if llm_client else None
        )
        self._last_db_mtime = self._db_mtime()

    def _save_space_meta(self) -> None:
        meta = {"namespace": self.namespace, "profile": self.profile.name, "timezone": self.timezone_name}
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.meta_path)

    def _db_mtime(self) -> float:
        p = self.store.db_path
        wal = Path(str(p) + "-wal")
        mt = p.stat().st_mtime if p.is_file() else 0.0
        if wal.is_file():
            mt = max(mt, wal.stat().st_mtime)
        return mt

    def sync_external_writes(self) -> None:
        cur = self._db_mtime()
        if cur != self._last_db_mtime:
            self.store.invalidate_vector_caches()
            self._last_db_mtime = cur

    def close(self) -> None:
        self.store.close()

    def set_profile(self, profile: str | MemoryProfile) -> MemoryProfile:
        self.profile = resolve_profile(profile)
        self.store.profile = self.profile
        if self.llm_client is not None:
            self.llm_consolidator = self.llm_client.make_llm_consolidator(self.profile)
        self._save_space_meta()
        self.store.sync_markdown_vault()
        return self.profile

    def refresh_providers(self, llm_client: Optional[LLMClient], embedding_client: Optional[EmbeddingClient]) -> None:
        self.llm_client = llm_client
        self.embedding_client = embedding_client
        self.store.embedder = embedding_client.make_embedder() if embedding_client else None
        self.store.embedding_sig = embedding_client.signature() if (embedding_client and embedding_client.is_active()) else ""
        self.store.invalidate_vector_caches()
        self.llm_consolidator = llm_client.make_llm_consolidator(self.profile) if llm_client else None
        self.query_expander = llm_client.make_query_expander() if llm_client else None

    def observe(
        self,
        text: str,
        *,
        role: str = "user",
        session_id: str = "default",
        now: Optional[datetime] = None,
        summary: str = "",
        affect_tone: str = "neutral",
        chunk_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        privacy_mode: bool = False,
    ) -> Optional[Episode]:
        """Fast online path: record lossless event/message with optional metadata & privacy guard."""
        clean = text.strip()
        if not clean:
            raise ValueError("text cannot be empty")
        if privacy_mode:
            return None
        ts = ensure_tz(now or datetime.now(TZ_CN))
        resolved_affect = affect_tone if affect_tone != "neutral" else (
            detect_affect_tone(clean) if self.profile.enable_affect_awareness else "neutral"
        )
        parts = [clean] if chunk_id is not None else (_split_lossless_paragraphs(clean, max_chars=900) or [clean])
        base_cid = chunk_id or f"ep_{ts.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        first_ep: Optional[Episode] = None
        meta = dict(metadata or {})
        for idx, part in enumerate(parts):
            cid = base_cid if idx == 0 else f"{base_cid}_p{idx + 1}"
            ep_ts = ts + timedelta(milliseconds=idx * 50)
            ep = Episode(
                chunk_id=cid,
                session_id=session_id,
                started_at=ep_ts,
                ended_at=ep_ts,
                timezone=self.timezone_name,
                raw_dialogue=part,
                summary=summary,
                affect_tone=resolved_affect,
                role="assistant" if role == "assistant" else "user",
                metadata=meta,
            )
            self.store.save_episode(ep)
            if first_ep is None:
                first_ep = ep
        self._last_db_mtime = self._db_mtime()
        return first_ep

    def consolidate(self, *, now: Optional[datetime] = None) -> dict:
        """Offline sleep-consolidation cycle."""
        self.sync_external_writes()
        ts = ensure_tz(now or datetime.now(TZ_CN))
        res = run_sleep_consolidation(
            self.store, ts, profile=self.profile, llm_consolidator=self.llm_consolidator
        )
        self._last_db_mtime = self._db_mtime()
        return res

    def recall(
        self,
        query: str,
        *,
        now: Optional[datetime] = None,
        top_k: Optional[int] = None,
        max_surface_items: Optional[int] = None,
        metadata_filter: Optional[dict[str, Any]] = None,
    ) -> RecallPacket:
        """Dual-channel hybrid recall + Five-Check Gate + dynamic relative time."""
        self.sync_external_writes()
        ts = ensure_tz(now or datetime.now(TZ_CN))
        policy = self.profile.gate_policy
        base_k = top_k if top_k is not None else policy.default_top_k
        q_low = query.lower()
        effective_k = max(base_k, policy.expanded_top_k) if any(c in q_low for c in EXPANDED_TOPK_CUES) else base_k

        all_items = self.store.list_items(metadata_filter=metadata_filter)
        for it in all_items:
            if advance_item_temporal_state(it, ts):
                self.store.upsert_item(it)

        boundary_tracks = self.profile.boundary_tracks()
        silent_tracks = self.profile.silent_tracks()
        active_boundaries = [
            it for it in all_items
            if it.status == "active" and (it.category == "hard_boundary" or it.track in boundary_tracks)
        ]

        current_affect = detect_affect_tone(query) if self.profile.enable_affect_awareness else "neutral"
        q_vec = _ngram_counter(query)
        filler_query = is_conversational_filler(query)

        if filler_query:
            raw_hits = []
            dense_item_scores: dict[str, float] = {}
            expanded_queries: list[str] = []
        else:
            raw_hits = self.store.search_episodes(query, top_k=effective_k, metadata_filter=metadata_filter)
            dense_item_scores = self.store.item_dense_scores(query)
            best_dense_score = max(dense_item_scores.values(), default=0.0)
            direct_best_sem = max(
                (_sparse_cosine(q_vec, _ngram_counter(ep.raw_dialogue)) for ep, _ in raw_hits),
                default=0.0,
            )
            semantic_confident = (direct_best_sem >= 0.16) or (best_dense_score >= 0.28)
            expanded_queries = []
            if self.query_expander and all_items and not semantic_confident:
                expanded_queries = self.query_expander(query) or []
                merged: dict[str, tuple[Episode, float]] = {}
                for ep, sc in raw_hits:
                    sem_ep = _sparse_cosine(q_vec, _ngram_counter(ep.raw_dialogue))
                    adj_direct = sc if (sem_ep >= 0.12 or self.store.embedder is not None) else round(sc * 0.45, 4)
                    merged[ep.chunk_id] = (ep, adj_direct)
                hit_votes: dict[str, int] = {}
                for eq in expanded_queries:
                    for ep, sc in self.store.search_episodes(eq, top_k=effective_k, metadata_filter=metadata_filter):
                        hit_votes[ep.chunk_id] = hit_votes.get(ep.chunk_id, 0) + 1
                        adj = round(min(0.95, sc * 0.90 + 0.08 * (hit_votes[ep.chunk_id] - 1)), 4)
                        if ep.chunk_id not in merged or adj > merged[ep.chunk_id][1]:
                            merged[ep.chunk_id] = (ep, adj)
                raw_hits = sorted(merged.values(), key=lambda p: p[1], reverse=True)[:effective_k]

        raw_excerpts = []
        matched_chunk_ids = set()
        for ep, score in raw_hits:
            matched_chunk_ids.add(ep.chunk_id)
            raw_excerpts.append(
                {
                    "chunk_id": ep.chunk_id,
                    "session_id": ep.session_id,
                    "role": ep.role,
                    "score": score,
                    "started_at": ep.started_at.isoformat(),
                    "raw_dialogue": ep.raw_dialogue,
                    "metadata": ep.metadata,
                    "is_neighbor": False,
                }
            )

        if raw_hits and policy.neighbor_window > 0 and policy.neighbor_anchor_limit > 0:
            neighbors = self.store.get_session_neighbors(
                raw_hits[: policy.neighbor_anchor_limit],
                window=policy.neighbor_window,
                metadata_filter=metadata_filter,
                exclude_ids=matched_chunk_ids,
            )
            for nb_ep, nb_score, anchor_cid in neighbors:
                raw_excerpts.append(
                    {
                        "chunk_id": nb_ep.chunk_id,
                        "session_id": nb_ep.session_id,
                        "role": nb_ep.role,
                        "score": nb_score,
                        "started_at": nb_ep.started_at.isoformat(),
                        "raw_dialogue": nb_ep.raw_dialogue,
                        "metadata": nb_ep.metadata,
                        "is_neighbor": True,
                        "anchor_chunk_id": anchor_cid,
                    }
                )

        surface: list[GateDecision] = []
        silent: list[GateDecision] = []
        suppressed: list[GateDecision] = []
        boundary_query_sims = {b.item_id: dense_item_scores.get(b.item_id, 0.0) for b in active_boundaries}
        exp_vecs = [_ngram_counter(eq) for eq in expanded_queries]
        q_lex_toks = set(t for t in tokenize_for_fts(query).split() if len(t) >= 2) if not filler_query else set()

        for item in all_items:
            it_vec = _ngram_counter(item.content)
            sim = 0.0 if filler_query else _sparse_cosine(q_vec, it_vec)
            dense_sc = dense_item_scores.get(item.item_id, 0.0)
            if dense_sc > sim:
                sim = dense_sc
            for ev in exp_vecs:
                sim = max(sim, 0.85 * _sparse_cosine(ev, it_vec))
            if set(item.evidence_chunks) & matched_chunk_ids:
                if (
                    not (policy.protect_distressed_affect and current_affect in NEGATIVE_AFFECTS)
                    or item.track in boundary_tracks
                    or item.track in silent_tracks
                ):
                    sim = max(sim, 0.35)
            boundary_dense_sims = (
                {b.item_id: self.store.item_pair_dense_sim(item.item_id, b.item_id) for b in active_boundaries}
                if active_boundaries and item.track not in boundary_tracks
                else None
            )
            decision = evaluate_five_checks(
                item,
                query,
                ts,
                active_boundaries,
                profile=self.profile,
                raw_similarity=sim,
                boundary_dense_sims=boundary_dense_sims,
                boundary_query_sims=boundary_query_sims,
                current_affect=current_affect,
            )
            if q_lex_toks:
                it_lex_toks = set(t for t in tokenize_for_fts(f"{item.subject} {item.content}").split() if len(t) >= 2)
                lex_overlap = len(q_lex_toks & it_lex_toks) / max(1, len(q_lex_toks))
            else:
                lex_overlap = 0.0
            ev_bonus = 0.06 if (set(item.evidence_chunks) & matched_chunk_ids) else 0.0
            heat_bonus = 0.02 * min(1.0, max(0.0, item.heat_score))
            if dense_sc > 0.0:
                rank_core = 0.65 * dense_sc + 0.35 * max(lex_overlap, _sparse_cosine(q_vec, it_vec))
            else:
                rank_core = 0.55 * lex_overlap + 0.45 * sim
            decision.relevance_score = round(max(sim * 0.5, rank_core) + ev_bonus + heat_bonus, 4)
            if decision.disposition == "surface":
                surface.append(decision)
            elif decision.disposition == "silent_grounding":
                silent.append(decision)
            else:
                suppressed.append(decision)

        # Query-scoped Top-K budgeting on Layer 2 semantic items (boundaries NEVER truncated)
        surface.sort(
            key=lambda d: (d.relevance_score, d.item.heat_score, d.item.observed_at.isoformat()),
            reverse=True,
        )
        eff_surface_cap = (
            policy.max_surface_items
            if max_surface_items is None
            else (None if max_surface_items < 0 else max_surface_items)
        )
        if eff_surface_cap is not None and len(surface) > eff_surface_cap:
            surface = surface[:eff_surface_cap]

        if policy.max_silent_notes is not None:
            silent_bounds = [
                d for d in silent
                if d.item.category == "hard_boundary" or d.item.track in boundary_tracks
            ]
            silent_notes = [
                d for d in silent
                if not (d.item.category == "hard_boundary" or d.item.track in boundary_tracks)
            ]
            silent_notes.sort(
                key=lambda d: (d.relevance_score, d.item.heat_score, d.item.observed_at.isoformat()),
                reverse=True,
            )
            silent = silent_bounds + silent_notes[: policy.max_silent_notes]

        # Render compact, high-density, chronologically ordered timeline (Top-K selected by relevance above)
        lines = [f"### 时钟：{ts.strftime('%Y-%m-%d')} | ns={self.namespace} | profile={self.profile.name}"]
        if self.profile.enable_affect_awareness and current_affect != "neutral":
            lines.append(f"### 当前情绪感知：{AFFECT_ZH_LABEL.get(current_affect, current_affect)}（优先承接情绪，不把情绪起伏当事实矛盾）")
        if surface:
            def _chrono_key(d: GateDecision) -> tuple[str, str, int, str]:
                it = d.item
                obs_iso = ensure_tz(it.observed_at).isoformat()
                ev_iso = ensure_tz(it.event_earliest).isoformat() if it.event_earliest is not None else obs_iso
                # Superseded historical states render right before newer active updates on the same timestamp
                status_ord = 0 if it.status == "superseded" else 1
                return (ev_iso, obs_iso, status_ord, it.item_id)

            rendered_surface = sorted(surface, key=_chrono_key)
            lines.append("\n#### 可自然提及的记忆（已通过五重门控，按时间线正序）")
            for d in rendered_surface:
                it = d.item
                obs_date = ensure_tz(it.observed_at).strftime("%Y-%m-%d")
                if it.event_precision in ("season", "month", "year") and it.event_raw:
                    date_anchor = f"{it.event_raw}|obs:{obs_date}"
                elif it.event_earliest is not None and it.event_precision == "day":
                    ev_d = ensure_tz(it.event_earliest).strftime("%Y-%m-%d")
                    date_anchor = ev_d if ev_d == obs_date else f"{ev_d}|obs:{obs_date}"
                else:
                    date_anchor = obs_date
                if it.status == "disputed":
                    tag = " · 存在矛盾·请温和核实"
                elif it.status == "superseded":
                    tag = " · 历史过往"
                else:
                    tag = ""
                ev_brief = f" ({','.join(it.evidence_chunks[:2])})" if it.evidence_chunks else ""
                extra = f" | 核实约束：{d.guidance}" if it.status == "disputed" else ""
                lines.append(f"- [{date_anchor}] ({it.track}/{it.subject}{tag}{ev_brief}) {it.content}{extra}")
        if silent:
            lines.append("\n#### 静默锚定区（严禁点破，仅用于避雷与校准语气）")
            for d in silent:
                it = d.item
                obs_date = ensure_tz(it.observed_at).strftime("%Y-%m-%d")
                lines.append(f"- [{obs_date}] ({it.track}/{it.subject}) {it.content}")
        if raw_excerpts:
            boundary_chunks = {cid for b in active_boundaries for cid in b.evidence_chunks}
            corrected_chunks = {cid for it in all_items if it.status == "corrected" for cid in it.evidence_chunks}
            superseded_chunks = {cid for it in all_items if it.status == "superseded" for cid in it.evidence_chunks}
            active_chunks = {cid for it in all_items if it.status == "active" for cid in it.evidence_chunks}
            safe_excerpts = sorted(
                (
                    ex for ex in raw_excerpts
                    if ex["chunk_id"] not in boundary_chunks
                    and not (ex["chunk_id"] in corrected_chunks and ex["chunk_id"] not in active_chunks)
                ),
                key=lambda ex: (str(ex.get("started_at", "")), str(ex.get("chunk_id", ""))),
            )
            if safe_excerpts:
                lines.append("\n#### 原始对话片段（按时间线正序，防指代与时间锚点丢失）")
                for ex in safe_excerpts:
                    ev_date = str(ex.get("started_at", ""))[:10]
                    role_tag = " [助手历史回复]" if ex.get("role") == "assistant" else ""
                    nb_tag = f" [邻接上下文<-{ex['anchor_chunk_id']}]" if ex.get("is_neighbor") else ""
                    stale_tag = " [历史已更新]" if (ex["chunk_id"] in superseded_chunks and ex["chunk_id"] not in active_chunks) else ""
                    raw_txt = str(ex.get("raw_dialogue") or "")
                    snippet = raw_txt if len(raw_txt) <= 1800 else (raw_txt[:1800] + "...")
                    lines.append(f"- [{ev_date}] ({ex['chunk_id']}{role_tag}{nb_tag}{stale_tag}) {snippet}")

        return RecallPacket(
            namespace=self.namespace,
            profile=self.profile.name,
            now_iso=ts.isoformat(),
            current_affect=current_affect,
            surface_memories=surface,
            silent_grounding=silent,
            suppressed=suppressed,
            raw_excerpts=raw_excerpts,
            active_boundaries=active_boundaries,
            rendered_context="\n".join(lines),
        )

    def forget(self, *, chunk_id: Optional[str] = None, item_id: Optional[str] = None, now: Optional[datetime] = None) -> dict:
        ts = ensure_tz(now or datetime.now(TZ_CN))
        if chunk_id:
            res = self.store.forget_episode_cascade(chunk_id, ts)
            self._last_db_mtime = self._db_mtime()
            return res
        if item_id:
            ok = self.store.forget_item(item_id, ts)
            self._last_db_mtime = self._db_mtime()
            return {"deleted_item": item_id if ok else None}
        raise ValueError("Provide chunk_id or item_id")

    def read_note(self, track: str) -> dict:
        tmap = self.profile.track_map()
        if track not in tmap:
            raise ValueError(f"Unknown track '{track}' for profile '{self.profile.name}'. Valid: {list(tmap.keys())}")
        spec = tmap[track]
        p = self.vault_dir / spec.filename
        if not p.is_file():
            self.store.sync_markdown_vault()
        return {"track": track, "file": spec.filename, "content": p.read_text(encoding="utf-8") if p.is_file() else ""}

    def write_note(self, track: str, content: str) -> dict:
        tmap = self.profile.track_map()
        if track not in tmap:
            raise ValueError(f"Unknown track '{track}' for profile '{self.profile.name}'. Valid: {list(tmap.keys())}")
        spec = tmap[track]
        target = self.vault_dir / spec.filename
        tmp = self.vault_dir / f".{spec.filename}.tmp"
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, target)
        return {"track": track, "saved": spec.filename, "bytes": len(content.encode("utf-8"))}

    def read_all_notes(self) -> dict[str, dict]:
        return {spec.key: self.read_note(spec.key) for spec in self.profile.tracks}

    def export_jsonl(self) -> str:
        self.sync_external_writes()
        return self.store.export_jsonl()

    def import_jsonl(self, payload: str) -> dict:
        res = self.store.import_jsonl(payload)
        self._last_db_mtime = self._db_mtime()
        return res

    def reindex_embeddings(self) -> dict:
        if not self.embedding_client or not self.embedding_client.is_active():
            raise ValueError("Embedding client is not configured or disabled.")
        res = self.store.reindex_embeddings(
            self.embedding_client.embed_batch, embedding_sig=self.embedding_client.signature()
        )
        self._last_db_mtime = self._db_mtime()
        return res

    def status(self, *, now: Optional[datetime] = None) -> dict:
        self.sync_external_writes()
        ts = ensure_tz(now or datetime.now(TZ_CN))
        items = self.store.list_items()
        episodes = self.store.list_episodes(limit=None)
        db_p = self.store.db_path
        db_mb = round(db_p.stat().st_size / (1024 * 1024), 3) if db_p.is_file() else 0.0
        btracks = self.profile.boundary_tracks()
        return {
            "namespace": self.namespace,
            "profile": self.profile.name,
            "tracks": [{"key": t.key, "file": t.filename, "silent_only": t.silent_only, "is_boundary": t.is_boundary} for t in self.profile.tracks],
            "vault_dir": str(self.vault_dir),
            "now_iso": ts.isoformat(),
            "sqlite_db_mb": db_mb,
            "episodes_total": len(episodes),
            "episodes_user": sum(1 for e in episodes if e.role == "user"),
            "episodes_assistant": sum(1 for e in episodes if e.role == "assistant"),
            "unconsolidated_user": sum(1 for e in episodes if e.role == "user" and not e.consolidated),
            "active_items": sum(1 for it in items if it.status == "active"),
            "disputed_items": sum(1 for it in items if it.status == "disputed"),
            "archived_items": sum(1 for it in items if it.status in ("archived", "superseded", "corrected")),
            "boundaries": sum(1 for it in items if it.status == "active" and (it.category == "hard_boundary" or it.track in btracks)),
            "embedding": self.store.embedding_stats(),
        }


class MemoryHub:
    """Thread-safe multi-namespace memory manager with shared provider/embedding configuration."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        default_profile: str | MemoryProfile = "general",
        llm_config: Optional[LLMConfig] = None,
        embedding_config: Optional[EmbeddingConfig] = None,
        llm_client: Optional[LLMClient] = None,
        embedding_client: Optional[EmbeddingClient] = None,
    ):
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.namespaces_dir = self.root_dir / "namespaces"
        self.namespaces_dir.mkdir(parents=True, exist_ok=True)
        self.providers_path = self.root_dir / ".providers.json"
        self.default_profile = resolve_profile(default_profile)
        self.lock = threading.RLock()

        self.llm_client = llm_client or LLMClient(llm_config or LLMConfig.from_env(self.providers_path))
        self.embedding_client = embedding_client or EmbeddingClient(
            embedding_config or EmbeddingConfig.from_env(self.providers_path)
        )
        self._spaces: dict[str, MemoryComponent] = {}

    def close(self) -> None:
        with self.lock:
            for sp in self._spaces.values():
                sp.close()
            self._spaces.clear()

    def _read_saved_profile(self, ns_dir: Path) -> Optional[str]:
        mp = ns_dir / ".space_meta.json"
        if mp.is_file():
            try:
                return str(json.loads(mp.read_text(encoding="utf-8")).get("profile") or "")
            except Exception:
                return None
        return None

    def space(self, namespace: str = "default", *, profile: Optional[str | MemoryProfile] = None) -> MemoryComponent:
        ns = sanitize_namespace(namespace)
        with self.lock:
            if ns in self._spaces:
                sp = self._spaces[ns]
                if profile is not None:
                    resolved = resolve_profile(profile)
                    if resolved.name != sp.profile.name:
                        sp.set_profile(resolved)
                return sp

            ns_dir = self.namespaces_dir / ns
            if profile is not None:
                eff_profile = resolve_profile(profile)
            else:
                saved = self._read_saved_profile(ns_dir)
                eff_profile = resolve_profile(saved) if (saved and saved in PROFILES) else self.default_profile

            sp = MemoryComponent(
                ns_dir,
                namespace=ns,
                profile=eff_profile,
                llm_client=self.llm_client,
                embedding_client=self.embedding_client,
            )
            self._spaces[ns] = sp
            return sp

    def list_namespaces(self) -> list[dict]:
        with self.lock:
            found: dict[str, dict] = {}
            for child in sorted(self.namespaces_dir.iterdir()):
                if not child.is_dir():
                    continue
                ns = child.name
                saved = self._read_saved_profile(child) or self.default_profile.name
                found[ns] = {"namespace": ns, "profile": saved, "path": str(child)}
            if "default" not in found:
                sp = self.space("default")
                found["default"] = {"namespace": "default", "profile": sp.profile.name, "path": str(sp.vault_dir)}
            return list(found.values())

    def delete_namespace(self, namespace: str) -> bool:
        ns = sanitize_namespace(namespace)
        with self.lock:
            sp = self._spaces.pop(ns, None)
            if sp is not None:
                sp.close()
            ns_dir = self.namespaces_dir / ns
            if ns_dir.is_dir():
                shutil.rmtree(ns_dir)
                return True
            return False

    def update_providers(self, *, llm_payload: Optional[dict] = None, embedding_payload: Optional[dict] = None) -> dict:
        with self.lock:
            if llm_payload:
                c = self.llm_client.config
                if llm_payload.get("mode") in ("auto", "openai", "offline"):
                    c.mode = llm_payload["mode"]
                if isinstance(llm_payload.get("base_url"), str) and llm_payload["base_url"].strip():
                    c.base_url = llm_payload["base_url"].strip()
                if isinstance(llm_payload.get("model"), str) and llm_payload["model"].strip():
                    c.model = llm_payload["model"].strip()
                if isinstance(llm_payload.get("api_key"), str) and llm_payload["api_key"].strip():
                    c.api_key = llm_payload["api_key"].strip()
                if llm_payload.get("clear_api_key"):
                    c.api_key = ""
            if embedding_payload:
                e = self.embedding_client.config
                if "enabled" in embedding_payload:
                    e.enabled = bool(embedding_payload["enabled"])
                if isinstance(embedding_payload.get("base_url"), str) and embedding_payload["base_url"].strip():
                    e.base_url = embedding_payload["base_url"].strip()
                if isinstance(embedding_payload.get("model"), str) and embedding_payload["model"].strip():
                    e.model = embedding_payload["model"].strip()
                if embedding_payload.get("dimensions"):
                    e.dimensions = int(embedding_payload["dimensions"])
                if isinstance(embedding_payload.get("api_key"), str) and embedding_payload["api_key"].strip():
                    e.api_key = embedding_payload["api_key"].strip()
                if embedding_payload.get("clear_api_key"):
                    e.api_key = ""
                self.embedding_client.clear_cache()

            save_providers_config(self.providers_path, self.llm_client.config, self.embedding_client.config)
            for sp in self._spaces.values():
                sp.refresh_providers(self.llm_client, self.embedding_client)
            return self.providers_status()

    def providers_status(self) -> dict:
        return {
            "llm": {
                "config": self.llm_client.config.public_dict(),
                "health": self.llm_client.health(),
            },
            "embedding": {
                "config": self.embedding_client.config.public_dict(),
            },
            "available_profiles": {
                k: {"name": v.name, "description": v.description, "tracks": list(v.track_keys())}
                for k, v in PROFILES.items()
            },
        }


def serialize_recall(pkt: RecallPacket) -> dict:
    return {
        "namespace": pkt.namespace,
        "profile": pkt.profile,
        "now_iso": pkt.now_iso,
        "current_affect": pkt.current_affect,
        "rendered_context": pkt.rendered_context,
        "surface": [
            {
                "item_id": d.item.item_id,
                "track": d.item.track,
                "category": d.item.category,
                "subject": d.item.subject,
                "status": d.item.status,
                "content": d.item.content,
                "relative_time": d.relative_time_label,
                "guidance": d.guidance,
                "evidence_chunks": d.item.evidence_chunks,
                "checks": [
                    {"name": c.name, "passed": c.passed, "severity": c.severity, "reason": c.reason}
                    for c in d.checks
                ],
            }
            for d in pkt.surface_memories
        ],
        "silent_grounding": [
            {
                "item_id": d.item.item_id,
                "track": d.item.track,
                "category": d.item.category,
                "subject": d.item.subject,
                "content": d.item.content,
                "relative_time": d.relative_time_label,
                "guidance": d.guidance,
                "checks": [
                    {"name": c.name, "passed": c.passed, "severity": c.severity, "reason": c.reason}
                    for c in d.checks
                ],
            }
            for d in pkt.silent_grounding
        ],
        "suppressed": [
            {
                "item_id": d.item.item_id,
                "track": d.item.track,
                "status": d.item.status,
                "content": d.item.content,
                "guidance": d.guidance,
                "checks": [
                    {"name": c.name, "passed": c.passed, "severity": c.severity, "reason": c.reason}
                    for c in d.checks
                ],
            }
            for d in pkt.suppressed
        ],
        "raw_excerpts": pkt.raw_excerpts,
    }
