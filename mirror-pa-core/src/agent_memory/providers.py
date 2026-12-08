"""Provider-agnostic LLM & Embedding adapters (zero third-party dependencies).

Supports:
- Any OpenAI-compatible Chat Completions endpoint (OpenAI, OpenCode Zen, DeepSeek, Ollama, vLLM, etc.)
- Alibaba DashScope Native Embeddings (`https://dashscope.aliyuncs.com/api/v1` + `text-embedding-v4`)
- Any OpenAI-compatible Embeddings endpoint (`/v1/embeddings`)
- Custom Python callables for embedded SDK usage
- Zero-key offline fallback mode
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Literal, Optional

from .models import Episode, MemoryItem, RecallPacket
from .profiles import MemoryProfile
from .temporal import ensure_tz, parse_fuzzy_time

TextType = Literal["document", "query"]
LLMMode = Literal["auto", "openai", "offline"]
LLMCallable = Callable[[str, str, list[dict]], str]


@dataclass
class LLMConfig:
    mode: LLMMode = "auto"
    base_url: str = "https://opencode.ai/zen/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    temperature: float = 0.5
    timeout_seconds: int = 45

    @classmethod
    def from_env(cls, config_path: Optional[Path] = None) -> "LLMConfig":
        data: dict = {}
        if config_path and config_path.is_file():
            try:
                raw = json.loads(config_path.read_text(encoding="utf-8"))
                data = raw.get("llm") if isinstance(raw.get("llm"), dict) else raw
            except Exception:
                data = {}
        env_key = os.environ.get("MEMORY_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENCODE_API_KEY") or ""
        return cls(
            mode=(os.environ.get("MEMORY_LLM_MODE") or data.get("mode") or "auto"),  # type: ignore[arg-type]
            base_url=os.environ.get("MEMORY_LLM_BASE_URL") or data.get("base_url") or "https://opencode.ai/zen/v1",
            api_key=env_key or data.get("api_key") or "",
            model=os.environ.get("MEMORY_LLM_MODEL") or data.get("model") or "gpt-4o-mini",
            temperature=float(data.get("temperature", 0.5)),
            timeout_seconds=int(os.environ.get("MEMORY_LLM_TIMEOUT") or data.get("timeout_seconds") or 45),
        )

    def public_dict(self) -> dict:
        d = asdict(self)
        raw_key = d.pop("api_key", "")
        d["has_api_key"] = bool(raw_key.strip())
        d["api_key_preview"] = (raw_key[:4] + "…" + raw_key[-4:]) if len(raw_key) >= 10 else ("已配置" if raw_key else "")
        d["active"] = (self.mode == "openai" and bool(raw_key.strip())) or (self.mode == "auto" and bool(raw_key.strip()))
        return d


@dataclass
class EmbeddingConfig:
    enabled: bool = True
    base_url: str = "https://dashscope.aliyuncs.com/api/v1"
    api_key: str = ""
    model: str = "text-embedding-v4"
    dimensions: int = 1024
    timeout_seconds: int = 30

    @classmethod
    def from_env(cls, config_path: Optional[Path] = None) -> "EmbeddingConfig":
        data: dict = {}
        if config_path and config_path.is_file():
            try:
                raw = json.loads(config_path.read_text(encoding="utf-8"))
                data = raw.get("embedding") if isinstance(raw.get("embedding"), dict) else raw
            except Exception:
                data = {}
        env_key = os.environ.get("MEMORY_EMBEDDING_API_KEY") or os.environ.get("DASHSCOPE_API_KEY") or ""
        return cls(
            enabled=bool(data.get("enabled", True)),
            base_url=os.environ.get("MEMORY_EMBEDDING_BASE_URL") or data.get("base_url") or "https://dashscope.aliyuncs.com/api/v1",
            api_key=env_key or data.get("api_key") or "",
            model=os.environ.get("MEMORY_EMBEDDING_MODEL") or data.get("model") or "text-embedding-v4",
            dimensions=int(os.environ.get("MEMORY_EMBEDDING_DIMENSIONS") or data.get("dimensions") or 1024),
            timeout_seconds=int(data.get("timeout_seconds") or 30),
        )

    def is_dashscope_native(self) -> bool:
        url = self.base_url.rstrip("/").lower()
        return ("dashscope" in url and "compatible-mode" not in url) or "/services/embeddings" in url

    def public_dict(self) -> dict:
        d = asdict(self)
        raw_key = d.pop("api_key", "")
        d["has_api_key"] = bool(raw_key.strip())
        d["api_key_preview"] = (raw_key[:4] + "…" + raw_key[-4:]) if len(raw_key) >= 10 else ("已配置" if raw_key else "")
        d["protocol"] = "dashscope-native" if self.is_dashscope_native() else "openai-compatible"
        d["active"] = bool(self.enabled and raw_key.strip())
        return d


def save_providers_config(path: Path, llm: LLMConfig, embedding: EmbeddingConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"llm": asdict(llm), "embedding": asdict(embedding)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, path)


class EmbeddingClient:
    """Cached, batched, protocol-auto-detecting dense embedding client."""

    def __init__(
        self,
        config: Optional[EmbeddingConfig] = None,
        *,
        custom_embedder: Optional[Callable[[list[str], TextType], list[list[float]]]] = None,
        cache_size: int = 512,
    ):
        self.config = config or EmbeddingConfig.from_env()
        self.custom_embedder = custom_embedder
        self._cache_size = cache_size
        self._cache: OrderedDict[tuple[str, str, int, str], list[float]] = OrderedDict()

    def is_active(self) -> bool:
        if self.custom_embedder is not None:
            return True
        return bool(self.config.enabled and self.config.api_key.strip())

    def signature(self) -> str:
        if self.custom_embedder is not None:
            return f"custom:{self.config.dimensions}"
        return f"{self.config.model}:{self.config.dimensions}"

    def clear_cache(self) -> None:
        self._cache.clear()

    def embed_one(self, text: str, *, text_type: TextType = "document") -> list[float]:
        vecs = self.embed_batch([text], text_type=text_type)
        return vecs[0] if vecs else []

    def embed_batch(self, texts: list[str], *, text_type: TextType = "document") -> list[list[float]]:
        if not texts:
            return []
        if not self.is_active():
            raise RuntimeError("Embedding provider is not configured or disabled.")
        if self.custom_embedder is not None:
            return self.custom_embedder(texts, text_type)

        results: list[Optional[list[float]]] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, raw in enumerate(texts):
            clean = raw.strip() or " "
            key = (self.config.model, text_type, self.config.dimensions, clean)
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(clean)

        batch_limit = 10 if self.config.is_dashscope_native() else 32
        for start in range(0, len(missing_texts), batch_limit):
            chunk_texts = missing_texts[start : start + batch_limit]
            chunk_idxs = missing_indices[start : start + batch_limit]
            vecs = (
                self._call_dashscope_native(chunk_texts, text_type=text_type)
                if self.config.is_dashscope_native()
                else self._call_openai_compat(chunk_texts)
            )
            for idx_pos, vec in zip(chunk_idxs, vecs):
                clean = texts[idx_pos].strip() or " "
                key = (self.config.model, text_type, self.config.dimensions, clean)
                self._cache[key] = vec
                self._cache.move_to_end(key)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
                results[idx_pos] = vec
        return [v or [] for v in results]

    def make_embedder(self):
        if not self.is_active():
            return None

        def _embed(text: str, text_type: TextType = "document") -> list[float]:
            return self.embed_one(text, text_type=text_type)

        return _embed

    def test_connection(self) -> dict:
        if not self.is_active():
            return {"ok": False, "error": "Embedding API Key 未配置或已禁用。"}
        t0 = time.monotonic()
        try:
            vec = self.embed_one("agent-memory-core connectivity check", text_type="query")
            return {
                "ok": True,
                "model": self.config.model,
                "protocol": "custom" if self.custom_embedder else ("dashscope-native" if self.config.is_dashscope_native() else "openai-compatible"),
                "dimensions": len(vec),
                "latency_ms": int((time.monotonic() - t0) * 1000),
            }
        except Exception as exc:
            return {"ok": False, "model": self.config.model, "error": str(exc)}

    def _call_dashscope_native(self, texts: list[str], *, text_type: TextType) -> list[list[float]]:
        base = self.config.base_url.rstrip("/")
        url = base if "/services/embeddings" in base else (base + "/services/embeddings/text-embedding/text-embedding")
        body = {
            "model": self.config.model,
            "input": {"texts": texts},
            "parameters": {"text_type": text_type, "dimension": self.config.dimensions},
        }
        data = self._post_json(url, body)
        embs = ((data.get("output") or {}).get("embeddings")) or []
        if len(embs) != len(texts):
            raise RuntimeError(f"DashScope returned {len(embs)} vectors for {len(texts)} inputs")
        ordered = sorted(embs, key=lambda x: int(x.get("text_index", 0)))
        return [[float(v) for v in row["embedding"]] for row in ordered]

    def _call_openai_compat(self, texts: list[str]) -> list[list[float]]:
        base = self.config.base_url.rstrip("/")
        url = base if base.endswith("/embeddings") else (base + "/embeddings")
        body = {"model": self.config.model, "input": texts, "dimensions": self.config.dimensions}
        data = self._post_json(url, body)
        rows = data.get("data") or []
        if len(rows) != len(texts):
            raise RuntimeError(f"Embeddings endpoint returned {len(rows)} vectors for {len(texts)} inputs")
        ordered = sorted(rows, key=lambda x: int(x.get("index", 0)))
        return [[float(v) for v in row["embedding"]] for row in ordered]

    def _post_json(self, url: str, body: dict) -> dict:
        req = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key.strip()}",
                "User-Agent": "agent-memory-core/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Embedding HTTP {e.code}: {e.read().decode('utf-8', errors='ignore')[:300]}") from e


QUERY_EXPANSION_PROMPT = """你是通用记忆系统的「多视角语义查询改写器」。
输入只有用户的当前查询（你看不到记忆库内容）。请把这句话拆解成 3–4 组简短的语义检索关键词（覆盖同义词、上位概念与关联场景），支持中英双语。
仅返回合法 JSON：{"queries": ["关键词组1", "关键词组2", "关键词组3"]}
"""


def build_consolidation_prompt(profile: MemoryProfile) -> str:
    tracks_str = "|".join(profile.track_keys())
    affect_rule = (
        "   - **情绪与感受层**：严禁把情绪波动标为 disputed 或 correction！同一主题情绪起伏设 track=\""
        f"{profile.process_track}\"、category=\"transient_mood\"、conflict_action=\"affect_shift\"；反复同向负面情绪设 conflict_action=\"confirm\" 折叠轨迹。\n"
        if profile.enable_affect_awareness
        else ""
    )
    return (
        f"你是通用记忆组件（profile={profile.name}）的「离线睡眠巩固引擎」。\n"
        f"领域指引：{profile.consolidation_domain_hint}\n\n"
        "严格规则：\n"
        "1. 若新输入仅是纯寒暄/语气词（如“哈哈哈”“okk”“嗨”“thanks”），返回 {\"items\": []}。\n"
        "2. 严禁编造输入中未出现的事实或精确日期；模糊时间保留原始表达。\n"
        "3. 保留提到的关键人物/协作者/实体，不要丢弃。\n"
        "4. 【冲突与演进对齐】先对照 active_memories（含 item_id 与 topic_key）：\n"
        "   - 任意事实、偏好、数值、金额、进度或计划更新 → conflict_action=\"evolution\"，在 target_item_ids 填入旧 item_id。\n"
        "   - 用户显式更正口误（如“说错了/纠正/actually I meant”）→ conflict_action=\"correction\"，填入旧 item_id。\n"
        "   - 同一时间线无过渡的客观事实硬矛盾（如同时声称过敏又爱吃）→ conflict_action=\"disputed\"，填入旧 item_id。\n"
        "   - 重复确认已有记忆 → conflict_action=\"confirm\"，填入旧 item_id 折叠证据。\n"
        f"{affect_rule}"
        "仅返回合法 JSON 对象：\n"
        "{\n"
        "  \"items\": [\n"
        "    {\n"
        f"      \"track\": \"{tracks_str}\",\n"
        "      \"category\": \"transient_mood|short_loop|preference|core_identity|hard_boundary\",\n"
        "      \"subject\": \"user 或 person:xxx / project:xxx\",\n"
        "      \"content\": \"简洁清晰的描述\",\n"
        "      \"event_raw\": \"原始时间表达或 null\",\n"
        "      \"horizon\": \"past_closed|open_loop|upcoming|recurring\",\n"
        "      \"topic_key\": \"优先复用已有 topic_key 或规范键名\",\n"
        "      \"conflict_action\": \"none|correction|evolution|disputed|confirm|affect_shift\",\n"
        "      \"target_item_ids\": [\"受影响的已有 item_id，无则空数组\"]\n"
        "    }\n"
        "  ]\n"
        "}\n"
    )


class LLMClient:
    """Provider-agnostic OpenAI-compatible LLM transport with graceful offline fallback."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        *,
        custom_callable: Optional[LLMCallable] = None,
    ):
        self.config = config or LLMConfig.from_env()
        self.custom_callable = custom_callable

    def resolved_mode(self) -> Literal["custom", "openai", "offline"]:
        if self.custom_callable is not None:
            return "custom"
        if self.config.mode == "offline":
            return "offline"
        if self.config.api_key.strip():
            return "openai"
        return "offline"

    def health(self) -> dict:
        eff = self.resolved_mode()
        return {
            "configured_mode": self.config.mode,
            "effective_mode": eff,
            "ready": True if eff in ("custom", "offline") else bool(self.config.api_key.strip()),
            "base_url": self.config.base_url,
            "model": self.config.model if eff != "offline" else "offline-rule-engine",
            "has_api_key": bool(self.config.api_key.strip()),
        }

    def generate(self, system_prompt: str, user_prompt: str, history: Optional[list[dict]] = None) -> dict:
        mode = self.resolved_mode()
        if mode == "custom" and self.custom_callable is not None:
            text = self.custom_callable(system_prompt, user_prompt, history or [])
            return {"text": text, "transport": "custom", "model": self.config.model}
        if mode == "openai":
            text = self._call_openai(system_prompt, user_prompt, history or [])
            return {"text": text, "transport": "openai-compat", "model": self.config.model}
        return {"text": "", "transport": "offline", "model": "offline-rule-engine"}

    def test_connection(self) -> dict:
        mode = self.resolved_mode()
        if mode == "offline":
            return {"ok": True, "mode": "offline", "reply": "本地离线模式就绪（无需 API Key）。"}
        t0 = time.monotonic()
        try:
            res = self.generate("Connectivity test.", "Reply with OK only.")
            return {
                "ok": True,
                "mode": res["transport"],
                "model": res["model"],
                "reply": res["text"][:100],
                "latency_ms": int((time.monotonic() - t0) * 1000),
            }
        except Exception as exc:
            return {"ok": False, "mode": mode, "error": str(exc)}

    @staticmethod
    def partition_session_history(
        history: list[dict],
        now: datetime,
        *,
        session_gap_hours: float = 6.0,
    ) -> tuple[list[dict], str]:
        now = ensure_tz(now)
        valid = [t for t in history if t.get("role") in ("user", "assistant") and t.get("content")]
        if not valid:
            return [], "### 会话连续性\n全新会话开场。"

        def _pts(turn: dict) -> Optional[datetime]:
            raw = turn.get("timestamp")
            if not raw:
                return None
            try:
                return ensure_tz(datetime.fromisoformat(str(raw)))
            except Exception:
                return None

        last_ts = _pts(valid[-1])
        if last_ts is None:
            return valid[-8:], "### 会话连续性\n正在连续对话中。"

        gap_sec = (now - last_ts).total_seconds()
        gap_hours = gap_sec / 3600.0
        if gap_hours >= session_gap_hours:
            gap_days = (now.date() - last_ts.date()).days
            cross_year = "（期间跨了年）" if now.year > last_ts.year else ""
            span = f"{gap_days} 天{cross_year}" if gap_days >= 1 else f"约 {int(round(gap_hours))} 小时"
            return [], (
                f"### 会话连续性（全新会话开场）\n"
                f"距离上次交互（{last_ts.strftime('%Y-%m-%d %H:%M')}）已过去 **{span}**，严禁把旧会话说成“刚才”。"
            )

        active: list[dict] = []
        cursor = now
        for turn in reversed(valid[-12:]):
            t_ts = _pts(turn)
            if t_ts is not None:
                if (cursor - t_ts).total_seconds() / 3600.0 >= session_gap_hours:
                    break
                if t_ts > now + timedelta(minutes=2):
                    continue
                cursor = t_ts
            active.append(turn)
        active.reverse()
        return active[-8:], "### 会话连续性\n同一活跃会话内连续对话中。"

    def reply_with_memory(
        self,
        user_message: str,
        recall: RecallPacket,
        profile: MemoryProfile,
        history: Optional[list[dict]] = None,
        *,
        now: Optional[datetime] = None,
    ) -> dict:
        cur_now = ensure_tz(now or datetime.fromisoformat(recall.now_iso))
        active_hist, continuity = self.partition_session_history(history or [], cur_now)
        sys_prompt = (
            f"{profile.reply_persona_hint}\n"
            "请严格遵守记忆组件返回的门控分区指令：\n"
            "1. 【可自然提及的记忆】：顺势使用，遵守模糊时间粒度；遇 [存在矛盾·请温和核实] 主动温和确认。\n"
            "2. 【静默锚定区】：严禁直接提及、影射或试探，仅静默避雷与校准语气。\n"
            "3. 【原始对话片段】：核对精确日期与助手历史产出。\n\n"
            f"{continuity}\n\n{recall.rendered_context}"
        )
        mode = self.resolved_mode()
        if mode != "offline":
            try:
                res = self.generate(sys_prompt, user_message, history=active_hist)
                if res["text"].strip():
                    return res
                raise RuntimeError("LLM returned empty content")
            except Exception as exc:
                return {
                    "text": self._offline_reply(recall),
                    "transport": f"offline-fallback ({mode} error)",
                    "model": "offline-rule-engine",
                    "warning": str(exc),
                }
        return {"text": self._offline_reply(recall), "transport": "offline", "model": "offline-rule-engine"}

    @staticmethod
    def _offline_reply(recall: RecallPacket) -> str:
        if recall.surface_memories:
            top = recall.surface_memories[0]
            return f"（离线预览回复）已召回 {len(recall.surface_memories)} 条记忆（首条：{top.item.content[:48]} · {top.relative_time_label}），静默避雷 {len(recall.silent_grounding)} 条。"
        return f"（离线预览回复）消息已记录。本轮静默锚定 {len(recall.silent_grounding)} 条，抑制 {len(recall.suppressed)} 条。"

    def make_llm_consolidator(self, profile: MemoryProfile):
        from .consolidation import rule_based_consolidate_episode

        sys_prompt = build_consolidation_prompt(profile)
        valid_tracks = set(profile.track_keys())
        boundary_tracks = profile.boundary_tracks()
        silent_tracks = profile.silent_tracks()

        def _consolidate(ep: Episode, existing: list[MemoryItem]) -> list[MemoryItem]:
            if self.resolved_mode() == "offline":
                return rule_based_consolidate_episode(ep, existing, profile)
            obs = ensure_tz(ep.ended_at)
            existing_brief = [
                {"item_id": it.item_id, "track": it.track, "topic_key": it.topic_key, "content": it.content}
                for it in existing if it.status == "active"
            ][:18]
            user_prompt = json.dumps(
                {
                    "now_iso": obs.isoformat(),
                    "timezone": ep.timezone,
                    "new_episode": ep.raw_dialogue,
                    "active_memories": existing_brief,
                },
                ensure_ascii=False,
            )
            try:
                out = self.chat_completion(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                    temperature=0.1,
                )
                m = re.search(r"\{.*\}", out, flags=re.S)
                if not m:
                    return rule_based_consolidate_episode(ep, existing, profile)
                parsed = json.loads(m.group(0))
                rows = parsed.get("items")
                if not isinstance(rows, list):
                    return rule_based_consolidate_episode(ep, existing, profile)
                if not rows:
                    return []

                results: list[MemoryItem] = []
                by_id = {it.item_id: it for it in existing}
                for idx, row in enumerate(rows[:6]):
                    track = str(row.get("track") or profile.default_track)
                    if track not in valid_tracks:
                        track = profile.default_track
                    cat = str(row.get("category") or "preference")
                    if cat not in profile.half_life_days:
                        cat = "preference"
                    if track in boundary_tracks or cat == "hard_boundary":
                        track = profile.boundary_track
                        cat = "hard_boundary"

                    row_subject = str(row.get("subject") or "user").strip() or "user"
                    content = str(row.get("content") or ep.raw_dialogue).strip()
                    ev_raw = row.get("event_raw")
                    fuzzy = parse_fuzzy_time(str(ev_raw or ep.raw_dialogue), obs)
                    topic_key = row.get("topic_key")
                    conflict_action = str(row.get("conflict_action") or "none")
                    raw_targets = row.get("target_item_ids") or []
                    target_ids = [str(x) for x in raw_targets if isinstance(x, str)] if isinstance(raw_targets, list) else []

                    if (track in silent_tracks or cat == "transient_mood") and conflict_action == "disputed":
                        conflict_action = "affect_shift"
                        track = profile.process_track

                    if conflict_action == "affect_shift":
                        targets = [
                            by_id[tid] for tid in target_ids
                            if tid in by_id and by_id[tid].status == "active" and (by_id[tid].metadata or {}) == (ep.metadata or {})
                        ]
                        if not targets and topic_key:
                            targets = [
                                old for old in existing
                                if old.status == "active"
                                and old.track == profile.process_track
                                and old.subject == row_subject
                                and (old.metadata or {}) == (ep.metadata or {})
                                and old.topic_key == topic_key
                            ]
                        if targets:
                            old = targets[0]
                            if ep.chunk_id not in old.evidence_chunks:
                                old.evidence_chunks.append(ep.chunk_id)
                            old.content = f"{old.content} | 情绪变化弧线（{obs.strftime('%m-%d')}）：{content}"
                            old.last_confirmed_at = obs
                            old.heat_score = 1.0
                            old.half_life_days = max(old.half_life_days or 5.0, 14.0)
                            old.revision += 1
                            results.append(old)
                            continue
                        track = profile.process_track
                        cat = "transient_mood"

                    if conflict_action == "confirm":
                        targets = [
                            by_id[tid] for tid in target_ids
                            if tid in by_id and by_id[tid].status == "active" and (by_id[tid].metadata or {}) == (ep.metadata or {})
                        ]
                        if not targets and topic_key:
                            targets = [
                                old for old in existing
                                if old.status == "active"
                                and old.subject == row_subject
                                and (old.metadata or {}) == (ep.metadata or {})
                                and old.topic_key == topic_key
                            ]
                        if targets:
                            old = targets[0]
                            if ep.chunk_id not in old.evidence_chunks:
                                old.evidence_chunks.append(ep.chunk_id)
                            old.last_confirmed_at = obs
                            old.heat_score = 1.0
                            if old.category == "transient_mood" and len(old.evidence_chunks) >= 2:
                                old.half_life_days = max(old.half_life_days or 5.0, 18.0)
                            old.revision += 1
                            results.append(old)
                            continue

                    if conflict_action in ("correction", "evolution", "disputed"):
                        affected: dict[str, MemoryItem] = {}
                        for tid in target_ids:
                            if tid in by_id and by_id[tid].status == "active" and (by_id[tid].metadata or {}) == (ep.metadata or {}):
                                affected[tid] = by_id[tid]
                        if topic_key:
                            for old in existing:
                                if (
                                    old.status == "active"
                                    and old.subject == row_subject
                                    and (old.metadata or {}) == (ep.metadata or {})
                                    and old.topic_key == topic_key
                                ):
                                    affected[old.item_id] = old
                        for old in affected.values():
                            if conflict_action == "correction":
                                old.status = "corrected"
                                old.valid_to = obs
                            elif conflict_action == "evolution":
                                old.status = "superseded"
                                old.valid_to = fuzzy.earliest if (fuzzy and fuzzy.earliest) else obs
                            else:
                                old.status = "disputed"
                            old.revision += 1
                            results.append(old)

                    iid = f"llm_{hashlib.sha256(f'{ep.chunk_id}:{idx}:{content}'.encode()).hexdigest()[:12]}"
                    results.append(
                        MemoryItem(
                            item_id=iid,
                            track=track,
                            category=cat,  # type: ignore[arg-type]
                            subject=row_subject,
                            content=content,
                            observed_at=obs,
                            event_raw=ev_raw or (fuzzy.raw_expression if fuzzy else None),
                            event_earliest=fuzzy.earliest if fuzzy else None,
                            event_latest=fuzzy.latest if fuzzy else None,
                            event_precision=fuzzy.precision if fuzzy else "unknown",
                            valid_from=fuzzy.earliest if (fuzzy and fuzzy.earliest) else obs,
                            horizon=row.get("horizon") if row.get("horizon") in ("past_closed", "open_loop", "upcoming", "recurring") else (fuzzy.horizon_hint if fuzzy else "past_closed"),
                            follow_up_start=fuzzy.follow_up_start if fuzzy else None,
                            sunset_at=fuzzy.sunset_at if fuzzy else None,
                            recurrence=fuzzy.recurrence if fuzzy else None,
                            status="disputed" if conflict_action == "disputed" else "active",
                            half_life_days=profile.half_life_days.get(cat, 60.0),
                            heat_score=1.0,
                            last_confirmed_at=obs,
                            evidence_chunks=[ep.chunk_id],
                            topic_key=topic_key,
                            metadata=dict(ep.metadata),
                        )
                    )
                return results
            except Exception:
                return rule_based_consolidate_episode(ep, existing, profile)

        _consolidate.is_online = lambda: self.resolved_mode() != "offline"  # type: ignore[attr-defined]
        return _consolidate

    def make_query_expander(self):
        def _expand(query: str) -> list[str]:
            if self.resolved_mode() == "offline":
                return []
            try:
                out = self.generate(QUERY_EXPANSION_PROMPT, query)["text"]
                m = re.search(r"\{.*\}", out, flags=re.S)
                if not m:
                    return []
                qs = json.loads(m.group(0)).get("queries")
                if not isinstance(qs, list):
                    return []
                return [str(q).strip() for q in qs if str(q).strip()][:4]
            except Exception:
                return []

        return _expand

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """Standard OpenAI-compatible chat completion helper (also supports custom_callable)."""
        if self.custom_callable is not None:
            sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
            non_sys = [m for m in messages if m.get("role") != "system" and m.get("content")]
            user_prompt = non_sys[-1]["content"] if non_sys else ""
            history = non_sys[:-1]
            return self.custom_callable("\n".join(sys_parts), user_prompt, history)

        if not self.config.api_key.strip():
            raise RuntimeError("LLM API Key is not configured.")
        base = self.config.base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else (base + "/chat/completions")
        body_dict: dict = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else float(temperature),
        }
        if max_tokens is not None:
            body_dict["max_tokens"] = int(max_tokens)
        payload = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")

        last_err: Optional[Exception] = None
        for attempt in range(2):
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.config.api_key.strip()}",
                    "User-Agent": "agent-memory-core/0.1",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices") or []
                if not choices:
                    last_err = RuntimeError(f"Empty choices: {body}")
                    continue
                text = str(((choices[0].get("message") or {}).get("content")) or "").strip()
                if text:
                    return text
                last_err = RuntimeError("Empty content returned by LLM")
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="ignore")[:300]
                last_err = RuntimeError(f"LLM HTTP {e.code}: {err_body}")
                if e.code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(1.5)
                    continue
                break
            except Exception as exc:
                last_err = exc
        raise last_err or RuntimeError("LLM call failed")

    def _call_openai(self, system_prompt: str, user_prompt: str, history: list[dict]) -> str:
        messages = [{"role": "system", "content": system_prompt}]
        for turn in history[-8:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": user_prompt})
        return self.chat_completion(messages)
