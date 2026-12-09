"""SQLite WAL + FTS5 + Compact Binary float32 BLOB + Dynamic Markdown + JSONL Portable Store."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from array import array
from collections import Counter
from datetime import datetime
from operator import mul
from pathlib import Path
from typing import Any, Callable, Optional

from .models import Episode, MemoryItem
from .profiles import GENERAL_PROFILE, MemoryProfile
from .temporal import ensure_tz

Embedder = Callable[..., list[float]]


def _dt_to_iso(dt: Optional[datetime]) -> Optional[str]:
    return ensure_tz(dt).isoformat() if dt else None


def _iso_to_dt(s: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(s) if s else None


STOP_TOKENS = frozenset({
    # Chinese conversational stopwords
    "我们", "是不是", "什么", "时候", "东西", "有关", "记得", "忘了", "来着", "自己", "觉得",
    "感觉", "不过", "还是", "但是", "就是", "这个", "那个", "一下", "一点", "怎么", "可以",
    "应该", "好像", "因为", "所以", "然后", "其实", "真的", "最近", "今天", "现在", "以前",
    "之前", "之后", "突然", "看来", "一直", "开始", "有点", "已经", "没有", "不是", "不会",
    # English functional stopwords
    "the", "and", "for", "that", "this", "with", "about", "what", "when", "where", "which",
    "who", "whom", "whose", "why", "how", "have", "has", "had", "having", "did", "does", "do",
    "doing", "done", "was", "were", "are", "is", "am", "be", "been", "being", "will", "would",
    "shall", "should", "can", "could", "may", "might", "must", "not", "no", "nor", "but", "or",
    "yet", "so", "if", "then", "than", "too", "very", "just", "only", "also", "even", "still",
    "from", "into", "onto", "over", "under", "between", "through", "during", "before", "after",
    "above", "below", "out", "off", "up", "down", "in", "on", "at", "by", "to", "of", "as",
    "her", "his", "him", "she", "he", "they", "them", "their", "theirs", "its", "it", "you",
    "your", "yours", "we", "us", "our", "ours", "me", "my", "mine", "myself", "yourself",
    "himself", "herself", "themselves", "some", "any", "all", "both", "each", "few", "more",
    "most", "other", "such", "own", "same", "here", "there", "now", "well", "really", "actually",
    "like", "just", "got", "get", "gets", "getting", "going", "go", "went", "gone", "make",
    "made", "take", "took", "say", "said", "know", "think", "see", "want", "one", "two",
    "something", "anything", "everything", "nothing", "someone", "anyone", "everyone",
    "likely", "mention", "mentioned", "conversation", "talk", "talked", "talking",
})


def _light_en_stem(word: str) -> str:
    """Zero-dependency conservative English inflection stemmer for recall without prefix collision."""
    if len(word) <= 4:
        return word
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 6:
        stem = word[:-3]
        return stem[:-1] if (len(stem) >= 3 and stem[-1] == stem[-2]) else stem
    if word.endswith("ed") and len(word) > 5:
        stem = word[:-2]
        return stem[:-1] if (len(stem) >= 3 and stem[-1] == stem[-2]) else stem
    if word.endswith("es") and len(word) > 5 and word[-3] in ("s", "x", "z", "h"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 4:
        return word[:-1]
    return word

STOP_CJK_CHARS = frozenset(
    "我你他她它们的了在是有就也都还很太真这那一二个只来去到上下里中说把被让给跟和与或"
    "吗呢吧啊呀哎嗯哦哈呵不没别又再刚都才要会能想可但而因所然其如果为从对向着过得地之"
    "什怎哪谁几多么些次点儿最更挺蛮好坏大小前后左右"
)


def tokenize_for_fts(text: str) -> str:
    primary: list[str] = []
    secondary: list[str] = []
    for word in re.findall(r"[A-Za-z0-9_]+", text.lower()):
        if len(word) >= 2 and word not in STOP_TOKENS:
            primary.append(word)
            stem = _light_en_stem(word)
            if stem != word and len(stem) >= 3 and stem not in STOP_TOKENS:
                secondary.append(stem)
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(run) == 1:
            if run not in STOP_CJK_CHARS:
                secondary.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in STOP_TOKENS and not (bg[0] in STOP_CJK_CHARS and bg[1] in STOP_CJK_CHARS):
                    primary.append(bg)
            for ch in run:
                if ch not in STOP_CJK_CHARS:
                    secondary.append(ch)
    return " ".join(primary + secondary)


def _ngram_counter(text: str) -> Counter:
    low = text.lower()
    grams: list[str] = []
    for word in re.findall(r"[a-z0-9_]{2,}", low):
        if word in STOP_TOKENS:
            continue
        grams.extend([word, word, word])
        stem = _light_en_stem(word)
        if stem != word and len(stem) >= 3 and stem not in STOP_TOKENS:
            grams.append(stem)
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in STOP_TOKENS and not (bg[0] in STOP_CJK_CHARS and bg[1] in STOP_CJK_CHARS):
                grams.append(bg)
        for ch in run:
            if ch not in STOP_CJK_CHARS:
                grams.append(f"c:{ch}")
    return Counter(grams)


def explicit_keyword_match(query: str, target: str) -> list[str]:
    q_en = {w for w in re.findall(r"[a-z0-9_]{3,}", query.lower()) if w not in STOP_TOKENS}
    t_en = {w for w in re.findall(r"[a-z0-9_]{3,}", target.lower()) if w not in STOP_TOKENS}
    hits: list[str] = []
    for qw in q_en:
        if qw in t_en or any((len(qw) >= 5 and len(tw) >= 5 and (qw.startswith(tw[:5]) or tw.startswith(qw[:5]))) for tw in t_en):
            hits.append(qw)
    return hits


def _sparse_cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _normalize_f32(vec: list[float] | array) -> array:
    arr = array("f", vec)
    norm = math.sqrt(sum(map(mul, arr, arr)))
    if norm > 1e-12:
        inv = 1.0 / norm
        return array("f", (x * inv for x in arr))
    return arr


def _unpack_f32(blob: bytes) -> array:
    arr = array("f")
    arr.frombytes(blob)
    return arr


def _unit_dot(a: array, b: array) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return float(sum(map(mul, a, b)))


def content_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _matches_metadata(meta: dict[str, Any], flt: Optional[dict[str, Any]]) -> bool:
    if not flt:
        return True
    return all(meta.get(k) == v for k, v in flt.items())


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    chunk_id       TEXT PRIMARY KEY,
    session_id     TEXT NOT NULL,
    started_at     TEXT NOT NULL,
    ended_at       TEXT NOT NULL,
    timezone       TEXT NOT NULL,
    raw_dialogue   TEXT NOT NULL,
    summary        TEXT NOT NULL DEFAULT '',
    affect_tone    TEXT NOT NULL DEFAULT 'neutral',
    role           TEXT NOT NULL DEFAULT 'user',
    consolidated   INTEGER NOT NULL DEFAULT 0,
    metadata_json  TEXT NOT NULL DEFAULT '{}',
    fts_tokens     TEXT NOT NULL,
    embedding_blob BLOB,
    embedding_sig  TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    chunk_id UNINDEXED,
    fts_tokens
);

CREATE INDEX IF NOT EXISTS idx_episodes_session_time
    ON episodes (session_id, started_at);

CREATE TABLE IF NOT EXISTS memory_items (
    item_id           TEXT PRIMARY KEY,
    track             TEXT NOT NULL,
    category          TEXT NOT NULL,
    subject           TEXT NOT NULL,
    content           TEXT NOT NULL,
    observed_at       TEXT NOT NULL,
    event_raw         TEXT,
    event_earliest    TEXT,
    event_latest      TEXT,
    event_precision   TEXT NOT NULL DEFAULT 'unknown',
    valid_from        TEXT,
    valid_to          TEXT,
    horizon           TEXT NOT NULL DEFAULT 'past_closed',
    follow_up_start   TEXT,
    sunset_at         TEXT,
    recurrence        TEXT,
    status            TEXT NOT NULL DEFAULT 'active',
    half_life_days    REAL,
    heat_score        REAL NOT NULL DEFAULT 1.0,
    last_confirmed_at TEXT NOT NULL,
    evidence_chunks   TEXT NOT NULL,
    topic_key         TEXT,
    user_confirmed    INTEGER NOT NULL DEFAULT 0,
    revision          INTEGER NOT NULL DEFAULT 1,
    metadata_json     TEXT NOT NULL DEFAULT '{}',
    embedding_blob    BLOB,
    embedding_sig     TEXT
);

CREATE INDEX IF NOT EXISTS idx_items_status_track ON memory_items(status, track);
CREATE INDEX IF NOT EXISTS idx_items_topic_key    ON memory_items(topic_key);
CREATE INDEX IF NOT EXISTS idx_items_horizon      ON memory_items(horizon, sunset_at);

CREATE TABLE IF NOT EXISTS forget_tombstones (
    tombstone_id  TEXT PRIMARY KEY,
    target_type   TEXT NOT NULL,
    target_hash   TEXT NOT NULL UNIQUE,
    forgotten_at  TEXT NOT NULL
);
"""


class MemoryStore:
    """Durable, WAL-enabled SQLite + profile-driven Markdown vault for one isolated namespace."""

    def __init__(
        self,
        vault_dir: str | Path,
        *,
        profile: MemoryProfile = GENERAL_PROFILE,
        embedder: Optional[Embedder] = None,
        embedding_sig: str = "",
    ):
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.profile = profile
        self.db_path = self.vault_dir / "memory.sqlite3"
        self.embedder = embedder
        self.embedding_sig = embedding_sig
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()
        self._ep_vec_cache: dict[str, tuple[str, array]] = {}
        self._item_vec_cache: dict[str, tuple[str, array]] = {}
        self._ep_cache_loaded = False
        self._item_cache_loaded = False

    def close(self) -> None:
        self.conn.close()

    def invalidate_vector_caches(self) -> None:
        self._ep_vec_cache.clear()
        self._item_vec_cache.clear()
        self._ep_cache_loaded = False
        self._item_cache_loaded = False

    def _embed_text(self, text: str, *, text_type: str = "document") -> Optional[list[float]]:
        if not self.embedder:
            return None
        try:
            return self.embedder(text, text_type=text_type)
        except TypeError:
            try:
                return self.embedder(text)
            except Exception:
                return None
        except Exception:
            return None

    @staticmethod
    def _calibrate_dense(raw_cos: float) -> float:
        if raw_cos <= 0.30:
            return 0.0
        return round(min(1.0, (raw_cos - 0.30) / 0.70), 4)

    def _load_ep_vec_cache(self) -> None:
        if self._ep_cache_loaded:
            return
        rows = self.conn.execute(
            "SELECT chunk_id, embedding_blob, embedding_sig FROM episodes WHERE embedding_blob IS NOT NULL"
        ).fetchall()
        for r in rows:
            self._ep_vec_cache[r["chunk_id"]] = (r["embedding_sig"] or "", _unpack_f32(r["embedding_blob"]))
        self._ep_cache_loaded = True

    def _load_item_vec_cache(self) -> None:
        if self._item_cache_loaded:
            return
        rows = self.conn.execute(
            "SELECT item_id, embedding_blob, embedding_sig FROM memory_items WHERE embedding_blob IS NOT NULL"
        ).fetchall()
        for r in rows:
            self._item_vec_cache[r["item_id"]] = (r["embedding_sig"] or "", _unpack_f32(r["embedding_blob"]))
        self._item_cache_loaded = True

    def embedding_stats(self) -> dict:
        ep_total = self.conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        it_total = self.conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0]
        if self.embedding_sig:
            ep_idx = self.conn.execute(
                "SELECT COUNT(*) FROM episodes WHERE embedding_blob IS NOT NULL AND embedding_sig = ?",
                (self.embedding_sig,),
            ).fetchone()[0]
            it_idx = self.conn.execute(
                "SELECT COUNT(*) FROM memory_items WHERE embedding_blob IS NOT NULL AND embedding_sig = ?",
                (self.embedding_sig,),
            ).fetchone()[0]
        else:
            ep_idx = self.conn.execute("SELECT COUNT(*) FROM episodes WHERE embedding_blob IS NOT NULL").fetchone()[0]
            it_idx = self.conn.execute("SELECT COUNT(*) FROM memory_items WHERE embedding_blob IS NOT NULL").fetchone()[0]
        return {
            "episodes_indexed": ep_idx,
            "episodes_total": ep_total,
            "items_indexed": it_idx,
            "items_total": it_total,
            "signature": self.embedding_sig,
        }

    def reindex_embeddings(self, batch_embedder, *, embedding_sig: str) -> dict:
        self.embedding_sig = embedding_sig
        ep_rows = self.conn.execute(
            "SELECT chunk_id, raw_dialogue FROM episodes WHERE embedding_blob IS NULL OR COALESCE(embedding_sig, '') != ?",
            (embedding_sig,),
        ).fetchall()
        it_rows = self.conn.execute(
            "SELECT item_id, content FROM memory_items WHERE embedding_blob IS NULL OR COALESCE(embedding_sig, '') != ?",
            (embedding_sig,),
        ).fetchall()

        ep_updated = 0
        if ep_rows:
            vecs = batch_embedder([r["raw_dialogue"] for r in ep_rows], text_type="document")
            with self.conn:
                for row, vec in zip(ep_rows, vecs):
                    unit = _normalize_f32(vec)
                    self.conn.execute(
                        "UPDATE episodes SET embedding_blob = ?, embedding_sig = ? WHERE chunk_id = ?",
                        (unit.tobytes(), embedding_sig, row["chunk_id"]),
                    )
                    self._ep_vec_cache[row["chunk_id"]] = (embedding_sig, unit)
                    ep_updated += 1

        it_updated = 0
        if it_rows:
            vecs = batch_embedder([r["content"] for r in it_rows], text_type="document")
            with self.conn:
                for row, vec in zip(it_rows, vecs):
                    unit = _normalize_f32(vec)
                    self.conn.execute(
                        "UPDATE memory_items SET embedding_blob = ?, embedding_sig = ? WHERE item_id = ?",
                        (unit.tobytes(), embedding_sig, row["item_id"]),
                    )
                    self._item_vec_cache[row["item_id"]] = (embedding_sig, unit)
                    it_updated += 1
        return {"episodes_reindexed": ep_updated, "items_reindexed": it_updated, **self.embedding_stats()}

    def item_dense_scores(self, query: str) -> dict[str, float]:
        if not self.embedder:
            return {}
        q_dense = self._embed_text(query, text_type="query")
        if not q_dense:
            return {}
        q_unit = _normalize_f32(q_dense)
        self._load_item_vec_cache()
        scores: dict[str, float] = {}
        for iid, (sig, vec) in self._item_vec_cache.items():
            if self.embedding_sig and sig and sig != self.embedding_sig:
                continue
            if len(vec) == len(q_unit):
                scores[iid] = self._calibrate_dense(_unit_dot(q_unit, vec))
        return scores

    def item_pair_dense_sim(self, item_id_a: str, item_id_b: str) -> float:
        self._load_item_vec_cache()
        ea = self._item_vec_cache.get(item_id_a)
        eb = self._item_vec_cache.get(item_id_b)
        if not ea or not eb:
            return 0.0
        sa, va = ea
        sb, vb = eb
        if (sa and sb and sa != sb) or len(va) != len(vb):
            return 0.0
        return self._calibrate_dense(_unit_dot(va, vb))

    # ── Tombstones ──

    def is_forgotten(self, text: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM forget_tombstones WHERE target_hash = ?", (content_hash(text),)
        ).fetchone()
        return row is not None

    def add_tombstone(self, target_type: str, text: str, now: datetime) -> str:
        h = content_hash(text)
        tid = f"tomb_{h[:16]}"
        self.conn.execute(
            "INSERT OR IGNORE INTO forget_tombstones (tombstone_id, target_type, target_hash, forgotten_at) VALUES (?, ?, ?, ?)",
            (tid, target_type, h, _dt_to_iso(now)),
        )
        return tid

    # ── Layer 1: Lossless Episodes ──

    def save_episode(self, ep: Episode) -> None:
        tokens = tokenize_for_fts(ep.raw_dialogue + " " + ep.summary)
        emb_vec = self._embed_text(ep.raw_dialogue, text_type="document")
        unit_vec = _normalize_f32(emb_vec) if emb_vec else None
        emb_blob = unit_vec.tobytes() if unit_vec is not None else None
        emb_sig = self.embedding_sig if unit_vec is not None else None
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO episodes
                (chunk_id, session_id, started_at, ended_at, timezone, raw_dialogue, summary, affect_tone, role, consolidated, metadata_json, fts_tokens, embedding_blob, embedding_sig)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ep.chunk_id,
                    ep.session_id,
                    _dt_to_iso(ep.started_at),
                    _dt_to_iso(ep.ended_at),
                    ep.timezone,
                    ep.raw_dialogue,
                    ep.summary,
                    ep.affect_tone,
                    ep.role,
                    1 if ep.consolidated else 0,
                    json.dumps(ep.metadata or {}, ensure_ascii=False),
                    tokens,
                    emb_blob,
                    emb_sig,
                ),
            )
            self.conn.execute("DELETE FROM episodes_fts WHERE chunk_id = ?", (ep.chunk_id,))
            self.conn.execute("INSERT INTO episodes_fts (chunk_id, fts_tokens) VALUES (?, ?)", (ep.chunk_id, tokens))
        if unit_vec is not None:
            self._ep_vec_cache[ep.chunk_id] = (emb_sig or "", unit_vec)
        else:
            self._ep_vec_cache.pop(ep.chunk_id, None)

    def mark_episodes_consolidated(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        placeholders = ",".join("?" * len(chunk_ids))
        with self.conn:
            self.conn.execute(f"UPDATE episodes SET consolidated = 1 WHERE chunk_id IN ({placeholders})", list(chunk_ids))

    def get_episode(self, chunk_id: str) -> Optional[Episode]:
        row = self.conn.execute("SELECT * FROM episodes WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return self._row_to_episode(row) if row else None

    def list_episodes(
        self,
        limit: Optional[int] = 50,
        *,
        ascending: bool = False,
        metadata_filter: Optional[dict[str, Any]] = None,
    ) -> list[Episode]:
        order = "ASC" if ascending else "DESC"
        if limit is None or metadata_filter:
            rows = self.conn.execute(f"SELECT * FROM episodes ORDER BY started_at {order}").fetchall()
        else:
            rows = self.conn.execute(f"SELECT * FROM episodes ORDER BY started_at {order} LIMIT ?", (limit,)).fetchall()
        eps = [self._row_to_episode(r) for r in rows]
        if metadata_filter:
            eps = [e for e in eps if _matches_metadata(e.metadata, metadata_filter)]
            if limit is not None:
                eps = eps[:limit]
        return eps

    def search_episodes(
        self,
        query: str,
        top_k: int = 6,
        *,
        metadata_filter: Optional[dict[str, Any]] = None,
    ) -> list[tuple[Episode, float]]:
        q_tokens = list(dict.fromkeys(t for t in tokenize_for_fts(query).split() if t))
        fts_scores: dict[str, float] = {}
        if q_tokens:
            fts_expr = " OR ".join(f'"{t}"' for t in q_tokens[:48])
            try:
                fts_rows = self.conn.execute(
                    "SELECT chunk_id, bm25(episodes_fts) AS rank FROM episodes_fts "
                    "WHERE episodes_fts MATCH ? ORDER BY rank ASC LIMIT ?",
                    (fts_expr, max(60, top_k * 8)),
                ).fetchall()
                # SQLite FTS5 bm25() is negative (more negative = stronger match)
                pos_ranks = [(r["chunk_id"], max(0.0, -float(r["rank"]))) for r in fts_rows]
                max_bm = max((sc for _, sc in pos_ranks), default=0.0)
                if max_bm > 1e-9:
                    for cid, sc in pos_ranks:
                        fts_scores[cid] = sc / max_bm
                else:
                    for idx, (cid, _) in enumerate(pos_ranks):
                        fts_scores[cid] = 1.0 / (idx + 1.5)
            except sqlite3.OperationalError:
                pass

        q_dense = self._embed_text(query, text_type="query") if self.embedder else None
        if q_dense is not None:
            q_unit = _normalize_f32(q_dense)
            self._load_ep_vec_cache()
            dense_scores: dict[str, float] = {}
            for cid, (sig, vec) in self._ep_vec_cache.items():
                if self.embedding_sig and sig and sig != self.embedding_sig:
                    continue
                if len(vec) == len(q_unit):
                    dense_scores[cid] = self._calibrate_dense(_unit_dot(q_unit, vec))

            cand_ids = set(dense_scores.keys()) | set(fts_scores.keys())
            if not cand_ids:
                return []
            prelim: list[tuple[str, float]] = []
            for cid in cand_ids:
                bm = fts_scores.get(cid, 0.0)
                if cid in dense_scores:
                    score = 0.35 * bm + 0.65 * dense_scores[cid]
                    if score > 0.10:
                        prelim.append((cid, round(score, 4)))
                elif bm > 0.03:
                    prelim.append((cid, round(0.55 * bm, 4)))
            prelim.sort(key=lambda pair: pair[1], reverse=True)
            fetch_n = top_k * 4 if metadata_filter else top_k
            top_pairs = prelim[:fetch_n]
            if not top_pairs:
                return []
            placeholders = ",".join("?" * len(top_pairs))
            rows = self.conn.execute(
                f"SELECT chunk_id, session_id, started_at, ended_at, timezone, raw_dialogue, summary, affect_tone, role, consolidated, metadata_json "
                f"FROM episodes WHERE chunk_id IN ({placeholders})",
                [cid for cid, _ in top_pairs],
            ).fetchall()
            by_cid = {r["chunk_id"]: self._row_to_episode(r) for r in rows}
            out = [(by_cid[cid], sc) for cid, sc in top_pairs if cid in by_cid and _matches_metadata(by_cid[cid].metadata, metadata_filter)]
            return out[:top_k]

        all_rows = self.conn.execute(
            "SELECT chunk_id, session_id, started_at, ended_at, timezone, raw_dialogue, summary, affect_tone, role, consolidated, metadata_json "
            "FROM episodes ORDER BY started_at DESC"
        ).fetchall()
        q_sparse = _ngram_counter(query)
        scored: list[tuple[Episode, float]] = []
        for r in all_rows:
            ep = self._row_to_episode(r)
            if not _matches_metadata(ep.metadata, metadata_filter):
                continue
            sem = _sparse_cosine(q_sparse, _ngram_counter(ep.raw_dialogue + " " + ep.summary))
            bm = fts_scores.get(ep.chunk_id, 0.0)
            score = 0.55 * bm + 0.45 * sem
            if score > 0.03:
                scored.append((ep, round(score, 4)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def get_session_neighbors(
        self,
        anchor_hits: list[tuple[Episode, float]],
        *,
        window: int = 1,
        metadata_filter: Optional[dict[str, Any]] = None,
        exclude_ids: Optional[set[str]] = None,
    ) -> list[tuple[Episode, float, str]]:
        """Fetch ±window adjacent turns inside the same session for top retrieved anchors."""
        if not anchor_hits or window <= 0:
            return []
        excluded = set(exclude_ids or set())
        excluded.update(ep.chunk_id for ep, _ in anchor_hits)

        session_ids = list(dict.fromkeys(ep.session_id for ep, _ in anchor_hits))
        placeholders = ",".join("?" * len(session_ids))
        rows = self.conn.execute(
            f"SELECT chunk_id, session_id, started_at, ended_at, timezone, raw_dialogue, summary, affect_tone, role, consolidated, metadata_json "
            f"FROM episodes WHERE session_id IN ({placeholders}) ORDER BY session_id ASC, started_at ASC, rowid ASC",
            session_ids,
        ).fetchall()

        by_session: dict[str, list[Episode]] = {}
        for r in rows:
            ep = self._row_to_episode(r)
            if _matches_metadata(ep.metadata, metadata_filter):
                by_session.setdefault(ep.session_id, []).append(ep)

        out: list[tuple[Episode, float, str]] = []
        seen_neighbors: set[str] = set()
        for anchor_ep, anchor_score in anchor_hits:
            seq = by_session.get(anchor_ep.session_id)
            if not seq:
                continue
            pos = next((i for i, e in enumerate(seq) if e.chunk_id == anchor_ep.chunk_id), None)
            if pos is None:
                continue
            lo = max(0, pos - window)
            hi = min(len(seq) - 1, pos + window)
            for idx in range(lo, hi + 1):
                if idx == pos:
                    continue
                nb = seq[idx]
                if nb.chunk_id in excluded or nb.chunk_id in seen_neighbors:
                    continue
                seen_neighbors.add(nb.chunk_id)
                out.append((nb, round(anchor_score * 0.85, 4), anchor_ep.chunk_id))
        return out

    # ── Layer 2: Structured Memory Items ──

    def upsert_item(self, item: MemoryItem, *, expected_revision: Optional[int] = None) -> bool:
        if self.is_forgotten(item.content):
            return False
        with self.conn:
            if expected_revision is not None:
                cur = self.conn.execute(
                    "SELECT revision, user_confirmed FROM memory_items WHERE item_id = ?", (item.item_id,)
                ).fetchone()
                if cur and cur["revision"] != expected_revision:
                    return False
                if cur and cur["user_confirmed"] and not item.user_confirmed:
                    return False

            existing_row = self.conn.execute(
                "SELECT content, embedding_blob, embedding_sig FROM memory_items WHERE item_id = ?", (item.item_id,)
            ).fetchone()
            emb_blob = existing_row["embedding_blob"] if existing_row else None
            emb_sig = existing_row["embedding_sig"] if existing_row else None
            unit_vec: Optional[array] = None
            need_embed = self.embedder is not None and (
                emb_blob is None
                or (existing_row and existing_row["content"] != item.content)
                or (self.embedding_sig and emb_sig != self.embedding_sig)
            )
            if need_embed:
                vec = self._embed_text(item.content, text_type="document")
                if vec:
                    unit_vec = _normalize_f32(vec)
                    emb_blob = unit_vec.tobytes()
                    emb_sig = self.embedding_sig

            self.conn.execute(
                """
                INSERT OR REPLACE INTO memory_items (
                    item_id, track, category, subject, content,
                    observed_at, event_raw, event_earliest, event_latest, event_precision,
                    valid_from, valid_to, horizon, follow_up_start, sunset_at, recurrence,
                    status, half_life_days, heat_score, last_confirmed_at, evidence_chunks,
                    topic_key, user_confirmed, revision, metadata_json, embedding_blob, embedding_sig
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.item_id,
                    item.track,
                    item.category,
                    item.subject,
                    item.content,
                    _dt_to_iso(item.observed_at),
                    item.event_raw,
                    _dt_to_iso(item.event_earliest),
                    _dt_to_iso(item.event_latest),
                    item.event_precision,
                    _dt_to_iso(item.valid_from),
                    _dt_to_iso(item.valid_to),
                    item.horizon,
                    _dt_to_iso(item.follow_up_start),
                    _dt_to_iso(item.sunset_at),
                    item.recurrence,
                    item.status,
                    item.half_life_days,
                    item.heat_score,
                    _dt_to_iso(item.last_confirmed_at or item.observed_at),
                    json.dumps(item.evidence_chunks, ensure_ascii=False),
                    item.topic_key,
                    1 if item.user_confirmed else 0,
                    item.revision,
                    json.dumps(item.metadata or {}, ensure_ascii=False),
                    emb_blob,
                    emb_sig,
                ),
            )
        if unit_vec is not None:
            self._item_vec_cache[item.item_id] = (emb_sig or "", unit_vec)
        return True

    def get_item(self, item_id: str) -> Optional[MemoryItem]:
        row = self.conn.execute("SELECT * FROM memory_items WHERE item_id = ?", (item_id,)).fetchone()
        return self._row_to_item(row) if row else None

    def list_items(
        self,
        *,
        statuses: Optional[tuple[str, ...]] = None,
        tracks: Optional[tuple[str, ...]] = None,
        topic_key: Optional[str] = None,
        metadata_filter: Optional[dict[str, Any]] = None,
    ) -> list[MemoryItem]:
        clauses, params = [], []
        if statuses:
            clauses.append(f"status IN ({','.join('?' * len(statuses))})")
            params.extend(statuses)
        if tracks:
            clauses.append(f"track IN ({','.join('?' * len(tracks))})")
            params.extend(tracks)
        if topic_key:
            clauses.append("topic_key = ?")
            params.append(topic_key)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM memory_items {where} ORDER BY heat_score DESC, observed_at DESC", params
        ).fetchall()
        items = [self._row_to_item(r) for r in rows]
        if metadata_filter:
            items = [it for it in items if _matches_metadata(it.metadata, metadata_filter)]
        return items

    def forget_episode_cascade(self, chunk_id: str, now: datetime) -> dict:
        ep = self.get_episode(chunk_id)
        removed_items: list[str] = []
        updated_items: list[str] = []
        with self.conn:
            if ep:
                self.add_tombstone("episode", ep.raw_dialogue, now)
                self.conn.execute("DELETE FROM episodes WHERE chunk_id = ?", (chunk_id,))
                self.conn.execute("DELETE FROM episodes_fts WHERE chunk_id = ?", (chunk_id,))
                self._ep_vec_cache.pop(chunk_id, None)
            for item in self.list_items():
                if chunk_id in item.evidence_chunks:
                    remaining = [c for c in item.evidence_chunks if c != chunk_id]
                    if not remaining:
                        self.add_tombstone("item", item.content, now)
                        self.conn.execute("DELETE FROM memory_items WHERE item_id = ?", (item.item_id,))
                        self._item_vec_cache.pop(item.item_id, None)
                        removed_items.append(item.item_id)
                    else:
                        item.evidence_chunks = remaining
                        item.revision += 1
                        self.conn.execute(
                            "UPDATE memory_items SET evidence_chunks = ?, revision = ? WHERE item_id = ?",
                            (json.dumps(remaining, ensure_ascii=False), item.revision, item.item_id),
                        )
                        updated_items.append(item.item_id)
        self.sync_markdown_vault()
        return {"deleted_episode": chunk_id if ep else None, "removed_items": removed_items, "updated_items": updated_items}

    def forget_item(self, item_id: str, now: datetime) -> bool:
        row = self.conn.execute("SELECT content FROM memory_items WHERE item_id = ?", (item_id,)).fetchone()
        if not row:
            return False
        with self.conn:
            self.add_tombstone("item", row["content"], now)
            self.conn.execute("DELETE FROM memory_items WHERE item_id = ?", (item_id,))
        self._item_vec_cache.pop(item_id, None)
        self.sync_markdown_vault()
        return True

    # ── Profile-Driven Human-Readable Markdown Projection ──

    def sync_markdown_vault(self) -> dict[str, Path]:
        all_items = self.list_items()
        written: dict[str, Path] = {}
        for spec in self.profile.tracks:
            subset = [it for it in all_items if it.track == spec.key]
            lines = [f"{spec.title}\n\n{spec.description}\n"]
            active = [it for it in subset if it.status == "active"]
            other = [it for it in subset if it.status != "active"]
            if active:
                lines.append("## 当前活跃\n")
                for it in active:
                    refs = ", ".join(it.evidence_chunks)
                    t_note = f" | 时间: {it.event_raw}" if it.event_raw else ""
                    h_note = f" | 状态: {it.horizon}" if it.horizon != "past_closed" else ""
                    lines.append(f"- **[{it.subject}]** {it.content}{t_note}{h_note} _(heat={it.heat_score:.2f}, ref: {refs})_")
                lines.append("")
            if other:
                lines.append("## 历史 / 归档 / 已更正 / 存疑\n")
                for it in other:
                    refs = ", ".join(it.evidence_chunks)
                    lines.append(f"- ~~[{it.status}]~~ **[{it.subject}]** {it.content} _(ref: {refs})_")
                lines.append("")
            if not subset:
                lines.append("_暂无记录_\n")

            target = self.vault_dir / spec.filename
            tmp = self.vault_dir / f".{spec.filename}.tmp"
            tmp.write_text("\n".join(lines), encoding="utf-8")
            os.replace(tmp, target)
            written[spec.key] = target
        return written

    # ── Portable JSONL Export / Import (zero SQLite vendor lock-in) ──

    def export_jsonl(self) -> str:
        lines: list[str] = []
        for ep in self.list_episodes(limit=None, ascending=True):
            lines.append(json.dumps({
                "record_type": "episode",
                "chunk_id": ep.chunk_id,
                "session_id": ep.session_id,
                "started_at": _dt_to_iso(ep.started_at),
                "ended_at": _dt_to_iso(ep.ended_at),
                "timezone": ep.timezone,
                "raw_dialogue": ep.raw_dialogue,
                "summary": ep.summary,
                "affect_tone": ep.affect_tone,
                "role": ep.role,
                "consolidated": ep.consolidated,
                "metadata": ep.metadata,
            }, ensure_ascii=False))
        for it in self.list_items():
            lines.append(json.dumps({
                "record_type": "item",
                "item_id": it.item_id,
                "track": it.track,
                "category": it.category,
                "subject": it.subject,
                "content": it.content,
                "observed_at": _dt_to_iso(it.observed_at),
                "event_raw": it.event_raw,
                "event_earliest": _dt_to_iso(it.event_earliest),
                "event_latest": _dt_to_iso(it.event_latest),
                "event_precision": it.event_precision,
                "valid_from": _dt_to_iso(it.valid_from),
                "valid_to": _dt_to_iso(it.valid_to),
                "horizon": it.horizon,
                "follow_up_start": _dt_to_iso(it.follow_up_start),
                "sunset_at": _dt_to_iso(it.sunset_at),
                "recurrence": it.recurrence,
                "status": it.status,
                "half_life_days": it.half_life_days,
                "heat_score": it.heat_score,
                "last_confirmed_at": _dt_to_iso(it.last_confirmed_at),
                "evidence_chunks": it.evidence_chunks,
                "topic_key": it.topic_key,
                "user_confirmed": it.user_confirmed,
                "revision": it.revision,
                "metadata": it.metadata,
            }, ensure_ascii=False))
        tomb_rows = self.conn.execute("SELECT tombstone_id, target_type, target_hash, forgotten_at FROM forget_tombstones").fetchall()
        for tr in tomb_rows:
            lines.append(json.dumps({
                "record_type": "tombstone",
                "tombstone_id": tr["tombstone_id"],
                "target_type": tr["target_type"],
                "target_hash": tr["target_hash"],
                "forgotten_at": tr["forgotten_at"],
            }, ensure_ascii=False))
        safe_lines = [
            ln.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
            for ln in lines
        ]
        return "\n".join(safe_lines) + ("\n" if safe_lines else "")

    def import_jsonl(self, payload: str) -> dict:
        eps_n = items_n = tombs_n = 0
        for raw_line in payload.replace("\r\n", "\n").split("\n"):
            s = raw_line.strip()
            if not s:
                continue
            rec = json.loads(s)
            rtype = rec.get("record_type")
            if rtype == "tombstone":
                with self.conn:
                    self.conn.execute(
                        "INSERT OR IGNORE INTO forget_tombstones (tombstone_id, target_type, target_hash, forgotten_at) VALUES (?, ?, ?, ?)",
                        (rec["tombstone_id"], rec["target_type"], rec["target_hash"], rec["forgotten_at"]),
                    )
                tombs_n += 1
            elif rtype == "episode":
                ep = Episode(
                    chunk_id=rec["chunk_id"],
                    session_id=rec.get("session_id", "imported"),
                    started_at=_iso_to_dt(rec["started_at"]),  # type: ignore[arg-type]
                    ended_at=_iso_to_dt(rec.get("ended_at") or rec["started_at"]),  # type: ignore[arg-type]
                    timezone=rec.get("timezone", "UTC"),
                    raw_dialogue=rec["raw_dialogue"],
                    summary=rec.get("summary", ""),
                    affect_tone=rec.get("affect_tone", "neutral"),
                    role=rec.get("role", "user"),
                    consolidated=bool(rec.get("consolidated", False)),
                    metadata=rec.get("metadata") or {},
                )
                self.save_episode(ep)
                eps_n += 1
            elif rtype == "item":
                it = MemoryItem(
                    item_id=rec["item_id"],
                    track=rec["track"],
                    category=rec["category"],
                    subject=rec.get("subject", "user"),
                    content=rec["content"],
                    observed_at=_iso_to_dt(rec["observed_at"]),  # type: ignore[arg-type]
                    event_raw=rec.get("event_raw"),
                    event_earliest=_iso_to_dt(rec.get("event_earliest")),
                    event_latest=_iso_to_dt(rec.get("event_latest")),
                    event_precision=rec.get("event_precision", "unknown"),
                    valid_from=_iso_to_dt(rec.get("valid_from")),
                    valid_to=_iso_to_dt(rec.get("valid_to")),
                    horizon=rec.get("horizon", "past_closed"),
                    follow_up_start=_iso_to_dt(rec.get("follow_up_start")),
                    sunset_at=_iso_to_dt(rec.get("sunset_at")),
                    recurrence=rec.get("recurrence"),
                    status=rec.get("status", "active"),
                    half_life_days=rec.get("half_life_days"),
                    heat_score=float(rec.get("heat_score", 1.0)),
                    last_confirmed_at=_iso_to_dt(rec.get("last_confirmed_at")),
                    evidence_chunks=list(rec.get("evidence_chunks") or []),
                    topic_key=rec.get("topic_key"),
                    user_confirmed=bool(rec.get("user_confirmed", False)),
                    revision=int(rec.get("revision", 1)),
                    metadata=rec.get("metadata") or {},
                )
                if self.upsert_item(it):
                    items_n += 1
        self.sync_markdown_vault()
        return {"episodes_imported": eps_n, "items_imported": items_n, "tombstones_imported": tombs_n}

    @staticmethod
    def _row_to_episode(r: sqlite3.Row) -> Episode:
        return Episode(
            chunk_id=r["chunk_id"],
            session_id=r["session_id"],
            started_at=_iso_to_dt(r["started_at"]),  # type: ignore[arg-type]
            ended_at=_iso_to_dt(r["ended_at"]),  # type: ignore[arg-type]
            timezone=r["timezone"],
            raw_dialogue=r["raw_dialogue"],
            summary=r["summary"],
            affect_tone=r["affect_tone"],
            role=r["role"] or "user",
            consolidated=bool(r["consolidated"]),
            metadata=json.loads(r["metadata_json"] or "{}"),
        )

    @staticmethod
    def _row_to_item(r: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            item_id=r["item_id"],
            track=r["track"],
            category=r["category"],
            subject=r["subject"],
            content=r["content"],
            observed_at=_iso_to_dt(r["observed_at"]),  # type: ignore[arg-type]
            event_raw=r["event_raw"],
            event_earliest=_iso_to_dt(r["event_earliest"]),
            event_latest=_iso_to_dt(r["event_latest"]),
            event_precision=r["event_precision"],
            valid_from=_iso_to_dt(r["valid_from"]),
            valid_to=_iso_to_dt(r["valid_to"]),
            horizon=r["horizon"],
            follow_up_start=_iso_to_dt(r["follow_up_start"]),
            sunset_at=_iso_to_dt(r["sunset_at"]),
            recurrence=r["recurrence"],
            status=r["status"],
            half_life_days=r["half_life_days"],
            heat_score=float(r["heat_score"]),
            last_confirmed_at=_iso_to_dt(r["last_confirmed_at"]),
            evidence_chunks=json.loads(r["evidence_chunks"] or "[]"),
            topic_key=r["topic_key"],
            user_confirmed=bool(r["user_confirmed"]),
            revision=int(r["revision"]),
            metadata=json.loads(r["metadata_json"] or "{}"),
        )
