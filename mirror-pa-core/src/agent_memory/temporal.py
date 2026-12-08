"""Temporal engine for agent-memory-core.

Handles:
1. Bilingual (ZH + EN) fuzzy temporal anchoring without fabricating exact dates.
2. Prospective horizon transitions (upcoming -> follow-up window -> auto-sunset).
3. Category-specific adaptive half-life decay (hard boundaries never decay).
4. Dual exact-date + dynamic relative time rendering at recall time.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from .models import FuzzyTime, MemoryItem

WEEKDAY_ZH = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
CN_WEEKDAY_MAP = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
EN_WEEKDAY_MAP = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
SEASON_MONTHS = {
    "春": (3, 5), "spring": (3, 5),
    "夏": (6, 8), "summer": (6, 8),
    "秋": (9, 11), "autumn": (9, 11), "fall": (9, 11),
    "冬": (12, 2), "winter": (12, 2),
}


def ensure_tz(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _month_end(year: int, month: int, tzinfo) -> datetime:
    if month == 12:
        return datetime(year, 12, 31, 23, 59, 59, tzinfo=tzinfo)
    return datetime(year, month + 1, 1, tzinfo=tzinfo) - timedelta(seconds=1)


def parse_fuzzy_time(text: str, now: datetime) -> Optional[FuzzyTime]:
    """Extract fuzzy, prospective, past-relative, or recurring temporal anchors."""
    now = ensure_tz(now)
    tz = now.tzinfo
    low = text.lower()

    # 1. Recurring rhythm
    m_rec = re.search(r"每(周|星期)([一二三四五六日天])(早上|上午|下午|晚上)?", text)
    if m_rec:
        wd = CN_WEEKDAY_MAP[m_rec.group(2)]
        tod = m_rec.group(3) or ""
        return FuzzyTime(
            raw_expression=m_rec.group(0),
            precision="week",
            horizon_hint="recurring",
            recurrence=f"weekly:{wd}:{tod}",
        )

    # 2. Chinese prospective weekday
    m_wd = re.search(r"(这|本|下)(周|星期)([一二三四五六日天])(上午|下午|晚上)?", text)
    if m_wd:
        prefix, _, wd_ch, tod = m_wd.groups()
        target_wd = CN_WEEKDAY_MAP[wd_ch]
        days_ahead = target_wd - now.weekday()
        if prefix == "下":
            days_ahead += 7
        elif days_ahead < 0:
            days_ahead += 7
        target_day = (now + timedelta(days=days_ahead)).replace(hour=9, minute=0, second=0, microsecond=0)
        if tod == "下午":
            start, end, prec = target_day.replace(hour=13), target_day.replace(hour=18), "exact_time"
        elif tod == "晚上":
            start, end, prec = target_day.replace(hour=19), target_day.replace(hour=23), "exact_time"
        elif tod == "上午":
            start, end, prec = target_day.replace(hour=8), target_day.replace(hour=12), "exact_time"
        else:
            start, end, prec = target_day.replace(hour=0), target_day.replace(hour=23, minute=59), "day"
        return FuzzyTime(
            raw_expression=m_wd.group(0),
            earliest=start,
            latest=end,
            precision=prec,
            horizon_hint="upcoming",
            follow_up_start=end + timedelta(hours=1),
            sunset_at=end + timedelta(days=4),
        )

    # 3. English prospective weekday
    m_en_wd = re.search(r"\b(this|next)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low)
    if m_en_wd:
        prefix, wd_name = m_en_wd.groups()
        target_wd = EN_WEEKDAY_MAP[wd_name]
        days_ahead = target_wd - now.weekday()
        if prefix == "next":
            days_ahead += 7
        elif days_ahead < 0:
            days_ahead += 7
        start = (now + timedelta(days=days_ahead)).replace(hour=0, minute=0, second=0, microsecond=0)
        end = start.replace(hour=23, minute=59)
        return FuzzyTime(
            raw_expression=m_en_wd.group(0),
            earliest=start,
            latest=end,
            precision="day",
            horizon_hint="upcoming",
            follow_up_start=end + timedelta(hours=1),
            sunset_at=end + timedelta(days=4),
        )

    # 3b. Weekend expressions BEFORE generic next/last week
    m_wknd = re.search(r"(这|本|下|上)周末", text)
    if m_wknd:
        prefix = m_wknd.group(1)
        days_to_sat = 5 - now.weekday()
        if prefix == "下":
            days_to_sat += 7
        elif prefix == "上":
            days_to_sat -= 7
        sat = (now + timedelta(days=days_to_sat)).replace(hour=0, minute=0, second=0, microsecond=0)
        sun = (sat + timedelta(days=1)).replace(hour=23, minute=59)
        is_past = prefix == "上"
        return FuzzyTime(
            raw_expression=m_wknd.group(0),
            earliest=sat,
            latest=sun,
            precision="day",
            horizon_hint="past_closed" if is_past else "upcoming",
            follow_up_start=None if is_past else sun + timedelta(hours=1),
            sunset_at=None if is_past else sun + timedelta(days=4),
        )

    # 4. Next week
    if "下周" in text or "next week" in low:
        days_to_mon = 7 - now.weekday()
        start = (now + timedelta(days=days_to_mon)).replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=6, hours=23, minutes=59)
        return FuzzyTime(
            raw_expression="下周" if "下周" in text else "next week",
            earliest=start,
            latest=end,
            precision="week",
            horizon_hint="upcoming",
            follow_up_start=end + timedelta(hours=1),
            sunset_at=end + timedelta(days=5),
        )

    # 5. Tomorrow
    if "明天" in text or "tomorrow" in low:
        start = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        end = start.replace(hour=23, minute=59)
        return FuzzyTime(
            raw_expression="明天" if "明天" in text else "tomorrow",
            earliest=start,
            latest=end,
            precision="day",
            horizon_hint="upcoming",
            follow_up_start=end + timedelta(hours=1),
            sunset_at=end + timedelta(days=3),
        )

    # 6. Seasons (strictly preserved at season granularity)
    m_season = re.search(r"(去年|今年)(春天|夏天|秋天|冬天|春|夏|秋|冬)", text)
    if m_season:
        yr_word, s_word = m_season.groups()
        year = now.year - 1 if yr_word == "去年" else now.year
        m1, m2 = SEASON_MONTHS[s_word[0]]
        start = datetime(year, m1, 1, tzinfo=tz)
        end = _month_end(year + 1 if m2 < m1 else year, m2, tz)
        return FuzzyTime(
            raw_expression=m_season.group(0),
            earliest=start,
            latest=end,
            precision="season",
            horizon_hint="past_closed",
        )

    m_en_season = re.search(r"\b(last|this)\s+(spring|summer|autumn|fall|winter)\b", low)
    if m_en_season:
        yr_word, s_word = m_en_season.groups()
        year = now.year - 1 if yr_word == "last" else now.year
        m1, m2 = SEASON_MONTHS[s_word]
        start = datetime(year, m1, 1, tzinfo=tz)
        end = _month_end(year + 1 if m2 < m1 else year, m2, tz)
        return FuzzyTime(
            raw_expression=m_en_season.group(0),
            earliest=start,
            latest=end,
            precision="season",
            horizon_hint="past_closed",
        )

    # 7. Past relative expressions (ZH + EN)
    if "上个月" in text or "last month" in low:
        year = now.year if now.month > 1 else now.year - 1
        month = now.month - 1 if now.month > 1 else 12
        return FuzzyTime(
            raw_expression="上个月" if "上个月" in text else "last month",
            earliest=datetime(year, month, 1, tzinfo=tz),
            latest=_month_end(year, month, tz),
            precision="month",
            horizon_hint="past_closed",
        )

    m_en_last_wd = re.search(r"\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low)
    if m_en_last_wd:
        target_wd = EN_WEEKDAY_MAP[m_en_last_wd.group(1)]
        days_back = (now.weekday() - target_wd) % 7 or 7
        d = (now - timedelta(days=days_back)).replace(hour=0, minute=0, second=0, microsecond=0)
        return FuzzyTime(
            raw_expression=m_en_last_wd.group(0),
            earliest=d,
            latest=d.replace(hour=23, minute=59),
            precision="day",
            horizon_hint="past_closed",
        )

    en_num_map = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
    m_en_days_ago = re.search(r"\b(\d+|a|one|two|three|four|five|six|seven)\s+days?\s+ago\b", low)
    if m_en_days_ago:
        raw_n = m_en_days_ago.group(1)
        n_days = en_num_map.get(raw_n, int(raw_n) if raw_n.isdigit() else 1)
        d = (now - timedelta(days=n_days)).replace(hour=0, minute=0, second=0, microsecond=0)
        return FuzzyTime(
            raw_expression=m_en_days_ago.group(0),
            earliest=d,
            latest=d.replace(hour=23, minute=59),
            precision="day",
            horizon_hint="past_closed",
        )

    m_en_weeks_ago = re.search(r"\b(\d+|a|one|two|three|four)\s+weeks?\s+ago\b", low)
    if m_en_weeks_ago:
        raw_n = m_en_weeks_ago.group(1)
        n_wks = en_num_map.get(raw_n, int(raw_n) if raw_n.isdigit() else 1)
        d = (now - timedelta(days=7 * n_wks)).replace(hour=0, minute=0, second=0, microsecond=0)
        return FuzzyTime(
            raw_expression=m_en_weeks_ago.group(0),
            earliest=d - timedelta(days=3),
            latest=d + timedelta(days=3),
            precision="week",
            horizon_hint="past_closed",
        )

    if "两周前" in text:
        d = (now - timedelta(days=14)).replace(hour=0, minute=0, second=0, microsecond=0)
        return FuzzyTime(
            raw_expression="两周前",
            earliest=d - timedelta(days=3),
            latest=d + timedelta(days=3),
            precision="week",
            horizon_hint="past_closed",
        )
    if "上周" in text or "last week" in low:
        d = (now - timedelta(days=7)).replace(hour=0, minute=0, second=0, microsecond=0)
        return FuzzyTime(
            raw_expression="上周" if "上周" in text else "last week",
            earliest=d - timedelta(days=3),
            latest=d + timedelta(days=3),
            precision="week",
            horizon_hint="past_closed",
        )
    if "前天" in text or "the day before yesterday" in low:
        d = (now - timedelta(days=2)).replace(hour=0, minute=0, second=0, microsecond=0)
        return FuzzyTime(
            raw_expression="前天" if "前天" in text else "the day before yesterday",
            earliest=d,
            latest=d.replace(hour=23, minute=59),
            precision="day",
            horizon_hint="past_closed",
        )
    if "昨晚" in text or "昨天" in text or "yesterday" in low:
        d = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return FuzzyTime(
            raw_expression="昨晚" if "昨晚" in text else ("昨天" if "昨天" in text else "yesterday"),
            earliest=d,
            latest=d.replace(hour=23, minute=59),
            precision="day",
            horizon_hint="past_closed",
        )
    return None


def compute_adaptive_heat(item: MemoryItem, now: datetime) -> float:
    """Category-aware exponential half-life decay. Hard boundaries never decay."""
    now = ensure_tz(now)
    hl = item.half_life_days
    if hl is None or item.category == "hard_boundary":
        return 1.0
    anchor = ensure_tz(item.last_confirmed_at or item.observed_at)
    elapsed_days = max(0.0, (now - anchor).total_seconds() / 86400.0)
    evidence_bonus = 1.0 + 0.15 * max(0, len(item.evidence_chunks) - 1)
    effective_hl = max(0.5, hl * evidence_bonus)
    return round(math.pow(0.5, elapsed_days / effective_hl), 4)


def advance_item_temporal_state(item: MemoryItem, now: datetime) -> bool:
    """Deterministic state transition for prospective horizons & adaptive decay."""
    now = ensure_tz(now)
    changed = False

    if item.status == "active" and item.horizon in ("upcoming", "open_loop") and item.sunset_at:
        if now > ensure_tz(item.sunset_at):
            item.horizon = "past_closed"
            item.status = "archived"
            item.valid_to = ensure_tz(item.sunset_at)
            changed = True

    new_heat = compute_adaptive_heat(item, now)
    if abs(new_heat - item.heat_score) >= 0.01:
        item.heat_score = new_heat
        changed = True

    if item.status == "active" and item.category == "transient_mood" and item.heat_score < 0.25:
        item.status = "archived"
        changed = True

    if changed:
        item.revision += 1
    return changed


def _human_delta(target: datetime, now: datetime) -> str:
    delta_days = (target.date() - now.date()).days
    wd = WEEKDAY_ZH[target.weekday()]
    if delta_days == 0:
        return f"今天（{wd}）"
    if delta_days == 1:
        return f"明天（{wd}）"
    if delta_days == 2:
        return f"后天（{wd}）"
    if delta_days == -1:
        return f"昨天（{wd}）"
    if delta_days == -2:
        return f"前天（{wd}）"
    if 2 < delta_days <= 14:
        return f"{delta_days} 天后（{wd}）"
    if -14 <= delta_days < -2:
        return f"{-delta_days} 天前（{wd}）"
    if delta_days > 14:
        return f"约 {round(delta_days / 7)} 周后"
    abs_d = -delta_days
    if abs_d < 45:
        return f"约 {round(abs_d / 7)} 周前"
    if abs_d < 330:
        return f"约 {round(abs_d / 30)} 个月前"
    return f"约 {abs_d / 365:.1f} 年前"


def format_relative_time(item: MemoryItem, now: datetime) -> str:
    """Render deterministic exact-date + dynamic relative time label."""
    now = ensure_tz(now)
    obs = ensure_tz(item.observed_at)
    if obs > now + timedelta(minutes=2):
        obs_str = f"记录于 {obs.strftime('%Y-%m-%d')}（晚于当前时钟）"
    else:
        obs_str = f"{obs.strftime('%Y-%m-%d')} · {_human_delta(obs, now)}提到"

    parts = [obs_str]
    if item.category == "hard_boundary":
        parts.append("永久硬约束（永不衰减）")
        return " · ".join(parts)

    if item.horizon == "recurring" and item.recurrence:
        parts.append(f"周期节律：{item.event_raw or item.recurrence}")
        return " · ".join(parts)

    if item.event_precision in ("season", "year", "life_phase") and item.event_raw:
        parts.append(f"模糊时间：{item.event_raw}（勿编造精确日期）")
    elif item.event_earliest:
        ev = ensure_tz(item.event_earliest)
        ev_date = f"{ev.strftime('%Y-%m-%d')} " if item.event_precision in ("exact_time", "day") else ""
        if item.horizon == "upcoming":
            if item.sunset_at and now > ensure_tz(item.sunset_at):
                parts.append(f"原定 {ev_date}{_human_delta(ev, now)}（已过日落期）")
            elif item.follow_up_start and now >= ensure_tz(item.follow_up_start):
                parts.append(f"原定 {ev_date}{_human_delta(ev, now)} · 正处事后自然关切窗口")
            else:
                parts.append(f"{ev_date}{_human_delta(ev, now)}发生 · 即将到来")
        else:
            parts.append(f"发生于 {ev_date}{_human_delta(ev, now)}")

    if item.status == "archived":
        parts.append("已归档淡化")
    elif item.status == "superseded":
        parts.append("历史阶段（已被更新）")
    elif item.status == "disputed":
        parts.append("存在未解冲突（待温和核实）")

    return " · ".join(parts)
