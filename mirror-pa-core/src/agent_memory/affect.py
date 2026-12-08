"""Zero-latency conversational affect detector & emotional valence classifier."""
from __future__ import annotations

from typing import Literal

AffectTone = Literal["distressed", "anxious", "frustrated", "tired", "positive_relief", "neutral"]

AFFECT_LEXICON: dict[AffectTone, tuple[str, ...]] = {
    "distressed": (
        "崩溃", "崩了", "想哭", "难受", "委屈", "绝望", "熬不住", "过街老鼠", "窒息", "透不过气",
        "心碎", "压抑", "孤独", "空落落", "难以启齿", "煎熬", "heartbroken", "devastated", "overwhelmed",
    ),
    "anxious": (
        "焦虑", "失眠", "睡不着", "紧张", "担心", "害怕", "慌", "压力大", "提心吊胆", "心慌",
        "anxious", "stressed", "nervous", "insomnia", "worried",
    ),
    "frustrated": (
        "烦死了", "气死", "受不了", "闹掰", "讨厌", "谈黄了", "泄气", "窝火", "心烦", "想离职",
        "憋屈", "无语", "frustrated", "annoyed", "furious", "fed up",
    ),
    "tired": (
        "好累", "太累", "疲惫", "耗神", "筋疲力尽", "撑不住", "累瘫", "困死了", "有点累", "累在",
        "exhausted", "burned out", "burnout", "drained",
    ),
    "positive_relief": (
        "松口气", "松了一口气", "搞定了", "拿下了", "太爽了", "好开心", "开心", "成就感", "过审", "顺利",
        "挺可爱", "治愈", "舒服多了", "踏实", "高兴", "轻松", "热血", "relieved", "excited", "happy", "proud", "grateful",
    ),
    "neutral": (),
}

AFFECT_ZH_LABEL: dict[str, str] = {
    "distressed": "低落/承压",
    "anxious": "焦虑/紧张",
    "frustrated": "烦躁/受挫",
    "tired": "疲惫/消耗",
    "positive_relief": "舒缓/积极",
    "neutral": "平稳",
}

NEGATIVE_AFFECTS = frozenset({"distressed", "anxious", "frustrated", "tired"})
POSITIVE_AFFECTS = frozenset({"positive_relief"})


def detect_affect_tone(text: str) -> AffectTone:
    """Fast deterministic affect classifier (0 ms) for Episode grounding & Gate Check 4."""
    low = text.lower()
    scores: dict[AffectTone, int] = {}
    for tone in ("distressed", "anxious", "frustrated", "tired", "positive_relief"):
        hits = sum(1 for kw in AFFECT_LEXICON[tone] if kw in low)
        if hits > 0:
            scores[tone] = hits
    if not scores:
        return "neutral"
    return max(scores.items(), key=lambda kv: (kv[1], 1 if kv[0] == "positive_relief" else 0))[0]


def affect_valence(tone: str) -> Literal["negative", "positive", "neutral"]:
    if tone in NEGATIVE_AFFECTS:
        return "negative"
    if tone in POSITIVE_AFFECTS:
        return "positive"
    return "neutral"


def is_emotional_expression(text: str) -> bool:
    """True when the utterance primarily expresses a felt emotion/mood rather than an objective fact."""
    tone = detect_affect_tone(text)
    if tone == "neutral":
        return False
    factual_anchors = (
        "不想再提", "别再提", "不要再提", "别提", "禁止", "不要修改",
        "搬去", "搬到", "搬回", "住在", "戒咖啡", "改喝", "说错了", "纠正一下",
        "本周五", "下周", "明天", "去年春天", "考试", "预批", "美元", "万",
    )
    if any(k in text for k in factual_anchors):
        return False
    return True
