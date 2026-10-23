from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from .domain import RawMessage
from .normalize import strip_urls

DetectorFactory.seed = 0  # детерминированный результат между запусками
_MIN_WORDS_FOR_DETECTOR = 5
_MIN_P_ENGLISH = 0.5


@dataclass(frozen=True)
class FilterConfig:
    min_chars: int = 10
    max_chars: int = 500
    min_ascii_ratio: float = 0.9
    min_alpha_ratio: float = 0.5
    ocr_min_alpha_ratio: float = 0.65


# Служебные слова английского и SMS-сленга. Ни одного в тексте — признак другого языка или OCR-обрывка.
_ENGLISH_WORDS = frozenset("""
a an the and or but if of to in on at by for with from as is are was were be been am do does did
have has had will would can could should not no yes it its this that these those i me my we our you
your u ur he she they them his her their what when where who how why which there here so up out
now just get got go going come see ok okay pls please thanks thank hi hello dear
""".split())
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def _ratio(count: int, total: int) -> float:
    return count / total if total else 0.0


def _p_english(text: str) -> float:
    try:
        return next((x.prob for x in detect_langs(text) if x.lang == "en"), 0.0)
    except LangDetectException:
        return 0.0


def _looks_english(text: str) -> bool:
    words = _WORD.findall(text.lower())
    if len(words) < 3:
        return False
    if len(words) < _MIN_WORDS_FOR_DETECTOR:  # короткие тексты детектор определяет плохо
        return any(w in _ENGLISH_WORDS for w in words)
    return _p_english(text) >= _MIN_P_ENGLISH


def check(msg: RawMessage, cfg: FilterConfig) -> str | None:
    """Возвращает причину отбраковки или None, если сообщение подходит."""
    text = msg.text.strip()
    if not text:
        return "empty"
    if len(text) < cfg.min_chars:
        return "too_short"
    if len(text) > cfg.max_chars:
        return "too_long"

    if "�" in text:
        return "encoding_noise"

    visible = [c for c in text if not c.isspace()]
    alpha_ratio = _ratio(sum(c.isalpha() for c in visible), len(visible))
    if alpha_ratio < cfg.min_alpha_ratio:
        return "low_alpha"
    if sum(c.isalpha() for c in strip_urls(text)) < 5:
        return "url_only"

    if msg.provenance.extra.get("smsType") == "image":
        if alpha_ratio < cfg.ocr_min_alpha_ratio:
            return "ocr_noise"

    # Язык определяем грубо: латиница, доля ASCII и детектор. Окончательно отсев остаётся за разметчиками.
    if any(c.isalpha() and not unicodedata.name(c, "").startswith("LATIN") for c in text):
        return "non_english"
    if _ratio(sum(c.isascii() for c in text), len(text)) < cfg.min_ascii_ratio:
        return "non_english"
    if not _looks_english(text):
        return "non_english"
    return None
