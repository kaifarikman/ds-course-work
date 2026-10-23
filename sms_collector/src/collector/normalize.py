from __future__ import annotations

import re
import unicodedata

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|info|io|co|ly|me|us|uk|top|xyz|cc|ru|cn|site|online|link|click|app|page)\b(?:/\S*)?",
    re.IGNORECASE,
)
_PHONE = re.compile(r"(?<![\w])\+?\d[\d\s\-().]{6,}\d(?![\w])")
_DIGITS = re.compile(r"\d+")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")


_INVISIBLE = re.compile("[​-‏⁠﻿­]")


def collapse_ws(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


def strip_invisible(text: str) -> str:
    """Символы нулевой ширины спамеры вставляют, чтобы обмануть фильтры; разметчикам они не нужны."""
    return _INVISIBLE.sub("", text)


def dedup_key(text: str) -> str:
    """Нормализация для поиска дублей: регистр, юникод, числа и знаки не влияют на ключ."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = _URL.sub(" url ", t)
    t = _DIGITS.sub("0", t)
    t = _NON_ALNUM.sub(" ", t)
    return collapse_ws(t)


def mask_pii(text: str) -> str:
    """Маскировка email, ссылок и телефонов. Вызывать после дедупликации, а не до неё."""
    t = _EMAIL.sub("<EMAIL>", text)
    t = _URL.sub("<URL>", t)
    t = _PHONE.sub("<PHONE>", t)
    return t


def strip_urls(text: str) -> str:
    return _URL.sub("", text)
