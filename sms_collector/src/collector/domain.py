from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Label = Literal["spam", "ham"]


@dataclass(frozen=True)
class Provenance:
    """Происхождение сообщения: ТЗ требует URL, дату обращения и лицензию."""

    source: str
    url: str
    accessed_at: str  # ISO-8601, UTC
    license: str
    citation: str
    source_id: str = ""
    published_at: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RawMessage:
    text: str
    prior_label: Label  # метка-подсказка от источника; аннотаторам не показывается
    provenance: Provenance


@dataclass
class Candidate:
    """Сообщение, прошедшее фильтры и дедупликацию."""

    message: RawMessage
    key: str  # нормализованный текст, по нему идёт дедупликация
    masked_text: str
    pool_id: str | None = None  # заполняется только у попавших в слепой пул
