from __future__ import annotations

from typing import Callable, Iterator, Mapping, Protocol, Sequence

from .domain import Candidate, RawMessage

# Сетевой доступ внедряется в адаптеры снаружи: в тестах он подменяется заглушкой.
Fetcher = Callable[[str, Mapping[str, str] | None], bytes]


class MessageSource(Protocol):
    """Источник сообщений. Работа разделена на два шага:
    fetch_raw — сеть → <data-dir>/raw (неизменяемые снимки), read — <data-dir>/raw → сообщения (без сети).
    """

    name: str

    def fetch_raw(self) -> None: ...

    def read(self) -> Iterator[RawMessage]: ...


class ReferenceCorpus(Protocol):
    """Базовый корпус, с которым сравниваем кандидатов при дедупликации."""

    def fetch_raw(self) -> None: ...

    def texts(self) -> Iterator[str]: ...


class CandidateSink(Protocol):
    def write(self, candidates: Sequence[Candidate]) -> None: ...
