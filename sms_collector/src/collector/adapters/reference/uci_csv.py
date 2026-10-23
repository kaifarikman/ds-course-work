from __future__ import annotations

import csv
import io
from typing import Iterator

from ...ports import Fetcher
from ...rawstore import RawStore, sha256_bytes

_RAW_NAME = "sms-spam-collection.csv"


class SmsSpamCollectionCsv:
    """Базовый датасет (codesignal/sms-spam-collection): с ним сверяются кандидаты."""

    name = "uci_codesignal"

    def __init__(self, store: RawStore, fetch: Fetcher, url: str, sha256: str | None = None):
        self._store, self._fetch, self._url, self._sha256 = store, fetch, url, sha256

    def fetch_raw(self) -> None:
        data = self._fetch(self._url, None)
        if self._sha256 and sha256_bytes(data) != self._sha256:
            raise ValueError("базовый датасет: контрольная сумма не совпала с ожидаемой")
        self._store.put(self.name, _RAW_NAME, data)

    def texts(self) -> Iterator[str]:
        snap = self._store.latest(self.name, _RAW_NAME)
        # newline="" нужен CSV-парсеру: в файле есть многострочное сообщение
        with io.open(snap.path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("message"):
                    yield row["message"]
