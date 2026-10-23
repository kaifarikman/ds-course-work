from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from typing import Iterator

from ...domain import Provenance, RawMessage
from ...ports import Fetcher
from ...rawstore import RawStore, sha256_bytes

_RAW_NAME = "corpus.zip"


class NusSource:
    """NUS SMS Corpus (ham). Берём только годы после выхода UCI, чтобы меньше пересекаться с базой."""

    name = "nus"

    def __init__(self, store: RawStore, fetch: Fetcher, url: str, license: str, citation: str,
                 years: tuple[int, int] = (2012, 2015), label: str = "ham",
                 expected_sha256: str | None = None):
        self._store, self._fetch, self._url = store, fetch, url
        self._license, self._citation = license, citation
        self._years, self._label, self._expected = years, label, expected_sha256

    def fetch_raw(self) -> None:
        data = self._fetch(self._url, None)
        if self._expected and sha256_bytes(data) != self._expected:
            raise ValueError("NUS: контрольная сумма архива не совпала с ожидаемой")
        self._store.put(self.name, _RAW_NAME, data)

    def read(self) -> Iterator[RawMessage]:
        snap = self._store.latest(self.name, _RAW_NAME)
        lo, hi = self._years
        with zipfile.ZipFile(snap.path) as zf:
            member = next(n for n in zf.namelist() if n.lower().endswith(".xml"))
            with zf.open(member) as f:
                for _, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag != "message":
                        continue
                    text = elem.findtext("text")
                    cm = elem.find("collectionMethod")
                    time = cm.get("time", "") if cm is not None else ""
                    year = int(time[:4]) if time[:4].isdigit() else None
                    msg_id = elem.get("id", "")
                    elem.clear()
                    if not text or year is None or not lo <= year <= hi:
                        continue
                    yield RawMessage(
                        text=text,
                        prior_label=self._label,  # type: ignore[arg-type]
                        provenance=Provenance(
                            source=self.name,
                            url=self._url,
                            accessed_at=snap.accessed_at,
                            license=self._license,
                            citation=self._citation,
                            source_id=msg_id,
                            published_at=time,
                        ),
                    )
