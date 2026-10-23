from __future__ import annotations

import csv
import io
import zipfile
from typing import Iterator, Mapping

from ...domain import Provenance, RawMessage
from ...ports import Fetcher
from ...rawstore import RawStore

_RAW_NAME = "dataset.zip"


class MendeleySource:
    """Mishra & Soni 2022: запасной источник spam. Метки источника приводятся к нашим через label_map."""

    name = "mendeley"

    def __init__(self, store: RawStore, fetch: Fetcher, url: str, license: str, citation: str,
                 label_map: Mapping[str, str], landing_url: str = ""):
        self._store, self._fetch, self._url = store, fetch, url
        self._license, self._citation = license, citation
        self._label_map = {k.lower(): v for k, v in label_map.items()}
        self._landing = landing_url or url

    def fetch_raw(self) -> None:
        self._store.put(self.name, _RAW_NAME, self._fetch(self._url, None))

    def read(self) -> Iterator[RawMessage]:
        snap = self._store.latest(self.name, _RAW_NAME)
        with zipfile.ZipFile(snap.path) as zf:
            member = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            raw = zf.read(member)
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = raw.decode("cp1252")
        for i, row in enumerate(csv.DictReader(io.StringIO(content))):
            label = self._label_map.get((row.get("LABEL") or "").strip().lower())
            text = row.get("TEXT")
            if label is None or not text:
                continue
            yield RawMessage(
                text=text,
                prior_label=label,  # type: ignore[arg-type]
                provenance=Provenance(
                    source=self.name,
                    url=self._landing,
                    accessed_at=snap.accessed_at,
                    license=self._license,
                    citation=self._citation,
                    source_id=str(i),
                    extra={"original_label": row.get("LABEL")},
                ),
            )
