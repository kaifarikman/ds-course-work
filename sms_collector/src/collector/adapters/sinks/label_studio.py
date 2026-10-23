from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from ...domain import Candidate

LABEL_CONFIG = """<View>
  <Text name="text" value="$text"/>
  <Choices name="label" toName="text" choice="single" showInline="true">
    <Choice value="spam"/>
    <Choice value="ham"/>
  </Choices>
</View>
"""

_PROVENANCE_COLUMNS = [
    "pool_id", "prior_label", "source", "source_id", "url", "accessed_at",
    "published_at", "license", "citation", "text",
]


class LabelStudioSink:
    """Слепой пул для Label Studio (без источника и без метки) + закрытая таблица происхождения."""

    def __init__(self, out_dir: Path):
        self._dir = Path(out_dir)

    def write(self, candidates: Sequence[Candidate]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        tasks = [
            {"data": {"pool_id": c.pool_id, "text": c.masked_text}}
            for c in sorted(candidates, key=lambda c: c.pool_id or "")
        ]
        (self._dir / "pool.json").write_text(
            json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (self._dir / "label_config.xml").write_text(LABEL_CONFIG, encoding="utf-8")
        with (self._dir / "provenance.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=_PROVENANCE_COLUMNS)
            w.writeheader()
            for c in sorted(candidates, key=lambda c: c.pool_id or ""):
                p = c.message.provenance
                w.writerow({
                    "pool_id": c.pool_id, "prior_label": c.message.prior_label,
                    "source": p.source, "source_id": p.source_id, "url": p.url,
                    "accessed_at": p.accessed_at, "published_at": p.published_at,
                    "license": p.license, "citation": p.citation, "text": c.message.text,
                })
