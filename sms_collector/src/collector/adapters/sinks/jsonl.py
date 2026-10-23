from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from ...domain import Candidate


class JsonlSink:
    """Все кандидаты с оригинальным текстом и полным происхождением (для аудита и отчёта)."""

    def __init__(self, path: Path):
        self._path = Path(path)

    def write(self, candidates: Sequence[Candidate]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as f:
            for c in candidates:
                record = {
                    "pool_id": c.pool_id,
                    "text": c.message.text,
                    "masked_text": c.masked_text,
                    "prior_label": c.message.prior_label,
                    "provenance": asdict(c.message.provenance),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
