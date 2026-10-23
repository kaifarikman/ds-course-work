from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_STAMP = "%Y%m%dT%H%M%SZ"


@dataclass(frozen=True)
class Snapshot:
    path: Path
    accessed_at: str  # ISO-8601, UTC


class RawStore:
    """Неизменяемые снимки сырых ответов: <root>/<source>/<метка времени>/<name> + .sha256."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def put(self, source: str, name: str, data: bytes, now: datetime | None = None) -> Path:
        now = now or datetime.now(timezone.utc)
        folder = self.root / source / now.strftime(_STAMP)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        if path.exists():
            raise FileExistsError(f"снимок неизменяем, файл уже есть: {path}")
        path.write_bytes(data)
        (folder / f"{name}.sha256").write_text(hashlib.sha256(data).hexdigest() + "\n")
        return path

    def snapshots(self, source: str, name: str) -> list[Snapshot]:
        """Все снимки файла, от старых к новым; контрольная сумма проверяется при чтении."""
        result = []
        base = self.root / source
        for folder in sorted(base.glob("*")) if base.exists() else []:
            path = folder / name
            if not path.is_file():
                continue
            sidecar = folder / f"{name}.sha256"
            if sidecar.exists() and sidecar.read_text().strip() != _sha256_file(path):
                raise ValueError(f"контрольная сумма не совпала: {path}")
            stamp = datetime.strptime(folder.name, _STAMP).replace(tzinfo=timezone.utc)
            result.append(Snapshot(path, stamp.strftime("%Y-%m-%dT%H:%M:%SZ")))
        return result

    def latest(self, source: str, name: str) -> Snapshot:
        found = self.snapshots(source, name)
        if not found:
            raise FileNotFoundError(
                f"нет сырых данных {source}/{name}; сначала выполните `sms-collector fetch`"
            )
        return found[-1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
