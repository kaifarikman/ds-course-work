"""Shared paths and reproducible file IO for the coursework."""
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/coursework"
MANIFESTS = ROOT / "manifests"
RESULTS = ROOT / "results"
CLASSES = ("car", "person", "traffic light", "traffic sign")


def annotation_protocol():
    """Manual annotators, the independent model check and synthetic data review."""
    import yaml
    return yaml.safe_load((ROOT / "configs/protocol.yaml").read_text(encoding="utf-8"))["annotation"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save_json(path, value):
    def write(stream):
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    atomic_write(path, write)


def save_csv(path, rows, fields=None):
    rows = list(rows)
    columns = fields or list(rows[0])
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)
