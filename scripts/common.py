"""Общие пути, константы протокола и чтение/запись файлов для всех этапов."""
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from functools import cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/coursework"
MANIFESTS = ROOT / "manifests"
RESULTS = ROOT / "results"
PROTOCOL_PATH = ROOT / "configs/protocol.yaml"
CLASSES = ("car", "person", "traffic light", "traffic sign")
FOLDS = tuple(f"fold{i}" for i in range(1, 6))
SPLITS = (*FOLDS, "final")  # пять фолдов кросс-валидации и финальное обучение на всей разработке
# шесть вариантов обучающей выборки из задания: 1 base, 2 real, 3 synthetic_small, 4 combined_small, 5 synthetic, 6 combined
MODES = ("base", "real", "synthetic_small", "combined_small", "synthetic", "combined")
WITH_REAL = ("real", "combined", "combined_small")
WITH_SYNTHETIC = ("synthetic", "combined")
WITH_SMALL_SYNTHETIC = ("synthetic_small", "combined_small")


@cache
def protocol():
    return yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))


def annotation_protocol():
    """Ручные разметчики, независимая проверка моделью и проверка синтетики."""
    return protocol()["annotation"]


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


def write_yolo(path, boxes):
    """Пишет YOLO-метки: boxes — (класс, x_центра, y_центра, ширина, высота) в долях кадра."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [" ".join([str(k), *(f"{v:.8f}" for v in rect)]) for k, *rect in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def read_yolo(path):
    """Читает YOLO-метки: список (класс, x_центра, y_центра, ширина, высота)."""
    boxes = []
    for line in path.read_text().splitlines():
        k, *rect = line.split()
        boxes.append((int(k), *map(float, rect)))
    return boxes


def iou(a, b):
    """IoU двух рамок (x1, y1, x2, y2); 0, если объединение пусто."""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def krippendorff_nominal(pairs):
    """Альфа Крипендорфа для двух разметчиков, номинальная шкала, без пропусков."""
    observed = Counter()
    for a, b in pairs:
        observed[(a, b)] += 1
        observed[(b, a)] += 1
    totals = Counter()
    for (a, _), v in observed.items():
        totals[a] += v
    n = sum(totals.values())
    d_o = sum(v for (a, b), v in observed.items() if a != b) / n
    d_e = sum(totals[a] * totals[b] for a in totals for b in totals if a != b) / (n * (n - 1))
    return 1 - d_o / d_e
