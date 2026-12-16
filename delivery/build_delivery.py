"""Упаковка итоговых датасетов в delivery/sms.zip и delivery/road.zip с SHA256SUMS для каждого архива.

Кадры BDD100K, их разметка и производные не распространяются (лицензия BDD100K): дорожный архив хранит
их идентификаторы, разбиения, параметры синтеза и порядок воссоздания.
"""

import csv
import hashlib
import io
import json
import zipfile

from coursework.common import CACHE, ROOT

OUT = ROOT / "delivery"

SMS_SOURCES = """# Источники SMS (дата обращения 23.10.2026)

| Коллекция | URL | Лицензия / условия | В архиве |
|---|---|---|---|
| SMS Spam Collection (Almeida, Gómez Hidalgo), копия codesignal/sms-spam-collection rev 93ffab6f | https://huggingface.co/datasets/codesignal/sms-spam-collection ; https://archive.ics.uci.edu/dataset/228/sms+spam+collection | CC BY 4.0 | снимок CSV, база |
| NUS SMS Corpus (Chen, Kan) | https://github.com/kite1988/nus-sms-corpus | public domain (по архивной копии сайта корпуса), с цитированием | снимок архива, ham-дополнение |
| SMS Phishing Dataset (Mishra, Soni), Mendeley Data | https://data.mendeley.com/datasets/f45bkkt8pr | CC BY 4.0 | снимок архива, spam-дополнение |
| SmishTank (Timko, Rahman) | https://smishtank.com | условия передачи не указаны | не включён; 30 размеченных сообщений исключены |

Аннотатор № 1 — Амир Князев, аннотатор № 2 — Егор Барышников.
В `annotation/manual_annotations.json` хранится общая ручная разметка двух участников.
Её сравнили с независимыми ответами Qwen3:8B в `quality/sms_qwen_annotation.csv`.

Синтетические SMS (`manifests/synthetic_*.csv`) созданы локальной моделью qwen3:8b (Ollama) и словарными заменами
из обучающих SMS соответствующего разбиения. Метка наследуется от исходного сообщения (`parent`).
Модель Qwen проверила 50 пар сообщений (`quality/sms_synthetic_review.csv`).
"""

ROAD_README = """# Набор дорожных кадров

* `manifests/base.csv`, `splits.csv` — 3 000 кадров официального train и 500 кадров val BDD100K (ID, хеши, классы,
  фолды). Сами кадры и аннотации BDD100K лицензией не разрешено распространять: получить их с
  https://bdd-data.berkeley.edu (набор 100K images + labels) и выполнить `coursework/prepare/prepare_bdd.py` из репозитория —
  скрипт сверяет SHA-256 каждого кадра с `base.csv`.
* `manifests/synthetic_pool.csv`, `synthetic_<split>.csv` — 6 000 производных кадров (родитель, seed, параметры,
  SHA-256 пикселей) и выборка 3 500 на разбиение; восстанавливаются детерминированно `coursework/synthesis/synthesize_road.py`.

Аннотатор № 1 — Амир Князев, аннотатор № 2 — Егор Барышников.
Оба участника вручную проверили и исправили рамки. Их общая разметка хранится в файлах `manual_annotations.json`.

Состав `real/`:

* `real/own/` — собственные фотографии (авторы — участники пары), экспорт разметки Label Studio, YOLO-метки.
* `real/openimages/` — 55 фотографий Open Images V7 (лицензия CC BY 2.0, автор и страница каждой фотографии в
  `attribution.csv`), экспорт разметки, правки участников, YOLO-метки. Принятые кадры — `manifests/real.csv`.
* `annotation/` — инструкция (codebook).
* `quality/` — независимые ответы Qwen2.5-VL:7B и метрики согласия с разметкой участников.
Qwen проверила 40 пар исходных и преобразованных кадров (`quality/road_pairs.csv`).
Классы YOLO: 0 car, 1 person, 2 traffic light, 3 traffic sign.
"""


def pack(name, files, extra):
    path = OUT / f"{name}.zip"
    sums = []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, src in sorted(files.items()):
            data = src.read_bytes()
            z.writestr(arc, data)
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {arc}")
        for arc, text in extra.items():
            data = text.encode()
            z.writestr(arc, data)
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {arc}")
        z.writestr("SHA256SUMS", "\n".join(sums) + "\n")
    return path


HIDDEN = "[текст SmishTank не распространяется]"


def redacted_annotation():
    """Annotation files with SmishTank message texts removed (redistribution terms unknown)."""
    folder = ROOT / "data/sms/annotation"
    with (folder / "provenance.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    secret = {r["pool_id"] for r in rows if r["source"] == "smishtank"}
    for r in rows:
        if r["pool_id"] in secret:
            r["text"] = HIDDEN
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    files = {"annotation/provenance.csv": out.getvalue()}
    for name in ("pool.json", "manual_annotations.json"):
        tasks = json.loads((folder / name).read_text(encoding="utf-8"))
        for t in tasks:
            if t["data"]["pool_id"] in secret:
                t["data"]["text"] = HIDDEN
        files[f"annotation/{name}"] = json.dumps(tasks, ensure_ascii=False, indent=1)
    return files


def tree(root, prefix, pattern="*"):
    root = ROOT / root
    return {f"{prefix}/{p.relative_to(root)}": p for p in root.rglob(pattern) if p.is_file() and p.name != ".DS_Store"}


def main():
    OUT.mkdir(exist_ok=True)
    sms = {}
    sms.update(tree("manifests/sms", "manifests", "*.csv"))
    sms["annotation/label_config.xml"] = ROOT / "data/sms/annotation/label_config.xml"
    for sub in ("uci_codesignal", "nus", "mendeley"):
        sms.update(tree(f"data/sms/raw/{sub}", f"raw/{sub}"))
    sms["annotation/codebook.md"] = ROOT / "docs/annotation-codebook.md"
    for f in (
        "sms_qwen_annotation.csv",
        "sms_agreement.json",
        "sms_synthesis.json",
        "sms_synthetic_review.csv",
        "sms_synthetic_quality.json",
    ):
        if (ROOT / "results" / f).exists():
            sms[f"quality/{f}"] = ROOT / "results" / f
    sms["synthesis/llm_responses.sqlite"] = CACHE / "sms_llm.sqlite"
    road = {}
    road.update(tree("manifests/road", "manifests", "*.csv"))
    road.update(tree("data/photos/raw", "real/own/raw"))
    road.update(tree("data/photos/annotation", "real/own/annotation"))
    road.update(tree("data/derived/own/labels", "real/own/labels_yolo"))
    road.update(tree("data/photos/openimages", "real/openimages"))
    road.update(tree("data/derived/openimages/labels", "real/openimages/labels_yolo"))
    road["quality/road_pairs.csv"] = ROOT / "results/review/road_pairs.csv"
    road["annotation/codebook.md"] = ROOT / "docs/annotation-codebook.md"
    for f in (
        "photo_qwen_annotation.csv",
        "photo_agreement.json",
        "road_synthesis.json",
        "road_coverage.csv",
        "road_synthetic_quality.json",
        "openimages_audit.json",
    ):
        if (ROOT / "results" / f).exists():
            road[f"quality/{f}"] = ROOT / "results" / f
    paths = [
        pack("sms", sms, {"SOURCES.md": SMS_SOURCES, **redacted_annotation()}),
        pack("road", road, {"README.md": ROAD_README}),
    ]
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in paths]
    (OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    for p in paths:
        print(p.name, round(p.stat().st_size / 2**20, 1), "MiB")


if __name__ == "__main__":
    main()
