"""Воспроизведение выборки для проверки и выделение готовых парных панелей для отчёта."""

import random
from collections import Counter

from PIL import Image

from coursework.common import MANIFESTS, RESULTS, annotation_protocol, read_csv, save_csv


def index(path):
    return {r["id"]: r for r in read_csv(path)}


def main():
    out = RESULTS / "review"
    out.mkdir(exist_ok=True)
    sms = MANIFESTS / "sms"
    reviewer = annotation_protocol()["synthetic"]["reviewer"]
    review = index(RESULTS / "sms_synthetic_review.csv")
    reviewers = {r["reviewer"] for r in review.values()}
    if reviewers != {reviewer}:
        raise ValueError(f"проверяющие в sms_synthetic_review.csv {reviewers} не совпадают с protocol.yaml: {reviewer}")
    generated = index(sms / "synthetic_final.csv")
    base = index(sms / "base.csv")
    verdicts = Counter(r["verdict"] for r in review.values())
    if verdicts != {"ok": 42, "minor": 5, "meaning-changed": 3}:
        raise ValueError(f"итоги проверки изменились: {dict(verdicts)}; обновите цифры в отчёте")
    for key, r in review.items():
        g = generated[key]
        original = base[g["parent"]]
        assert original["text"] == r["parent"] and g["text"] == r["synthetic"]
        assert original["label"] == g["label"] == r["label"] and r["label_preserved"] == "yes"
    real = index(sms / "real.csv")
    excluded = index(sms / "excluded.csv")
    conflicts = []
    for r in read_csv(RESULTS / "sms_qwen_annotation.csv"):
        if r["manual_label"] == r["qwen_label"]:
            continue
        key = r["id"]
        assert (key in real) != (key in excluded)
        conflicts.append(
            dict(
                id=key,
                manual_label=r["manual_label"],
                qwen_label=r["qwen_label"],
                training_label=real.get(key, {}).get("label", ""),
                exclusion_reason=excluded.get(key, {}).get("reason", ""),
            )
        )
    assert len(conflicts) == 6
    save_csv(out / "sms_conflicts.csv", conflicts)

    road = MANIFESTS / "road"
    pool = index(road / "synthetic_pool.csv")
    rows = read_csv(road / "synthetic_fold1.csv")
    random.Random(42).shuffle(rows)  # same layout as road_gallery.py
    pairs = []
    for i, row in enumerate(rows[:40]):
        p = pool[row["id"]]
        page, line = divmod(i, 5)
        pairs.append(
            dict(
                sheet=f"fold1-{page:02}.jpg",
                row=line + 1,
                id=row["id"],
                before=p["parent_boxes"],
                after=p["boxes"],
                flip=p["flip"],
                removed=int(p["parent_boxes"]) - int(p["boxes"]),
                reviewer=reviewer,
            )
        )
    save_csv(out / "road_pairs.csv", pairs)
    assert max(pairs, key=lambda p: p["removed"])["id"] == "995059c3-a6cec6a6-s1"
    for pair in pairs:
        if pair["id"] in ("570c07af-0b4764f6-s1", "995059c3-a6cec6a6-s1"):
            with Image.open(RESULTS / "road_synth_pairs" / pair["sheet"]) as sheet:
                assert sheet.size == (960, 1350)
                y = (pair["row"] - 1) * 270
                sheet.crop((0, y, 960, y + 270)).save(out / (pair["id"] + ".png"))


if __name__ == "__main__":
    main()
