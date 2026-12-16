"""Усреднённая разметка ручного дополнения: общая ручная разметка участников + независимая разметка Qwen.

SMS: итоговая метка — среднее двух меток. Где разметчики согласны, это 0 или 1. Спорное сообщение
получает 0,5: оно входит в обучение дважды, как spam и как ham, каждое с весом 0,5 (столбец weight).

Кадры: рамки одного класса сопоставляются жадно по убыванию IoU (порог 0,5, как при расчёте согласия).
Координаты сопоставленной пары усредняются. Рамка, которую поставили только участники, остаётся: Qwen
пропускает мелкие объекты, и 13 его ответов обрезаны по длине. Рамка, которую поставил только Qwen,
отбрасывается: без подтверждения вторым разметчиком она не проходит большинство голосов.

Выход: manifests/sms/real_averaged.csv, manifests/road/real_averaged.csv,
data/derived/averaged/{images,labels}, results/label_averaging.json.
"""
import json
import shutil

import numpy as np
from PIL import Image

from common import CLASSES, MANIFESTS, RESULTS, ROOT, iou, read_csv, save_csv, save_json

OUT = ROOT / "data/derived/averaged"


def average_sms():
    qwen = {r["id"]: r["qwen_label"] for r in read_csv(RESULTS / "sms_qwen_annotation.csv")}
    rows, disputed = [], []
    for r in read_csv(MANIFESTS / "sms/real.csv"):
        if qwen[r["id"]] == r["label"]:
            rows.append({**r, "weight": 1.0})
        else:
            disputed.append({"id": r["id"], "manual": r["label"], "qwen": qwen[r["id"]]})
            rows += [{**r, "label": "spam", "weight": 0.5}, {**r, "label": "ham", "weight": 0.5}]
    save_csv(MANIFESTS / "sms/real_averaged.csv", rows)
    return {"messages": len({r["id"] for r in rows}), "rows": len(rows), "disputed": disputed}


def manual_boxes(label_path, size):
    w, h = size
    out = []
    for line in (ROOT / label_path).read_text().splitlines():
        k, x, y, bw, bh = line.split()
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        out.append((int(k), x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2))
    return out


def match(a, b):
    """Жадное сопоставление рамок одного класса по убыванию IoU; возвращает пары индексов (i, j, IoU)."""
    pairs = sorted(((iou(x[1:], y[1:]), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if x[0] == y[0]),
                   reverse=True)
    used_a, used_b, out = set(), set(), []
    for v, i, j in pairs:
        if v >= 0.5 and i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            out.append((i, j, v))
    return out


def average_road():
    qwen = {r["id"]: json.loads(r["qwen_boxes"]) for r in read_csv(RESULTS / "photo_qwen_annotation.csv")}
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    rows = []
    stats = {k: dict(manual=0, qwen=0, averaged=0, manual_only=0, qwen_only_dropped=0, shift_px=[], iou=[])
             for k in CLASSES}
    for r in read_csv(MANIFESTS / "road/real.csv"):
        with Image.open(ROOT / r["image"]) as im:
            w, h = im.size
        a = manual_boxes(r["label"], (w, h))
        b = [(CLASSES.index(c), x1, y1, x2, y2) for c, x1, y1, x2, y2 in qwen[r["id"]]]
        pairs = match(a, b)
        matched_a = {i: (j, v) for i, j, v in pairs}
        lines = []
        for i, box in enumerate(a):
            name = CLASSES[box[0]]
            stats[name]["manual"] += 1
            if i in matched_a:
                j, v = matched_a[i]
                merged = [box[0], *((np.array(box[1:]) + np.array(b[j][1:])) / 2)]
                stats[name]["averaged"] += 1
                stats[name]["iou"].append(v)
                stats[name]["shift_px"].append(float(np.abs(np.array(box[1:]) - np.array(merged[1:])).mean()))
            else:
                merged = list(box)
                stats[name]["manual_only"] += 1
            k, x1, y1, x2, y2 = merged
            x1, x2 = max(0.0, x1), min(float(w), x2)
            y1, y2 = max(0.0, y1), min(float(h), y2)
            lines.append(f"{k} {(x1 + x2) / 2 / w:.8f} {(y1 + y2) / 2 / h:.8f} {(x2 - x1) / w:.8f} {(y2 - y1) / h:.8f}")
        for box in b:
            stats[CLASSES[box[0]]]["qwen"] += 1
        for j in set(range(len(b))) - {j for _, j, _ in pairs}:
            stats[CLASSES[b[j][0]]]["qwen_only_dropped"] += 1
        # отдельная папка: YOLO ищет разметку, заменяя /images/ на /labels/ в пути кадра
        image = OUT / "images" / f"{r['id']}.jpg"
        label = OUT / "labels" / f"{r['id']}.txt"
        shutil.copyfile(ROOT / r["image"], image)
        label.write_text("\n".join(lines) + "\n")
        rows.append({**r, "image": str(image.relative_to(ROOT)), "label": str(label.relative_to(ROOT))})
    save_csv(MANIFESTS / "road/real_averaged.csv", rows)
    summary = {}
    for k, s in stats.items():
        summary[k] = {key: s[key] for key in ("manual", "qwen", "averaged", "manual_only", "qwen_only_dropped")}
        summary[k]["mean_iou_averaged"] = float(np.mean(s["iou"])) if s["iou"] else None
        summary[k]["mean_coordinate_shift_px"] = float(np.mean(s["shift_px"])) if s["shift_px"] else None
    total = {key: sum(v[key] for v in summary.values())
             for key in ("manual", "qwen", "averaged", "manual_only", "qwen_only_dropped")}
    total["mean_coordinate_shift_px"] = float(np.mean([x for s in stats.values() for x in s["shift_px"]]))
    return {"frames": len(rows), "per_class": summary, "total": total}


def main():
    result = {"rule": __doc__.split("\n\n")[1:3], "sms": average_sms(), "road": average_road()}
    save_json(RESULTS / "label_averaging.json", result)
    print(json.dumps({"sms": result["sms"], "road_total": result["road"]["total"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
