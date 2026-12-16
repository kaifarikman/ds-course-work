"""Независимая проверка Qwen ручной разметки принятых реальных кадров (собственные + Open Images) и согласие.

qwen2.5vl:7b видит только изображение и правила классов, но не рамки участников. Изображение приводится
к сторонам, кратным 28 (сетка патчей Qwen2.5-VL), чтобы возвращённые координаты относились к реально
отправленному изображению; затем они масштабируются обратно к исходному кадру.
Согласие: рамки сопоставляются по классам при IoU ≥ 0,5 (жадно по IoU) и каппа Коэна для решений
«на кадре есть класс» (кадры × 4 класса).
"""

import argparse
import base64
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from sklearn.metrics import cohen_kappa_score

from coursework.common import (
    CLASSES,
    MANIFESTS,
    RESULTS,
    ROOT,
    annotation_protocol,
    krippendorff_nominal,
    read_csv,
    save_csv,
    save_json,
)
from coursework.common import iou as xyxy_iou
from coursework.ollama import chat

MODEL = annotation_protocol()["independent_check"]["photos"]
RULES = {
    "car": "passenger cars, SUVs, minivans (parked too). Not buses, trucks, vans for cargo, motorcycles, bicycles.",
    "person": "a pedestrian on foot. Not drivers, not cyclists or motorcyclists riding, not people inside vehicles, "
    "not pictures of people.",
    "traffic light": "one road or pedestrian signal housing, any side. Not the pole, not countdown timers.",
    "traffic sign": "the face of a road sign (regulatory, warning, direction, parking). Not the back side, not "
    "street-name plates, shop signs or advertising.",
}


def class_prompt(name):
    return (
        "Detect every instance of one object class in this street photo, including small and distant ones.\n"
        f"Class definition - {name}: {RULES[name]}\n"
        f'Answer with JSON only: [{{"label": "{name}", "bbox_2d": [x1, y1, x2, y2]}}, ...] '
        "in pixel coordinates; [] if none."
    )


def resize(image, limit=1008):
    w, h = image.size
    scale = min(1.0, limit / max(w, h))
    nw, nh = max(28, round(w * scale / 28) * 28), max(28, round(h * scale / 28) * 28)
    return image.resize((nw, nh), Image.BICUBIC)


def ask(prompt, img):
    body = chat(
        MODEL,
        [dict(role="user", content=prompt, images=[img])],
        timeout=900,
        options=dict(temperature=0, seed=42, num_predict=1500),
    )
    text = body["message"]["content"]
    # разбираем объект за объектом: ответ, обрезанный по num_predict, сохраняет целые рамки
    items = []
    for m in re.findall(r"\{[^{}]*\}", text):
        try:
            items.append(json.loads(m))
        except ValueError:
            pass
    return items, body.get("done_reason") == "length"


def iou(a, b):
    """IoU рамок вида (класс, x1, y1, x2, y2)."""
    return xyxy_iou(a[1:], b[1:])


def annotate(path, workers=1):
    """One request per class: a single request for all classes returned only a few objects per frame."""
    with Image.open(path) as im:
        image = im.convert("RGB")
    sent = resize(image)
    buffer = io.BytesIO()
    sent.save(buffer, format="JPEG", quality=92)
    img = base64.b64encode(buffer.getvalue()).decode()
    sx, sy = image.size[0] / sent.size[0], image.size[1] / sent.size[1]
    boxes, truncated = [], 0
    start = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:  # порядок ответов сохраняется: от него зависит отсев дубликатов
        answers = list(pool.map(lambda name: ask(class_prompt(name), img), CLASSES))
    for k, (items, cut) in enumerate(answers):
        truncated += cut
        for it in items:
            box = it.get("bbox_2d")
            if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
                continue
            new = (k, box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
            if new[3] - new[1] >= 8 and new[4] - new[2] >= 8 and all(b[0] != k or iou(b, new) < 0.9 for b in boxes):
                boxes.append(new)
    return boxes, image.size, time.perf_counter() - start, truncated


def manual_boxes(label_path, size):
    w, h = size
    out = []
    for line in (ROOT / label_path).read_text().splitlines():
        k, x, y, bw, bh = line.split()
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        out.append((int(k), x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2))
    return out


def match(a, b):
    pairs = sorted(((iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if x[0] == y[0]), reverse=True)
    used_a, used_b, ious = set(), set(), []
    for v, i, j in pairs:
        if v >= 0.5 and i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            ious.append((a[i][0], v))
    return ious


def main(workers=1):
    frames = read_csv(MANIFESTS / "road/real.csv")
    rows, presence_1, presence_2 = [], [], []
    totals = {k: dict(a1=0, a2=0, matched=0, ious=[]) for k in CLASSES}
    for r in frames:
        boxes2, size, seconds, truncated = annotate(ROOT / r["image"], workers)
        boxes1 = manual_boxes(r["label"], size)
        matched = match(boxes1, boxes2)
        for k, name in enumerate(CLASSES):
            totals[name]["a1"] += sum(b[0] == k for b in boxes1)
            totals[name]["a2"] += sum(b[0] == k for b in boxes2)
            totals[name]["matched"] += sum(c == k for c, _ in matched)
            totals[name]["ious"] += [v for c, v in matched if c == k]
            presence_1.append(int(any(b[0] == k for b in boxes1)))
            presence_2.append(int(any(b[0] == k for b in boxes2)))
        rows.append(
            dict(
                id=r["id"],
                source=r["source"],
                manual_box_count=len(boxes1),
                qwen_box_count=len(boxes2),
                matched_iou50=len(matched),
                qwen_seconds=round(seconds, 2),
                truncated_answers=truncated,
                qwen_boxes=json.dumps([[CLASSES[b[0]], *map(lambda v: round(v, 1), b[1:])] for b in boxes2]),
            )
        )
        print(r["file"], len(boxes1), len(boxes2), len(matched), round(seconds, 1), flush=True)
    save_csv(RESULTS / "photo_qwen_annotation.csv", rows)
    per_class = {}
    for name, t in totals.items():
        p = t["matched"] / t["a2"] if t["a2"] else 0.0
        rc = t["matched"] / t["a1"] if t["a1"] else 0.0
        per_class[name] = dict(
            manual_box_count=t["a1"],
            qwen_box_count=t["a2"],
            matched_iou50=t["matched"],
            share_of_manual_matched=rc,
            share_of_qwen_matched=p,
            f1_agreement=2 * p * rc / (p + rc) if p + rc else 0.0,
            mean_iou_matched=float(np.mean(t["ious"])) if t["ious"] else None,
        )
    a1 = sum(t["a1"] for t in totals.values())
    a2 = sum(t["a2"] for t in totals.values())
    m = sum(t["matched"] for t in totals.values())
    summary = dict(
        frames=len(frames),
        manual_annotators=annotation_protocol()["manual"],
        comparison="manual vs Qwen",
        qwen=f"{MODEL} via Ollama, temperature 0, blind, one request per class",
        truncated_answers=sum(r["truncated_answers"] for r in rows),
        box_f1_agreement_iou50=2 * m / (a1 + a2),
        per_class=per_class,
        presence_items=len(presence_1),
        presence_percent_agreement=float(np.mean(np.array(presence_1) == np.array(presence_2))),
        presence_cohen_kappa=float(cohen_kappa_score(presence_1, presence_2)),
        presence_krippendorff_alpha=float(krippendorff_nominal(zip(presence_1, presence_2))),
        mean_qwen_seconds=float(np.mean([r["qwen_seconds"] for r in rows])),
    )
    save_json(RESULTS / "photo_agreement.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="параллельных запросов к Ollama (по классам)")
    main(parser.parse_args().workers)
