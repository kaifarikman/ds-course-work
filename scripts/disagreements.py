"""Disagreements between the two annotators of the real additions, by type, with examples for the report.

SMS: the six label conflicts (results/review/sms_conflicts.csv) with text from the blind pool; texts from SmishTank
are not printed (redistribution terms unresolved), only their ids.
Frames: every box without a partner at IoU >= 0.5 is assigned one type —
  missed_small / missed_large: box of annotator 1 with no box of annotator 2 nearby (short side < 20 px = small);
  boundary: a box of the same class overlaps with IoU 0.1–0.5 (both saw the object, borders differ);
  class: a box of another class overlaps with IoU >= 0.5 (same object, different class);
  extra: box of annotator 2 with nothing of annotator 1 nearby.
Outputs: results/review/photo_disagreements.csv (counts by class and type),
results/review/photo_disagreement_boxes.csv (every unmatched box), results/review/crops/*.png (examples),
results/review/sms_disagreements.csv.
"""
import json

import pandas as pd
from PIL import Image, ImageDraw

from common import CLASSES, MANIFESTS, RESULTS, ROOT, read_csv, save_csv
from second_annotator_photos import first_annotator, iou

OUT = RESULTS / "review"
SMALL = 20


def unmatched(a, b):
    pairs = sorted(((iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if x[0] == y[0]), reverse=True)
    ua, ub = set(), set()
    for v, i, j in pairs:
        if v >= 0.5 and i not in ua and j not in ub:
            ua.add(i); ub.add(j)
    return [i for i in range(len(a)) if i not in ua], [j for j in range(len(b)) if j not in ub]


def kind(box, others, own_side):
    same = max((iou(box, o) for o in others if o[0] == box[0]), default=0)
    other = max((iou(box, o) for o in others if o[0] != box[0]), default=0)
    if other >= 0.5:
        return "class"
    if same >= 0.1:
        return "boundary"
    if own_side == 1:
        return "missed_small" if min(box[3] - box[1], box[4] - box[2]) < SMALL else "missed_large"
    return "extra"


def frames():
    real = {r["id"]: r for r in read_csv(MANIFESTS / "road/real.csv")}
    rows, boxes = [], []
    for r in read_csv(RESULTS / "photo_second_annotation.csv"):
        meta = real[r["id"]]
        with Image.open(ROOT / meta["image"]) as im:
            size = im.size
        a = first_annotator(meta["label"], size)
        b = [(CLASSES.index(c), x1, y1, x2, y2) for c, x1, y1, x2, y2 in json.loads(r["boxes_2"])]
        ia, ib = unmatched(a, b)
        for side, idx, own, other in ((1, ia, a, b), (2, ib, b, a)):
            for i in idx:
                box = own[i]
                k = kind(box, other, side)
                if side == 2 and k == "boundary":
                    continue  # counted once, from the side of annotator 1
                boxes.append(dict(frame=r["id"], source=r["source"], annotator=side, cls=CLASSES[box[0]], type=k,
                                  x1=round(box[1]), y1=round(box[2]), x2=round(box[3]), y2=round(box[4]),
                                  short_side=round(min(box[3] - box[1], box[4] - box[2])),
                                  truncated=int(r["truncated_answers"])))
    df = pd.DataFrame(boxes)
    save_csv(OUT / "photo_disagreement_boxes.csv", df.to_dict("records"))
    table = df.pivot_table(index="cls", columns="type", values="frame", aggfunc="count", fill_value=0)
    table.loc["всего"] = table.sum()
    save_csv(OUT / "photo_disagreements.csv", table.reset_index().to_dict("records"))
    print(table.to_string())
    print("frames with truncated answers:", (pd.DataFrame(read_csv(RESULTS / "photo_second_annotation.csv"))
                                              .truncated_answers.astype(int) > 0).sum())
    return df, real


def crop(frame, real, cls, around, path, margin=90):
    """Annotator 1 — green, annotator 2 — red dashed; only boxes of one class are drawn."""
    meta = real[frame]
    with Image.open(ROOT / meta["image"]) as im:
        image = im.convert("RGB")
    a = first_annotator(meta["label"], image.size)
    r = {x["id"]: x for x in read_csv(RESULTS / "photo_second_annotation.csv")}[frame]
    b = [(CLASSES.index(c), x1, y1, x2, y2) for c, x1, y1, x2, y2 in json.loads(r["boxes_2"])]
    k = CLASSES.index(cls)
    draw = ImageDraw.Draw(image)
    for box in a:
        if box[0] == k:
            draw.rectangle(box[1:], outline=(0, 200, 0), width=4)
    for box in b:
        if box[0] == k:
            x1, y1, x2, y2 = box[1:]
            for t in range(0, int(x2 - x1), 14):
                draw.line([(x1 + t, y1), (min(x1 + t + 7, x2), y1)], fill=(230, 0, 0), width=3)
                draw.line([(x1 + t, y2), (min(x1 + t + 7, x2), y2)], fill=(230, 0, 0), width=3)
            for t in range(0, int(y2 - y1), 14):
                draw.line([(x1, y1 + t), (x1, min(y1 + t + 7, y2))], fill=(230, 0, 0), width=3)
                draw.line([(x2, y1 + t), (x2, min(y1 + t + 7, y2))], fill=(230, 0, 0), width=3)
    x1, y1, x2, y2 = around
    w, h = image.size
    box = (max(0, x1 - margin), max(0, y1 - margin), min(w, x2 + margin), min(h, y2 + margin))
    piece = image.crop(box)
    piece.thumbnail((900, 600))
    piece.save(path)


def examples(df, real):
    (OUT / "crops").mkdir(exist_ok=True)
    chosen = []
    for t, cls in (("missed_small", "traffic light"), ("missed_small", "person"), ("extra", "traffic sign"),
                   ("boundary", "car"), ("class", None)):
        d = df[(df.type == t) & ((df.cls == cls) if cls else True) & (df.truncated == 0)]
        if d.empty:
            continue
        # frame with the most disagreements of this type: the example is typical, not a single outlier
        frame = d.frame.value_counts().index[0]
        rows = d[d.frame == frame]
        around = (rows.x1.min(), rows.y1.min(), rows.x2.max(), rows.y2.max())
        name = f"{t}-{rows.cls.iloc[0].replace(' ', '_')}-{frame[:8]}.png"
        crop(frame, real, rows.cls.iloc[0], around, OUT / "crops" / name)
        chosen.append(dict(type=t, cls=rows.cls.iloc[0], frame=frame, source=rows.source.iloc[0],
                           boxes_of_type=len(rows), file=f"results/review/crops/{name}"))
    save_csv(OUT / "crops/index.csv", chosen)
    print(pd.DataFrame(chosen).to_string())


def sms():
    pool = {x["data"]["pool_id"]: x["data"]["text"] for x in json.loads((ROOT / "data/sms/annotation/pool.json").read_text())}
    prov = {r["pool_id"]: r for r in read_csv(ROOT / "data/sms/annotation/provenance.csv")}
    rows = []
    for r in read_csv(OUT / "sms_conflicts.csv"):
        source = prov[r["id"]]["source"]
        rows.append(dict(id=r["id"], source=source, annotator_1=r["first"], annotator_2=r["second"],
                         training_label=r["training_label"] or "исключено",
                         text=pool[r["id"]] if source != "smishtank" else "(текст не воспроизводится: условия SmishTank)"))
    save_csv(OUT / "sms_disagreements.csv", rows)
    print(pd.DataFrame(rows).drop(columns="text").to_string())


if __name__ == "__main__":
    data, real_rows = frames()
    examples(data, real_rows)
    sms()
