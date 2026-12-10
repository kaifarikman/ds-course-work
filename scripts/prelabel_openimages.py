"""Draft boxes for Open Images candidates and pick frames that close the per-class frame quota.

Draft = YOLO11x (COCO car, person, traffic light, stop sign) + the dataset's own human boxes for
traffic and stop signs. Drafts are reviewed by annotator 1 (review_openimages.py) before use.
Selection is greedy over drafts with a margin of 6 frames per class for rejections at review.
"""
import csv
import json
import os

os.environ.setdefault("YOLO_OFFLINE", "true")
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

from common import CACHE, CLASSES, MANIFESTS, RESULTS, read_csv, save_json, sha256

OI = CACHE / "openimages"
COCO = {2: 0, 0: 1, 9: 2, 11: 3}
SIGN_MIDS = {"Traffic sign", "Stop sign"}
COLORS = ("deepskyblue", "orange", "lime", "red")
MARGIN = 6


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0


def human_signs():
    with (OI / "classes.csv").open() as f:
        names = dict(csv.reader(f))
    boxes = {}
    for name in ("boxes.csv", "test-boxes.csv"):
        with (OI / name).open() as f:
            for r in csv.DictReader(f):
                if names[r["LabelName"]] in SIGN_MIDS and r["IsDepiction"] == "0" and r["IsGroupOf"] == "0":
                    boxes.setdefault(r["ImageID"], []).append(
                        [float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax")])
    return boxes


def main():
    candidates = read_csv(MANIFESTS / "road/openimages_candidates.csv")
    signs = human_signs()
    model = YOLO(str(CACHE / "weights/yolo11x.pt"))
    drafts = {}
    for row in candidates:
        path = OI / "images" / (row["id"] + ".jpg")
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        w, h = image.size
        result = model.predict(image, imgsz=1280, conf=0.25, device="mps", verbose=False)[0]
        boxes = []
        for (x1, y1, x2, y2), c in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
            if int(c) in COCO:
                boxes.append(dict(cls=COCO[int(c)], box=[x1, y1, x2, y2], origin="yolo11x"))
        for x1, y1, x2, y2 in signs.get(row["id"], []):
            b = [x1 * w, y1 * h, x2 * w, y2 * h]
            if not any(o["cls"] == 3 and iou(o["box"], b) > 0.5 for o in boxes):
                boxes.append(dict(cls=3, box=b, origin="openimages-human"))
        drafts[row["id"]] = dict(width=w, height=h, sha256=sha256(path), boxes=boxes)
    coverage = {k: int(r["accepted_frames"]) for k, r in
                ((r["label"], r) for r in read_csv(RESULTS / "road_coverage.csv"))}
    need = {k: max(0, 50 + MARGIN - coverage[k]) for k in CLASSES}
    present = {i: {CLASSES[b["cls"]] for b in d["boxes"]} for i, d in drafts.items()}
    chosen = []
    while any(need.values()):
        best = max((i for i in drafts if i not in chosen),
                   key=lambda i: (sum(1 for k in present[i] if need[k] > 0), len(drafts[i]["boxes"]) <= 40, i))
        if not any(need[k] > 0 for k in present[best]):
            break
        chosen.append(best)
        for k in present[best]:
            need[k] = max(0, need[k] - 1)
    save_json(CACHE / "openimages_drafts.json", drafts)
    save_json(RESULTS / "openimages_selection.json", dict(
        candidates=len(candidates), selected=chosen, remaining_need_with_margin=need,
        draft_frames_by_class={k: sum(1 for i in chosen if k in present[i]) for k in CLASSES},
        detector="yolo11x.pt imgsz=1280 conf=0.25", detector_sha256=sha256(CACHE / "weights/yolo11x.pt")))
    review = RESULTS / "openimages_review"
    review.mkdir(exist_ok=True)
    for n, i in enumerate(chosen):
        with Image.open(OI / "images" / (i + ".jpg")) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        draw = ImageDraw.Draw(image)
        for j, b in enumerate(drafts[i]["boxes"]):
            draw.rectangle(b["box"], outline=COLORS[b["cls"]], width=3)
            draw.text((b["box"][0] + 2, b["box"][1] + 1), str(j), fill="white", stroke_width=2, stroke_fill="black")
        image.thumbnail((1400, 1400))
        image.save(review / f"{n:02}-{i}.jpg", quality=88)
    print(len(chosen), need, json.dumps({k: sum(1 for i in chosen if k in present[i]) for k in CLASSES}))


if __name__ == "__main__":
    main()
