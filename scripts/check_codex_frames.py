"""Do the original BDD boxes still hold on Codex-edited frames?

YOLO11x (COCO) is run on the original and on the edit; a ground-truth box counts as found when a detection of the
same class overlaps it with IoU >= 0.3 (BDD objects are tiny). Reported: share of boxes found on the original that
are still found on the edit. Overlays (original | edit, same boxes) go to data/derived/codex_synth/check/.
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/derived/codex_synth"
COCO = {2: 0, 0: 1, 9: 2, 11: 3}
NAMES = ["car", "person", "traffic light", "traffic sign"]
COLORS = ["red", "yellow", "lime", "cyan"]


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def main():
    model = YOLO(str(ROOT / ".cache/coursework/weights/yolo11x.pt"))
    (OUT / "check").mkdir(exist_ok=True)
    totals = {k: [0, 0, 0] for k in NAMES}  # boxes, found on original, of those still found on edit
    frames = []
    for line in (OUT / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["error"] or not (OUT / "images" / r["file"]).exists():
            continue
        original = Image.open(ROOT / r["image"]).convert("RGB")
        w, h = original.size
        edit = Image.open(OUT / "images" / r["file"]).convert("RGB").resize((w, h), Image.LANCZOS)
        boxes = []
        for row in (ROOT / r["label"]).read_text().split("\n"):
            if row.strip():
                k, x, y, bw, bh = row.split()
                x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
                boxes.append((int(k), (x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2)))
        found = []
        for image in (original, edit):
            res = model.predict(image, imgsz=1280, conf=0.15, verbose=False, device="mps")[0]
            dets = [(COCO[int(c)], b) for c, b in zip(res.boxes.cls.tolist(), res.boxes.xyxy.tolist()) if int(c) in COCO]
            found.append([any(c == k and iou(b, d) >= 0.3 for c, d in dets) for k, b in boxes])
        for (k, _), before, after in zip(boxes, *found):
            t = totals[NAMES[k]]
            t[0] += 1
            t[1] += before
            t[2] += before and after
        seen = sum(found[0])
        kept = sum(a and b for a, b in zip(*found))
        frames.append(dict(file=r["file"], parent=r["parent"], image=r["image"], label=r["label"], look=r["look"],
                           found_on_original=seen, kept_on_edit=kept,
                           accepted=seen < 3 or kept / seen >= 0.8))  # rule fixed before any training
        pair = Image.new("RGB", (w * 2, h))
        for j, image in enumerate((original, edit)):
            canvas = image.copy()
            draw = ImageDraw.Draw(canvas)
            for k, b in boxes:
                draw.rectangle(b, outline=COLORS[k], width=2)
            pair.paste(canvas, (j * w, 0))
        pair.save(OUT / "check" / (Path(r["file"]).stem + ".jpg"), quality=90)
    out = {k: dict(boxes=a, found_on_original=b, kept_on_edit=c, kept_share=c / b if b else None)
           for k, (a, b, c) in totals.items()}
    b, c = sum(v[1] for v in totals.values()), sum(v[2] for v in totals.values())
    out["all"] = dict(found_on_original=b, kept_on_edit=c, kept_share=c / b if b else None)
    out["frames"] = len(frames)
    out["accepted_frames"] = sum(f["accepted"] for f in frames)
    (OUT / "check.json").write_text(json.dumps(out, indent=1))
    (OUT / "frames.json").write_text(json.dumps(frames, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
