"""Рисует пары родитель/производная с рамками YOLO для визуальной проверки (5 пар на страницу)."""

import random
import sys

from PIL import Image, ImageDraw

from coursework.common import MANIFESTS, RESULTS, ROOT, read_csv
from coursework.synthesis.synthesize_road import read_boxes

COLORS = ("deepskyblue", "orange", "lime", "red")


def tile(image, label, size=(480, 270)):
    with Image.open(ROOT / image) as im:
        im = im.convert("RGB")
    draw = ImageDraw.Draw(im)
    w, h = im.size
    for k, x, y, bw, bh in read_boxes(label):
        draw.rectangle([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h], outline=COLORS[k], width=3)
    im.thumbnail(size)
    return im


def main(split="fold1", pairs=40):
    base = {r["id"]: r for r in read_csv(MANIFESTS / "road/base.csv")}
    rows = read_csv(MANIFESTS / f"road/synthetic_{split}.csv")
    random.Random(42).shuffle(rows)
    out = RESULTS / "road_synth_pairs"
    out.mkdir(exist_ok=True)
    for page in range(0, pairs, 5):
        sheet = Image.new("RGB", (960, 270 * 5), "white")
        for i, r in enumerate(rows[page : page + 5]):
            p = base[r["parent"]]
            sheet.paste(tile(p["image"], p["label"]), (0, i * 270))
            sheet.paste(tile(r["image"], r["label"]), (480, i * 270))
        sheet.save(out / f"{split}-{page // 5:02}.jpg", quality=85)


if __name__ == "__main__":
    main(*sys.argv[1:2])
