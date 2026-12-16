"""Производные обучающие кадры из кадров разработки BDD100K преобразованиями, сохраняющими разметку.

Рецепт варианта: необязательное отражение по горизонтали, масштаб 0,9–1,1, сдвиг до 5 % с каждой стороны,
яркость и контраст 0,8–1,2. Та же геометрия переносит каждый угол рамки. Объекты, вышедшие из кадра, отбрасываются;
вариант перерисовывается, если частично видимый объект сохраняет меньше половины преобразованной рамки.
Один пул обслуживает все разбиения: разбиение использует только варианты, чей родитель в его обучающей части.
"""

import concurrent.futures
import hashlib
import random
from collections import Counter

import numpy as np
from PIL import Image, ImageEnhance

from coursework.common import MANIFESTS, RESULTS, ROOT, SPLITS, protocol, read_csv, save_csv, save_json

OUT = ROOT / "data/derived/road_synth"
PER_PARENT = 2
QUOTA = protocol()["road"]["synthetic_minimum"]
SEED = protocol()["seed"]
RECIPE = "flip-scale-shift-brightness-contrast-v1"


def read_boxes(path):
    boxes = []
    for line in (ROOT / path).read_text().splitlines():
        k, x, y, w, h = line.split()
        boxes.append((int(k), float(x), float(y), float(w), float(h)))
    return boxes


def draw(rng):
    return dict(
        flip=rng.random() < 0.5,
        scale=rng.uniform(0.9, 1.1),
        dx=rng.uniform(-0.05, 0.05),
        dy=rng.uniform(-0.05, 0.05),
        brightness=rng.uniform(0.8, 1.2),
        contrast=rng.uniform(0.8, 1.2),
    )


def move(boxes, p, w, h):
    """Return transformed boxes in pixels or None when a cut object keeps < 50% of its area."""
    kept = []
    for k, x, y, bw, bh in boxes:
        x1, x2 = (x - bw / 2) * w, (x + bw / 2) * w
        y1, y2 = (y - bh / 2) * h, (y + bh / 2) * h
        if p["flip"]:
            x1, x2 = w - x2, w - x1
        s = p["scale"]
        x1, x2 = [(v - w / 2) * s + w / 2 + p["dx"] * w for v in (x1, x2)]
        y1, y2 = [(v - h / 2) * s + h / 2 + p["dy"] * h for v in (y1, y2)]
        full = (x2 - x1) * (y2 - y1)
        cx1, cx2, cy1, cy2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            continue  # fully outside: the object is no longer in the frame
        if (cx2 - cx1) * (cy2 - cy1) < 0.5 * full:
            return None
        if cx2 - cx1 >= 1 and cy2 - cy1 >= 1:
            kept.append((k, cx1, cy1, cx2, cy2))
    return kept


def render(image, p):
    w, h = image.size
    if p["flip"]:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    s = p["scale"]
    # PIL отображает выход во вход: x_in = (x_out - w/2 - dx*w)/s + w/2
    a, c = 1 / s, w / 2 - (w / 2 + p["dx"] * w) / s
    e, f = 1 / s, h / 2 - (h / 2 + p["dy"] * h) / s
    image = image.transform(
        (w, h), Image.Transform.AFFINE, (a, 0, c, 0, e, f), resample=Image.Resampling.BILINEAR, fillcolor=(114, 114, 114)
    )
    image = ImageEnhance.Brightness(image).enhance(p["brightness"])
    return ImageEnhance.Contrast(image).enhance(p["contrast"])


def derive(row):
    out = []
    with Image.open(ROOT / row["image"]) as im:
        image = im.convert("RGB")
    w, h = image.size
    boxes = read_boxes(row["label"])
    for k in range(PER_PARENT):
        seed = int(hashlib.sha256(f"{row['id']}|{RECIPE}|{k}".encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        for attempt in range(10):  # до 10 попыток подобрать преобразование, при котором рамки остаются в кадре
            p = draw(rng)
            moved = move(boxes, p, w, h)
            if moved is not None:
                break
        else:
            continue
        result = render(image, p)
        vid = f"{row['id']}-s{k}"
        path = OUT / "images" / (vid + ".jpg")
        path.parent.mkdir(parents=True, exist_ok=True)
        result.save(path, quality=92)
        label = OUT / "labels" / (vid + ".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(
            "".join(
                f"{c} {(x1 + x2) / 2 / w:.8f} {(y1 + y2) / 2 / h:.8f} {(x2 - x1) / w:.8f} {(y2 - y1) / h:.8f}\n"
                for c, x1, y1, x2, y2 in moved
            )
        )
        pixels = hashlib.sha256(np.asarray(result).tobytes()).hexdigest()
        out.append(
            dict(
                id=vid,
                parent=row["id"],
                group=row["group"],
                recipe=RECIPE,
                seed=seed,
                attempts=attempt + 1,
                flip=int(p["flip"]),
                scale=round(p["scale"], 4),
                dx=round(p["dx"], 4),
                dy=round(p["dy"], 4),
                brightness=round(p["brightness"], 4),
                contrast=round(p["contrast"], 4),
                boxes=len(moved),
                parent_boxes=len(boxes),
                pixels_sha256=pixels,
                image=str(path.relative_to(ROOT)),
                label=str(label.relative_to(ROOT)),
            )
        )
    return out


def main():
    partitions = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "road/splits.csv")}
    dev = [r for r in read_csv(MANIFESTS / "road/base.csv") if partitions[r["id"]] != "test"]
    with concurrent.futures.ProcessPoolExecutor() as pool:
        pool_rows = [v for chunk in pool.map(derive, dev, chunksize=16) for v in chunk]
    seen, unique = set(), []
    for v in pool_rows:
        if v["pixels_sha256"] not in seen:
            seen.add(v["pixels_sha256"])
            unique.append(v)
    save_csv(MANIFESTS / "road/synthetic_pool.csv", unique)
    counts = {}
    for split in SPLITS:
        eligible = [v for v in unique if partitions[v["parent"]] not in ("test", split)]
        random.Random(SEED).shuffle(eligible)
        chosen = sorted(eligible[:QUOTA], key=lambda v: v["id"])
        if len(chosen) != QUOTA:
            raise ValueError(f"{split}: only {len(eligible)} eligible variants")
        assert all(partitions[v["parent"]] not in ("test", split) for v in chosen)
        save_csv(
            MANIFESTS / f"road/synthetic_{split}.csv",
            [dict(id=v["id"], parent=v["parent"], group=v["group"], image=v["image"], label=v["label"]) for v in chosen],
        )
        counts[split] = dict(eligible=len(eligible), selected=len(chosen), parents=len({v["parent"] for v in chosen}))
    save_json(
        RESULTS / "road_synthesis.json",
        dict(
            recipe=RECIPE,
            per_parent=PER_PARENT,
            development_parents=len(dev),
            generated=len(pool_rows),
            unique_pixels=len(unique),
            redraws=sum(v["attempts"] - 1 for v in pool_rows),
            dropped_boxes=sum(v["parent_boxes"] - v["boxes"] for v in pool_rows),
            flips=Counter(v["flip"] for v in pool_rows),
            splits=counts,
        ),
    )
    print(counts)


if __name__ == "__main__":
    main()
