"""Построение разбиения BDD 3 000+500 и технического пилота 256/64 из официальных ключевых кадров."""

import concurrent.futures
import json
import random
import zipfile
from collections import Counter

import imagehash
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from coursework.common import CLASSES, MANIFESTS, RESULTS, ROOT, protocol, save_csv, save_json, sha256, write_yolo
from coursework.prepare.bdd_store import ImageStore, labels_archive

BDD = ROOT / "data/bdd"
TEST_FRAMES, DEV_FRAMES = 500, 3000
LEGACY_VAL = {"car": 102506, "person": 13262, "traffic light": 26885, "traffic sign": 34908}


def objects(d):
    return [o for o in d["frames"][0]["objects"] if o.get("category") in CLASSES and "box2d" in o]


def export_frame(store, item):
    split, data = item
    name = data["name"].removesuffix(".jpg")
    path = BDD / "images" / split / (name + ".jpg")
    store.fetch(split, path.name, path)
    with Image.open(path) as im:
        im.load()
        w, h = im.size
        perceptual = imagehash.phash(im)
    boxes = []
    for o in objects(data):
        rect = o["box2d"]
        x1, x2 = [min(w, max(0, rect[k])) for k in ("x1", "x2")]
        y1, y2 = [min(h, max(0, rect[k])) for k in ("y1", "y2")]
        if x2 > x1 and y2 > y1:
            boxes.append((CLASSES.index(o["category"]), (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    label = BDD / "labels" / split / (name + ".txt")
    write_yolo(label, boxes)
    attrs = data.get("attributes", {})
    return dict(
        id=name,
        group=name.split("-")[0],
        source="bdd100k",
        split=split,
        image=str(path.relative_to(ROOT)),
        label=str(label.relative_to(ROOT)),
        sha256=sha256(path),
        phash=str(perceptual),
        width=w,
        height=h,
        scene=attrs.get("scene", "unknown"),
        lighting=attrs.get("timeofday", "unknown"),
        classes="|".join(sorted({CLASSES[b[0]] for b in boxes})),
        boxes=len(boxes),
    )


def main():
    archive = labels_archive()
    store = ImageStore()
    members = store.members
    val_count = Counter()
    collected = []
    used_groups = set()
    used_hashes = []
    seen = set()
    with zipfile.ZipFile(archive) as z, concurrent.futures.ThreadPoolExecutor(12) as pool:
        # сравниваем числа в релизе и сохраняем разницу в аудите
        val_files = sorted(n for n in z.namelist() if n.startswith("100k/val/") and n.endswith(".json"))
        for n in val_files:
            val_count.update(o["category"] for o in objects(json.loads(z.read(n))))
        assert len(val_files) == 10000 and set(val_count) == set(CLASSES), val_count
        # сначала резервируем тест; в train отсекаем общие префиксы мест и перцептивные дубликаты
        for split, target in (("val", TEST_FRAMES), ("train", DEV_FRAMES)):
            names = sorted(n for n in z.namelist() if n.startswith(f"100k/{split}/") and n.endswith(".json"))
            random.Random(protocol()["seed"]).shuffle(names)
            kept = []
            for pos in range(0, len(names), 64):
                batch = []
                for name in names[pos : pos + 64]:
                    d = json.loads(z.read(name))
                    if d["name"].split("-")[0] in used_groups or f"100k/{split}/{d['name']}.jpg" not in members:
                        continue
                    batch.append((split, d))
                for row in pool.map(lambda it: export_frame(store, it), batch):
                    ph = int(row["phash"], 16)
                    if row["sha256"] in seen or any((ph ^ h).bit_count() <= 6 for h in used_hashes):
                        continue
                    seen.add(row["sha256"])
                    used_hashes.append(ph)
                    kept.append(row)
                    if len(kept) == target:
                        break
                if len(kept) == target:
                    break
            if len(kept) != target:
                raise ValueError(f"{split}: only {len(kept)} usable frames")
            used_groups.update(r["group"] for r in kept)
            collected.extend(kept)
            print(split, len(kept), flush=True)
    train = [r for r in collected if r["split"] == "train"]
    assignments = {r["id"]: "test" for r in collected if r["split"] == "val"}
    strata = [r["lighting"] + "|" + str("traffic light" in r["classes"]) for r in train]
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for k, (_, indexes) in enumerate(folds.split(train, strata, [r["group"] for r in train]), 1):
        for i in indexes:
            assignments[train[i]["id"]] = f"fold{k}"
    groups = {}
    for r in collected:
        part = assignments[r["id"]]
        assert groups.setdefault(r["group"], part) == part
    output = MANIFESTS / "road"
    save_csv(output / "base.csv", collected)
    save_csv(output / "splits.csv", (dict(id=r["id"], group=r["group"], partition=assignments[r["id"]]) for r in collected))
    pilot = []
    for is_val, size, role in ((False, 256, "train"), (True, 64, "val")):
        subset = [r for r in train if (assignments[r["id"]] == "fold1") == is_val][:size]
        assert set(CLASSES) == {k for r in subset for k in r["classes"].split("|") if k}
        pilot.extend(dict(id=r["id"], group=r["group"], role=role, image=r["image"], label=r["label"]) for r in subset)
    save_csv(output / "pilot.csv", pilot)
    save_json(
        RESULTS / "bdd_audit.json",
        dict(
            source="Berkeley per-image 100k labels",
            labels_sha256=sha256(archive),
            official_val_boxes=val_count,
            legacy_val_boxes=LEGACY_VAL,
            development=DEV_FRAMES,
            test=TEST_FRAMES,
            splits=Counter(assignments.values()),
            accepted_classes=Counter(k for r in collected for k in r["classes"].split("|") if k),
        ),
    )
    print("pilot and base ready", flush=True)


if __name__ == "__main__":
    main()
