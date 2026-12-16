"""Собственные фото: проверка исходников и разметки Label Studio, перевод в YOLO-метки, отбор принятых кадров."""

from collections import Counter

import imagehash
from PIL import Image, ImageDraw, ImageOps

from coursework.common import (
    CLASSES,
    MANIFESTS,
    RESULTS,
    ROOT,
    read_csv,
    read_json,
    read_yolo,
    save_csv,
    save_json,
    sha256,
    write_yolo,
)

PHOTOS = ROOT / "data/photos"
DERIVED = ROOT / "data/derived/own"
COLORS = ("deepskyblue", "orange", "lime", "red")
NEAR_DUPLICATE_BITS = 6  # расстояние pHash, при котором кадры считаются почти одинаковыми
PORTRAIT_FRAMES = ("02.51.34", "02.51.42")  # вертикальные кадры исключены вручную
EXPECTED_COUNTS = (31, 29, 436)  # файлов, уникальных кадров, рамок
QUOTA_PER_CLASS = 50
TILE, TILE_IMAGE, SHEET_COLUMNS = (240, 172), (230, 145), 5


def overlay(image, boxes):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = image.size
    for k, x, y, bw, bh in boxes:
        draw.rectangle([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h], outline=COLORS[k], width=2)
    return canvas


def check_sources(exports):
    """Сверяет файлы, манифест и экспорт разметки по контрольным суммам. Возвращает {файл: sha256}."""
    raw = {f.name: sha256(f) for f in (PHOTOS / "raw").iterdir() if f.suffix.lower() in (".jpg", ".jpeg")}
    entries = read_csv(PHOTOS / "annotation/manifest.csv")
    if raw != {r["file_name"]: r["sha256"] for r in entries}:
        raise ValueError("файлы в raw/ не совпали с manifest.csv")
    if any(raw[r["annotated_file_name"]] != r["sha256"] for r in entries):
        raise ValueError("размеченный файл не совпал с исходным")
    if {r["data"]["sha256"] for r in exports} != set(raw.values()) or len(exports) != len(set(raw.values())):
        raise ValueError("экспорт разметки не совпал с набором фотографий")
    return raw


def task_boxes(task, image):
    """Рамки одного задания Label Studio в формате YOLO: (класс, x, y, ширина, высота) в долях кадра."""
    (annotation,) = task["annotations"]
    if annotation["was_cancelled"]:
        raise ValueError(f"{task['data']['file_name']}: разметка отменена")
    boxes = []
    for box in annotation["result"]:
        value = box["value"]
        if (box["original_width"], box["original_height"]) != image.size:
            raise ValueError(f"{task['data']['file_name']}: размер в разметке не совпал с изображением")
        if box["type"] != "rectanglelabels" or value.get("rotation", 0):
            raise ValueError(f"{task['data']['file_name']}: поддерживаются только неповёрнутые прямоугольники")
        (label,) = value["rectanglelabels"]
        x, y, w, h = (value[k] / 100 for k in ("x", "y", "width", "height"))
        if min(x, y) < 0 or min(w, h) <= 0 or max(x + w, y + h) > 1 + 1e-8:
            raise ValueError(f"{task['data']['file_name']}: рамка выходит за кадр")
        boxes.append((CLASSES.index(label), x + w / 2, y + h / 2, w, h))
    return boxes


def render_overlay(image, label_path, source):
    """Рисует рамки из записанного файла меток (проверка того, что прочтёт обучение). Возвращает плитку для общего листа."""
    rendered = overlay(image, read_yolo(label_path))
    out = RESULTS / "photo_overlays" / (source.stem + ".jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    rendered.thumbnail((960, 960))
    rendered.save(out, quality=88)
    rendered.thumbnail(TILE_IMAGE)
    tile = Image.new("RGB", TILE, "white")
    tile.paste(rendered, (0, 0))
    ImageDraw.Draw(tile).text((3, 148), source.stem[-19:], fill="black")
    return tile


def save_contact_sheet(tiles):
    width, height = TILE
    sheet = Image.new("RGB", (SHEET_COLUMNS * width, -(-len(tiles) // SHEET_COLUMNS) * height), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (i % SHEET_COLUMNS * width, i // SHEET_COLUMNS * height))
    sheet.save(RESULTS / "own-contact-sheet.jpg", quality=90)


def main():
    exports = read_json(PHOTOS / "annotation/manual_annotations.json")
    raw = check_sources(exports)
    inventory, tiles, kept_hashes = [], [], []
    box_counts, frame_counts = Counter(), Counter()
    kept_boxes, kept_frames = Counter(), Counter()
    for task in exports:
        digest = task["data"]["sha256"]
        source = PHOTOS / "raw" / task["data"]["file_name"]
        if sha256(source) != digest:
            raise ValueError(f"{source.name}: контрольная сумма изменилась")
        with Image.open(source) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        boxes = task_boxes(task, image)
        label_path = DERIVED / "labels" / (digest + ".txt")
        image_path = DERIVED / "images" / (digest + ".jpg")
        write_yolo(label_path, boxes)
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(image_path, quality=95)
        tiles.append(render_overlay(image, label_path, source))

        counts = Counter(CLASSES[b[0]] for b in boxes)
        box_counts.update(counts)
        frame_counts.update(counts.keys())
        phash = imagehash.phash(image)
        near = [old for old, h in kept_hashes if phash - h <= NEAR_DUPLICATE_BITS]
        reason = "portrait" if source.stem.endswith(PORTRAIT_FRAMES) else ""
        if near and not reason:
            reason = "near duplicate of " + near[0]
        if not reason:
            kept_hashes.append((digest, phash))
            kept_frames.update(counts.keys())
            kept_boxes.update(counts)
        inventory.append(
            {
                "id": digest,
                "file": source.name,
                "source": "own",
                "group": "own-collection",
                "phash": str(phash),
                "classes": "|".join(counts),
                "accepted": int(not reason),
                "reason": reason,
                "image": str(image_path.relative_to(ROOT)),
                "label": str(label_path.relative_to(ROOT)),
            }
        )
    save_contact_sheet(tiles)
    save_csv(MANIFESTS / "road/own.csv", inventory)
    save_csv(MANIFESTS / "road/real.csv", [r for r in inventory if r["accepted"]])
    save_csv(
        RESULTS / "road_coverage.csv",
        [
            {
                "label": k,
                "raw_boxes": box_counts[k],
                "raw_frames": frame_counts[k],
                "accepted_boxes": kept_boxes[k],
                "accepted_frames": kept_frames[k],
                "needed": max(0, QUOTA_PER_CLASS - kept_frames[k]),
            }
            for k in CLASSES
        ],
    )
    result = {
        "files": len(raw),
        "unique": len(exports),
        "boxes": sum(box_counts.values()),
        "frames_by_class": frame_counts,
        "boxes_by_class": box_counts,
        "accepted": sum(r["accepted"] for r in inventory),
    }
    save_json(RESULTS / "photos_audit.json", result)
    if (result["files"], result["unique"], result["boxes"]) != EXPECTED_COUNTS:
        raise ValueError(f"размеры набора {(result['files'], result['unique'], result['boxes'])} не совпали с {EXPECTED_COUNTS}")
    if (RESULTS / "sms_audit.json").exists():
        save_json(RESULTS / "audit.json", {"sms": read_json(RESULTS / "sms_audit.json"), "photos": result})
    print(result, flush=True)


if __name__ == "__main__":
    main()
