"""Применение ручной проверки участников к черновикам Open Images, экспорт меток и добавление в ручное дополнение.

Запускать после prepare_photos.py: он дописывает принятые кадры Open Images в manifests/road/real.csv
и пересчитывает results/road_coverage.csv по собственным кадрам и Open Images.
"""

import shutil
from collections import Counter

import imagehash
from PIL import Image, ImageOps

from coursework.common import (
    CACHE,
    CLASSES,
    MANIFESTS,
    RESULTS,
    ROOT,
    annotation_protocol,
    read_csv,
    read_json,
    save_csv,
    save_json,
    sha256,
    write_yolo,
)

OI = CACHE / "openimages"
DATA = ROOT / "data/photos/openimages"
MIN_SIDE = 8


def main():
    drafts = read_json(CACHE / "openimages_drafts.json")
    review = read_json(DATA / "manual_review.json")
    if review["manual_annotators"] != annotation_protocol()["manual"]:
        raise ValueError(
            f"разметчики в manual_review.json ({review['manual_annotators']}) "
            f"не совпадают с protocol.yaml ({annotation_protocol()['manual']})"
        )
    candidates = {r["id"]: r for r in read_csv(MANIFESTS / "road/openimages_candidates.csv")}
    own = read_csv(MANIFESTS / "road/own.csv")
    own_hashes = [imagehash.hex_to_hash(r["phash"]) for r in own]
    rows, tasks, attribution = [], [], []
    for oid, decision in review["frames"].items():
        draft = drafts[oid]
        w, h = draft["width"], draft["height"]
        src = OI / "images" / (oid + ".jpg")
        raw = DATA / "raw" / (oid + ".jpg")
        raw.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, raw)
        with Image.open(raw) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        assert image.size == (w, h)
        boxes = [(b["cls"], *b["box"]) for j, b in enumerate(draft["boxes"]) if j not in decision["drop"]]
        boxes += [tuple(a) for a in decision["add"]]
        clean = []
        for k, x1, y1, x2, y2 in boxes:
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if min(x2 - x1, y2 - y1) >= MIN_SIDE:
                clean.append((int(k), x1, y1, x2, y2))
        digest = sha256(raw)
        label = ROOT / "data/derived/openimages/labels" / (digest + ".txt")
        write_yolo(
            label, [(k, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h) for k, x1, y1, x2, y2 in clean]
        )
        image_out = ROOT / "data/derived/openimages/images" / (digest + ".jpg")
        image_out.parent.mkdir(parents=True, exist_ok=True)
        image.save(image_out, quality=95)
        classes = Counter(CLASSES[k] for k, *_ in clean)
        phash = imagehash.phash(image)
        reason = decision.get("exclude", "")
        if not reason and any(phash - o <= 6 for o in own_hashes):
            reason = "near duplicate of own photo"
        if not reason and not clean:
            reason = "no target objects after review"
        rows.append(
            dict(
                id=digest,
                file=raw.name,
                source="openimages-v7",
                group="oi-" + oid,
                phash=str(phash),
                classes="|".join(classes),
                accepted=int(not reason),
                reason=reason,
                image=str(image_out.relative_to(ROOT)),
                label=str(label.relative_to(ROOT)),
            )
        )
        c = candidates[oid]
        attribution.append(
            dict(
                image_id=oid,
                file=raw.name,
                sha256=digest,
                author=c["author"],
                title=c["title"],
                license=c["license"],
                landing_url=c["url"],
                download_url=c["download"],
                accessed="2026-12-10",
                accepted=int(not reason),
            )
        )
        tasks.append(
            dict(
                data=dict(
                    image=f"/data/local-files/?d=photos/openimages/raw/{raw.name}",
                    file_name=raw.name,
                    sha256=digest,
                    source="openimages-v7",
                ),
                annotations=[
                    dict(
                        was_cancelled=False,
                        result=[
                            dict(
                                from_name="label",
                                to_name="image",
                                type="rectanglelabels",
                                original_width=w,
                                original_height=h,
                                value=dict(
                                    x=x1 / w * 100,
                                    y=y1 / h * 100,
                                    width=(x2 - x1) / w * 100,
                                    height=(y2 - y1) / h * 100,
                                    rotation=0,
                                    rectanglelabels=[CLASSES[k]],
                                ),
                            )
                            for k, x1, y1, x2, y2 in clean
                        ],
                    )
                ],
            )
        )
    save_json(DATA / "manual_annotations.json", tasks)
    save_csv(DATA / "attribution.csv", attribution)
    save_csv(MANIFESTS / "road/openimages.csv", rows)
    real = [r for r in own if r["accepted"] == "1"] + [r for r in rows if r["accepted"]]
    save_csv(MANIFESTS / "road/real.csv", real)
    frames, boxes = Counter(), Counter()
    by_source = Counter()
    for r in real:
        counts = Counter(CLASSES[int(line.split()[0])] for line in (ROOT / r["label"]).read_text().splitlines())
        frames.update(counts.keys())
        boxes.update(counts)
        by_source[r["source"]] += 1
    coverage = [dict(label=k, accepted_boxes=boxes[k], accepted_frames=frames[k], needed=max(0, 50 - frames[k])) for k in CLASSES]
    save_csv(RESULTS / "road_coverage.csv", coverage)
    edits = dict(
        dropped=sum(len(d["drop"]) for d in review["frames"].values()),
        added=sum(len(d["add"]) for d in review["frames"].values()),
        draft_boxes=sum(len(drafts[i]["boxes"]) for i in review["frames"]),
    )
    save_json(
        RESULTS / "openimages_audit.json",
        dict(
            frames=len(rows),
            accepted=sum(r["accepted"] for r in rows),
            review_seconds_total=review["review_seconds_total"],
            review_edits=edits,
            real_frames_by_source=by_source,
            coverage=coverage,
        ),
    )
    print(coverage, by_source, edits)


if __name__ == "__main__":
    main()
