"""Verify all source images, convert Label Studio geometry and draw converted boxes."""
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import imagehash

from common import CLASSES, MANIFESTS, RESULTS, ROOT, read_csv, read_json, save_csv, save_json, sha256

PHOTOS = ROOT/"data/photos"
COLORS = ("deepskyblue", "orange", "lime", "red")


def write_yolo(path, boxes):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [" ".join([str(k), *(f"{v:.8f}" for v in rect)]) for k, *rect in boxes]
    path.write_text("\n".join(lines)+ ("\n" if lines else ""))


def overlay(image, boxes):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = image.size
    for k, x, y, bw, bh in boxes:
        rect = [(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]
        draw.rectangle(rect, outline=COLORS[k], width=2)
    return canvas


def main():
    raw = {f.name:sha256(f) for f in (PHOTOS/"raw").iterdir() if f.suffix.lower() in (".jpg",".jpeg")}
    entries = read_csv(PHOTOS/"annotation/manifest.csv")
    assert raw == {r["file_name"]:r["sha256"] for r in entries}
    for r in entries:
        assert raw[r["annotated_file_name"]] == r["sha256"]
    exports = read_json(PHOTOS/"annotation/manual_annotations.json")
    assert {r["data"]["sha256"] for r in exports} == set(raw.values())
    assert len(exports) == len(set(raw.values()))
    inventory, overlays = [], []
    box_counts, frame_counts = Counter(), Counter()
    kept_boxes, kept_frames = Counter(), Counter()
    derived = ROOT/"data/derived/own"
    hashes = []
    for task in exports:
        data = task["data"]
        source = PHOTOS/"raw"/data["file_name"]
        digest = data["sha256"]
        assert sha256(source) == digest
        with Image.open(source) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        ann, = task["annotations"]
        assert not ann["was_cancelled"]
        boxes = []
        for box in ann["result"]:
            v = box["value"]
            assert (box["original_width"],box["original_height"]) == image.size
            assert box["type"] == "rectanglelabels" and not v.get("rotation",0)
            label, = v["rectanglelabels"]
            x,y,w,h = (v[k]/100 for k in ("x","y","width","height"))
            assert min(x,y)>=0 and min(w,h)>0 and max(x+w,y+h)<=1+1e-8
            boxes.append((CLASSES.index(label),x+w/2,y+h/2,w,h))
        path = derived/"labels"/(digest+".txt")
        write_yolo(path,boxes)
        (derived/"images").mkdir(parents=True,exist_ok=True)
        image.save(derived/"images"/(digest+".jpg"),quality=95)
        # Re-read emitted labels to validate the consumer's coordinates.
        checked = []
        for line in path.read_text().splitlines():
            k,*rect = line.split()
            checked.append((int(k),*map(float,rect)))
        rendered = overlay(image,checked)
        out = RESULTS/"photo_overlays"/(source.stem+".jpg")
        out.parent.mkdir(parents=True,exist_ok=True)
        rendered.thumbnail((960,960));rendered.save(out,quality=88)
        rendered.thumbnail((230,145))
        tile = Image.new("RGB",(240,172),"white");tile.paste(rendered,(0,0))
        ImageDraw.Draw(tile).text((3,148),source.stem[-19:],fill="black")
        overlays.append(tile)
        counts = Counter(CLASSES[b[0]] for b in boxes)
        box_counts.update(counts);frame_counts.update(counts.keys())
        phash = imagehash.phash(image)
        near = [old for old, h in hashes if phash-h <= 6]
        reason = "portrait" if source.stem.endswith(("02.51.34","02.51.42")) else ""
        if near and not reason:
            reason = "near duplicate of " + near[0]
        if not reason:
            hashes.append((digest,phash));kept_frames.update(counts.keys());kept_boxes.update(counts)
        inventory.append(dict(id=digest,file=source.name,source="own",group="own-collection",
                              phash=str(phash),classes="|".join(counts),accepted=int(not reason),
                              reason=reason,image=str((derived/"images"/(digest+".jpg")).relative_to(ROOT)),
                              label=str(path.relative_to(ROOT))))
    sheet = Image.new("RGB",(5*240,((len(overlays)+4)//5)*172),"white")
    for i,tile in enumerate(overlays): sheet.paste(tile,(i%5*240,i//5*172))
    sheet.save(RESULTS/"own-contact-sheet.jpg",quality=90)
    save_csv(MANIFESTS/"road/own.csv",inventory)
    save_csv(MANIFESTS/"road/real.csv",[r for r in inventory if r["accepted"]])
    save_csv(RESULTS/"road_coverage.csv",[
        dict(label=k,raw_boxes=box_counts[k],raw_frames=frame_counts[k],accepted_boxes=kept_boxes[k],
             accepted_frames=kept_frames[k],needed=max(0,50-kept_frames[k])) for k in CLASSES])
    result=dict(files=len(raw),unique=len(exports),boxes=sum(box_counts.values()),
                frames_by_class=frame_counts,boxes_by_class=box_counts,
                accepted=sum(r["accepted"] for r in inventory))
    save_json(RESULTS/"photos_audit.json",result)
    assert (len(raw),len(exports),sum(box_counts.values())) == (31,29,436)
    if (RESULTS/"sms_audit.json").exists():
        save_json(RESULTS/"audit.json",dict(sms=read_json(RESULTS/"sms_audit.json"),photos=result))
    print(result,flush=True)


if __name__ == "__main__":
    main()
