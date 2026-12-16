"""Превращение принятых правок Codex в обучающие кадры: JPEG 1280×720 с метками родителя.

Пишет data/derived/codex_synth/frames/{images,labels} и manifests/road/codex.csv. Запускать после check_codex_frames.py.
"""

import json
import shutil

from PIL import Image

from coursework.common import MANIFESTS, ROOT, save_csv

OUT = ROOT / "data/derived/codex_synth"


def main():
    images, labels = OUT / "frames/images", OUT / "frames/labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in json.loads((OUT / "frames.json").read_text()):
        if not r["accepted"]:
            continue
        stem = r["file"].rsplit(".", 1)[0]
        with Image.open(ROOT / r["image"]) as parent:
            size = parent.size
        with Image.open(OUT / "images" / r["file"]) as im:
            im.convert("RGB").resize(size, Image.LANCZOS).save(images / f"{stem}.jpg", quality=92)
        shutil.copyfile(ROOT / r["label"], labels / f"{stem}.txt")
        rows.append(
            dict(
                id=f"codex-{stem}",
                parent=r["parent"],
                look=r["look"],
                image=str((images / f"{stem}.jpg").relative_to(ROOT)),
                label=str((labels / f"{stem}.txt").relative_to(ROOT)),
            )
        )
    save_csv(MANIFESTS / "road/codex.csv", sorted(rows, key=lambda r: r["id"]))
    print(len(rows), "frames")


if __name__ == "__main__":
    main()
