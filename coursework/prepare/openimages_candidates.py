"""Сбор кандидатов уличных сцен с подходящей лицензией. Рамки источника используются только для поиска."""

import csv
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image, ImageDraw

from coursework.common import CACHE, MANIFESTS, RESULTS, save_csv

DIRECTORY = CACHE / "openimages"
BUCKET = "https://storage.googleapis.com/openimages/"
FILES = {"classes.csv": "v7/oidv7-class-descriptions-boxable.csv"}
for split, stem in (("validation", ""), ("test", "test-")):
    FILES[stem + "metadata.csv"] = f"2018_04/{split}/{split}-images-with-rotation.csv"
    FILES[stem + "boxes.csv"] = f"v5/{split}-annotations-bbox.csv"


def fetch(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with requests.get(url, timeout=(8, 30), stream=True) as resp:
                resp.raise_for_status()
                tmp = path.with_suffix(".part")
                with tmp.open("wb") as stream:
                    for part in resp.iter_content(262144):
                        stream.write(part)
                tmp.replace(path)
            return
        except requests.RequestException:
            if attempt == 2:
                raise


def main():
    for name, url in FILES.items():
        fetch(BUCKET + url, DIRECTORY / name)
    with (DIRECTORY / "classes.csv").open() as f:
        names = dict(csv.reader(f))
    rows = []
    for split, stem in (("validation", ""), ("test", "test-")):
        classes = defaultdict(set)
        with (DIRECTORY / (stem + "boxes.csv")).open() as f:
            for r in csv.DictReader(f):
                if r["IsDepiction"] == "0":
                    classes[r["ImageID"]].add(names[r["LabelName"]])
        with (DIRECTORY / (stem + "metadata.csv")).open() as f:
            for r in csv.DictReader(f):
                idx = r["ImageID"]
                tags = classes[idx]
                if not tags.intersection(("Traffic light", "Traffic sign", "Stop sign")):
                    continue
                if r["License"] != "https://creativecommons.org/licenses/by/2.0/":
                    continue
                rows.append(
                    dict(
                        id=idx,
                        split=split,
                        author=r["Author"],
                        license=r["License"],
                        url=r["OriginalLandingURL"],
                        title=r["Title"],
                        download=f"https://open-images-dataset.s3.amazonaws.com/{split}/{idx}.jpg",
                        light=int("Traffic light" in tags),
                        sign=int(bool(tags.intersection(("Traffic sign", "Stop sign")))),
                        car=int("Car" in tags),
                        person=int(bool(tags.intersection(("Person", "Man", "Woman")))),
                    )
                )
    rows.sort(key=lambda r: r["id"])
    random.Random(42).shuffle(rows)
    rows.sort(key=lambda r: -(r["light"] * 2 + r["sign"] + r["car"] + r["person"]))
    # оставляем кандидатов с запасом, в том числе и светофоры, и знаки
    selected = [r for r in rows if r["light"]][:85] + [r for r in rows if not r["light"] and r["sign"]][:55]

    def get(row):
        file = DIRECTORY / "images" / (row["id"] + ".jpg")
        fetch(row["download"], file)
        with Image.open(file) as im:
            im.verify()

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(get, selected))
    save_csv(MANIFESTS / "road/openimages_candidates.csv", selected)
    for offset in range(0, len(selected), 20):
        sheet = Image.new("RGB", (5 * 260, 4 * 185), "white")
        for i, row in enumerate(selected[offset : offset + 20]):
            with Image.open(DIRECTORY / "images" / (row["id"] + ".jpg")) as im:
                im.thumbnail((252, 153))
                x, y = i % 5 * 260, i // 5 * 185
                sheet.paste(im, (x, y))
                ImageDraw.Draw(sheet).text((x + 3, y + 155), f"{offset + i:03} {row['id']}", fill="black")
        sheet.save(RESULTS / f"candidates-{offset:03}.jpg")
    print("Candidate frames", len(selected))


if __name__ == "__main__":
    main()
