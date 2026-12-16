"""Пилот: переделка кадров разработки BDD100K через редактирование изображений Codex с сохранением положения объектов.

Родители — только кадры разработки (не тест). Результаты и производные BDD лежат в data/derived/
(в .gitignore, не распространяются). Запуск возобновляемый: готовые результаты пропускаются.

  ai-account run codex <profile> -- .cache/coursework/codex-venv/bin/python -m coursework.experiments.edit_frames_codex --count 10
"""

import argparse
import concurrent.futures
import csv
import json
import random
import shutil
import threading
import time
from pathlib import Path

from openai_codex import Codex, LocalImageInput, Sandbox, TextInput
from openai_codex.generated.v2_all import ReasoningEffort
from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[2]  # без импорта common: скрипт идёт в отдельном окружении Codex
OUT = ROOT / "data/derived/codex_synth"
PROMPT_VERSION = "restyle-hq-v2"
MODEL, EFFORT = "gpt-6.1-terra", ReasoningEffort.medium
LOOKS = {
    "night": "night: dark sky, street lamps and headlights on",
    "rain": "heavy rain: grey sky, wet road with reflections",
    "fog": "light fog: reduced contrast in the distance",
    "snow": "winter: snow on roadsides and roofs, overcast sky",
    "dusk": "dusk: low warm sun and long shadows",
}
PROMPT = (
    "Edit the attached dashcam photo with your built-in image generation tool and save the single result as "
    "{name} in the current directory. Do not draw with code.\n\n"
    "Change the weather and lighting to {look}. Also make it a high-quality photograph: sharp focus, no motion blur, "
    "no sensor noise or compression artefacts, clean detail and natural colours, as if shot on a good camera. "
    "Sharpen what is already there; never invent detail that changes what an object is.\n"
    "This image keeps its existing object annotations, so: every car, "
    "person, traffic light and traffic sign must stay at exactly the same pixel position, size and shape; do not "
    "add, remove, move, resize or replace any object; keep the same camera viewpoint, crop and 16:9 framing, "
    "including very small distant objects."
)
LOCK = threading.Lock()
STOP = threading.Event()
ERRORS = []  # consecutive failures; many in a row means the quota or the service is gone


def read(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def choose(count):
    partitions = {r["id"]: r["partition"] for r in read(ROOT / "manifests/road/splits.csv")}
    dev = [r for r in read(ROOT / "manifests/road/base.csv") if partitions[r["id"]] != "test"]
    random.Random(42).shuffle(dev)
    pilot, rest = dev[:10], dev[10:]  # the first ten are the pilot, taken before the daytime rule
    chosen = pilot[:count]
    for row in rest:
        if len(chosen) >= count:
            break
        with Image.open(ROOT / row["image"]) as im:  # restyle daytime frames only, so night and dusk change something
            if ImageStat.Stat(im.convert("L").resize((160, 90))).mean[0] >= 80:
                chosen.append(row)
    return chosen


def work(job):
    row, look = job
    name = f"{Path(row['image']).stem}-{look}.png"
    target = OUT / "images" / name
    if target.exists() or STOP.is_set():
        return
    folder = OUT / "work" / target.stem
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "source.jpg"
    shutil.copy(ROOT / row["image"], source)
    start = time.perf_counter()
    try:
        with Codex() as codex:
            thread = codex.thread_start(cwd=str(folder), sandbox=Sandbox.workspace_write, model=MODEL)
            thread.run([TextInput(PROMPT.format(name=name, look=LOOKS[look])), LocalImageInput(str(source))], effort=EFFORT)
        error = "" if (folder / name).exists() else "no output file"
        if not error:
            with Image.open(folder / name) as check:  # reject a half-written copy; a rerun regenerates it
                check.load()
    except Exception as exc:  # quota or transport errors: record and keep the other jobs going
        error = f"{type(exc).__name__}: {exc}"[:300]
    if not error:
        shutil.move(folder / name, target)
    record = dict(
        parent=row["id"],
        image=row["image"],
        label=row["label"],
        look=look,
        file=name,
        seconds=round(time.perf_counter() - start, 1),
        model=MODEL,
        prompt=PROMPT_VERSION,
        error=error,
    )
    with LOCK:
        with (OUT / "log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(name[:20], look, record["seconds"], error or "ok", flush=True)
        ERRORS.append(1) if error else ERRORS.clear()
        if len(ERRORS) >= 8:
            print("8 failures in a row, stopping; rerun later to resume", flush=True)
            STOP.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    looks = list(LOOKS)
    jobs = [(row, looks[i % len(looks)]) for i, row in enumerate(choose(args.count))]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, jobs))


if __name__ == "__main__":
    main()
