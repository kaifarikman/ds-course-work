"""Трёхэпохный технический пилот на BDD100K, включая настоящий перезапуск процесса."""

import argparse
import hashlib
import json
import math
import os
import random
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from coursework.common import (
    CACHE,
    CLASSES,
    MANIFESTS,
    PROTOCOL_PATH,
    RESULTS,
    ROOT,
    protocol,
    read_csv,
    read_json,
    save_json,
    sha256,
)

MANIFEST = MANIFESTS / "road/pilot.csv"
WEIGHTS = CACHE / "weights/yolo11n.pt"


def prepare(device):
    cfg = protocol()
    settings = cfg["road"]["pilot"]
    rows = read_csv(MANIFEST)
    groups = {}
    seen = set()
    digest = hashlib.sha256()
    digest.update(PROTOCOL_PATH.read_bytes())
    digest.update(MANIFEST.read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update((device + torch.__version__ + ultralytics.__version__).encode())
    paths = {"train": [], "val": []}
    for row in rows:
        role = row["role"]
        if row["id"] in seen or groups.setdefault(row["group"], role) != role:
            raise ValueError(f"Duplicate or shared pilot scene: {row['id']}")
        seen.add(row["id"])
        image, label = (ROOT / row[key] for key in ("image", "label"))
        if image.parent != ROOT / "data/bdd/images/train" or image.stem != label.stem:
            raise ValueError(f"Unexpected pilot pair: {image}, {label}")
        paths[role].append(str(image))
        for path in (image, label):
            digest.update(bytes.fromhex(sha256(path)))
    if [len(paths[k]) for k in ("train", "val")] != [settings["train_frames"], settings["validation_frames"]]:
        raise ValueError("Unexpected pilot size")
    if sha256(WEIGHTS) != cfg["road"]["initial_weights_sha256"]:
        raise ValueError("Unexpected initial detector weights")
    signature = digest.hexdigest()
    directory = ROOT / "runs/pilot-road" / signature[:12]
    directory.mkdir(parents=True, exist_ok=True)
    for role, files in paths.items():
        (directory / f"{role}.txt").write_text("\n".join(files) + "\n")
    dataset = {"path": str(directory), "train": "train.txt", "val": "val.txt", "names": list(CLASSES)}
    (directory / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    return cfg, directory, signature


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


class TimedTrainer(DetectionTrainer):
    def validate(self):
        sync(self.device.type)
        start = time.perf_counter()
        metrics = super().validate()
        sync(self.device.type)
        self.validation_seconds = time.perf_counter() - start
        return metrics

    def save_model(self):
        start = time.perf_counter()
        result = super().save_model()
        self.save_seconds = time.perf_counter() - start
        return result


class SavedFirstEpoch(Exception):
    pass


def train_stage(device, stage):
    cfg, directory, signature = prepare(device)
    settings = cfg["road"]["pilot"]
    run = directory / "detector"
    checkpoint = run / "weights/last.pt"
    previous = read_json(directory / "epoch-1.json") if stage == "resume" else None
    model = YOLO(str(checkpoint if previous else WEIGHTS))
    steps = []
    memory = []
    step_start = 0.0
    epoch_start = 0.0
    launched = time.perf_counter()
    startup = 0.0

    def begin(t):
        nonlocal startup
        startup = time.perf_counter() - launched
        if t.device.type != device:
            raise RuntimeError(f"Expected {device}, got {t.device}")
        if previous:
            if (
                t.start_epoch != 1
                or t.ema.updates != previous["cumulative_updates"]
                or not t.optimizer.state
                or signature != previous["signature"]
                or t.scheduler.last_epoch != t.start_epoch - 1
            ):
                raise ValueError("Checkpoint state or dataset differs at restart")

    def begin_epoch(t):
        nonlocal epoch_start
        # генераторы перемешивания и аугментаций берутся из номера эпохи: новый процесс получает те же потоки
        seed = cfg["seed"] + t.epoch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device == "mps":
            torch.mps.manual_seed(seed)
        t.train_loader.generator.manual_seed(seed)
        t.train_loader.reset()
        steps.clear()
        memory.clear()
        epoch_start = time.perf_counter()

    def begin_batch(t):
        nonlocal step_start
        sync(device)
        step_start = time.perf_counter()

    def end_batch(t):
        sync(device)
        steps.append(time.perf_counter() - step_start)
        if device == "mps":
            memory.append(torch.mps.driver_allocated_memory())

    def end_epoch(t):
        epoch = t.epoch + 1
        if epoch > settings["epochs"]:
            return
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        save_json(
            directory / f"epoch-{epoch}.json",
            dict(
                epoch=epoch,
                signature=signature,
                cumulative_updates=t.ema.updates,
                start_epoch=t.start_epoch,
                scheduler_epoch=t.scheduler.last_epoch,
                learning_rate=t.optimizer.param_groups[0]["lr"],
                epoch_seed=cfg["seed"] + t.epoch,
                process_id=os.getpid(),
                startup_seconds=startup,
                epoch_seconds=time.perf_counter() - epoch_start,
                step_seconds=steps,
                validation_seconds=t.validation_seconds,
                save_seconds=t.save_seconds,
                peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
                peak_sampled_mps_driver_bytes=max(memory, default=0),
                metrics=t.metrics,
            ),
        )
        if stage == "first" and epoch == 1:
            raise SavedFirstEpoch()

    for name, callback in (
        ("on_train_start", begin),
        ("on_train_epoch_start", begin_epoch),
        ("on_train_batch_start", begin_batch),
        ("on_train_batch_end", end_batch),
        ("on_fit_epoch_end", end_epoch),
    ):
        model.add_callback(name, callback)
    try:
        model.train(
            trainer=TimedTrainer,
            data=str(directory / "dataset.yaml"),
            project=str(directory),
            name="detector",
            exist_ok=True,
            resume=bool(previous),
            device=device,
            epochs=settings["epochs"],
            imgsz=settings["image_size"],
            batch=settings["batch"],
            nbs=settings["batch"],
            optimizer="AdamW",
            lr0=0.001,
            warmup_epochs=0.0,
            workers=0,
            amp=False,
            seed=cfg["seed"],
            cache=False,
            plots=False,
            mosaic=0,
            mixup=0,
            copy_paste=0,
            cutmix=0,
            close_mosaic=0,
            translate=0,
            scale=0,
            degrees=0,
            shear=0,
            perspective=0,
            flipud=0,
            fliplr=0,
            hsv_h=0,
            hsv_s=0,
            hsv_v=0,
            bgr=0,
        )
    except SavedFirstEpoch:
        if not checkpoint.is_file():
            raise


def main(device):
    cfg, directory, signature = prepare(device)
    settings = cfg["road"]["pilot"]
    checkpoint = directory / "detector/weights/last.pt"
    finished = directory / "complete.json"
    if not finished.exists():
        for stage in ("first", "resume"):
            if stage == "first" and (directory / "epoch-1.json").exists() and checkpoint.exists():
                continue
            with (directory / f"{stage}.log").open("a") as log:
                subprocess.run(
                    [sys.executable, "-m", "coursework.pilots.pilot_road", "--device", device, "--stage", stage],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        records = [read_json(directory / f"epoch-{i + 1}.json") for i in range(settings["epochs"])]
        expected = math.ceil(settings["train_frames"] / settings["batch"])
        if any(
            len(r["step_seconds"]) != expected or r["cumulative_updates"] != expected * r["epoch"] or r["signature"] != signature
            for r in records
        ):
            raise ValueError("Incomplete epochs or optimizer updates")
        if records[0]["process_id"] == records[1]["process_id"] or records[1]["start_epoch"] != 1:
            raise ValueError("Restart was not exercised")
        if not checkpoint.is_file() or not all(math.isfinite(v) for v in records[-1]["metrics"].values()):
            raise ValueError("Missing weights or invalid metrics")
        warm = [s for r in records for s in r["step_seconds"][1:]]
        val_frame = np.mean([r["validation_seconds"] / settings["validation_frames"] for r in records])
        batch = settings["batch"]
        # только сценарий: один проход по самому большому варианту, 50 реальных кадров условно
        steps_total = 20 * math.ceil((2400 + 3500 + 50) / batch) + 4 * math.ceil((3000 + 3500 + 50) / batch)
        startup = records[0]["startup_seconds"]
        overhead = (20 * 600 + 4 * 500) * val_frame + 24 * (np.mean([r["save_seconds"] for r in records]) + startup)
        estimate = [(steps_total * v + overhead) / 3600 for v in np.percentile(warm, [10, 90])]
        summary = dict(
            task="road",
            pilot=True,
            device=device,
            torch=torch.__version__,
            ultralytics=ultralytics.__version__,
            settings=settings,
            signature=signature,
            manifest_sha256=sha256(MANIFEST),
            initial_weights_sha256=sha256(WEIGHTS),
            final_weights=str(checkpoint.relative_to(ROOT)),
            final_weights_sha256=sha256(checkpoint),
            restarted_after_epoch=1,
            total_optimizer_updates=records[-1]["cumulative_updates"],
            epoch_seconds=[r["epoch_seconds"] for r in records],
            first_batch_seconds=records[0]["step_seconds"][0],
            warm_mean_batch_seconds=float(np.mean(warm)),
            validation_seconds_per_frame=float(val_frame),
            peak_rss_bytes=max(r["peak_rss_bytes"] for r in records),
            peak_mps_driver_bytes_sampled_per_batch=max(r["peak_sampled_mps_driver_bytes"] for r in records),
            last_epoch_metrics=records[-1]["metrics"],
            projected_detector_hours_p10_p90=estimate,
            projection_assumptions="24 runs, one largest-mode pass (50 real frames assumed), one validation and save per run; excludes data preparation, robustness tests and resume overhead.",
        )
        save_json(finished, summary)
    summary = read_json(finished)
    save_json(RESULTS / "pilot.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--stage", choices=["first", "resume"])
    args = parser.parse_args()
    if args.stage:
        train_stage(args.device, args.stage)
    else:
        main(args.device)
