"""Сравнение YOLO11n и YOLO11s в настройках основной серии: results/model_choice_road.csv.

Обе модели стартуют с весов COCO и учатся на базовой обучающей части фолда 1 (2 400 кадров) три эпохи при 640 px
с оптимизатором, батчем и выключенными аугментациями основной серии, затем оцениваются на проверочных
кадрах фолда 1. Тестовые кадры не используются.
"""

import os
import resource
import shutil
import time

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from coursework.common import CACHE, CLASSES, MANIFESTS, RESULTS, ROOT, protocol, read_csv
from coursework.training.train_road import evaluate


def main(device="mps"):
    cfg = protocol()
    s = cfg["road"]["series"]
    partitions = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "road/splits.csv")}
    base = read_csv(MANIFESTS / "road/base.csv")
    train = [str(ROOT / r["image"]) for r in base if partitions[r["id"]] not in ("test", "fold1")]
    val = [str(ROOT / r["image"]) for r in base if partitions[r["id"]] == "fold1"]
    rows = []
    for name in ("yolo11n", "yolo11s"):
        weights = CACHE / f"weights/{name}.pt"
        if not weights.exists():  # official Ultralytics release asset, fetched once
            weights.parent.mkdir(parents=True, exist_ok=True)
            YOLO(f"{name}.pt")
            shutil.move(f"{name}.pt", weights)
        directory = ROOT / "runs/model_choice_road" / name
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        (directory / "train.txt").write_text("\n".join(train) + "\n")
        (directory / "val.txt").write_text("\n".join(val) + "\n")
        (directory / "dataset.yaml").write_text(
            yaml.safe_dump({"path": str(directory), "train": "train.txt", "val": "val.txt", "names": list(CLASSES)})
        )
        model = YOLO(str(weights))
        params = sum(p.numel() for p in model.model.parameters())
        start = time.perf_counter()
        model.train(
            data=str(directory / "dataset.yaml"),
            project=str(directory),
            name="detector",
            exist_ok=True,
            device=device,
            epochs=s["epochs"],
            imgsz=s["image_size"],
            batch=s["batch"],
            nbs=s["batch"],
            optimizer="AdamW",
            lr0=s["lr0"],
            warmup_epochs=0.0,
            workers=s["workers"],
            amp=False,
            seed=cfg["seed"],
            deterministic=True,
            cache=False,
            plots=False,
            val=False,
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
            erasing=0,
        )
        seconds = time.perf_counter() - start
        metrics = evaluate(directory / "detector/weights/last.pt", val, directory, "clean", s["image_size"], device)
        rows.append(
            dict(
                model=name,
                parameters_m=params / 1e6,
                train_seconds=seconds,
                seconds_per_epoch=seconds / s["epochs"],
                map50_95=metrics["map50_95"],
                map50=metrics["map50"],
                eval_ms_per_frame=1000 * metrics["eval_seconds"] / len(val),
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                torch=torch.__version__,
            )
        )
        pd.DataFrame(rows).to_csv(RESULTS / "model_choice_road.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
