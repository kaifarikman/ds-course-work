"""Обучение и оценка YOLO11n для одного разбиения и варианта детекции.

Число обновлений одинаково у всех вариантов: «эпоха» разбиения — список длины самого большого варианта
(база + ручное + синтетика). Малые варианты повторяют свои кадры в воспроизводимом перемешанном порядке.
Встроенные аугментации выключены, поэтому варианты различаются только данными. Оцениваются последние
веса по расписанию; финальный тест используется один раз на финальную модель.
"""

import argparse
import json
import math
import os
import random
import resource
import shutil
import time

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

from coursework.common import (
    CACHE,
    CLASSES,
    MANIFESTS,
    MODES,
    PROTOCOL_PATH,
    ROOT,
    SPLITS,
    WITH_REAL,
    WITH_SMALL_SYNTHETIC,
    WITH_SYNTHETIC,
    protocol,
    read_csv,
    save_json,
    sha256,
)

WEIGHTS = CACHE / "weights/yolo11n.pt"
ROBUST = ROOT / "data/derived/robust"
CONDITIONS = ("clean", "brightness_0.75", "brightness_0.50", "blur_sigma1", "blur_sigma2")


class StatsValidator(DetectionValidator):
    """Сохраняет статистику совпадений по каждому кадру: по ней метрику на тесте бутстрапят по кадрам."""

    def update_metrics(self, preds, batch):
        before = len(self.metrics.stats.get("tp", []))
        super().update_metrics(preds, batch)
        store = getattr(self, "per_image", [])
        for i in range(before, len(self.metrics.stats["tp"])):
            store.append({k: self.metrics.stats[k][i] for k in ("tp", "conf", "pred_cls", "target_cls")})
        self.per_image = store


def image_paths(manifest):
    return [str(ROOT / r["image"]) for r in read_csv(MANIFESTS / "road" / manifest)]


def lists(split, mode, cfg, labels="manual"):
    """Возвращает список кадров «эпохи», кадры оценки и число уникальных обучающих кадров.

    labels="averaged": ручные кадры берутся с усреднённой разметкой (coursework/prepare/average_labels.py).
    """
    base = read_csv(MANIFESTS / "road/base.csv")
    partition = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "road/splits.csv")}
    held_out = "test" if split == "final" else split
    train = [str(ROOT / r["image"]) for r in base if partition[r["id"]] not in ("test", split)]
    evaluation = [str(ROOT / r["image"]) for r in base if partition[r["id"]] == held_out]
    real = image_paths("real_averaged.csv" if labels == "averaged" else "real.csv")
    synthetic = image_paths(f"synthetic_{split}.csv")
    if len(synthetic) != cfg["road"]["synthetic_minimum"]:
        raise ValueError(f"synthetic_{split}.csv: ожидалось {cfg['road']['synthetic_minimum']} кадров, получено {len(synthetic)}")
    epoch_length = len(train) + len(real) + len(synthetic)
    items = list(train)
    if mode in WITH_REAL:
        items += real
    if mode in WITH_SYNTHETIC:
        items += synthetic
    if mode in WITH_SMALL_SYNTHETIC:  # варианты 3 и 4: синтетика в объёме ручного дополнения
        small = image_paths(f"synthetic_small_{split}.csv")
        if len(small) != len(real):
            raise ValueError(f"synthetic_small_{split}.csv: ожидалось {len(real)} кадров, получено {len(small)}")
        items += small
    if mode == "codex":  # побочный эксперимент: часть синтетики заменена кадрами, переделанными Codex
        edited = [
            str(ROOT / r["image"])
            for r in read_csv(MANIFESTS / "road/codex.csv")
            if partition[r["parent"]] not in ("test", split)
        ]
        keep = random.Random(f"{cfg['seed']}|{split}|swap").sample(synthetic, len(synthetic) - len(edited))
        items += keep + edited
    rng = random.Random(f"{cfg['seed']}|{split}|{mode}")
    epoch = []
    while len(epoch) < epoch_length:
        block = list(items)
        rng.shuffle(block)
        epoch += block
    return epoch[:epoch_length], evaluation, len(items)


def evaluate(weights, val_list, directory, name, imgsz, device):
    data = directory / f"eval-{name}.yaml"
    (directory / f"eval-{name}.txt").write_text("\n".join(val_list) + "\n")
    data.write_text(
        yaml.safe_dump({"path": str(directory), "train": f"eval-{name}.txt", "val": f"eval-{name}.txt", "names": list(CLASSES)})
    )
    model = YOLO(str(weights))
    created = []

    class Capture(StatsValidator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    start = time.perf_counter()
    metrics = model.val(
        data=str(data),
        imgsz=imgsz,
        batch=16,
        device=device,
        conf=0.001,
        iou=0.7,
        plots=False,
        verbose=False,
        validator=Capture,
        project=str(directory),
        name=f"val-{name}",
        exist_ok=True,
    )
    seconds = time.perf_counter() - start
    validator = created[0]
    per_image = validator.per_image
    np.savez_compressed(
        directory / f"stats-{name}.npz",
        tp=np.array([s["tp"] for s in per_image], dtype=object),
        conf=np.array([s["conf"] for s in per_image], dtype=object),
        pred_cls=np.array([s["pred_cls"] for s in per_image], dtype=object),
        target_cls=np.array([s["target_cls"] for s in per_image], dtype=object),
        files=np.array(validator.dataloader.dataset.im_files),
    )
    box = metrics.box
    return dict(
        map50_95=float(box.map),
        map50=float(box.map50),
        precision=float(box.mp),
        recall=float(box.mr),
        ap50_95_by_class={CLASSES[int(c)]: float(a) for c, a in zip(box.ap_class_index, box.maps[box.ap_class_index])},
        frames=len(val_list),
        eval_seconds=seconds,
    )


def control_ready(directory, expected, epoch, evaluation):
    try:
        metrics = json.loads((directory / "metrics.json").read_text())
        metrics.setdefault("init", "coco")
        if "imgsz" not in metrics:
            metrics["imgsz"] = yaml.safe_load((directory / "detector/args.yaml").read_text())["imgsz"]
        return (
            all(metrics[key] == value for key, value in expected.items())
            and (directory / "train.txt").read_text().splitlines() == epoch
            and (directory / "val.txt").read_text().splitlines() == evaluation
            and metrics["weights_sha256"] == sha256(directory / "detector/weights/last.pt")
            and len((directory / "curve.csv").read_text().splitlines()) == expected["epochs"] + 1
            and all(math.isfinite(metrics["clean"][key]) for key in ("map50", "map50_95"))
            and metrics["train_seconds"] > 0
        )
    except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError):
        return False


def run(split, mode, device, epochs=None, imgsz=None, labels="manual", scratch=False, coco_control=False):
    cfg = protocol()
    s = dict(cfg["road"]["series"])
    extended = epochs is not None or imgsz is not None  # побочный эксперимент с большим бюджетом: своя папка запусков
    s["epochs"] = epochs or s["epochs"]
    s["image_size"] = imgsz or s["image_size"]
    epoch, evaluation, unique = lists(split, mode, cfg, labels)
    root = "runs/road_long" if extended else ("runs/road_codex" if mode == "codex" else "runs/road")
    init = "scratch" if scratch else "coco"
    control = scratch or coco_control
    if control:
        root = f"runs/road_{init}"
    if labels == "averaged":
        root += "_averaged"
    directory = ROOT / root / split / mode
    if control:
        expected = dict(init=init, imgsz=s["image_size"], epochs=s["epochs"], split=split, mode=mode,
                        labels=labels, device=device, protocol_sha256=sha256(PROTOCOL_PATH), batch=s["batch"])
        candidates = [directory, *sorted(directory.parent.glob(f"{mode}-retry-*"))]
        if coco_control and labels == "manual":
            candidates.append(ROOT / "runs/road_long" / split / mode)
        for candidate in candidates:
            if control_ready(candidate, expected, epoch, evaluation):
                print("done", candidate)
                return
        index = 0
        while directory.exists():
            index += 1
            directory = directory.with_name(f"{mode}-retry-{index}")
        directory.mkdir(parents=True)
    elif (directory / "metrics.json").exists():
        print("done", directory)
        return
    else:
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
    (directory / "train.txt").write_text("\n".join(epoch) + "\n")
    # финальные модели мониторятся на фиксированной части разработки; тест оценивается один раз после обучения
    monitor = evaluation if split != "final" else epoch[:200]
    (directory / "val.txt").write_text("\n".join(monitor) + "\n")
    (directory / "dataset.yaml").write_text(
        yaml.safe_dump({"path": str(directory), "train": "train.txt", "val": "val.txt", "names": list(CLASSES)})
    )
    if not scratch and sha256(WEIGHTS) != cfg["road"]["initial_weights_sha256"]:
        raise ValueError(f"{WEIGHTS}: контрольная сумма начальных весов не совпала с протоколом")
    memory = []
    model = YOLO("yolo11n.yaml") if scratch else YOLO(str(WEIGHTS))

    def sample(trainer):
        if device == "mps":
            memory.append(torch.mps.driver_allocated_memory())

    model.add_callback("on_train_batch_end", sample)
    start = time.perf_counter()
    model.train(
        **({"pretrained": False} if scratch else {}),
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
        val=True,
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
    train_seconds = time.perf_counter() - start
    weights = directory / "detector/weights/last.pt"
    curve = directory / "detector/results.csv"
    shutil.copyfile(curve, directory / "curve.csv")
    steps = s["epochs"] * math.ceil(len(epoch) / s["batch"])
    result = dict(
        task="road",
        split=split,
        mode=mode,
        labels=labels,
        device=device,
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        unique_train_frames=unique,
        epoch_length=len(epoch),
        epochs=s["epochs"],
        batch=s["batch"],
        optimizer_steps=steps,
        train_seconds=train_seconds,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_mps_driver_bytes_sampled_per_batch=max(memory, default=0),
        protocol_sha256=sha256(PROTOCOL_PATH),
        weights_sha256=sha256(weights),
    )
    conditions = CONDITIONS if split == "final" else ("clean",)
    for condition in conditions:
        files = (
            evaluation if condition == "clean" else [str(ROBUST / condition / "images" / os.path.basename(f)) for f in evaluation]
        )
        result[condition] = evaluate(weights, files, directory, condition, s["image_size"], device)
    if control:
        result.update(init=init, imgsz=s["image_size"])
    save_json(directory / "metrics.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "clean"}, default=str)[:400])
    print("clean", result["clean"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--mode", choices=[*MODES, "codex"], required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--labels", choices=["manual", "averaged"], default="manual")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scratch", action="store_true")
    group.add_argument("--coco-control", action="store_true")
    args = parser.parse_args()
    run(**vars(args))
