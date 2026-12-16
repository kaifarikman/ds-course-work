"""Train and evaluate YOLO11n for one split and mode of the road series.

Equal optimizer updates: every run of a partition iterates an epoch list of the same length
(the size of the largest mode, base + real + synthetic). Smaller modes repeat their own frames in
reproducible shuffled order to fill it. Online augmentation is disabled in every mode, so modes differ
only in data. The last scheduled weights are evaluated; the final test is touched once per final model.
"""
import argparse
import json
import math
import os
import random
import resource
import shutil
import sys
import time

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

from common import CACHE, CLASSES, MANIFESTS, RESULTS, ROOT, read_csv, save_csv, save_json, sha256

CONFIG = ROOT / "configs/protocol.yaml"
WEIGHTS = CACHE / "weights/yolo11n.pt"
ROBUST = ROOT / "data/derived/robust"
CONDITIONS = ("clean", "brightness_0.75", "brightness_0.50", "blur_sigma1", "blur_sigma2")


class StatsValidator(DetectionValidator):
    """Keep per-image match statistics so the test metric can be bootstrapped by frame."""

    def update_metrics(self, preds, batch):
        before = len(self.metrics.stats.get("tp", []))
        super().update_metrics(preds, batch)
        store = getattr(self, "per_image", [])
        for i in range(before, len(self.metrics.stats["tp"])):
            store.append({k: self.metrics.stats[k][i] for k in ("tp", "conf", "pred_cls", "target_cls")})
        self.per_image = store


def lists(split, mode, cfg):
    partitions = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "road/splits.csv")}
    base = read_csv(MANIFESTS / "road/base.csv")
    train = [str(ROOT / r["image"]) for r in base if partitions[r["id"]] not in ("test", split)]
    evaluation = [str(ROOT / r["image"]) for r in base if partitions[r["id"]] == ("test" if split == "final" else split)]
    real = [str(ROOT / r["image"]) for r in read_csv(MANIFESTS / "road/real.csv")]
    synthetic = [str(ROOT / r["image"]) for r in read_csv(MANIFESTS / f"road/synthetic_{split}.csv")]
    if len(synthetic) != cfg["road"]["synthetic_minimum"]:
        raise ValueError("Unexpected synthetic count")
    epoch_length = len(train) + len(real) + len(synthetic)
    items = list(train)
    if mode in ("real", "combined", "combined_small"):
        items += real
    if mode in ("synthetic", "combined"):
        items += synthetic
    if mode in ("synthetic_small", "combined_small"):
        # variant 3/4 of the assignment: generated frames in the volume of the real addition
        small = [str(ROOT / r["image"]) for r in read_csv(MANIFESTS / f"road/synthetic_small_{split}.csv")]
        if len(small) != len(real):
            raise ValueError("Unexpected small synthetic count")
        items += small
    if mode == "codex":
        # side experiment: the synthetic set with some frames swapped for Codex-edited ones, same size and steps
        partition_of_parent = {r["id"]: partitions[r["id"]] for r in base}
        edited = [str(ROOT / r["image"]) for r in read_csv(MANIFESTS / "road/codex.csv")
                  if partition_of_parent[r["parent"]] not in ("test", split)]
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
    data.write_text(yaml.safe_dump({"path": str(directory), "train": f"eval-{name}.txt",
                                    "val": f"eval-{name}.txt", "names": list(CLASSES)}))
    model = YOLO(str(weights))
    validator_holder = {}

    class Capture(StatsValidator):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            validator_holder["v"] = self

    start = time.perf_counter()
    metrics = model.val(data=str(data), imgsz=imgsz, batch=16, device=device, conf=0.001, iou=0.7,
                        plots=False, verbose=False, validator=Capture, project=str(directory), name=f"val-{name}",
                        exist_ok=True)
    seconds = time.perf_counter() - start
    per_image = validator_holder["v"].per_image
    np.savez_compressed(directory / f"stats-{name}.npz",
                        tp=np.array([s["tp"] for s in per_image], dtype=object),
                        conf=np.array([s["conf"] for s in per_image], dtype=object),
                        pred_cls=np.array([s["pred_cls"] for s in per_image], dtype=object),
                        target_cls=np.array([s["target_cls"] for s in per_image], dtype=object),
                        files=np.array(validator_holder["v"].dataloader.dataset.im_files))
    box = metrics.box
    return dict(map50_95=float(box.map), map50=float(box.map50), precision=float(box.mp), recall=float(box.mr),
                ap50_95_by_class={CLASSES[int(c)]: float(a) for c, a in zip(box.ap_class_index, box.maps[box.ap_class_index])},
                frames=len(val_list), eval_seconds=seconds)


def run(split, mode, device, epochs=None, imgsz=None):
    cfg = yaml.safe_load(CONFIG.read_text())
    s = dict(cfg["road"]["series"])
    extended = epochs is not None or imgsz is not None  # side experiment with a larger budget, own run folder
    s["epochs"] = epochs or s["epochs"]
    s["image_size"] = imgsz or s["image_size"]
    epoch, evaluation, unique = lists(split, mode, cfg)
    root = "runs/road_long" if extended else ("runs/road_codex" if mode == "codex" else "runs/road")
    directory = ROOT / root / split / mode
    if (directory / "metrics.json").exists():
        print("done", directory)
        return
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    (directory / "train.txt").write_text("\n".join(epoch) + "\n")
    # Final models are monitored on a fixed development subset; the test is evaluated once after training.
    monitor = evaluation if split != "final" else epoch[:200]
    (directory / "val.txt").write_text("\n".join(monitor) + "\n")
    (directory / "dataset.yaml").write_text(yaml.safe_dump({"path": str(directory), "train": "train.txt",
                                                            "val": "val.txt", "names": list(CLASSES)}))
    if sha256(WEIGHTS) != cfg["road"]["initial_weights_sha256"]:
        raise ValueError("Unexpected initial weights")
    memory = []
    model = YOLO(str(WEIGHTS))

    def sample(trainer):
        if device == "mps":
            memory.append(torch.mps.driver_allocated_memory())

    model.add_callback("on_train_batch_end", sample)
    start = time.perf_counter()
    model.train(data=str(directory / "dataset.yaml"), project=str(directory), name="detector", exist_ok=True,
                device=device, epochs=s["epochs"], imgsz=s["image_size"], batch=s["batch"], nbs=s["batch"],
                optimizer="AdamW", lr0=s["lr0"], warmup_epochs=0.0, workers=s["workers"], amp=False,
                seed=cfg["seed"], deterministic=True, cache=False, plots=False, val=True,
                mosaic=0, mixup=0, copy_paste=0, cutmix=0, close_mosaic=0, translate=0, scale=0, degrees=0,
                shear=0, perspective=0, flipud=0, fliplr=0, hsv_h=0, hsv_s=0, hsv_v=0, bgr=0, erasing=0)
    train_seconds = time.perf_counter() - start
    weights = directory / "detector/weights/last.pt"
    curve = directory / "detector/results.csv"
    shutil.copyfile(curve, directory / "curve.csv")
    steps = s["epochs"] * math.ceil(len(epoch) / s["batch"])
    result = dict(task="road", split=split, mode=mode, device=device, torch=torch.__version__,
                  ultralytics=ultralytics.__version__, unique_train_frames=unique, epoch_length=len(epoch),
                  epochs=s["epochs"], batch=s["batch"], optimizer_steps=steps, train_seconds=train_seconds,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  peak_mps_driver_bytes_sampled_per_batch=max(memory, default=0),
                  protocol_sha256=sha256(CONFIG), weights_sha256=sha256(weights))
    conditions = CONDITIONS if split == "final" else ("clean",)
    for condition in conditions:
        files = evaluation if condition == "clean" else [
            str(ROBUST / condition / "images" / os.path.basename(f)) for f in evaluation]
        result[condition] = evaluate(weights, files, directory, condition, s["image_size"], device)
    save_json(directory / "metrics.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "clean"}, default=str)[:400])
    print("clean", result["clean"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=[f"fold{i}" for i in range(1, 6)] + ["final"], required=True)
    parser.add_argument("--mode", choices=["base", "real", "synthetic_small", "combined_small", "synthetic", "combined", "codex"], required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()
    run(args.split, args.mode, args.device, args.epochs, args.imgsz)
