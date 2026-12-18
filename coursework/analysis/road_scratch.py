"""Сводка парных запусков YOLO11n на fold1."""

import csv
import json

import matplotlib.pyplot as plt

from coursework.common import PROTOCOL_PATH, ROOT, read_csv, sha256


def main():
    rows = []
    steps = set()
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True, sharey="row")
    for col, mode in enumerate(("base", "combined")):
        inputs = set()
        axes[0, col].set_title(mode)
        for init, color in (("scratch", "#b74713"), ("coco", "#135f98")):
            directory = ROOT / f"runs/road_{init}/fold1/{mode}"
            metrics = json.loads((directory / "metrics.json").read_text())
            expected = dict(
                split="fold1",
                mode=mode,
                init=init,
                epochs=30,
                imgsz=640,
                batch=8,
                device="mps",
                labels="manual",
                protocol_sha256=sha256(PROTOCOL_PATH),
                weights_sha256=sha256(directory / "detector/weights/last.pt"),
            )
            if not expected.items() <= metrics.items():
                raise ValueError(f"Проверьте параметры {directory}")
            inputs.add((sha256(directory / "train.txt"), sha256(directory / "val.txt")))
            steps.add(metrics["optimizer_steps"])
            rows.append(
                dict(
                    split="fold1",
                    mode=mode,
                    init=init,
                    epochs=metrics["epochs"],
                    map50_95=metrics["clean"]["map50_95"],
                    map50=metrics["clean"]["map50"],
                    train_seconds=metrics["train_seconds"],
                )
            )
            curve = read_csv(directory / "curve.csv")
            epochs = [int(r["epoch"]) for r in curve]
            if epochs != list(range(1, 31)):
                raise ValueError(f"Неполная кривая {directory}")
            for i, loss in enumerate(("box_loss", "cls_loss", "dfl_loss")):
                ax = axes[i, col]
                if not col:
                    ax.set_ylabel(loss)
                for part, style, name in (("train", "-", "обучение"), ("val", "--", "проверка")):
                    values = [float(r[f"{part}/{loss}"]) for r in curve]
                    ax.plot(epochs, values, style, color=color, label=f"{init}, {name}")
        if len(inputs) != 1 or len(steps) != 1:
            raise ValueError(f"Разные списки данных или бюджеты для {mode}")
        axes[-1, col].set_xlabel("Эпоха")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    results = ROOT / "results"
    fig.savefig(results / "figures/road_scratch.png", dpi=200)
    plt.close(fig)
    with (results / "road_scratch.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
