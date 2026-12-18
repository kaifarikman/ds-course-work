"""Рисунки и небольшие таблицы для отчёта, не требующие переобучения.

- results/figures/road_long_curves.png — 15 эпох при 960 px, финальное разбиение, четыре варианта (runs/road_long);
- results/review/road_best.png, road_worst.png — лучший и худший сгенерированный кадр финального разбиения
  с рамками, выбор по заявленному правилу (см. choose_frames); results/review/road_extremes.csv — числа выбора;
- results/review/sms_extremes.csv — лучшая и худшая сгенерированная SMS по ручной проверке 50 пар.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from coursework.common import MANIFESTS, RESULTS, ROOT, read_csv, save_csv
from coursework.modes import COLOR, LABEL, MARKER
from coursework.synthesis.road_gallery import tile

FIG = RESULTS / "figures"
REVIEW = RESULTS / "review"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def long_curves():
    """Final runs are monitored on the first 200 frames of their own training list (train_road.run), so the
    curves show how well each variant fits its training frames; the held-out test after epoch 15 is added."""
    import json

    from coursework.analysis.summarize import road_losses

    test = json.loads((RESULTS / "road_long.json").read_text())
    panels = [
        ("train_loss", "Суммарные потери, обучение"),
        ("val_loss", "Суммарные потери, монитор обучения"),
        ("metrics/mAP50-95(B)", "mAP50–95"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for mode in ("base", "real", "synthetic", "combined"):
        d = road_losses(pd.read_csv(ROOT / f"runs/road_long/final/{mode}/curve.csv").rename(columns=lambda c: c.strip()))
        for ax, (col, title) in zip(axes, panels):
            ax.plot(d.epoch, d[col], "--" if col == "val_loss" else "-", color=COLOR[mode], marker=MARKER[mode], ms=4, label=LABEL[mode])
            ax.set_title(title)
        axes[2].plot([15.6], [test[mode]["test"]], marker=MARKER[mode], color=COLOR[mode], ms=7, mfc="white", mew=1.5, ls="none")
    axes[2].annotate(
        "отложенный тест\nпосле 15 эпох",
        (15.6, 0.21),
        xytext=(10.3, 0.17),
        fontsize=7,
        arrowprops=dict(arrowstyle="->", color="0.4", lw=0.8),
    )
    axes[2].text(1, 0.47, "сплошные линии —\n200 обучающих кадров", fontsize=7, color="0.3")
    for ax in axes:
        ax.set_xlabel("Эпоха")
        ax.grid(alpha=0.2)
        ax.set_xticks(range(1, 16, 2))
    axes[0].legend(fontsize=7)
    fig.savefig(FIG / "road_long_curves.png", dpi=170)
    plt.close(fig)


def choose_frames():
    """Among generated frames of the final split: best = all boxes kept, the largest geometric change
    (shift and scale) without grey fill dominating; worst = the largest number of lost boxes, ties broken
    by the largest shift."""
    final = {r["id"] for r in read_csv(MANIFESTS / "road/synthetic_final.csv")}
    pool = pd.DataFrame(read_csv(MANIFESTS / "road/synthetic_pool.csv"))
    pool = pool[pool.id.isin(final)].copy()
    for c in ("boxes", "parent_boxes", "flip", "scale", "dx", "dy", "brightness", "contrast"):
        pool[c] = pd.to_numeric(pool[c])
    pool["lost"] = pool.parent_boxes - pool.boxes
    pool["shift"] = pool.dx.abs() + pool.dy.abs() + (pool.scale - 1).abs()
    kept = pool[(pool.lost == 0) & (pool.parent_boxes >= 15)]
    best = kept.sort_values("shift", ascending=False).iloc[0]
    worst = pool.sort_values(["lost", "shift"], ascending=False).iloc[0]
    rows = []
    for kind, r in (("best", best), ("worst", worst)):
        rows.append(
            dict(
                kind=kind,
                id=r.id,
                parent=r.parent,
                parent_boxes=int(r.parent_boxes),
                boxes=int(r.boxes),
                lost=int(r.lost),
                flip=int(r.flip),
                scale=round(r.scale, 3),
                dx=round(r.dx, 3),
                dy=round(r.dy, 3),
                brightness=round(r.brightness, 3),
                contrast=round(r.contrast, 3),
                frames_with_loss=int((pool.lost > 0).sum()),
                frames=len(pool),
                max_lost=int(pool.lost.max()),
            )
        )
        pair(r, REVIEW / f"road_{kind}.png")
    save_csv(REVIEW / "road_extremes.csv", rows)
    print(pd.DataFrame(rows).to_string())


def pair(r, path):
    base = {b["id"]: b for b in read_csv(MANIFESTS / "road/base.csv")}
    parent = base[r.parent]
    size = (900, 506)
    sheet = Image.new("RGB", (size[0] * 2 + 20, size[1]), "white")
    sheet.paste(tile(parent["image"], parent["label"], size), (0, 0))
    sheet.paste(tile(r.image, r.label, size), (size[0] + 20, 0))
    sheet.save(path)


def sms_extremes():
    review = pd.DataFrame(read_csv(RESULTS / "sms_synthetic_review.csv"))
    rank = {"ok": 0, "minor": 1, "meaning-changed": 2}
    review["rank"] = review.verdict.map(rank)
    review["len_ratio"] = review.synthetic.str.len() / review.parent.str.len()
    rows = review.sort_values(["rank", "len_ratio"]).to_dict("records")
    save_csv(
        REVIEW / "sms_extremes.csv",
        [
            dict(
                id=r["id"],
                label=r["label"],
                verdict=r["verdict"],
                comment=r["comment"],
                parent=r["parent"],
                synthetic=r["synthetic"],
            )
            for r in rows
        ],
    )
    print(review.verdict.value_counts().to_string())
    # лучший: вердикт ok и наибольшее нормированное расстояние правки (формулировка изменена сильнее всего, смысл сохранён), по классам
    # худший: вердикт meaning-changed, по числу изменённых элементов смысла, отмеченных при проверке
    from rapidfuzz.distance import Levenshtein

    review["edit"] = [Levenshtein.normalized_distance(a, b) for a, b in zip(review.parent, review.synthetic)]
    best = review[review.verdict == "ok"].sort_values("edit", ascending=False).groupby("label").head(1)
    worst = review[review.verdict == "meaning-changed"].copy()
    worst["changes"] = worst.comment.str.count("->") + worst.comment.str.count("became")
    worst = worst.sort_values(["changes", "edit"], ascending=False)
    pick = [
        dict(kind="best", id=r.id, label=r.label, edit=round(r.edit, 3), comment="", parent=r.parent, synthetic=r.synthetic)
        for r in best.itertuples()
    ]
    pick += [
        dict(
            kind="worst", id=r.id, label=r.label, edit=round(r.edit, 3), comment=r.comment, parent=r.parent, synthetic=r.synthetic
        )
        for r in worst.itertuples()
    ]
    save_csv(REVIEW / "sms_best_worst.csv", pick)


def crops_figure():
    """Five disagreement crops with letters, for the agreement section."""
    index = read_csv(REVIEW / "crops/index.csv")
    order = ["missed_small", "extra", "boundary", "class"]
    rows = sorted(index, key=lambda r: (order.index(r["type"]), r["cls"]))
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), gridspec_kw={"wspace": 0.04, "hspace": 0.18})
    for ax, r, letter in zip(axes.flat, rows, "абвгд"):
        ax.imshow(Image.open(ROOT / r["file"]))
        ax.set_title(f"{letter}) {r['frame'][:8]}", fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(rows) :]:
        ax.axis("off")
    fig.savefig(REVIEW / "disagreement_crops.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    crops_figure()
    long_curves()
    choose_frames()
    sms_extremes()
