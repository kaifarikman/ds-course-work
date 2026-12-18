"""Пошаговая диагностика SMS-классификатора для шести вариантов на пяти проверочных фолдах.

Переобучает 30 фолдовых моделей с записью потерь на каждом шаге оптимизатора (runs/sms_diagnostics/, результаты не меняются),
затем рисует: validation.png — средние потери на обучении и проверке за первые 60 шагов (дальше кривые плоские,
уровень плато подписан под рисунком); batches.png — потери каждого батча до обновления, база против
полной синтетики на одной оси, со скользящим стандартным отклонением. --plot-only перерисовывает по steps.csv.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from coursework.common import MODES, RESULTS, ROOT, save_csv
from coursework.modes import COLOR, LABEL, SHORT

ZOOM = 60  # steps shown on the learning curves
SETTLED = 50  # batch-loss spread is measured after this step
WINDOW = 10


def collect():
    from coursework.training.train_sms import run

    frames = []
    for mode in MODES:
        for i in range(1, 6):
            split = f"fold{i}"
            run(split, mode, False, diagnostics=True)
            data = pd.read_csv(ROOT / "runs" / "sms_diagnostics" / split / mode / "curve.csv")
            frames.append(data.assign(mode=mode, fold=i))
    return pd.concat(frames, ignore_index=True)


def validation(df, folder):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), sharex=True, sharey=True, layout="constrained")
    for ax, mode in zip(axes.flat, MODES):
        g = df[(df["mode"] == mode) & (df.step <= ZOOM)].groupby("step")
        ax.plot(g.train_loss.mean(), color=COLOR[mode], label="обучение")
        ax.plot(g.val_loss.mean(), "--", color=COLOR[mode], label="проверка")
        ax.fill_between(
            g.val_loss.min().index,
            g.val_loss.min(),
            g.val_loss.max(),
            color=COLOR[mode],
            alpha=0.15,
            lw=0,
            label="размах проверки по разбиениям",
        )
        ax.set_title(f"{SHORT[mode].split()[0]}. {LABEL[mode]}", fontsize=9)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel(f"Шаг оптимизатора (первые {ZOOM} из 213)")
    fig.supylabel("Log loss, среднее по 5 разбиениям")
    fig.savefig(folder / "validation.png", dpi=170)
    plt.close(fig)


def batches(df, folder):
    """Batch loss of fold 1 for base and full generated data on the same axis, plus rolling spread."""
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 5.6), sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[2, 1])
    )
    for mode in ("base", "synthetic"):
        f = df[(df["mode"] == mode) & (df.fold == 1)].set_index("step").batch_loss.iloc[1:]
        top.plot(f, color=COLOR[mode], lw=1, alpha=0.85, label=LABEL[mode])
        bottom.plot(f.rolling(WINDOW).std(), color=COLOR[mode], lw=1.5, label=LABEL[mode])
    top.set_ylabel("Log loss батча до обновления")
    bottom.set_ylabel(f"Ст. откл. за {WINDOW} шагов")
    bottom.set_xlabel("Шаг оптимизатора, первое разбиение")
    top.axvline(SETTLED, color="0.6", lw=0.8, ls=":")
    bottom.axvline(SETTLED, color="0.6", lw=0.8, ls=":")
    top.legend(fontsize=8)
    for ax in (top, bottom):
        ax.grid(alpha=0.2)
    fig.savefig(folder / "batches.png", dpi=170)
    plt.close(fig)


def summary(df, folder):
    rows = []
    for mode in MODES:
        d = df[df["mode"] == mode]
        after = d[d.step > SETTLED]
        g = d.groupby("step").val_loss.mean()
        rows.append(
            dict(
                mode=mode,
                batch_loss_std_after_50=after.groupby("fold").batch_loss.std().mean(),
                batch_loss_mean_after_50=after.batch_loss.mean(),
                val_loss_step30=g.loc[30],
                val_loss_step60=g.loc[ZOOM],
                val_loss_last=g.iloc[-1],
                val_loss_min=g.min(),
                step_of_min=int(g.idxmin()),
            )
        )
    save_csv(folder / "summary.csv", rows)
    print(pd.DataFrame(rows).to_string())


def controls():
    """Five-fold interventions, keeping the optimizer budget and original validation sets fixed."""
    from coursework.training.train_sms import run

    experiments = [
        ("size", 5572, {}), *[("size", n, {"synthetic_limit": n}) for n in (3000, 1500, 500)],
        *[("weight", w, {"synthetic_weight": w}) for w in (0.25, 0.5)],
        ("batch", "stratified", {"stratified": True}),
    ]
    baseline = pd.read_csv(RESULTS / "sms_diagnostics/steps.csv")
    frames = []
    for experiment, value, options in experiments:
        for i in range(1, 6):
            if not options:
                data = baseline[(baseline["mode"] == "synthetic") & (baseline.fold == i)].copy()
            else:
                data = pd.DataFrame(run(f"fold{i}", "synthetic", False, diagnostics=True, control=True, **options))
            frames.append(data.assign(experiment=experiment, factor=str(value), fold=i))
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(RESULTS / "synthetic_slowdown_steps.csv", index=False)
    rows = []
    for (experiment, factor), d in data.groupby(["experiment", "factor"], sort=False):
        for fold, f in d.groupby("fold"):
            rows.append(control_metrics(experiment, factor, fold, f))
        mean = d.groupby("step").mean(numeric_only=True).reset_index()
        rows.append(control_metrics(experiment, factor, "mean_curve", mean))
    for experiment, factor in (("weight", "1"), ("batch", "random")):
        rows.extend([{**r, "experiment": experiment, "factor": factor}
                     for r in rows.copy() if r["experiment"] == "size" and r["factor"] == "5572"])
    detail = pd.DataFrame(rows)
    stats = detail[detail.fold != "mean_curve"].drop(columns="fold").groupby(["experiment", "factor"], sort=False)
    aggregate = stats.agg(["mean", "std"])
    aggregate.columns = ["_".join(c) for c in aggregate.columns]
    detail = detail.merge(aggregate.reset_index(), on=["experiment", "factor"])
    fold_rows = detail[detail.fold != "mean_curve"]
    metrics = ["step_of_min", "val_loss_min", "val_loss_last"]
    reference = fold_rows[(fold_rows.experiment == "size") & (fold_rows.factor == "5572")].set_index("fold")[metrics]
    paired = []
    for (experiment, factor), group in fold_rows.groupby(["experiment", "factor"]):
        delta = group.set_index("fold")[metrics] - reference
        paired.append(dict(experiment=experiment, factor=factor, **{
            f"{metric}_paired_{stat}": getattr(delta[metric], stat)()
            for metric in metrics for stat in ("mean", "std")
        }))
    detail = detail.merge(pd.DataFrame(paired), on=["experiment", "factor"])
    detail.to_csv(RESULTS / "synthetic_slowdown.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, experiment, title in zip(axes, ("size", "weight", "batch"),
                                    ("Число синтетических SMS", "Вес синтетического SMS", "Состав пакета")):
        for factor, f in detail[(detail.experiment == experiment) & (detail.fold == "mean_curve")].groupby("factor"):
            ax.errorbar(f.step_of_min_mean, f.val_loss_min_mean, xerr=f.step_of_min_std, yerr=f.val_loss_min_std,
                        marker="o", capsize=3, label=factor)
        ax.set_title(title)
        ax.set_xlabel("Шаг минимума")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Минимум log loss (среднее ± SD)")
    fig.savefig(RESULTS / "figures/synthetic_slowdown.png", dpi=170)
    plt.close(fig)


def control_metrics(experiment, factor, fold, d):
    d = d.sort_values("step")
    best = d.loc[d.val_loss.idxmin()]
    return dict(experiment=experiment, factor=factor, fold=fold, step_of_min=int(best.step),
                val_loss_min=best.val_loss, val_loss_last=d.val_loss.iloc[-1],
                generated_fraction=d.generated_fraction.mean(), epoch_of_min=best.epoch)


if __name__ == "__main__":
    folder = RESULTS / "sms_diagnostics"
    folder.mkdir(exist_ok=True)
    if "--controls" in sys.argv:
        controls()
        sys.exit(0)
    if "--plot-only" in sys.argv:
        data = pd.read_csv(folder / "steps.csv")
    else:
        data = collect()
        data.to_csv(folder / "steps.csv", index=False)
    validation(data, folder)
    batches(data, folder)
    summary(data, folder)
