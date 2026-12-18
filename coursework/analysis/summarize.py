"""Пересборка всех таблиц и рисунков серии из сохранённых запусков без переобучения.

Результаты: results/metrics.csv, cv_summary.csv, final_test.csv, robustness.csv, costs.csv, run_index.csv
и рисунки в results/figures/.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from ultralytics.utils.metrics import ap_per_class

from coursework.common import FOLDS, MODES, RESULTS, ROOT, read_json, save_csv
from coursework.modes import COLOR, LABEL, MARKER, SHORT

PRIMARY = {"sms": "f1_spam", "road": "map50_95"}
FIG = RESULTS / "figures"
TITLE = {"sms": "Классификация SMS, F1 класса spam", "road": "Детекция, mAP50–95"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
B = 1000


def primary(task, m):
    return m[PRIMARY[task]] if task == "sms" else m["clean"]["map50_95"]


def load():
    rows = []
    for task in ("sms", "road"):
        for path in sorted((ROOT / "runs" / task).glob("*/*/metrics.json")):
            m = read_json(path)
            rows.append(
                dict(
                    task=task,
                    split=m["split"],
                    mode=m["mode"],
                    metric=PRIMARY[task],
                    value=primary(task, m),
                    train_seconds=m["train_seconds"],
                    steps=m.get("steps", m.get("optimizer_steps")),
                    train_examples=m.get("train_count", m.get("unique_train_frames")),
                    peak_rss_bytes=m.get("process_peak_rss_bytes", m.get("peak_rss_bytes")),
                    peak_mps_bytes=m.get("peak_mps_driver_bytes_sampled_per_batch", ""),
                    protocol_sha256=m["protocol_sha256"],
                    path=str(path.parent.relative_to(ROOT)),
                    raw=m,
                )
            )
    return rows


def cv_summary(rows):
    out = []
    t = stats.t.ppf(0.975, 4)
    for task in ("sms", "road"):
        values = {(r["mode"], r["split"]): r["value"] for r in rows if r["task"] == task and r["split"] in FOLDS}
        for mode in MODES:
            v = np.array([values[(mode, f)] for f in FOLDS if (mode, f) in values])
            if len(v) < 5:
                continue
            base = np.array([values[("base", f)] for f in FOLDS])
            d = v - base
            rec = dict(
                task=task,
                mode=mode,
                folds=len(v),
                mean=v.mean(),
                std=v.std(ddof=1),
                ci95_low=v.mean() - t * v.std(ddof=1) / np.sqrt(5),
                ci95_high=v.mean() + t * v.std(ddof=1) / np.sqrt(5),
                diff_vs_base_mean=d.mean(),
                diff_std=d.std(ddof=1) if mode != "base" else 0.0,
                diff_ci95_low="",
                diff_ci95_high="",
                paired_t_p="",
                folds_better="",
            )
            if mode != "base":
                rec.update(
                    diff_ci95_low=d.mean() - t * d.std(ddof=1) / np.sqrt(5),
                    diff_ci95_high=d.mean() + t * d.std(ddof=1) / np.sqrt(5),
                    paired_t_p=float(stats.ttest_rel(v, base).pvalue),
                    folds_better=int((d > 0).sum()),
                )
            out.append(rec)
    return out


def sms_bootstrap():
    preds = {m: pd.read_csv(ROOT / f"runs/sms/final/{m}/predictions.csv") for m in MODES}
    groups = preds["base"]["group"].unique()
    index = {g: np.where(preds["base"]["group"].values == g)[0] for g in groups}
    rng = np.random.default_rng(42)
    truth = {m: (preds[m]["label"] == "spam").to_numpy() for m in MODES}
    predicted = {m: (preds[m]["p_spam"] >= 0.5).to_numpy() for m in MODES}
    draws = {m: [] for m in MODES}
    for _ in range(B):
        pick = np.concatenate([index[g] for g in rng.choice(groups, len(groups))])
        for m in MODES:
            y, hat = truth[m][pick], predicted[m][pick]
            tp, fp, fn = (y & hat).sum(), (~y & hat).sum(), (y & ~hat).sum()
            draws[m].append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)  # F1 класса spam
    return draws


def road_bootstrap():
    data = {}
    for m in MODES:
        z = np.load(ROOT / f"runs/road/final/{m}/stats-clean.npz", allow_pickle=True)
        data[m] = {k: list(z[k]) for k in ("tp", "conf", "pred_cls", "target_cls")}
    n = len(data["base"]["tp"])
    rng = np.random.default_rng(42)
    draws = {m: [] for m in MODES}

    def score(d, pick):
        tp = np.concatenate([d["tp"][i] for i in pick])
        conf = np.concatenate([d["conf"][i] for i in pick])
        pc = np.concatenate([d["pred_cls"][i] for i in pick])
        tc = np.concatenate([d["target_cls"][i] for i in pick])
        return float(ap_per_class(tp, conf, pc, tc)[5].mean())

    for _ in range(B):
        pick = rng.integers(0, n, n)
        for m in MODES:
            draws[m].append(score(data[m], pick))
    return draws


def final_table(rows):
    final = {(r["task"], r["mode"]): r["value"] for r in rows if r["split"] == "final"}
    out = []
    for task, boot in (("sms", sms_bootstrap), ("road", road_bootstrap)):
        if not all((task, m) in final for m in MODES):
            continue
        draws = boot()
        for m in MODES:
            v = np.array(draws[m])
            d = v - np.array(draws["base"])
            out.append(
                dict(
                    task=task,
                    mode=m,
                    metric=PRIMARY[task],
                    test=final[(task, m)],
                    boot_ci95_low=np.percentile(v, 2.5),
                    boot_ci95_high=np.percentile(v, 97.5),
                    diff_vs_base=final[(task, m)] - final[(task, "base")],
                    diff_ci95_low=np.percentile(d, 2.5) if m != "base" else 0.0,
                    diff_ci95_high=np.percentile(d, 97.5) if m != "base" else 0.0,
                    share_boot_better=float((d > 0).mean()) if m != "base" else None,
                    bootstrap=f"{B} paired resamples of {'message groups' if task == 'sms' else 'test frames'}, seed 42",
                )
            )
    return out


def robustness(rows):
    out = []
    for r in rows:
        if r["split"] != "final":
            continue
        m = r["raw"]
        if r["task"] == "sms":
            for k, v in m.items():
                if isinstance(v, dict) and "f1_spam" in v:
                    out.append(
                        dict(
                            task="sms",
                            mode=r["mode"],
                            condition=k,
                            clean=m["f1_spam"],
                            distorted=v["f1_spam"],
                            drop=m["f1_spam"] - v["f1_spam"],
                            relative_drop=(m["f1_spam"] - v["f1_spam"]) / m["f1_spam"],
                            changed=f"{v['changed_messages']}/{v['messages']}",
                        )
                    )
        else:
            for k, v in m.items():
                if isinstance(v, dict) and "map50_95" in v and k != "clean":
                    c = m["clean"]["map50_95"]
                    out.append(
                        dict(
                            task="road",
                            mode=r["mode"],
                            condition=k,
                            clean=c,
                            distorted=v["map50_95"],
                            drop=c - v["map50_95"],
                            relative_drop=(c - v["map50_95"]) / c,
                            changed="500/500",
                        )
                    )
    return out


def road_losses(data):
    """Ultralytics logs already-weighted box, classification and DFL components."""
    for phase in ("train", "val"):
        data[f"{phase}_loss"] = data[[f"{phase}/{part}_loss" for part in ("box", "cls", "dfl")]].sum(axis=1)
    return data


def fold_curves(task, mode):
    frames = []
    for f in FOLDS:
        path = ROOT / f"runs/{task}/{f}/{mode}/curve.csv"
        if path.exists():
            frames.append(pd.read_csv(path).rename(columns=lambda c: c.strip()).assign(fold=f))
    if len(frames) != len(FOLDS):
        return None
    data = pd.concat(frames)
    return road_losses(data) if task == "road" else data


def loss_summary():
    rows = []
    for task in ("sms", "road"):
        x = "step" if task == "sms" else "epoch"
        for mode in MODES:
            data = fold_curves(task, mode)
            if task == "sms":
                # Full step-level diagnostics, same settings and folds as the main series.
                diagnostic = RESULTS / "sms_diagnostics/steps.csv"
                if diagnostic.exists():
                    all_steps = pd.read_csv(diagnostic)
                    data = all_steps[all_steps["mode"] == mode]
            if data is None:
                continue
            groups = list(data.groupby("fold")) + [("mean", data.groupby(x)[["train_loss", "val_loss"]].mean().reset_index())]
            for split, d in groups:
                d = d.sort_values(x).reset_index(drop=True)
                best, last, previous = d.loc[d.val_loss.idxmin()], d.iloc[-1], d.iloc[-2]
                rows.append(dict(
                    task=task, mode=mode, split=split, unit=x,
                    min_step=int(best[x]), val_loss_min=best.val_loss, last_step=int(last[x]),
                    train_loss_at_val_min=best.train_loss, train_loss_last=last.train_loss, val_loss_last=last.val_loss,
                    gap_last=last.val_loss-last.train_loss,
                    val_rise_from_min=last.val_loss-best.val_loss,
                    train_change_last=last.train_loss-previous.train_loss,
                    val_change_last=last.val_loss-previous.val_loss,
                    overfit_last=bool(last.val_loss > previous.val_loss and last.train_loss < previous.train_loss),
                ))
    save_csv(RESULTS / "loss_summary.csv", rows)


def curves(task):
    """Small multiples: one panel per variant, fold range as a band, so variants never overlap."""
    if task == "sms":
        x, cols, xlabel = "step", [("train_loss", "обучение"), ("val_loss", "проверка")], "Шаг оптимизатора"
        ylabel, metric, mlabel = "Log loss", "val_f1", "F1 spam на проверке"
    else:
        x, cols, xlabel = "epoch", [("train_loss", "обучение"), ("val_loss", "проверка")], "Эпоха"
        ylabel, metric, mlabel = "Суммарные потери (box + cls + dfl)", "metrics/mAP50-95(B)", "mAP50–95 на проверке"
    data = {m: fold_curves(task, m) for m in MODES}
    data = {m: d for m, d in data.items() if d is not None}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
    for ax, mode in zip(axes.flat, MODES):
        ax.set_title(f"{SHORT[mode].split()[0]}. {LABEL[mode]}", fontsize=9)
        if mode not in data:
            ax.text(0.5, 0.5, "нет запусков", ha="center", transform=ax.transAxes)
            continue
        g = data[mode].groupby(x)
        for (col, name), style in zip(cols, ("-", "--")):
            mean, lo, hi = g[col].mean(), g[col].min(), g[col].max()
            ax.plot(mean.index, mean, style, color=COLOR[mode], marker=MARKER[mode] if task == "road" else None, ms=4, label=name)
            ax.fill_between(mean.index, lo, hi, color=COLOR[mode], alpha=0.15, lw=0)
        ax.grid(alpha=0.2)
        if task == "road":
            ax.set_xticks([1, 2, 3])
    axes[0, 0].legend(fontsize=8, title="среднее по 5 разбиениям,\nполоса — размах", title_fontsize=7)
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    fig.savefig(FIG / f"{task}_curves.png", dpi=170)
    plt.close(fig)
    # одна метрика, все варианты на одной оси с разными маркерами
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for mode, d in data.items():
        g = d.groupby(x)[metric].mean()
        ax.plot(
            g.index,
            g,
            color=COLOR[mode],
            marker=MARKER[mode],
            ms=5 if task == "road" else 0,
            markevery=None if task == "road" else 20,
            label=SHORT[mode],
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(mlabel)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=2)
    if task == "road":
        ax.set_xticks([1, 2, 3])
    fig.savefig(FIG / f"{task}_metric_curves.png", dpi=170)
    plt.close(fig)


def bars(cv, final):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for ax, task in zip(axes, ("sms", "road")):
        c = {r["mode"]: r for r in cv if r["task"] == task}
        f = {r["mode"]: r for r in final if r["task"] == task}
        modes = [m for m in MODES if m in c]
        x = np.arange(len(modes))
        for i, m in enumerate(modes):
            r = c[m]
            ax.errorbar(
                i - 0.15,
                r["mean"],
                yerr=[[r["mean"] - r["ci95_low"]], [r["ci95_high"] - r["mean"]]],
                fmt=MARKER[m],
                color=COLOR[m],
                capsize=3,
                ms=6,
                mfc="white",
                label="кросс-валидация, 95 % t-интервал" if i == 0 else None,
            )
            if m in f:
                t = f[m]
                ax.errorbar(
                    i + 0.15,
                    t["test"],
                    yerr=[[t["test"] - t["boot_ci95_low"]], [t["boot_ci95_high"] - t["test"]]],
                    fmt=MARKER[m],
                    color=COLOR[m],
                    capsize=3,
                    ms=6,
                    label="отложенный тест, 95 % bootstrap" if i == 0 else None,
                )
        ax.set_xticks(x, [SHORT[m] for m in modes], rotation=20)
        ax.set_title(TITLE[task])
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8)
    fig.savefig(FIG / "modes_comparison.png", dpi=170)
    plt.close(fig)


def robustness_plot(rob):
    names = {
        "adjacent_letter_swap_0.05": "перест. 5 %",
        "adjacent_letter_swap_0.1": "перест. 10 %",
        "case_inversion_0.2": "регистр 20 %",
        "case_inversion_0.5": "регистр 50 %",
        "brightness_0.75": "яркость ×0,75",
        "brightness_0.50": "яркость ×0,5",
        "blur_sigma1": "размытие σ=1",
        "blur_sigma2": "размытие σ=2",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, task in zip(axes, ("sms", "road")):
        conds = [c for c in names if any(r["condition"] == c and r["task"] == task for r in rob)]
        modes = [m for m in MODES if any(r["mode"] == m and r["task"] == task for r in rob)]
        x = np.arange(len(conds))
        w = 0.8 / max(1, len(modes))
        for j, mode in enumerate(modes):
            v = {r["condition"]: r["relative_drop"] for r in rob if r["task"] == task and r["mode"] == mode}
            ax.bar(
                x + (j - (len(modes) - 1) / 2) * w,
                [100 * v.get(c, np.nan) for c in conds],
                w,
                label=SHORT[mode],
                color=COLOR[mode],
            )
        ax.set_xticks(x, [names[c] for c in conds], fontsize=8)
        ax.set_ylabel("Относительное падение метрики, %")
        ax.set_title(TITLE[task])
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=7, ncol=2)
    fig.savefig(FIG / "robustness.png", dpi=170)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load()
    save_csv(RESULTS / "metrics.csv", [{k: v for k, v in r.items() if k != "raw"} for r in rows])
    save_csv(
        RESULTS / "run_index.csv",
        [
            dict(task=r["task"], split=r["split"], mode=r["mode"], run=r["path"], protocol_sha256=r["protocol_sha256"])
            for r in rows
        ],
    )
    cv = cv_summary(rows)
    save_csv(RESULTS / "cv_summary.csv", cv)
    final = final_table(rows)
    if final:
        save_csv(RESULTS / "final_test.csv", final)
    rob = robustness(rows)
    if rob:
        save_csv(RESULTS / "robustness.csv", rob)
        robustness_plot(rob)
    costs = []
    for task in ("sms", "road"):
        for mode in MODES:
            rs = [r for r in rows if r["task"] == task and r["mode"] == mode]
            if rs:
                costs.append(
                    dict(
                        task=task,
                        mode=mode,
                        runs=len(rs),
                        mean_train_seconds=np.mean([r["train_seconds"] for r in rs]),
                        total_train_seconds=np.sum([r["train_seconds"] for r in rs]),
                        steps_per_run=sorted({r["steps"] for r in rs}),
                        mean_unique_train_examples=np.mean([r["train_examples"] for r in rs]),
                        max_peak_rss_mb=max(r["peak_rss_bytes"] for r in rs) / 2**20,
                        max_peak_mps_mb=(max(r["peak_mps_bytes"] or 0 for r in rs) / 2**20) if task == "road" else "",
                    )
                )
    save_csv(RESULTS / "costs.csv", costs)
    for task in ("sms", "road"):
        curves(task)
    loss_summary()
    from coursework.analysis.report_figures import long_curves

    long_curves()
    if cv:
        bars(cv, final)
    print(pd.DataFrame(cv).to_string())
    if final:
        print(pd.DataFrame(final).drop(columns=["bootstrap"]).to_string())


if __name__ == "__main__":
    main()
