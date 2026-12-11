"""Rebuild every results table and figure of the series from saved runs, without retraining.

Outputs: results/metrics.csv, results/cv_summary.csv, results/final_test.csv, results/robustness.csv,
results/costs.csv, results/run_index.csv and figures in results/figures/.
"""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
from ultralytics.utils.metrics import ap_per_class

from common import RESULTS, ROOT, read_json, save_csv, sha256

MODES = ["base", "real", "synthetic", "combined"]
FOLDS = [f"fold{i}" for i in range(1, 6)]
PRIMARY = {"sms": "f1_spam", "road": "map50_95"}
FIG = RESULTS / "figures"
COLORS = {"base": "#4C72B0", "real": "#DD8452", "synthetic": "#55A868", "combined": "#C44E52"}
B = 1000


def primary(task, m):
    return m[PRIMARY[task]] if task == "sms" else m["clean"]["map50_95"]


def load():
    rows = []
    for task in ("sms", "road"):
        for path in sorted((ROOT / "runs" / task).glob("*/*/metrics.json")):
            m = read_json(path)
            rows.append(dict(task=task, split=m["split"], mode=m["mode"], metric=PRIMARY[task],
                             value=primary(task, m), train_seconds=m["train_seconds"],
                             steps=m.get("steps", m.get("optimizer_steps")),
                             train_examples=m.get("train_count", m.get("unique_train_frames")),
                             peak_rss_bytes=m.get("process_peak_rss_bytes", m.get("peak_rss_bytes")),
                             peak_mps_bytes=m.get("peak_mps_driver_bytes_sampled_per_batch", ""),
                             protocol_sha256=m["protocol_sha256"], path=str(path.parent.relative_to(ROOT)), raw=m))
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
            rec = dict(task=task, mode=mode, folds=len(v), mean=v.mean(), std=v.std(ddof=1),
                       ci95_low=v.mean() - t * v.std(ddof=1) / np.sqrt(5), ci95_high=v.mean() + t * v.std(ddof=1) / np.sqrt(5),
                       diff_vs_base_mean=d.mean(), diff_std=d.std(ddof=1) if mode != "base" else 0.0,
                       diff_ci95_low="", diff_ci95_high="", paired_t_p="", folds_better="")
            if mode != "base":
                rec.update(diff_ci95_low=d.mean() - t * d.std(ddof=1) / np.sqrt(5),
                           diff_ci95_high=d.mean() + t * d.std(ddof=1) / np.sqrt(5),
                           paired_t_p=float(stats.ttest_rel(v, base).pvalue), folds_better=int((d > 0).sum()))
            out.append(rec)
    return out


def sms_bootstrap():
    preds = {m: pd.read_csv(ROOT / f"runs/sms/final/{m}/predictions.csv") for m in MODES}
    groups = preds["base"]["group"].unique()
    index = {g: np.where(preds["base"]["group"].values == g)[0] for g in groups}
    rng = np.random.default_rng(42)
    draws = {m: [] for m in MODES}
    for _ in range(B):
        pick = np.concatenate([index[g] for g in rng.choice(groups, len(groups))])
        for m in MODES:
            p = preds[m].iloc[pick]
            draws[m].append(f1_score(p["label"] == "spam", p["p_spam"] >= 0.5, zero_division=0))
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
            out.append(dict(task=task, mode=m, metric=PRIMARY[task], test=final[(task, m)],
                            boot_ci95_low=np.percentile(v, 2.5), boot_ci95_high=np.percentile(v, 97.5),
                            diff_vs_base=final[(task, m)] - final[(task, "base")],
                            diff_ci95_low=np.percentile(d, 2.5) if m != "base" else 0.0,
                            diff_ci95_high=np.percentile(d, 97.5) if m != "base" else 0.0,
                            share_boot_better=float((d > 0).mean()) if m != "base" else None,
                            bootstrap=f"{B} paired resamples of {'message groups' if task == 'sms' else 'test frames'}, seed 42"))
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
                    out.append(dict(task="sms", mode=r["mode"], condition=k, clean=m["f1_spam"], distorted=v["f1_spam"],
                                    drop=m["f1_spam"] - v["f1_spam"], relative_drop=(m["f1_spam"] - v["f1_spam"]) / m["f1_spam"],
                                    changed=f'{v["changed_messages"]}/{v["messages"]}'))
        else:
            for k, v in m.items():
                if isinstance(v, dict) and "map50_95" in v and k != "clean":
                    c = m["clean"]["map50_95"]
                    out.append(dict(task="road", mode=r["mode"], condition=k, clean=c, distorted=v["map50_95"],
                                    drop=c - v["map50_95"], relative_drop=(c - v["map50_95"]) / c, changed="500/500"))
    return out


def curves(task):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for mode in MODES:
        frames = []
        for f in FOLDS:
            path = ROOT / f"runs/{task}/{f}/{mode}/curve.csv"
            if path.exists():
                frames.append(pd.read_csv(path).rename(columns=lambda c: c.strip()))
        if not frames:
            continue
        df = pd.concat(frames)
        if task == "sms":
            g = df.groupby("step").mean(numeric_only=True)
            ax[0].plot(g.index, g["train_loss"], label=f"{mode} train", color=COLORS[mode])
            ax[0].plot(g.index, g["val_loss"], "--", label=f"{mode} val", color=COLORS[mode])
            ax[1].plot(g.index, g["val_f1"], label=mode, color=COLORS[mode])
            ax[0].set_xlabel("optimizer step"); ax[1].set_xlabel("optimizer step")
            ax[0].set_ylabel("log loss"); ax[1].set_ylabel("validation F1 (spam)")
        else:
            g = df.groupby("epoch").mean(numeric_only=True)
            ax[0].plot(g.index, g["train/box_loss"], label=f"{mode} train", color=COLORS[mode])
            ax[0].plot(g.index, g["val/box_loss"], "--", label=f"{mode} val", color=COLORS[mode])
            ax[1].plot(g.index, g["metrics/mAP50-95(B)"], marker="o", label=mode, color=COLORS[mode])
            ax[0].set_xlabel("epoch (equal optimizer steps)"); ax[1].set_xlabel("epoch (equal optimizer steps)")
            ax[0].set_ylabel("box loss"); ax[1].set_ylabel("validation mAP50-95")
    for a in ax:
        a.legend(fontsize=7)
    fig.suptitle(f"{task}: learning curves, mean over 5 folds")
    fig.tight_layout(); fig.savefig(FIG / f"{task}_curves.png", dpi=150); plt.close(fig)


def bars(cv, final):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, task in enumerate(("sms", "road")):
        c = [r for r in cv if r["task"] == task]
        f = {r["mode"]: r for r in final if r["task"] == task}
        x = np.arange(len(c))
        ax[i].bar(x - 0.2, [r["mean"] for r in c], 0.4, yerr=[[r["mean"] - r["ci95_low"] for r in c],
                  [r["ci95_high"] - r["mean"] for r in c]], color=[COLORS[r["mode"]] for r in c], alpha=0.6,
                  capsize=3, label="5-fold CV mean, t 95% CI")
        if f:
            ax[i].bar(x + 0.2, [f[r["mode"]]["test"] for r in c], 0.4,
                      yerr=[[f[r["mode"]]["test"] - f[r["mode"]]["boot_ci95_low"] for r in c],
                            [f[r["mode"]]["boot_ci95_high"] - f[r["mode"]]["test"] for r in c]],
                      color=[COLORS[r["mode"]] for r in c], hatch="//", capsize=3, label="held-out test, bootstrap 95% CI")
        ax[i].set_xticks(x, [r["mode"] for r in c]); ax[i].set_ylabel(PRIMARY[task]); ax[i].set_title(task)
        lo = min(r["ci95_low"] for r in c)
        ax[i].set_ylim(max(0, lo - 0.1 * abs(lo)), None); ax[i].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "modes_comparison.png", dpi=150); plt.close(fig)


def robustness_plot(rob):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, task in enumerate(("sms", "road")):
        conds = sorted({r["condition"] for r in rob if r["task"] == task})
        x = np.arange(len(conds))
        for j, mode in enumerate(MODES):
            v = {r["condition"]: r["relative_drop"] for r in rob if r["task"] == task and r["mode"] == mode}
            ax[i].bar(x + (j - 1.5) * 0.2, [100 * v.get(c, np.nan) for c in conds], 0.2, label=mode, color=COLORS[mode])
        ax[i].set_xticks(x, conds, rotation=15, fontsize=7); ax[i].set_ylabel("relative drop of primary metric, %")
        ax[i].set_title(task); ax[i].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "robustness.png", dpi=150); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load()
    save_csv(RESULTS / "metrics.csv", [{k: v for k, v in r.items() if k != "raw"} for r in rows])
    save_csv(RESULTS / "run_index.csv", [dict(task=r["task"], split=r["split"], mode=r["mode"], run=r["path"],
                                              protocol_sha256=r["protocol_sha256"]) for r in rows])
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
                costs.append(dict(task=task, mode=mode, runs=len(rs),
                                  mean_train_seconds=np.mean([r["train_seconds"] for r in rs]),
                                  total_train_seconds=np.sum([r["train_seconds"] for r in rs]),
                                  steps_per_run=sorted({r["steps"] for r in rs}),
                                  mean_unique_train_examples=np.mean([r["train_examples"] for r in rs]),
                                  max_peak_rss_mb=max(r["peak_rss_bytes"] for r in rs) / 2**20,
                                  max_peak_mps_mb=(max(r["peak_mps_bytes"] or 0 for r in rs) / 2**20) if task == "road" else ""))
    save_csv(RESULTS / "costs.csv", costs)
    for task in ("sms", "road"):
        curves(task)
    if cv:
        bars(cv, final)
    print(pd.DataFrame(cv).to_string())
    if final:
        print(pd.DataFrame(final).drop(columns=["bootstrap"]).to_string())


if __name__ == "__main__":
    main()
