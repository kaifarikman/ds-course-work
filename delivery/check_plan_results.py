"""Cross-check the new report tables against the exact curves used for plotting."""
import math

import pandas as pd

from coursework.common import FOLDS, MODES, RESULTS, ROOT

TEX = ROOT / "delivery/latex/main.tex"


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
        raise AssertionError(f"{actual} != {expected}")


def number(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def same_summary(row, curve, x):
    curve = curve.sort_values(x)
    best = curve.loc[curve.val_loss.idxmin()]
    last = curve.iloc[-1]
    assert row.min_step == best[x] and row.last_step == last[x]
    close(row.val_loss_min, best.val_loss)
    close(row.train_loss_at_val_min, best.train_loss)
    close(row.val_loss_last, last.val_loss)
    close(row.train_loss_last, last.train_loss)
    close(row.gap_last, last.val_loss - last.train_loss)


def verify_losses(text):
    summary = pd.read_csv(RESULTS / "loss_summary.csv")
    sms = pd.read_csv(RESULTS / "sms_diagnostics/steps.csv")
    mean_rows = []
    for task in ("sms", "road"):
        x = "step" if task == "sms" else "epoch"
        for mode in MODES:
            frames = []
            for fold in FOLDS:
                if task == "sms":
                    frame = sms[(sms["mode"] == mode) & (sms.fold == int(fold[-1]))].copy()
                    split = fold[-1]
                else:
                    frame = pd.read_csv(ROOT / f"runs/road/{fold}/{mode}/curve.csv")
                    frame.columns = frame.columns.str.strip()
                    for phase in ("train", "val"):
                        frame[f"{phase}_loss"] = sum(frame[f"{phase}/{part}_loss"] for part in ("box", "cls", "dfl"))
                    split = fold
                row = summary[(summary.task == task) & (summary["mode"] == mode) & (summary.split == split)].iloc[0]
                same_summary(row, frame, x)
                frames.append(frame)
                if task == "road":
                    assert row.min_step == row.last_step == 3 and not row.overfit_last
            average = pd.concat(frames).groupby(x)[["train_loss", "val_loss"]].mean().reset_index()
            row = summary[(summary.task == task) & (summary["mode"] == mode) & (summary.split == "mean")].iloc[0]
            same_summary(row, average, x)
            mean_rows.append(row)
    sms_mean, road_mean = pd.DataFrame(mean_rows[:6]), pd.DataFrame(mean_rows[6:])
    early = ", ".join(str(int(v)) for v in (sms_mean.last_step - sms_mean.min_step).iloc[:-1])
    assert f"{early} и {int(sms_mean.last_step.iloc[-1] - sms_mean.min_step.iloc[-1])} шагов" in text
    assert f"{number(sms_mean.gap_last.iloc[0], 4)} у базы и {number(sms_mean.gap_last.iloc[4], 4)}" in text
    for group in (road_mean.iloc[:4], road_mean.iloc[4:]):
        assert f"{number(group.gap_last.min(), 2)}--{number(group.gap_last.max(), 2)}" in text


def verify_controls(text):
    results = pd.read_csv(RESULTS / "synthetic_slowdown.csv", dtype={"factor": str, "fold": str})
    steps = pd.read_csv(RESULTS / "synthetic_slowdown_steps.csv", dtype={"factor": str, "fold": str})
    labels = {
        ("size", "5572"): "A: 5 572", ("size", "3000"): "A: 3 000",
        ("size", "1500"): "A: 1 500", ("size", "500"): "A: 500",
        ("weight", "1"): "D: вес 1", ("weight", "0.5"): "D: вес 0,5",
        ("weight", "0.25"): "D: вес 0,25", ("batch", "random"): "E: обычный пакет",
        ("batch", "stratified"): "E: фиксированная доля",
    }
    for (experiment, factor), label in labels.items():
        d = results[(results.experiment == experiment) & (results.factor == factor)]
        folds = d[d.fold != "mean_curve"]
        assert set(folds.fold) == {"1", "2", "3", "4", "5"} and len(folds) == 5
        raw = steps[(steps.experiment == experiment) & (steps.factor == factor)]
        if raw.empty:
            raw = steps[(steps.experiment == "size") & (steps.factor == "5572")]
        for row in folds.itertuples():
            curve = raw[raw.fold == row.fold].sort_values("step")
            assert curve.step.tolist() == list(range(1, 214))
            best = curve.loc[curve.val_loss.idxmin()]
            assert row.step_of_min == best.step
            close(row.val_loss_min, best.val_loss)
            close(row.val_loss_last, curve.val_loss.iloc[-1])
        cells = [label]
        for metric, digits in (("step_of_min", 1), ("val_loss_min", 4), ("val_loss_last", 4)):
            mean, std = folds[metric].mean(), folds[metric].std()
            close(folds[f"{metric}_mean"].iloc[0], mean)
            close(folds[f"{metric}_std"].iloc[0], std)
            cells.append(f"{number(mean, digits)} ± {number(std, digits)}")
        assert " & ".join(cells) in text, label
    baseline = results.query("experiment == 'size' and factor == '5572' and fold == 'mean_curve'").iloc[0]
    assert baseline.step_of_min == 56


def main():
    text = TEX.read_text()
    verify_losses(text)
    verify_controls(text)
    print("Кривые, минимумы, разрывы, 5 фолдов и строки контрольной таблицы совпадают с отчётом.")


if __name__ == "__main__":
    main()
