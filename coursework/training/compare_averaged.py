"""Сравнение обучения на ручной и на усреднённой разметке (coursework/prepare/average_labels.py).

SMS: варианты 2, 4, 6 на пяти фолдах и финальном разбиении. Спорные сообщения в усреднённой разметке
входят дважды, поэтому меняется длина выборки и вместе с ней порядок перемешивания. Чтобы отделить эффект
меток от эффекта порядка, есть контроль: те же строки и веса, но у обеих копий ручная метка.

Детектор: вариант 2 (runs/road_averaged, запускается train_road.py --labels averaged). Порядок кадров
у обеих разметок одинаковый: он зависит только от числа кадров.

Выход: results/label_averaging_runs.csv, results/label_averaging_summary.json.
"""

import contextlib
import io
import json

import numpy as np
from scipy import stats

from coursework.common import FOLDS, RESULTS, ROOT, read_csv, save_csv, save_json
from coursework.training import train_sms

SMS_MODES = ("real", "combined_small", "combined")
CONTROL = ROOT / "runs/sms_averaged_control"


def manual_labels_on_averaged_rows(path):
    rows = read_csv(path)
    if path.name == "real_averaged.csv":
        manual = {r["id"]: r["label"] for r in read_csv(path.parent / "real.csv")}
        rows = [{**r, "label": manual[r["id"]]} for r in rows]
    return rows


def run_sms():
    for mode in SMS_MODES:
        for split in (*FOLDS, "final"):
            with contextlib.redirect_stdout(io.StringIO()):
                train_sms.run(split, mode, False, labels="averaged")
    # контроль пишется в отдельную папку: подменяем корень и чтение манифеста только на время запуска
    root, reader = train_sms.ROOT, train_sms.read_csv
    train_sms.ROOT, train_sms.read_csv = CONTROL, manual_labels_on_averaged_rows
    try:
        for mode in SMS_MODES:
            for split in (*FOLDS, "final"):
                with contextlib.redirect_stdout(io.StringIO()):
                    train_sms.run(split, mode, False, labels="averaged")
    finally:
        train_sms.ROOT, train_sms.read_csv = root, reader


def load(folder, split, mode):
    path = folder / split / mode / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def paired(a, b):
    diff = np.array(b) - np.array(a)
    return dict(
        mean_a=float(np.mean(a)),
        mean_b=float(np.mean(b)),
        diff=float(diff.mean()),
        p=(float(stats.ttest_rel(b, a).pvalue) if np.any(diff) else 1.0) if len(diff) > 1 else None,
        per_fold=[round(float(x), 4) for x in diff],
    )


def main():
    run_sms()
    rows, summary = [], {"sms": {}, "road": {}}
    sources = {"manual": ROOT / "runs/sms", "averaged": ROOT / "runs/sms_averaged", "control": CONTROL / "runs/sms_averaged"}
    for mode in SMS_MODES:
        f1 = {k: [load(v, f, mode)["f1_spam"] for f in FOLDS] for k, v in sources.items()}
        test = {k: load(v, "final", mode) for k, v in sources.items()}
        summary["sms"][mode] = dict(
            averaged_vs_manual=paired(f1["manual"], f1["averaged"]),
            averaged_vs_control=paired(f1["control"], f1["averaged"]),
            test_f1={k: v["f1_spam"] for k, v in test.items()},
            test_loss={k: v["loss"] for k, v in test.items()},
        )
        for k in sources:
            for f, v in zip(FOLDS, f1[k]):
                rows.append(dict(task="sms", mode=mode, labels=k, split=f, metric="f1_spam", value=round(v, 6)))
            rows.append(
                dict(task="sms", mode=mode, labels=k, split="final", metric="f1_spam", value=round(test[k]["f1_spam"], 6))
            )
    manual, averaged = ROOT / "runs/road", ROOT / "runs/road_averaged"
    done = [f for f in FOLDS if load(averaged, f, "real")]
    if done:
        a = [load(manual, f, "real")["clean"]["map50_95"] for f in done]
        b = [load(averaged, f, "real")["clean"]["map50_95"] for f in done]
        summary["road"]["real"] = dict(folds=done, manual=a, averaged=b, averaged_vs_manual=paired(a, b))
        for f, x, y in zip(done, a, b):
            rows += [
                dict(task="road", mode="real", labels="manual", split=f, metric="map50_95", value=round(x, 6)),
                dict(task="road", mode="real", labels="averaged", split=f, metric="map50_95", value=round(y, 6)),
            ]
        final = load(averaged, "final", "real")
        if final:
            reference = load(manual, "final", "real")
            summary["road"]["real"]["test"] = {
                k: {c: m[c]["map50_95"] for c in ("clean", "brightness_0.75", "brightness_0.50", "blur_sigma1", "blur_sigma2")}
                for k, m in (("manual", reference), ("averaged", final))
            }
            for k, m in (("manual", reference), ("averaged", final)):
                rows.append(
                    dict(
                        task="road",
                        mode="real",
                        labels=k,
                        split="final",
                        metric="map50_95",
                        value=round(m["clean"]["map50_95"], 6),
                    )
                )
    save_csv(RESULTS / "label_averaging_runs.csv", rows)
    save_json(RESULTS / "label_averaging_summary.json", summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
