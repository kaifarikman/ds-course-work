"""Обучение и оценка SMS-классификатора (TF-IDF + SGDClassifier) для одного разбиения и варианта.

Число шагов оптимизатора у всех вариантов одинаково: оно задаётся размером самого большого варианта
(база + ручное + синтетика), поэтому малые варианты проходят свои данные чаще.
Пилот (`--pilot`) работает на урезанном фолде и финальный тест не трогает.
"""

import argparse
import hashlib
import math
import random
import re
import resource
import sys
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_score, recall_score
from sklearn.pipeline import FeatureUnion

from coursework.common import (
    MANIFESTS,
    MODES,
    PROTOCOL_PATH,
    RESULTS,
    ROOT,
    SPLITS,
    WITH_REAL,
    WITH_SMALL_SYNTHETIC,
    WITH_SYNTHETIC,
    protocol,
    read_csv,
    save_csv,
    save_json,
    sha256,
)

# слова из латинских букв длиной от 4: заглушки <URL>, HTML-сущности и числа не затрагиваются
WORD = re.compile(r"(?<![<&\w])[A-Za-z]{4,}(?![\w>;])")
PILOT_STEPS, PILOT_TRAIN, PILOT_EVAL = 12, 512, 128


def assess(truth, probability):
    pred = (probability >= 0.5).astype(int)
    return {
        "f1_spam": f1_score(truth, pred, zero_division=0),
        "macro_f1": f1_score(truth, pred, average="macro"),
        "precision": precision_score(truth, pred, zero_division=0),
        "recall": recall_score(truth, pred, zero_division=0),
        "loss": log_loss(truth, probability, labels=[0, 1]),
        "confusion": confusion_matrix(truth, pred, labels=[0, 1]).tolist(),
    }


def perturb(rows, kind, level, seed):
    """Искажает долю подходящих слов: меняет местами две соседние внутренние буквы или инвертирует регистр.

    Возвращает искажённые строки и число изменённых сообщений.
    """
    noisy, changed = [], 0
    for row in rows:
        rng = random.Random(f"{seed}|{kind}|{level}|{row['id']}")

        def edit(match, rng=rng):
            word = match.group()
            if rng.random() >= level:
                return word
            if kind == "case_inversion":
                return word.swapcase()
            i = rng.randrange(1, len(word) - 2)
            return word[:i] + word[i + 1] + word[i] + word[i + 2 :]

        text = WORD.sub(edit, row["text"])
        changed += text != row["text"]
        noisy.append({**row, "text": text})
    return noisy, changed


def load_data(split, mode, pilot, settings, labels="manual"):
    """Возвращает обучающие строки, строки оценки, размер самого большого варианта и число синтетических строк.

    labels="averaged": ручное дополнение берётся с усреднённой разметкой (coursework/prepare/average_labels.py),
    спорные сообщения входят дважды с весом 0,5. Размер вариантов и число шагов не меняются.
    """
    folder = MANIFESTS / "sms"
    partition = {r["id"]: r["partition"] for r in read_csv(folder / "splits.csv")}
    base, real = read_csv(folder / "base.csv"), read_csv(folder / "real.csv")
    held_out = "test" if split == "final" else split
    train = [r for r in base if partition[r["id"]] not in ("test", split)]
    evaluation = [r for r in base if partition[r["id"]] == held_out]
    if pilot:
        train, evaluation = train[:PILOT_TRAIN], evaluation[:PILOT_EVAL]
    largest = len(train) + len(real) + settings["synthetic_minimum"]
    n_generated = 0
    if mode in WITH_REAL:
        train += read_csv(folder / "real_averaged.csv") if labels == "averaged" else real
    if mode in WITH_SYNTHETIC:
        synthetic = read_csv(folder / f"synthetic_{split}.csv")
        if len(synthetic) != settings["synthetic_minimum"]:
            raise ValueError(f"synthetic_{split}.csv: ожидалось {settings['synthetic_minimum']} строк, получено {len(synthetic)}")
        train += synthetic
        n_generated = len(synthetic)
    if mode in WITH_SMALL_SYNTHETIC:  # варианты 3 и 4: синтетика в объёме ручного дополнения
        synthetic = read_csv(folder / f"synthetic_small_{split}.csv")
        if len(synthetic) != len(real):
            raise ValueError(f"synthetic_small_{split}.csv: ожидалось {len(real)} строк, получено {len(synthetic)}")
        train += synthetic
        n_generated = len(synthetic)
    return train, evaluation, largest, n_generated


def stratified_batches(generated, batch, seed):
    """Shuffle each source independently; use its proportional share in every batch."""
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(~generated), np.flatnonzero(generated)]
    n_generated = round(batch * generated.mean())
    orders = [rng.permutation(pool) for pool in pools]
    cursors = [0, 0]
    while True:
        parts = []
        for i, count in enumerate((batch - n_generated, n_generated)):
            picked = orders[i][cursors[i]:cursors[i] + count]
            cursors[i] += len(picked)
            if cursors[i] == len(orders[i]):
                orders[i] = rng.permutation(pools[i])
                cursors[i] = count - len(picked)
                picked = np.concatenate([picked, orders[i][:cursors[i]]])
            parts.append(picked)
        yield rng.permutation(np.concatenate(parts))


def train_model(X, y, weight, steps, batch, alpha, seed, on_step, generated=None):
    """Мини-батчевое обучение. `on_step(step, model, ids)` вызывается после каждого шага; ids — индексы батча."""
    model = SGDClassifier(loss="log_loss", alpha=alpha, random_state=seed, shuffle=False)
    rng = np.random.default_rng(seed)
    order, cursor = rng.permutation(len(y)), 0
    batches = stratified_batches(generated, batch, seed) if generated is not None else None
    for step in range(1, steps + 1):
        if batches is not None:
            ids = next(batches)
        else:
            ids = order[cursor : cursor + batch]
            cursor += len(ids)
            if cursor == len(y):  # эпоха закончилась ровно здесь: новая перестановка, добираем батч
                order = rng.permutation(len(y))
                cursor = batch - len(ids)
                ids = np.concatenate([ids, order[:cursor]])
        on_step(step, model, ids, before=True)
        model.partial_fit(X[ids], y[ids], classes=[0, 1], sample_weight=weight[ids])
        on_step(step, model, ids, before=False)
    return model


def predictions(rows, probability):
    return (
        {"id": r["id"], "group": r["group"], "label": r["label"], "p_spam": float(p)}
        for r, p in zip(rows, probability, strict=True)
    )


def run(split, mode, pilot, diagnostics=False, labels="manual", *, synthetic_limit=None, synthetic_weight=1.0,
        stratified=False, control=False):
    """Одно обучение. В режиме diagnostics пишется только кривая по каждому шагу (для разбора динамики)."""
    if diagnostics and (pilot or split == "final"):
        raise ValueError("Диагностика работает только на проверочных фолдах")
    if pilot and (split == "final" or mode != "base"):
        raise ValueError("Пилот запускается на фолде и в варианте base")
    cfg = protocol()
    settings = cfg["sms"]
    train, evaluation, largest, n_generated = load_data(split, mode, pilot, settings, labels)
    if control:
        if not diagnostics or mode != "synthetic":
            raise ValueError("Контрольные эксперименты предназначены для диагностики synthetic")
        if synthetic_limit is not None and synthetic_limit < n_generated:
            from sklearn.model_selection import train_test_split

            generated = train[-n_generated:]
            _, selected = train_test_split(generated, test_size=synthetic_limit, random_state=cfg["seed"],
                                           stratify=[r["label"] for r in generated])
            train = train[:-n_generated] + selected
            n_generated = len(selected)
    folder = "sms_diagnostics" if diagnostics else "pilot-sms" if pilot else "sms"
    out = ROOT / "runs" / (folder + ("_averaged" if labels == "averaged" else "")) / split / mode
    if not control:
        out.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )
    X = features.fit_transform([r["text"] for r in train])
    Q = features.transform([r["text"] for r in evaluation])
    y = np.array([r["label"] == "spam" for r in train], dtype=int)
    weight = np.array([float(r.get("weight") or 1) for r in train])
    generated = np.arange(len(y)) >= len(y) - n_generated
    weight[generated] *= synthetic_weight
    truth = np.array([r["label"] == "spam" for r in evaluation], dtype=int)

    batch = settings["batch"]
    steps = PILOT_STEPS if pilot else math.ceil(largest / batch) * settings["passes_over_largest_mode"]
    curve, batch_loss = [], {}

    def on_step(step, model, ids, before):
        if before:
            if diagnostics:  # на первом шаге у модели нет весов: все сообщения получают вероятность 0,5
                prob = model.predict_proba(X[ids])[:, 1] if step > 1 else np.full(len(ids), 0.5)
                batch_loss["value"] = log_loss(y[ids], prob, labels=[0, 1])
            return
        if not (diagnostics or step in (1, steps) or step % max(1, steps // 6) == 0):
            return
        record = {
            "step": step,
            "epoch": step * batch / len(y),
            "train_loss": log_loss(y, model.predict_proba(X), labels=[0, 1], sample_weight=weight),
        }
        if split != "final":
            val = assess(truth, model.predict_proba(Q)[:, 1])
            record.update(val_loss=val["loss"], val_f1=val["f1_spam"])
        if diagnostics:
            record.update(
                batch_loss=batch_loss["value"],
                generated_fraction=float(np.mean(ids >= len(y) - n_generated)) if n_generated else 0.0,
            )
        curve.append(record)

    model = train_model(X, y, weight, steps, batch, settings["alpha"], cfg["seed"], on_step, generated if stratified else None)
    if control:
        return curve
    if diagnostics:
        save_csv(out / "curve.csv", curve)
        return

    probability = model.predict_proba(Q)[:, 1]
    train_seconds = time.perf_counter() - started
    joblib.dump((features, model), out / "model.joblib")
    save_csv(out / "predictions.csv", predictions(evaluation, probability))
    save_csv(out / "curve.csv", curve)
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "task": "sms",
        "split": split,
        "mode": mode,
        "pilot": pilot,
        "labels": labels,
        "train_count": len(y),
        "eval_count": len(truth),
        "train_seconds": train_seconds,
        "process_peak_rss_bytes": peak_rss if sys.platform == "darwin" else peak_rss * 1024,
        "steps": steps,
        "batch": batch,
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "train_digest": hashlib.sha256("\n".join(r["id"] + " " + r["text"] for r in train).encode()).hexdigest(),
        **assess(truth, probability),
    }
    if split == "final" and not pilot:
        for kind, levels in settings["robustness"].items():
            for level in levels:
                noisy, changed = perturb(evaluation, kind, level, cfg["seed"])
                noisy_probability = model.predict_proba(features.transform([r["text"] for r in noisy]))[:, 1]
                result[f"{kind}_{level}"] = {
                    "changed_messages": changed,
                    "messages": len(noisy),
                    **assess(truth, noisy_probability),
                }
                save_csv(out / f"predictions_{kind}_{level}.csv", predictions(evaluation, noisy_probability))
    save_json(out / "metrics.json", result)
    if pilot:
        save_json(RESULTS / "sms_pilot.json", result)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="fold1")
    parser.add_argument("--mode", choices=MODES, default="base")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--labels", choices=["manual", "averaged"], default="manual")
    args = parser.parse_args()
    run(args.split, args.mode, args.pilot, labels=args.labels)


if __name__ == "__main__":
    main()
