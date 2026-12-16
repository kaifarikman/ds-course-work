"""Сравнение кандидатов-классификаторов SMS на пяти базовых фолдах (без теста): results/model_choice_sms.csv.

У всех общие признаки TF-IDF основной серии (слова 1–2, символы char_wb 3–5), и они видят только базовую
обучающую часть каждого фолда. Цель — обосновать выбор, поэтому каждая модель обучается до сходимости
с настройками библиотеки по умолчанию; выбранная в основной серии учится фиксированным числом шагов SGD.
"""

import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from coursework.common import FOLDS, MANIFESTS, RESULTS, protocol, read_csv

cfg = protocol()
SEED = cfg["seed"]
CANDIDATES = {
    "MultinomialNB": lambda: MultinomialNB(alpha=0.1),
    "ComplementNB": lambda: ComplementNB(alpha=0.3),
    "LinearSVC": lambda: LinearSVC(C=1.0, random_state=SEED),
    "LogisticRegression": lambda: LogisticRegression(C=10.0, max_iter=2000),
    "SGD log_loss": lambda: SGDClassifier(loss="log_loss", alpha=cfg["sms"]["alpha"], random_state=SEED),
}


def main():
    partitions = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "sms/splits.csv")}
    base = read_csv(MANIFESTS / "sms/base.csv")
    rows = []
    for k, fold in enumerate(FOLDS, 1):
        train = [r for r in base if partitions[r["id"]] not in ("test", fold)]
        val = [r for r in base if partitions[r["id"]] == fold]
        features = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ]
        )
        X = features.fit_transform([r["text"] for r in train])
        Q = features.transform([r["text"] for r in val])
        y = np.array([r["label"] == "spam" for r in train], dtype=int)
        truth = np.array([r["label"] == "spam" for r in val], dtype=int)
        for name, make in CANDIDATES.items():
            model = make()
            start = time.perf_counter()
            model.fit(X, y)
            seconds = time.perf_counter() - start
            pred = model.predict(Q)
            rows.append(
                dict(
                    model=name,
                    fold=fold,
                    f1_spam=f1_score(truth, pred),
                    fit_seconds=seconds,
                    probabilities=hasattr(model, "predict_proba"),
                    partial_fit=hasattr(model, "partial_fit"),
                )
            )
    data = pd.DataFrame(rows)
    data.to_csv(RESULTS / "model_choice_sms_folds.csv", index=False)
    summary = (
        data.groupby("model", sort=False)
        .agg(
            f1_mean=("f1_spam", "mean"),
            f1_std=("f1_spam", "std"),
            fit_seconds=("fit_seconds", "mean"),
            probabilities=("probabilities", "first"),
            partial_fit=("partial_fit", "first"),
        )
        .reset_index()
    )
    summary.to_csv(RESULTS / "model_choice_sms.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()
