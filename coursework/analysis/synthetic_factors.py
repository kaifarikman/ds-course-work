"""Characteristics of SMS synthesis and paired YOLO timing, using development data only."""
import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from coursework.common import FOLDS, MANIFESTS, MODES, RESULTS, read_csv, save_csv
from coursework.analysis.summarize import load


def sms_factors():
    folder = MANIFESTS / "sms"
    base = pd.DataFrame(read_csv(folder / "base.csv"))
    partitions = pd.DataFrame(read_csv(folder / "splits.csv"))[["id", "partition"]]
    base = base.merge(partitions, on="id").query("partition != 'test'")
    real = pd.DataFrame(read_csv(folder / "real.csv"))
    synthetic = pd.DataFrame(read_csv(folder / "synthetic_final.csv")).merge(
        base[["id", "partition"]], left_on="parent", right_on="id", suffixes=("", "_parent")
    )
    similarity, shift, auc = [], [], []
    for fold in FOLDS:
        b = base[base.partition != fold].reset_index(drop=True)
        s = pd.DataFrame(read_csv(folder / f"synthetic_{fold}.csv"))
        parents = b.set_index("id").loc[s.parent, "text"].tolist()
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        X = vec.fit_transform(b.text)
        for name, frame in (("synthetic", s), ("real", real)):
            Q = vec.transform(frame.text)
            for start in range(0, len(frame), 128):
                stop = start + 128
                texts = frame.text.iloc[start:stop].tolist()
                edit = process.cdist(texts, b.text.tolist(), scorer=Levenshtein.normalized_similarity, dtype=np.float64, workers=1).max(axis=1)
                cosine = (Q[start:stop] @ X.T).max(axis=1).toarray().ravel()
                similarity.extend(dict(fold=fold, source=name, comparison="nearest_base", edit=float(e), cosine=float(c))
                                  for e, c in zip(edit, cosine))
            if name == "synthetic":
                edit = [Levenshtein.normalized_similarity(a, z) for a, z in zip(frame.text, parents)]
                cosine = np.asarray(Q.multiply(vec.transform(parents)).sum(axis=1)).ravel()
                similarity.extend(dict(fold=fold, source=name, comparison="parent", edit=e, cosine=c)
                                  for e, c in zip(edit, cosine))
        vocab = set(" ".join(b.text).lower().split())
        for name, frame in (("base", b), ("real", real), ("synthetic", s)):
            words = " ".join(frame.text).lower().split()
            shift.append(dict(fold=fold, source=name, n=len(frame), mean_chars=frame.text.str.len().mean(),
                              mean_upper_fraction=np.mean([sum(c.isupper() for c in t)/max(1,sum(c.isalpha() for c in t))
                                                           for t in frame.text]),
                              type_token_ratio=len(set(words))/len(words),
                              unseen_token_fraction=sum(w not in vocab for w in words)/len(words)))
        # Parents and all of their generated variants stay in the same original partition.
        combined = pd.concat([base.assign(generated=0), synthetic.assign(generated=1)], ignore_index=True)
        train, val = combined[combined.partition != fold], combined[combined.partition == fold]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        X, Q = vec.fit_transform(train.text), vec.transform(val.text)
        model = LogisticRegression(max_iter=1000, random_state=42).fit(X, train.generated)
        auc.append(dict(fold=fold, auc=roc_auc_score(val.generated, model.predict_proba(Q)[:, 1]),
                        train_count=len(train), val_count=len(val)))
    d = pd.DataFrame(similarity)
    d["edit_ge_09"] = d.edit >= .9
    d["cosine_ge_09"] = d.cosine >= .9
    d.groupby(["source", "comparison", "fold"]).mean().reset_index().to_csv(RESULTS / "synthetic_similarity.csv", index=False)
    save_csv(RESULTS / "synthetic_shift.csv", shift)
    save_csv(RESULTS / "synthetic_origin_auc.csv", auc)


def road_timing():
    d = pd.DataFrame(load()).query("task == 'road'")
    times = d.pivot(index="split", columns="mode", values="train_seconds")
    rows = []
    for mode in MODES:
        all_runs = times[mode]
        fold_times = times.loc[list(FOLDS), mode]
        diff = fold_times - times.loc[list(FOLDS), "base"]
        rows.append(dict(mode=mode, runs=len(all_runs), mean_seconds=all_runs.mean(), std_seconds=all_runs.std(),
                         fold_mean_seconds=fold_times.mean(), paired_diff_mean=diff.mean(), paired_diff_std=diff.std(),
                         paired_t_p=stats.ttest_1samp(diff, 0).pvalue if mode != "base" else None))
    save_csv(RESULTS / "road_timing_comparison.csv", rows)


if __name__ == "__main__":
    sms_factors()
    road_timing()
