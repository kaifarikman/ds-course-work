"""Variant 3 of the assignment: generated data in the same volume as the collected real data.

For every partition, draws a reproducible subset of the already filtered generated set of that partition
(manifests/{task}/synthetic_{split}.csv), so parents stay inside the training part. The size equals the real
addition: 167 SMS (class shares as in the full generated set of the split) and 79 frames.
"""
import random

from common import MANIFESTS, read_csv, save_csv

SPLITS = [f"fold{i}" for i in range(1, 6)] + ["final"]
SEED = 42


def sms(split):
    rows = read_csv(MANIFESTS / f"sms/synthetic_{split}.csv")
    size = len(read_csv(MANIFESTS / "sms/real.csv"))
    rng = random.Random(f"{SEED}|{split}|sms-small")
    spam = [r for r in rows if r["label"] == "spam"]
    ham = [r for r in rows if r["label"] == "ham"]
    n_spam = round(size * len(spam) / len(rows))
    chosen = rng.sample(spam, n_spam) + rng.sample(ham, size - n_spam)
    rng.shuffle(chosen)
    save_csv(MANIFESTS / f"sms/synthetic_small_{split}.csv", chosen)
    return len(chosen), n_spam


def road(split):
    rows = read_csv(MANIFESTS / f"road/synthetic_{split}.csv")
    size = len(read_csv(MANIFESTS / "road/real.csv"))
    chosen = random.Random(f"{SEED}|{split}|road-small").sample(rows, size)
    save_csv(MANIFESTS / f"road/synthetic_small_{split}.csv", chosen)
    return len(chosen)


if __name__ == "__main__":
    for split in SPLITS:
        print(split, "sms", sms(split), "road", road(split))
