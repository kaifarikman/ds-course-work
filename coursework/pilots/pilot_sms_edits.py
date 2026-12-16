"""Сбалансированный пилот осторожных правок SMS на разных обучающих группах."""

import hashlib
import random
from collections import Counter

from collector.normalize import dedup_key
from rapidfuzz import fuzz, process

from coursework.common import MANIFESTS, read_csv, save_csv
from coursework.synthesis.edits import candidates


def main():
    folder = MANIFESTS / "sms"
    partitions = {r["id"]: r["partition"] for r in read_csv(folder / "splits.csv")}
    base = read_csv(folder / "base.csv")
    old_parents = {r["parent"] for r in read_csv(folder / "pilot_synthetic_fold1.csv")}
    used_groups = {r["group"] for r in base if r["id"] in old_parents}
    forbidden = [dedup_key(r["text"]) for r in base if partitions[r["id"]] in ("fold1", "test")]
    seen = {dedup_key(r["text"]) for r in base + read_csv(folder / "real.csv")}
    rows = [r for r in base if partitions[r["id"]] not in ("fold1", "test")]
    seed = 43
    rng = random.Random(seed)
    rng.shuffle(rows)
    counts = Counter()
    accepted = []
    for r in rows:
        label = r["label"]
        if counts[label] >= 20 or r["group"] in used_groups:
            continue
        variants = list(candidates(r["text"]))
        rng.shuffle(variants)
        for text, original_span, replacement in variants:
            key = dedup_key(text)
            if key in seen or process.extractOne(key, forbidden, scorer=fuzz.ratio, score_cutoff=90):
                continue
            accepted.append(
                dict(
                    id=hashlib.sha256(text.encode()).hexdigest(),
                    parent=r["id"],
                    group=r["group"],
                    label=label,
                    recipe="single-equivalent-sms-edit-v1",
                    seed=seed,
                    original_span=original_span,
                    replacement=replacement,
                    text=text,
                )
            )
            counts[label] += 1
            used_groups.add(r["group"])
            seen.add(key)
            break
        if len(accepted) == 40:
            break
    if counts != {"ham": 20, "spam": 20}:
        raise ValueError(f"Incomplete quality pilot: {counts}")
    save_csv(folder / "pilot_edits_fold1.csv", accepted)


if __name__ == "__main__":
    main()
