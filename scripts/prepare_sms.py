"""Audit the immutable SMS snapshots and construct group-disjoint partitions."""
import hashlib
import random
import re
from collections import Counter, defaultdict

from collector.normalize import dedup_key, mask_pii
from rapidfuzz import fuzz, process
from sklearn.model_selection import StratifiedGroupKFold

from common import MANIFESTS, RESULTS, ROOT, protocol, read_csv, read_json, save_csv, save_json, sha256

OUT = MANIFESTS / "sms"


def message_id(text):
    return "sms-" + hashlib.sha256(text.encode()).hexdigest()[:20]


def group_templates(rows):
    # Connected components preserve transitive template matches across all sources.
    parents = list(range(len(rows)))
    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    keys = [dedup_key(r["text"]) for r in rows]
    for i, key in enumerate(keys):
        for _, _, offset in process.extract_iter(key, keys[i+1:], scorer=fuzz.ratio,
                                                 score_cutoff=90):
            other = root(i + 1 + offset)
            parents[other] = root(i)
    for i, row in enumerate(rows):
        row["group"] = rows[root(i)]["id"]


def folds(rows):
    def split(items):
        return StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
            items, [r["label"] for r in items], [r["group"] for r in items])
    train, test = next(split(rows))
    dev = [rows[i] for i in train]
    assignments = {rows[i]["id"]: "test" for i in test}
    for fold, (_, val) in enumerate(split(dev), 1):
        for i in val:
            assignments[dev[i]["id"]] = f"fold{fold}"
    group_splits = defaultdict(set)
    partitions = defaultdict(set)
    for row in rows:
        part = assignments[row["id"]]
        group_splits[row["group"]].add(part)
        partitions[part].add(row["label"])
    assert len(partitions) == 6 and all(v == {"spam", "ham"} for v in partitions.values())
    assert all(len(s) == 1 for s in group_splits.values())
    return assignments


# размеры корпуса после аудита: строки, уникальные тексты, после маскирования ПД, дополнение, слепой пул
EXPECTED_COUNTS = (5572, 5169, 5157, 200, 200)


def main():
    directory = ROOT / "data/sms"
    raw, = directory.glob("raw/uci_codesignal/*/*.csv")
    hashes = {}
    for digest in sorted(directory.glob("raw/*/*/*.sha256")):
        path = digest.with_suffix("")
        hashes[str(path.relative_to(ROOT))] = sha256(path)
        assert hashes[str(path.relative_to(ROOT))] == digest.read_text().split()[0]
    rows = read_csv(raw)
    unique = defaultdict(set)
    masked = defaultdict(set)
    for row in rows:
        assert row["message"].strip() and row["label"] in ("spam", "ham")
        unique[row["message"]].add(row["label"])
        masked[mask_pii(row["message"])].add(row["label"])
    assert all(len(v) == 1 for v in unique.values())
    assert all(len(v) == 1 for v in masked.values())
    base = sorted((dict(id=message_id(t), text=t, label=next(iter(ls)), source="uci")
                   for t, ls in masked.items()), key=lambda r: r["id"])
    pool = {r["data"]["pool_id"]: r["data"] for r in read_json(directory/"annotation/pool.json")}
    provenance = {r["pool_id"]:r for r in read_csv(directory/"annotation/provenance.csv")}
    source_counts = defaultdict(Counter)
    extras, audits = [], []
    notes = {}
    for line in (ROOT/"docs/annotation-summary.md").read_text().splitlines():
        if line.startswith("| m"):
            for pid in re.findall(r'\bm\d{4}\b', line):
                notes[pid] = line.split("|")[-2].strip()
    for task in read_json(directory/"annotation/manual_annotations.json"):
        pid = task["data"]["pool_id"]
        annotation, = task["annotations"]
        result, = annotation["result"]
        label, = result["value"]["choices"]
        src = provenance[pid]
        assert label in ("spam", "ham") and not annotation["was_cancelled"]
        assert result["type"] == "choices" and task["data"] == pool[pid]
        assert mask_pii(src["text"].strip()) == pool[pid]["text"]
        source_counts[src["source"]][label] += 1
        extras.append(dict(id=pid, text=pool[pid]["text"], label=label, source=src["source"]))
        if label != src["prior_label"] or pid in notes:
            audits.append(dict(id=pid, source=src["source"], prior=src["prior_label"],
                               final=label, note=notes.get(pid, "Расхождение с предварительной меткой источника.")))
    assert set(pool) == set(provenance) == {r["id"] for r in extras}
    counts = (len(rows), len(unique), len(masked), len(extras), len(pool))
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"размеры корпуса {counts} не совпали с ожидаемыми {EXPECTED_COUNTS}")
    group_templates(base + extras)
    occupied = {r["group"] for r in base}
    excluded, real = [], []
    rng = random.Random(protocol()["seed"])
    candidates = sorted(extras, key=lambda r:r["id"])
    rng.shuffle(candidates)
    counts = Counter()
    for r in candidates:
        reason = None
        if r["source"] == "smishtank":
            reason = "snapshot redistribution terms unresolved"
        elif r["group"] in occupied:
            reason = "template already represented"
        elif counts[r["label"]] >= 100:
            reason = "class quota"
        if reason:
            excluded.append(dict(id=r["id"], reason=reason))
        else:
            occupied.add(r["group"])
            counts[r["label"]] += 1
            real.append(r)
    assert all(50 <= counts[k] <= 100 for k in ("ham", "spam")), counts
    assignments = folds(base)
    assert set(r["group"] for r in base).isdisjoint(r["group"] for r in real)
    save_csv(OUT/"base.csv", base)
    save_csv(OUT/"real.csv", sorted(real, key=lambda r:r["id"]))
    save_csv(OUT/"excluded.csv", sorted(excluded, key=lambda r:r["id"]))
    save_csv(OUT/"splits.csv", (dict(id=r["id"],group=r["group"],partition=assignments[r["id"]]) for r in base))
    save_csv(RESULTS/"annotation_audit.csv", audits)
    result = dict(raw_records=len(rows), exact_texts=len(unique), masked_texts=len(base),
                  raw_classes=Counter(r["label"] for r in rows), source_hashes=hashes,
                  manual_annotations=len(extras), final_by_source=source_counts,
                  disagreements=sum(r["prior"]!=r["final"] for r in audits),
                  accepted_real=counts, partitions=Counter(assignments.values()),
                  base_groups=len({r["group"] for r in base}))
    save_json(RESULTS/"sms_audit.json",result)
    print("SMS partitions",result["partitions"],"real",counts)


if __name__ == "__main__":
    main()
