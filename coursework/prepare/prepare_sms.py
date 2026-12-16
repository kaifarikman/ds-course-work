"""Аудит неизменяемых снимков SMS и построение разбиений без пересечения групп."""

import hashlib
import random
import re
from collections import Counter, defaultdict

from collector.normalize import dedup_key, mask_pii
from rapidfuzz import fuzz, process
from sklearn.model_selection import StratifiedGroupKFold

from coursework.common import MANIFESTS, RESULTS, ROOT, protocol, read_csv, read_json, save_csv, save_json, sha256

OUT = MANIFESTS / "sms"


def message_id(text):
    return "sms-" + hashlib.sha256(text.encode()).hexdigest()[:20]


def group_templates(rows):
    # компоненты связности сохраняют транзитивные совпадения шаблонов между всеми источниками
    parents = list(range(len(rows)))

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    keys = [dedup_key(r["text"]) for r in rows]
    for i, key in enumerate(keys):
        for _, _, offset in process.extract_iter(key, keys[i + 1 :], scorer=fuzz.ratio, score_cutoff=90):
            other = root(i + 1 + offset)
            parents[other] = root(i)
    for i, row in enumerate(rows):
        row["group"] = rows[root(i)]["id"]


def folds(rows):
    def split(items):
        return StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
            items, [r["label"] for r in items], [r["group"] for r in items]
        )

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


def verify_source_hashes(directory):
    """Сверяет сырые файлы с записанными рядом контрольными суммами; возвращает {путь: sha256}."""
    hashes = {}
    for digest in sorted(directory.glob("raw/*/*/*.sha256")):
        path = digest.with_suffix("")
        key = str(path.relative_to(ROOT))
        hashes[key] = sha256(path)
        if hashes[key] != digest.read_text().split()[0]:
            raise ValueError(f"{key}: контрольная сумма не совпала с {digest.name}")
    return hashes


def build_base(rows):
    """Базовый корпус: тексты после маскирования ПД, у каждого одна метка. Возвращает (база, число точных текстов)."""
    exact, masked = defaultdict(set), defaultdict(set)
    for row in rows:
        if not row["message"].strip() or row["label"] not in ("spam", "ham"):
            raise ValueError(f"некорректная строка корпуса: {row}")
        exact[row["message"]].add(row["label"])
        masked[mask_pii(row["message"])].add(row["label"])
    if any(len(v) != 1 for v in [*exact.values(), *masked.values()]):
        raise ValueError("у одного текста несколько меток")
    base = sorted(
        ({"id": message_id(t), "text": t, "label": next(iter(labels)), "source": "uci"} for t, labels in masked.items()),
        key=lambda r: r["id"],
    )
    return base, len(exact)


def review_notes():
    """Пояснения к спорным сообщениям из таблицы в docs/annotation-summary.md."""
    notes = {}
    for line in (ROOT / "docs/annotation-summary.md").read_text().splitlines():
        if line.startswith("| m"):
            for pid in re.findall(r"\bm\d{4}\b", line):
                notes[pid] = line.split("|")[-2].strip()
    return notes


def load_manual_extras(directory):
    """Ручное дополнение: метки участников для слепого пула. Возвращает (сообщения, расхождения, счётчик по источникам, размер пула)."""
    pool = {r["data"]["pool_id"]: r["data"] for r in read_json(directory / "annotation/pool.json")}
    provenance = {r["pool_id"]: r for r in read_csv(directory / "annotation/provenance.csv")}
    notes = review_notes()
    source_counts = defaultdict(Counter)
    extras, audits = [], []
    for task in read_json(directory / "annotation/manual_annotations.json"):
        pid = task["data"]["pool_id"]
        (annotation,) = task["annotations"]
        (result,) = annotation["result"]
        (label,) = result["value"]["choices"]
        src = provenance[pid]
        if label not in ("spam", "ham") or annotation["was_cancelled"]:
            raise ValueError(f"{pid}: некорректная аннотация")
        if result["type"] != "choices" or task["data"] != pool[pid] or mask_pii(src["text"].strip()) != pool[pid]["text"]:
            raise ValueError(f"{pid}: задание не совпало с пулом")
        source_counts[src["source"]][label] += 1
        extras.append({"id": pid, "text": pool[pid]["text"], "label": label, "source": src["source"]})
        if label != src["prior_label"] or pid in notes:
            audits.append(
                {
                    "id": pid,
                    "source": src["source"],
                    "prior": src["prior_label"],
                    "final": label,
                    "note": notes.get(pid, "Расхождение с предварительной меткой источника."),
                }
            )
    if not set(pool) == set(provenance) == {r["id"] for r in extras}:
        raise ValueError("пул, происхождение и разметка содержат разные сообщения")
    return extras, audits, source_counts, len(pool)


def select_real(extras, base, seed):
    """Отбор ручного дополнения: до 100 на класс, шаблон не должен встречаться в базе. Возвращает (отобранные, исключённые, счётчик)."""
    occupied = {r["group"] for r in base}
    candidates = sorted(extras, key=lambda r: r["id"])
    random.Random(seed).shuffle(candidates)
    excluded, real, counts = [], [], Counter()
    for r in candidates:
        if r["source"] == "smishtank":
            reason = "snapshot redistribution terms unresolved"
        elif r["group"] in occupied:
            reason = "template already represented"
        elif counts[r["label"]] >= 100:
            reason = "class quota"
        else:
            reason = None
        if reason:
            excluded.append({"id": r["id"], "reason": reason})
        else:
            occupied.add(r["group"])
            counts[r["label"]] += 1
            real.append(r)
    if not all(50 <= counts[k] <= 100 for k in ("ham", "spam")):
        raise ValueError(f"в ручном дополнении неожиданное число сообщений по классам: {dict(counts)}")
    return real, excluded, counts


def main():
    directory = ROOT / "data/sms"
    (raw,) = directory.glob("raw/uci_codesignal/*/*.csv")
    hashes = verify_source_hashes(directory)
    rows = read_csv(raw)
    base, n_exact = build_base(rows)
    extras, audits, source_counts, n_pool = load_manual_extras(directory)
    sizes = (len(rows), n_exact, len(base), len(extras), n_pool)
    if sizes != EXPECTED_COUNTS:
        raise ValueError(f"размеры корпуса {sizes} не совпали с ожидаемыми {EXPECTED_COUNTS}")
    group_templates(base + extras)
    real, excluded, counts = select_real(extras, base, protocol()["seed"])
    assignments = folds(base)
    if not {r["group"] for r in base}.isdisjoint(r["group"] for r in real):
        raise ValueError("шаблоны ручного дополнения пересекаются с базой")
    save_csv(OUT / "base.csv", base)
    save_csv(OUT / "real.csv", sorted(real, key=lambda r: r["id"]))
    save_csv(OUT / "excluded.csv", sorted(excluded, key=lambda r: r["id"]))
    save_csv(OUT / "splits.csv", ({"id": r["id"], "group": r["group"], "partition": assignments[r["id"]]} for r in base))
    save_csv(RESULTS / "annotation_audit.csv", audits)
    result = {
        "raw_records": len(rows),
        "exact_texts": n_exact,
        "masked_texts": len(base),
        "raw_classes": Counter(r["label"] for r in rows),
        "source_hashes": hashes,
        "manual_annotations": len(extras),
        "final_by_source": source_counts,
        "disagreements": sum(r["prior"] != r["final"] for r in audits),
        "accepted_real": counts,
        "partitions": Counter(assignments.values()),
        "base_groups": len({r["group"] for r in base}),
    }
    save_json(RESULTS / "sms_audit.json", result)
    print("SMS partitions", result["partitions"], "real", counts)


if __name__ == "__main__":
    main()
