"""Сбалансированный пилот осторожных правок SMS на разных обучающих группах."""

import hashlib
import random
import re
from collections import Counter

from rapidfuzz import fuzz, process

from collector.normalize import dedup_key
from common import MANIFESTS, read_csv, save_csv

# эти формы в SMS значат одно и то же; в примере правится только один фрагмент
# отдельные числа, маркеры контактов, команды заглавными и коды в кавычках не правятся
FORMS = [
    ("please", "pls"),
    ("thanks", "thx"),
    ("message", "msg"),
    ("tomorrow", "tmrw"),
    ("okay", "ok"),
    ("tonight", "tonite"),
    ("do not", "don't"),
    ("cannot", "can't"),
    ("will not", "won't"),
    ("are not", "aren't"),
    ("did not", "didn't"),
    ("does not", "doesn't"),
    ("we are", "we're"),
    ("you are", "you're"),
    ("they are", "they're"),
    ("we have", "we've"),
    ("you have", "you've"),
    ("I am", "I'm"),
    ("I will", "I'll"),
    ("it is", "it's"),
]
# «it's» может значить и «it has»: сокращаем только «it is», где смысл однозначен
EDITS = {a.lower(): b for a, b in FORMS}
EDITS.update({b.lower(): a for a, b in FORMS if b != "it's"})
PATTERN = re.compile(
    r"(?<![\w'-])(?:" + "|".join(re.escape(s) for s in sorted(EDITS, key=len, reverse=True)) + r")(?![\w'-])", re.I
)
PROTECTED = re.compile(r"<[^>]*>|&\w+;|(?:https?://|www\.)\S+|\S+@\S+|[\"“][^\"”]*[\"”]|(?<!\w)'[^'\n]+'(?!\w)", re.I)


def candidates(text):
    protected = [m.span() for m in PROTECTED.finditer(text)]
    for m in PATTERN.finditer(text):
        word = m.group()
        if word.isupper() or any(a < m.end() and b > m.start() for a, b in protected):
            continue
        # сокращаем вспомогательное have только там, где следующее причастие однозначно
        if word.lower() in {"we have", "you have"} and not re.match(
            r"\s+(?:been|won|done|received|seen|finished)\b", text[m.end() :], re.I
        ):
            continue
        replacement = EDITS[word.lower()]
        if word[0].isupper():
            replacement = replacement[0].upper() + replacement[1:]
        yield text[: m.start()] + replacement + text[m.end() :], word, replacement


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
