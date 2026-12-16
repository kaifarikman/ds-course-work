"""Отбор парафразов LLM и словарных правок в манифесты синтетических SMS по разбиениям.

Каждый кандидат происходит от обучающего родителя. Разбиение получает только тех кандидатов, чей родитель
лежит в его обучающей части и кто не является почти дубликатом (RapidFuzz ≥ 90) текстов его оценки или теста.
Каждое разбиение получает ровно минимум из протокола в пропорциях классов своей обучающей части.
"""

import hashlib
import html
import json
import random
import re
import sqlite3
from collections import Counter

import numpy as np
from collector.normalize import dedup_key
from rapidfuzz import fuzz, process

from coursework.common import CACHE, MANIFESTS, RESULTS, SPLITS, protocol, read_csv, save_csv, save_json
from coursework.synthesis.edits import candidates as edit_candidates
from coursework.synthesis.generate_sms_llm import MODEL, PROMPT_VERSION

PLACEHOLDER = re.compile(r"<[^>]+>")
DIGITS = re.compile(r"\d+")
# в SMS «2» и «4» пишут вместо to/for: одиночная 2 или 4 между словами — слово, а не число для защиты
SMS_SPEAK = re.compile(r"(?<![\w£$€.,/:#+-])[24](?![\w%.,/:£$€-])")
LEAK = re.compile(r"/?no_think|/think|</?think>", re.I)  # qwen3 control tokens echoed into the answer
META = re.compile(r"^(sure|here (is|are)|i can(no|')t|i'm sorry|as an ai|paraphrase|rewrite)", re.I)


def restore(parent, text):
    """Write placeholders the way the parent does (the UCI snapshot stores &lt;#&gt; entities)."""
    if "&lt;" in parent or "&gt;" in parent:
        text = PLACEHOLDER.sub(lambda m: html.escape(m.group(), quote=False), html.unescape(text))
    return text


def check(parent, text):
    parent, text = html.unescape(parent), html.unescape(text)
    if not text or dedup_key(text) == dedup_key(parent):
        return "identical to parent"
    if LEAK.search(text):
        return "control token leaked"
    if META.match(text.strip()):
        return "model commentary"
    if Counter(PLACEHOLDER.findall(parent)) != Counter(PLACEHOLDER.findall(text)):
        return "placeholder changed"
    if Counter(DIGITS.findall(SMS_SPEAK.sub(" ", parent))) != Counter(DIGITS.findall(SMS_SPEAK.sub(" ", text))):
        return "number changed"
    ratio = len(text) / max(1, len(parent))
    if not 0.5 <= ratio <= 2.0:
        return "length out of range"
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.9:
        return "non-English characters"
    return None


def main():
    cfg = protocol()
    quota = cfg["sms"]["synthetic_minimum"]
    partitions = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "sms/splits.csv")}
    base = read_csv(MANIFESTS / "sms/base.csv")
    real = read_csv(MANIFESTS / "sms/real.csv")
    parents = {r["id"]: r for r in base if partitions[r["id"]] != "test"}
    db = sqlite3.connect(CACHE / "sms_llm.sqlite")
    llm = {
        p: json.loads(v)
        for p, v in db.execute("select parent, variants from paraphrase where model=? and prompt=?", (MODEL, PROMPT_VERSION))
    }
    raw, rejected = [], Counter()
    for pid, row in sorted(parents.items()):
        for k, text in enumerate(llm.get(pid, [])):
            raw.append(dict(parent=pid, method="llm-paraphrase", variant=k, text=restore(row["text"], text.strip())))
        options = list(edit_candidates(row["text"]))
        if options:
            rng = random.Random(int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16))
            text, span, repl = rng.choice(options)
            raw.append(dict(parent=pid, method="dictionary-edit", variant=0, text=text, edit=f"{span}->{repl}"))
    seen = {dedup_key(r["text"]) for r in base + real}
    pool = []
    for c in raw:
        reason = check(parents[c["parent"]]["text"], c["text"])
        key = dedup_key(c["text"])
        if not reason and key in seen:
            reason = "duplicate"
        if reason:
            rejected[(c["method"], reason)] += 1
            continue
        seen.add(key)
        p = parents[c["parent"]]
        pool.append(
            dict(
                id="syn-" + hashlib.sha256(c["text"].encode()).hexdigest()[:20],
                text=c["text"],
                label=p["label"],
                source="synthetic",
                group=p["group"],
                parent=c["parent"],
                method=c["method"],
                edit=c.get("edit", ""),
                key=key,
            )
        )
    keys = [c["key"] for c in pool]
    summary = dict(
        llm_parents=len(llm),
        candidates=Counter(c["method"] for c in raw),
        accepted_pool=Counter(c["method"] for c in pool),
        rejected={f"{m}: {r}": n for (m, r), n in sorted(rejected.items())},
        splits={},
    )
    for split in SPLITS:
        held = [r for r in base if partitions[r["id"]] in ("test", split if split != "final" else "test")]
        scores = process.cdist(
            keys, [dedup_key(r["text"]) for r in held], scorer=fuzz.ratio, score_cutoff=90, workers=-1, dtype=np.uint8
        )
        near = scores.max(axis=1) >= 90 if len(held) else np.zeros(len(keys), bool)
        eligible = [c for c, n in zip(pool, near) if partitions[c["parent"]] not in ("test", split) and not n]
        train = [r for r in base if partitions[r["id"]] not in ("test", split)]
        spam_share = sum(r["label"] == "spam" for r in train) / len(train)
        want = {"spam": round(quota * spam_share)}
        want["ham"] = quota - want["spam"]
        rng = random.Random(f"42|{split}")
        chosen = []
        for label in ("spam", "ham"):
            group = sorted((c for c in eligible if c["label"] == label), key=lambda c: c["id"])
            rng.shuffle(group)
            if len(group) < want[label]:
                raise ValueError(f"{split}: only {len(group)} eligible {label} for {want[label]}")
            chosen += group[: want[label]]
        assert len(chosen) == quota and len({c["key"] for c in chosen}) == quota
        save_csv(
            MANIFESTS / f"sms/synthetic_{split}.csv",
            [
                {k: c[k] for k in ("id", "text", "label", "source", "group", "parent", "method", "edit")}
                for c in sorted(chosen, key=lambda c: c["id"])
            ],
        )
        summary["splits"][split] = dict(
            eligible=len(eligible),
            near_duplicates_of_heldout=int(near.sum()),
            selected=len(chosen),
            by_class=Counter(c["label"] for c in chosen),
            by_method=Counter(c["method"] for c in chosen),
            parents=len({c["parent"] for c in chosen}),
        )
    save_json(RESULTS / "sms_synthesis.json", summary)
    print(json.dumps(summary, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
