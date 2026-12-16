"""Обратный перевод SMS внутри фолда (en→de→en) и воспроизводимая выборка для слепой проверки."""

import argparse
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter

import ctranslate2
import sentencepiece as spm
from collector.normalize import dedup_key
from rapidfuzz import fuzz, process

from coursework.common import CACHE, MANIFESTS, RESULTS, SPLITS, protocol, read_csv, save_csv

MODELS = CACHE / "translation"
PROTECTED = re.compile(r"(<(?:PHONE|EMAIL|URL)>|\d+(?:[.,:/-]\d+)*)")
NEG = re.compile(r"\b(?:no|never|not|cannot|without)\b|n't\b", re.I)
PILOT_TARGET = 40  # сколько вариантов отбирать в технических пилотах
RECIPE = "opus-en-de-en-7980339e-db24c5cd-beam6-v1"


class Translator:
    def __init__(self, pair):
        directory = MODELS / pair
        self.model = ctranslate2.Translator(str(directory), device="cpu", compute_type="int8", inter_threads=1, intra_threads=4)
        self.src = spm.SentencePieceProcessor(model_file=str(directory / "source.spm"))
        self.tgt = spm.SentencePieceProcessor(model_file=str(directory / "target.spm"))

    def translate(self, segments, nbest):
        tokens = [self.src.encode(s, out_type=str) + ["</s>"] for s in segments]
        output = self.model.translate_batch(
            tokens, beam_size=max(2, nbest), num_hypotheses=nbest, max_batch_size=16, max_decoding_length=128
        )
        return [[self.tgt.decode(h) for h in r.hypotheses] for r in output]


def variants(texts, forward, back):
    # переводим лексические фрагменты, позиции чисел и заглушек остаются на месте
    pieces = [PROTECTED.split(t) for t in texts]
    segments = sorted({p.strip() for ps in pieces for p in ps[::2] if re.search(r"[a-z]", p, re.I)})
    if not segments:
        return [[] for _ in texts]
    german = [r[0] for r in forward.translate(segments, 1)]
    decoded = dict(zip(segments, back.translate(german, 6), strict=True))
    out = []
    for text, ps in zip(texts, pieces, strict=True):
        candidates = []
        for rank in range(6):
            parts = ps.copy()
            for i in range(0, len(parts), 2):
                block = ps[i]
                word = block.strip()
                if word in decoded:
                    parts[i] = (" " if block.startswith(" ") else "") + decoded[word][rank] + (" " if block.endswith(" ") else "")
            cand = "".join(parts).strip()
            if (
                not cand
                or dedup_key(cand) == dedup_key(text)
                or PROTECTED.findall(cand) != PROTECTED.findall(text)
                or bool(NEG.search(text)) != bool(NEG.search(cand))
                or not 0.6 <= len(cand) / len(text) <= 1.6
            ):
                continue
            candidates.append(cand)
        out.append(list(dict.fromkeys(candidates)))
    return out


def main(split, pilot):
    folder = MANIFESTS / "sms"
    partitions = {r["id"]: r["partition"] for r in read_csv(folder / "splits.csv")}
    base = read_csv(folder / "base.csv")
    train = [r for r in base if partitions[r["id"]] not in ("test", split)]
    other = [r for r in base if partitions[r["id"]] in ("test", split)]
    forbidden = [dedup_key(r["text"]) for r in other]
    original = {dedup_key(r["text"]) for r in base + read_csv(folder / "real.csv")}
    rng = random.Random(protocol()["seed"])
    rng.shuffle(train)
    target = PILOT_TARGET if pilot else protocol()["sms"]["synthetic_minimum"]
    prop = sum(r["label"] == "spam" for r in train) / len(train)
    quota = {"spam": round(target * prop), "ham": target - round(target * prop)}
    models = (Translator("en-de"), Translator("de-en"))
    cache = sqlite3.connect(CACHE / "translations.sqlite")
    cache.execute("create table if not exists pairs (recipe text, parent text, variants text, primary key(recipe,parent))")
    selected = []
    used = set()
    counts = Counter()
    for start in range(0, len(train), 16):
        batch = [r for r in train[start : start + 16] if counts[r["label"]] < quota[r["label"]]]
        data = {}
        missing = []
        for r in batch:
            hit = cache.execute("select variants from pairs where recipe=? and parent=?", (RECIPE, r["id"])).fetchone()
            if hit:
                data[r["id"]] = json.loads(hit[0])
            else:
                missing.append(r)
        if missing:
            generated = variants([r["text"] for r in missing], *models)
            for r, words in zip(missing, generated, strict=True):
                data[r["id"]] = words
                cache.execute("insert or replace into pairs values(?,?,?)", (RECIPE, r["id"], json.dumps(words)))
            cache.commit()
        for r in batch:
            for cand in data[r["id"]]:
                if counts[r["label"]] >= quota[r["label"]]:
                    break
                key = dedup_key(cand)
                if key in used or key in original or process.extractOne(key, forbidden, scorer=fuzz.ratio, score_cutoff=90):
                    continue
                used.add(key)
                counts[r["label"]] += 1
                selected.append(
                    dict(
                        id=hashlib.sha256(cand.encode()).hexdigest(),
                        parent=r["id"],
                        group=r["group"],
                        recipe=RECIPE,
                        seed=42,
                        text=cand,
                        label=r["label"],
                    )
                )
        if len(selected) == target:
            break
    cache.close()
    if len(selected) != target:
        raise ValueError(f"{split}: insufficient accepted candidates: {counts}")
    prefix = "pilot_" if pilot else ""
    save_csv(folder / f"{prefix}synthetic_{split}.csv", selected)
    originals = {r["id"]: r["text"] for r in train}
    review = []
    for label in ("ham", "spam"):
        group = [r for r in selected if r["label"] == label]
        for r in rng.sample(group, min(25, len(group))):
            review.append(
                dict(
                    id=r["id"],
                    parent=r["parent"],
                    original=originals[r["parent"]],
                    variant=r["text"],
                    label=label,
                    review="pending",
                )
            )
    save_csv(RESULTS / f"{prefix}sms_pairs_{split}.csv", review)
    print(split, counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=[*SPLITS, "all"], default="fold1")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    for split in SPLITS if args.split == "all" else [args.split]:
        main(split, args.pilot)
