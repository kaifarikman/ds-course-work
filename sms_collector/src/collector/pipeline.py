from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from rapidfuzz import fuzz, process

from . import filters
from .domain import Candidate, RawMessage
from .normalize import dedup_key, mask_pii


@dataclass(frozen=True)
class PipelineConfig:
    seed: int
    quotas: Mapping[str, int]  # метка → сколько сообщений нужно в пуле
    priority: tuple[str, ...]  # порядок источников: при дефиците добираем из следующих
    filters: filters.FilterConfig = field(default_factory=filters.FilterConfig)
    near_threshold: float = 90.0  # fuzz.ratio по нормализованным ключам
    mask: bool = True


@dataclass
class PipelineResult:
    candidates: list[Candidate]  # всё, что пережило фильтры и дедупликацию
    pool: list[Candidate]  # выбранные в слепой пул, уже перемешаны
    funnel: dict


def run(
    messages: Mapping[str, Iterable[RawMessage]],
    reference_texts: Iterable[str],
    cfg: PipelineConfig,
) -> PipelineResult:
    ref_keys = {k for k in map(dedup_key, reference_texts) if k}
    ref_list = list(ref_keys)
    seen_keys: set[str] = set()
    seen_list: list[str] = []

    kept: dict[str, list[Candidate]] = {}
    funnel: dict = {"reference_size": len(ref_keys), "sources": {}}

    for source in cfg.priority:
        stats: Counter = Counter()
        kept[source] = []
        for msg in messages.get(source, ()):
            stats["fetched"] += 1
            reason = filters.check(msg, cfg.filters)
            if reason:
                stats[f"filtered:{reason}"] += 1
                continue
            key = dedup_key(msg.text)
            if not key:
                stats["filtered:empty_key"] += 1
                continue
            dup = _find_duplicate(key, ref_keys, ref_list, seen_keys, seen_list, cfg.near_threshold)
            if dup:
                stats[f"dup:{dup}"] += 1
                continue
            seen_keys.add(key)
            seen_list.append(key)
            text = msg.text.strip()
            kept[source].append(
                Candidate(msg, key, mask_pii(text) if cfg.mask else text)
            )
            stats["kept"] += 1
        funnel["sources"][source] = dict(stats)

    rng = random.Random(cfg.seed)
    selected = _sample(kept, cfg, rng, funnel)
    rng.shuffle(selected)
    for i, cand in enumerate(selected, 1):
        cand.pool_id = f"m{i:04d}"

    funnel["pool"] = dict(Counter(c.message.prior_label for c in selected))
    funnel["pool_by_source"] = dict(
        Counter(f"{c.message.provenance.source}:{c.message.prior_label}" for c in selected)
    )
    candidates = [c for source in cfg.priority for c in kept[source]]
    return PipelineResult(candidates, selected, funnel)


def _find_duplicate(key, ref_keys, ref_list, seen_keys, seen_list, threshold) -> str | None:
    if key in ref_keys:
        return "reference_exact"
    if key in seen_keys:
        return "internal_exact"
    if process.extractOne(key, ref_list, scorer=fuzz.ratio, score_cutoff=threshold):
        return "reference_near"
    if process.extractOne(key, seen_list, scorer=fuzz.ratio, score_cutoff=threshold):
        return "internal_near"
    return None


def _sample(kept, cfg, rng, funnel) -> list[Candidate]:
    selected: list[Candidate] = []
    funnel["shortfall"] = {}
    for label, quota in cfg.quotas.items():
        remaining = quota
        for source in cfg.priority:
            if remaining <= 0:
                break
            pool = sorted(
                (c for c in kept[source] if c.message.prior_label == label),
                key=lambda c: (c.message.provenance.source_id, c.key),
            )
            take = rng.sample(pool, min(remaining, len(pool)))
            selected.extend(take)
            remaining -= len(take)
        if remaining > 0:
            funnel["shortfall"][label] = remaining
    return selected
