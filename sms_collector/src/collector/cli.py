"""Composition root: единственное место, где ядро соединяется с конкретными адаптерами."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from . import pipeline
from .adapters.reference.uci_csv import SmsSpamCollectionCsv
from .adapters.sinks.jsonl import JsonlSink
from .adapters.sinks.label_studio import LabelStudioSink
from .adapters.sources.mendeley_csv import MendeleySource
from .adapters.sources.nus_xml import NusSource
from .adapters.sources.smishtank import SmishTankSource
from .filters import FilterConfig
from .http import HttpFetcher
from .ports import Fetcher, MessageSource
from .rawstore import RawStore


def build_sources(cfg: dict, store: RawStore, fetch: Fetcher) -> dict[str, MessageSource]:
    sources: dict[str, MessageSource] = {}
    for name, s in cfg["sources"].items():
        if not s.get("enabled", True):
            continue
        common = dict(store=store, fetch=fetch, license=s["license"], citation=s["citation"])
        if name == "smishtank":
            sources[name] = SmishTankSource(
                endpoint=s["endpoint"], label=s["label"], site_url=s.get("site_url", ""), **common
            )
        elif name == "nus":
            sources[name] = NusSource(
                url=s["url"], years=tuple(s["years"]), label=s["label"],
                expected_sha256=s.get("sha256"), **common,
            )
        elif name == "mendeley":
            sources[name] = MendeleySource(
                url=s["url"], label_map=s["label_map"],
                landing_url=s.get("landing_url", ""), **common,
            )
        else:
            raise ValueError(f"неизвестный источник в конфиге: {name}")
    return sources


def build_reference(cfg: dict, store: RawStore, fetch: Fetcher) -> SmsSpamCollectionCsv:
    r = cfg["reference"]
    return SmsSpamCollectionCsv(store, fetch, r["url"], r.get("sha256"))


def pipeline_config(cfg: dict, enabled: list[str]) -> pipeline.PipelineConfig:
    return pipeline.PipelineConfig(
        seed=cfg["seed"],
        quotas=cfg["quotas"],
        priority=tuple(n for n in cfg["priority"] if n in enabled),
        filters=FilterConfig(**cfg.get("filters", {})),
        near_threshold=cfg.get("dedup", {}).get("near_threshold", 90),
        mask=cfg.get("mask", {}).get("enabled", True),
    )


def cmd_fetch(cfg, data_dir: Path, fetch: Fetcher) -> None:
    store = RawStore(data_dir / "raw")
    build_reference(cfg, store, fetch).fetch_raw()
    for name, source in build_sources(cfg, store, fetch).items():
        print(f"fetch: {name}")
        source.fetch_raw()


def cmd_build_pool(cfg, data_dir: Path, fetch: Fetcher) -> None:
    """Работает только по сохранённому raw/, сеть не нужна."""
    store = RawStore(data_dir / "raw")
    sources = build_sources(cfg, store, fetch)
    result = pipeline.run(
        {name: s.read() for name, s in sources.items()},
        build_reference(cfg, store, fetch).texts(),
        pipeline_config(cfg, list(sources)),
    )
    JsonlSink(data_dir / "collected" / "candidates.jsonl").write(result.candidates)
    LabelStudioSink(data_dir / "annotation").write(result.pool)
    funnel_path = data_dir / "collected" / "funnel.json"
    funnel_path.write_text(json.dumps(result.funnel, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result.funnel, ensure_ascii=False, indent=2))
    if result.funnel["shortfall"]:
        raise SystemExit(f"не хватает сообщений для квот: {result.funnel['shortfall']}")


def main(argv: list[str] | None = None, fetch: Fetcher | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sms-collector")
    parser.add_argument("--config", default=os.environ.get("COLLECTOR_CONFIG", "sources.yaml"))
    parser.add_argument("--data-dir", default=os.environ.get("COLLECTOR_DATA_DIR", "data/sms"))
    parser.add_argument("command", choices=["fetch", "build-pool", "run"])
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_dir = Path(args.data_dir)
    fetch = fetch or HttpFetcher()
    if args.command in ("fetch", "run"):
        cmd_fetch(cfg, data_dir, fetch)
    if args.command in ("build-pool", "run"):
        cmd_build_pool(cfg, data_dir, fetch)


if __name__ == "__main__":
    main()
