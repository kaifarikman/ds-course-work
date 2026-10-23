import csv
import json

import yaml

from collector import cli


def _config(tmp_path):
    cfg = yaml.safe_load(open("sources.yaml", encoding="utf-8"))
    cfg["quotas"] = {"spam": 2, "ham": 1}
    cfg["reference"]["sha256"] = None
    cfg["sources"]["nus"]["years"] = [2012, 2015]
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def test_run_then_offline_rebuild(tmp_path, smishtank_json, nus_zip, mendeley_zip, uci_csv):
    calls = []

    def fake_fetch(url, params=None):
        calls.append(url)
        if "getsmish" in url:
            return smishtank_json
        if "nus-sms-corpus" in url:
            return nus_zip
        if "mendeley" in url:
            return mendeley_zip
        return uci_csv

    config, data = _config(tmp_path), tmp_path / "data"
    cli.main(["--config", str(config), "--data-dir", str(data), "run"], fetch=fake_fetch)

    pool = json.loads((data / "annotation" / "pool.json").read_text(encoding="utf-8"))
    assert len(pool) == 3
    for task in pool:
        assert set(task["data"]) == {"pool_id", "text"}  # слепой пул: ни источника, ни метки

    rows = list(csv.DictReader(open(data / "annotation" / "provenance.csv", encoding="utf-8")))
    assert {r["pool_id"] for r in rows} == {t["data"]["pool_id"] for t in pool}
    assert all(r["url"] and r["accessed_at"] and r["license"] for r in rows)

    # build-pool не ходит в сеть и воспроизводит тот же пул
    before = (data / "annotation" / "pool.json").read_text(encoding="utf-8")
    n_calls = len(calls)

    def no_network(*a, **k):
        raise AssertionError("build-pool не должен обращаться к сети")

    cli.main(["--config", str(config), "--data-dir", str(data), "build-pool"], fetch=no_network)
    assert len(calls) == n_calls
    assert (data / "annotation" / "pool.json").read_text(encoding="utf-8") == before
