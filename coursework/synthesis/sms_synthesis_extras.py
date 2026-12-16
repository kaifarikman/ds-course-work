"""После build_sms_synthetic.py: запись стоимости генерации LLM и 50 пар для ручной проверки.

* results/sms_llm_timing.json — время модели на запрос из кеша и пропускная способность по логу.
* results/sms_synthetic_review.csv — 25 spam и 25 ham синтетических сообщений финального разбиения с родителями;
  столбцы `verdict` и `comment` заполняет проверяющий (keep / reject и причина).
"""

import random
import re
import sqlite3

from coursework.common import CACHE, MANIFESTS, RESULTS, ROOT, read_csv, save_csv, save_json


def timing():
    db = sqlite3.connect(CACHE / "sms_llm.sqlite")
    n, total, tokens = db.execute("select count(*), sum(seconds), sum(tokens) from paraphrase").fetchone()
    log = (ROOT / "runs/sms_llm_generation.log").read_text()
    m = re.search(r"(\d+) cached, (\d+) to generate", log)
    rates = re.findall(r"(\d+)/(\d+) ([\d.]+) msg/s", log)
    out = dict(
        parents=n,
        model="qwen3:8b",
        request_seconds_total=total,
        seconds_per_parent=total / n,
        completion_tokens_total=tokens,
        note="request_seconds are per-request latencies with 4 concurrent requests to one Ollama server, "
        "so their sum exceeds wall-clock time; wall-clock throughput is from the resumed session log",
    )
    if rates:
        done, todo, rate = rates[-1]
        out.update(
            resumed_session_parents=int(m.group(2)),
            resumed_session_rate_msg_per_s=float(rate),
            resumed_session_wall_seconds_estimate=int(m.group(2)) / float(rate),
        )
    save_json(RESULTS / "sms_llm_timing.json", out)
    print(out)


def review_sample():
    synth = read_csv(MANIFESTS / "sms/synthetic_final.csv")
    base = {r["id"]: r["text"] for r in read_csv(MANIFESTS / "sms/base.csv")}
    rng = random.Random(42)
    rows = []
    for label in ("spam", "ham"):
        pick = rng.sample([r for r in synth if r["label"] == label], 25)
        for r in pick:
            rows.append(
                dict(
                    id=r["id"],
                    label=label,
                    method=r["method"],
                    parent=base[r["parent"]],
                    synthetic=r["text"],
                    verdict="",
                    comment="",
                )
            )
    path = RESULTS / "sms_synthetic_review.csv"
    if path.exists():
        print("review file exists, not overwritten")
        return
    save_csv(path, rows)
    print("wrote", path)


if __name__ == "__main__":
    timing()
    review_sample()
