"""Парафразы каждой SMS разработки локальной LLM. Результаты кешируются, запуск возобновляемый.

Родители берутся только из разработки (не из отложенного теста). Какие родители доступны разбиению,
решает build_sms_synthetic.py, поэтому один кеш обслуживает пять фолдов и финальную модель.
"""

import argparse
import concurrent.futures
import hashlib
import json
import sqlite3
import threading
import time

import requests

from common import CACHE, MANIFESTS, read_csv

MODEL = "qwen3:8b"
PROMPT_VERSION = "sms-paraphrase-v1"
TEMPERATURE = 0.8
VARIANTS = 2
SYSTEM = (
    "You rewrite SMS messages for a dataset used to train a spam filter. "
    "Paraphrase the given SMS so it keeps exactly the same purpose, meaning and sender intent. "
    "Keep it a realistic SMS in the same register (casual chat stays casual, abbreviations allowed). "
    "Copy every placeholder in angle brackets such as <URL> or <PHONE>, every number, price, code "
    "and keyword in capitals exactly. Do not add new facts, links, names or numbers. "
    "Do not answer the message. "
    'Return JSON: {"variants": ["...", "..."]} with two different rewrites.'
)
DB = CACHE / "sms_llm.sqlite"
LOCK = threading.Lock()


def seed_for(parent_id):
    return int(hashlib.sha256((parent_id + PROMPT_VERSION).encode()).hexdigest()[:8], 16)


def ask(text, seed):
    start = time.perf_counter()
    response = requests.post(
        "http://localhost:11434/api/chat",
        timeout=300,
        json=dict(
            model=MODEL,
            stream=False,
            format="json",
            think=False,
            options=dict(temperature=TEMPERATURE, seed=seed, num_predict=400),
            messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)],
        ),
    )
    response.raise_for_status()
    body = response.json()
    try:
        variants = json.loads(body["message"]["content"])["variants"]
        variants = [v.strip() for v in variants if isinstance(v, str) and v.strip()]
    except (ValueError, KeyError, TypeError):
        variants = []
    return variants, time.perf_counter() - start, body.get("eval_count", 0)


def main(workers, limit):
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB, check_same_thread=False)
    db.execute("""create table if not exists paraphrase(parent text, model text, prompt text, seed int,
                  temperature real, variants text, seconds real, tokens int, primary key(parent, model, prompt))""")
    partitions = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "sms/splits.csv")}
    parents = [r for r in read_csv(MANIFESTS / "sms/base.csv") if partitions[r["id"]] != "test"]
    done = {p for (p,) in db.execute("select parent from paraphrase where model=? and prompt=?", (MODEL, PROMPT_VERSION))}
    todo = [r for r in parents if r["id"] not in done][:limit]
    print(f"{len(parents)} development parents, {len(done)} cached, {len(todo)} to generate", flush=True)

    def work(row):
        seed = seed_for(row["id"])
        variants, seconds, tokens = ask(row["text"], seed)
        with LOCK:
            db.execute(
                "insert or replace into paraphrase values (?,?,?,?,?,?,?,?)",
                (row["id"], MODEL, PROMPT_VERSION, seed, TEMPERATURE, json.dumps(variants, ensure_ascii=False), seconds, tokens),
            )
            db.commit()

    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(work, todo), 1):
            if i % 100 == 0:
                rate = i / (time.perf_counter() - start)
                print(f"{i}/{len(todo)} {rate:.2f} msg/s, eta {(len(todo) - i) / rate / 60:.0f} min", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    main(args.workers, args.limit)
