"""Independent Qwen check of the manual labels for the 200 collected SMS, followed by agreement statistics.

The model sees only the codebook and the masked text from pool.json; it never sees the two
participants' labels, the source or the prior label. Time per message is recorded.
"""
import json
import re
import time

import requests
from sklearn.metrics import cohen_kappa_score

from common import RESULTS, ROOT, annotation_protocol, read_json, save_csv, save_json

MODEL = annotation_protocol()["independent_check"]["sms"]
# The model needs the classification rules only. Keep names and review metadata out of the prompt.
CODEBOOK = (ROOT / "docs/annotation-codebook.md").read_text(encoding="utf-8").split("## Фотографии")[0]
CODEBOOK = CODEBOOK[CODEBOOK.index("## SMS:"):]
SYSTEM = ("You are an annotator. Label one SMS as spam or ham strictly following this codebook "
          "(written in Russian):\n\n" + CODEBOOK +
          '\n\nAnswer with JSON only: {"label": "spam"} or {"label": "ham"}.')


def krippendorff_nominal(pairs):
    """Krippendorff's alpha for two coders, nominal data, no missing values."""
    from collections import Counter
    o = Counter()
    for a, b in pairs:
        o[(a, b)] += 1
        o[(b, a)] += 1
    n_c = Counter()
    for (a, _), v in o.items():
        n_c[a] += v
    n = sum(n_c.values())
    d_o = sum(v for (a, b), v in o.items() if a != b) / n
    d_e = sum(n_c[a] * n_c[b] for a in n_c for b in n_c if a != b) / (n * (n - 1))
    return 1 - d_o / d_e


def parse_label(answer, pool_id):
    """Достаёт spam или ham из JSON-ответа Qwen, а при сломанном JSON — первое такое слово в тексте."""
    try:
        label = json.loads(answer)["label"].strip().lower()
    except (ValueError, KeyError, AttributeError):
        found = re.findall(r"spam|ham", answer.lower())
        label = found[0] if found else None
    if label not in ("spam", "ham"):
        raise ValueError(f"SMS {pool_id}: Qwen не вернула spam или ham: {answer!r}")
    return label


def main():
    tasks = read_json(ROOT / "data/sms/annotation/manual_annotations.json")
    rows = []
    for task in tasks:
        text = task["data"]["text"]
        start = time.perf_counter()
        response = requests.post("http://localhost:11434/api/chat", timeout=300, json=dict(
            model=MODEL, stream=False, format="json", think=False, options=dict(temperature=0, seed=42),
            messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)]))
        response.raise_for_status()
        seconds = time.perf_counter() - start
        label = parse_label(response.json()["message"]["content"], task["data"]["pool_id"])
        manual = task["annotations"][0]["result"][0]["value"]["choices"][0]
        rows.append(dict(id=task["data"]["pool_id"], manual_label=manual, qwen_label=label,
                         agree=int(manual == label), qwen_seconds=round(seconds, 3)))
    save_csv(RESULTS / "sms_qwen_annotation.csv", rows)
    a1 = [r["manual_label"] for r in rows]
    a2 = [r["qwen_label"] for r in rows]
    summary = dict(
        items=len(rows), manual_annotators=annotation_protocol()["manual"], comparison="manual vs Qwen",
        qwen=f"{MODEL} via Ollama, temperature 0, blind to manual labels",
        percent_agreement=sum(r["agree"] for r in rows) / len(rows),
        cohen_kappa=cohen_kappa_score(a1, a2), krippendorff_alpha=krippendorff_nominal(zip(a1, a2)),
        confusion={f"{x}->{y}": sum(1 for r in rows if (r["manual_label"], r["qwen_label"]) == (x, y))
                   for x in ("spam", "ham") for y in ("spam", "ham")},
        mean_qwen_seconds=sum(r["qwen_seconds"] for r in rows) / len(rows))
    save_json(RESULTS / "sms_agreement.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
