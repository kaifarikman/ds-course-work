"""Независимая проверка Qwen ручной разметки 200 собранных SMS и статистики согласия.

Модель видит только кодбук и замаскированный текст из pool.json; метки двух участников, источник и
предварительная метка ей недоступны. Время на сообщение записывается.
"""

import json
import re
import time

import requests
from sklearn.metrics import cohen_kappa_score

from common import RESULTS, ROOT, annotation_protocol, krippendorff_nominal, read_json, save_csv, save_json

MODEL = annotation_protocol()["independent_check"]["sms"]
# модели нужны только правила классификации; имена и служебные данные проверки в промпт не попадают
CODEBOOK = (ROOT / "docs/annotation-codebook.md").read_text(encoding="utf-8").split("## Фотографии")[0]
CODEBOOK = CODEBOOK[CODEBOOK.index("## SMS:") :]
SYSTEM = (
    "You are an annotator. Label one SMS as spam or ham strictly following this codebook "
    "(written in Russian):\n\n" + CODEBOOK + '\n\nAnswer with JSON only: {"label": "spam"} or {"label": "ham"}.'
)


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
        response = requests.post(
            "http://localhost:11434/api/chat",
            timeout=300,
            json=dict(
                model=MODEL,
                stream=False,
                format="json",
                think=False,
                options=dict(temperature=0, seed=42),
                messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)],
            ),
        )
        response.raise_for_status()
        seconds = time.perf_counter() - start
        label = parse_label(response.json()["message"]["content"], task["data"]["pool_id"])
        manual = task["annotations"][0]["result"][0]["value"]["choices"][0]
        rows.append(
            dict(
                id=task["data"]["pool_id"],
                manual_label=manual,
                qwen_label=label,
                agree=int(manual == label),
                qwen_seconds=round(seconds, 3),
            )
        )
    save_csv(RESULTS / "sms_qwen_annotation.csv", rows)
    a1 = [r["manual_label"] for r in rows]
    a2 = [r["qwen_label"] for r in rows]
    summary = dict(
        items=len(rows),
        manual_annotators=annotation_protocol()["manual"],
        comparison="manual vs Qwen",
        qwen=f"{MODEL} via Ollama, temperature 0, blind to manual labels",
        percent_agreement=sum(r["agree"] for r in rows) / len(rows),
        cohen_kappa=cohen_kappa_score(a1, a2),
        krippendorff_alpha=krippendorff_nominal(zip(a1, a2)),
        confusion={
            f"{x}->{y}": sum(1 for r in rows if (r["manual_label"], r["qwen_label"]) == (x, y))
            for x in ("spam", "ham")
            for y in ("spam", "ham")
        },
        mean_qwen_seconds=sum(r["qwen_seconds"] for r in rows) / len(rows),
    )
    save_json(RESULTS / "sms_agreement.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
