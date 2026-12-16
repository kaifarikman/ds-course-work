"""Независимая проверка Qwen ручной разметки 200 собранных SMS и статистики согласия.

Модель видит только кодбук и замаскированный текст из pool.json; метки двух участников, источник и
предварительная метка ей недоступны. Время на сообщение записывается.
"""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

from sklearn.metrics import cohen_kappa_score

from coursework.common import RESULTS, ROOT, annotation_protocol, krippendorff_nominal, read_json, save_csv, save_json
from coursework.ollama import chat

MODEL = annotation_protocol()["independent_check"]["sms"]
# модели нужны только правила классификации; имена и служебные данные проверки в промпт не попадают
CODEBOOK = (ROOT / "docs/annotation-codebook.md").read_text(encoding="utf-8").split("## Фотографии")[0]
CODEBOOK = CODEBOOK[CODEBOOK.index("## SMS:") :]
SYSTEM = (
    "You are an annotator. Label one SMS as spam or ham strictly following this codebook "
    "(written in Russian):\n\n" + CODEBOOK + '\n\nAnswer with JSON only: {"label": "spam"} or {"label": "ham"}.'
)


def parse_label(answer, pool_id):
    """Достаёт spam или ham из ответа Qwen: из поля label JSON, а при сломанном JSON — из всего текста."""
    try:
        text = str(json.loads(answer)["label"])
    except (ValueError, KeyError, TypeError):
        text = answer
    found = re.findall(r"spam|ham", text.lower())
    if not found:
        raise ValueError(f"SMS {pool_id}: Qwen не вернула spam или ham: {answer!r}")
    return found[0]


def check_one(task):
    """Строка сравнения для одного задания: ручная метка, ответ Qwen и время ответа."""
    start = time.perf_counter()
    body = chat(
        MODEL,
        [dict(role="system", content=SYSTEM), dict(role="user", content=task["data"]["text"])],
        format="json",
        think=False,
        options=dict(temperature=0, seed=42),
    )
    seconds = time.perf_counter() - start
    label = parse_label(body["message"]["content"], task["data"]["pool_id"])
    manual = task["annotations"][0]["result"][0]["value"]["choices"][0]
    return dict(
        id=task["data"]["pool_id"],
        manual_label=manual,
        qwen_label=label,
        agree=int(manual == label),
        qwen_seconds=round(seconds, 3),
    )


def main(workers=1):
    """workers > 1 ускоряет проверку, но время ответа тогда измеряется под нагрузкой, а метки при батчинге могут чуть отличаться."""
    tasks = read_json(ROOT / "data/sms/annotation/manual_annotations.json")
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(check_one, tasks))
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="параллельных запросов к Ollama")
    main(parser.parse_args().workers)
