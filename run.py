#!/usr/bin/env python
"""Единая точка входа: запускает этапы работы по порядку.

    python run.py                    список этапов
    python run.py train-road         один этап
    python run.py data synth         несколько этапов подряд
    python run.py all                весь основной конвейер (без пилотов и побочных экспериментов)
    python run.py all --dry-run      только показать команды

Каждый этап — это набор команд `python -m coursework.<подпакет>.<модуль> ...`. Обучение пропускает уже
завершённые запуски (есть metrics.json), поэтому любой этап можно безопасно запускать повторно.
Запускайте интерпретатором из виртуального окружения: `.venv/bin/python run.py ...`
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from coursework.common import MODES, SPLITS

ROOT = Path(__file__).resolve().parent

# Интерпретатор для шага Codex: нужен пакет openai-codex (отдельное окружение, см. README)
CODEX_PYTHON = os.environ.get("CODEX_PYTHON", str(ROOT / ".cache/coursework/codex-venv/bin/python"))


def script(name, *args, python=None):
    """Команда запуска модуля `<подпакет>.<модуль>`: coursework.* — этапы конвейера, delivery.* — сборка сдачи."""
    module = name if name.startswith("delivery.") else f"coursework.{name}"
    return [python or sys.executable, "-m", module, *args]


def train(task, out, extra=(), splits=SPLITS, modes=MODES):
    """Команды обучения для всех разбиений и режимов; готовые запуски (есть metrics.json) пропускаются."""
    return [
        (script(f"training.train_{task}", "--split", split, "--mode", mode, *extra), ROOT / out / split / mode / "metrics.json")
        for split in splits
        for mode in modes
    ]


# Этап: (описание, список команд или (команда, файл-признак готовности))
STAGES = {
    "road-scratch": (
        "YOLO11n на fold1 с нуля и с весами COCO",
        [
            script("training.train_road", "--split", "fold1", "--mode", mode, "--epochs", "30",
                   "--imgsz", "640", "--device", "mps", "--labels", "manual", flag)
            for mode in ("base", "combined")
            for flag in ("--scratch", "--coco-control")
        ],
    ),
    # --- 1. данные ---
    "data-sms": ("Аудит SMS, разбиения на фолды", [script("prepare.prepare_sms")]),
    "data-bdd": ("Выборка BDD100K 3000+500, YOLO-метки (нужны кадры BDD100K и сеть)", [script("prepare.prepare_bdd")]),
    "data-photos": ("Собственные фото: проверка разметки, метки, манифест", [script("prepare.prepare_photos")]),
    "data-openimages": (
        "Open Images: кандидаты, черновая разметка, итоговые метки (нужна сеть)",
        [script("prepare.openimages_candidates"), script("prepare.prelabel_openimages"), script("prepare.prepare_openimages")],
    ),
    "data-robust": ("Тестовый набор с искажениями (яркость, размытие)", [script("prepare.prepare_robustness")]),
    # --- 2. синтез ---
    "synth-road": (
        "Синтетические кадры: геометрия + пересчёт рамок, галерея пар",
        [script("synthesis.synthesize_road"), script("synthesis.road_gallery")],
    ),
    "synth-sms": (
        "Синтетические SMS: генерация qwen3:8b (нужен Ollama), отбор, добавки",
        [script("synthesis.generate_sms_llm"), script("synthesis.build_sms_synthetic"), script("synthesis.sms_synthesis_extras")],
    ),
    "synth-small": (
        "Варианты 3 и 4: подвыборки сгенерированных данных в объёме ручного дополнения",
        [script("synthesis.make_small_synthetic")],
    ),
    # --- 3. разметка и качество ---
    "annotate": (
        "Сравнение ручной разметки двух участников с ответами Qwen (нужен Ollama)",
        [script("annotation.qwen_check_sms"), script("annotation.qwen_check_photos"), script("annotation.review_examples")],
    ),
    "quality": (
        "Качество синтетики: перплексия, FID, распределения, t-SNE",
        [script("analysis.synthetic_quality", "sms"), script("analysis.synthetic_quality", "road")],
    ),
    # --- 4. обучение ---
    "train-sms": ("Обучение SMS: 6 разбиений × 6 вариантов = 36 запусков, минуты", train("sms", "runs/sms")),
    "train-road": ("Обучение детектора: 6 разбиений × 6 вариантов = 36 запусков, около 4,5 часа", train("road", "runs/road")),
    "model-choice": (
        "Обоснование моделей: классификаторы SMS и YOLO11n против YOLO11s",
        [script("training.model_choice_sms"), script("training.model_choice_road")],
    ),
    "summarize": (
        "Сводные таблицы и рисунки из runs/ без переобучения",
        [
            script("analysis.summarize"),
            script("analysis.sms_diagnostics", "--plot-only"),
            script("analysis.eda_figures"),
            script("analysis.report_figures"),
            script("annotation.disagreements"),
        ],
    ),
    # --- 5. отчёт и сдача ---
    "report": ("Сборка отчёта delivery/latex/main.pdf из delivery/latex/main.tex", [script("delivery.build_pdf")]),
    "package": (
        "Архивы данных sms.zip и road.zip, чистый репозиторий сдачи",
        [script("delivery.build_delivery"), script("delivery.make_submission_repo")],
    ),
    # --- пилоты (технические проверки до основной серии) ---
    "pilots": (
        "Пилоты: детектор с перезапуском, правки и обратный перевод SMS, SMS-модель",
        [
            script("pilots.pilot_road", "--stage", "first"),
            script("pilots.pilot_road", "--stage", "resume"),
            script("pilots.synthesize_sms", "--split", "fold1", "--pilot"),
            script("pilots.pilot_sms_edits"),
            script("training.train_sms", "--split", "fold1", "--mode", "base", "--pilot"),
        ],
    ),
    # --- побочные эксперименты ---
    "extra-long": (
        "Расширенный бюджет: 15 эпох, 960 px, финальное разбиение, 4 режима, около 5 часов",
        train("road", "runs/road_long", extra=("--epochs", "15", "--imgsz", "960"), splits=["final"]),
    ),
    "extra-codex": (
        "Кадры, переделанные Codex: генерация (нужен Codex, см. README), проверка, 6 запусков",
        [
            script("experiments.edit_frames_codex", "--count", "900", python=CODEX_PYTHON),
            script("experiments.check_codex_frames"),
            script("experiments.prepare_codex_frames"),
        ]
        + train("road", "runs/road_codex", modes=["codex"]),
    ),
}
MAIN = [
    "data-sms",
    "data-bdd",
    "data-photos",
    "data-openimages",
    "data-robust",
    "synth-road",
    "synth-sms",
    "synth-small",
    "annotate",
    "quality",
    "train-sms",
    "train-road",
    "model-choice",
    "summarize",
    "report",
    "package",
]


# Входные файлы этапов: что должно существовать до запуска и какой этап это создаёт.
# Нужны, чтобы этап не стартовал на пустом месте и не собрал отчёт из устаревших таблиц.
NEEDS = {
    "annotate": (["manifests/sms/base.csv", "manifests/road/real.csv"], "data-sms, data-photos, data-openimages"),
    "synth-small": (["manifests/sms/synthetic_final.csv", "manifests/road/synthetic_final.csv"], "synth-sms, synth-road"),
    "quality": (["manifests/sms/synthetic_final.csv", "manifests/road/synthetic_final.csv"], "synth-sms, synth-road"),
    "train-sms": (["manifests/sms/splits.csv", "manifests/sms/synthetic_small_final.csv"], "data-sms, synth-sms, synth-small"),
    "train-road": (
        ["manifests/road/splits.csv", "manifests/road/synthetic_small_final.csv"],
        "data-bdd, synth-road, synth-small",
    ),
    "model-choice": (["manifests/road/base.csv", "manifests/sms/base.csv"], "data-bdd, data-sms"),
    "summarize": (["runs/sms/final/base/metrics.json", "runs/road/final/base/metrics.json"], "train-sms, train-road"),
    "report": (["results/cv_summary.csv", "results/model_choice_road.csv"], "summarize, model-choice"),
    "package": (["delivery/latex/main.pdf"], "report"),
}


def missing_inputs(stage):
    return [path for path in NEEDS.get(stage, ([], ""))[0] if not (ROOT / path).exists()]


def commands(stage):
    for item in STAGES[stage][1]:
        yield item if isinstance(item[0], list) else (item, None)


def run_stage(name, dry):
    print(f"\n=== {name}: {STAGES[name][0]}", flush=True)
    missing = missing_inputs(name)
    if missing and not dry:
        sys.exit(f"Для этапа {name} нет файлов: {', '.join(missing)}\nСначала запустите: {NEEDS[name][1]}")
    if missing:
        print(f"  (нет входных файлов: {', '.join(missing)}; создаёт {NEEDS[name][1]})")
    for cmd, done in commands(name):
        line = " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))
        if done and done.exists():
            print(f"  пропуск (готово): {line}")
            continue
        print(f"  $ {line}", flush=True)
        if dry:
            continue
        start = time.time()
        if subprocess.run(cmd, cwd=ROOT).returncode:
            sys.exit(
                f"\nЭтап {name} остановился на команде: {line}\nИсправьте причину и запустите этап снова: готовое пропускается."
            )
        print(f"  готово за {time.time() - start:.0f} с")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", help="имена этапов или all")
    parser.add_argument("--dry-run", action="store_true", help="показать команды, не запуская")
    args = parser.parse_args()
    if not args.stages:
        print("Этапы (по порядку; * входит в `all`):\n")
        for name, (text, _) in STAGES.items():
            print(f"  {'*' if name in MAIN else ' '} {name:16} {text}")
        print("\nПример: python run.py train-sms summarize     |     python run.py all --dry-run")
        return
    names = [n for s in args.stages for n in (MAIN if s == "all" else [s])]
    unknown = [n for n in names if n not in STAGES]
    if unknown:
        sys.exit(f"Нет такого этапа: {', '.join(unknown)}. Список: python run.py")
    for name in names:
        run_stage(name, args.dry_run)


if __name__ == "__main__":
    main()
