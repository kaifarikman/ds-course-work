"""Сборка отчёта: delivery/report.md + числа из results/ → delivery/latex/main.tex → main.pdf.

Текст лежит в одном markdown-файле. Числа и сгенерированные таблицы записаны метками {{...}} и подставляются
здесь из results/*.csv|json, поэтому отчёт не может разойтись с запусками. Соглашения report.md:

  Таблица: подпись {#tab:имя}         строка прямо над таблицей в формате pipe (или метка {{TAB:имя}})
  ![подпись](путь){#fig:имя w=0.9}    рисунок на отдельной строке
  @tab:имя, @fig:имя, @sec:имя        ссылки, выводятся как \\ref
  [[TODO: текст]]                     пропуск для участников, печатается красным
"""

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import CLASSES, MANIFESTS, MODES, read_csv  # noqa: E402
from modes import LABEL  # noqa: E402

R = ROOT / "results"
SRC = ROOT / "delivery/report.md"
OUT = ROOT / "delivery/latex"
TEMPLATE = OUT / "template.tex"
TOPIC = (
    "СРАВНИТЕЛЬНЫЙ АНАЛИЗ ВЛИЯНИЯ РУЧНОГО И ИСКУССТВЕННОГО ОБОГАЩЕНИЯ ДАННЫХ НА КАЧЕСТВО "
    "И УСТОЙЧИВОСТЬ ОБУЧЕНИЯ МОДЕЛЕЙ МАШИННОГО ОБУЧЕНИЯ"
)


# ---------------------------------------------------------------------------------------------------- numbers
def f(x, d=3):
    s = f"{float(x):.{d}f}".replace(".", ",").replace("-", "−")
    return s


def n(x):
    return f"{int(round(float(x))):,}".replace(",", "\u00a0")


def pct(x, d=1):
    return f(100 * float(x), d) + "\u00a0%"


def pval(p):
    p = float(p)
    return "< 0,001" if p < 0.001 else f(p, 3)


def rows(name):
    with (R / name).open() as fh:
        return list(csv.DictReader(fh))


def eda(name):
    """Строки таблицы results/eda/<name> без заголовка."""
    with (R / "eda" / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))[1:]


def count_rows(manifest):
    return len(read_csv(MANIFESTS / manifest))


def development_size(task):
    """Число примеров разработки (всё, кроме отложенного теста) по манифесту разбиений."""
    return sum(r["partition"] != "test" for r in read_csv(MANIFESTS / task / "splits.csv"))


def real_boxes_per_class():
    """Число рамок каждого класса на кадрах ручного дополнения по YOLO-меткам."""
    counts = dict.fromkeys(CLASSES, 0)
    for row in read_csv(MANIFESTS / "road/real.csv"):
        for line in (ROOT / row["label"]).read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[CLASSES[int(line.split()[0])]] += 1
    return counts


def load(name):
    return json.loads((R / name).read_text())


def table(name, caption, header, body, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    lines = [f"Таблица: {caption} {{#tab:{name}}}", "", "| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(lines)


TASKS = (("sms", "S"), ("road", "R"))


def scores_tokens(T, V):
    """Основные результаты: кросс-валидация и финальный тест для шести вариантов."""
    cv = {(r["task"], r["mode"]): r for r in rows("cv_summary.csv")}
    test = {(r["task"], r["mode"]): r for r in rows("final_test.csv")}
    metric = {"sms": "F1", "road": "mAP50–95"}
    for task, key in (("sms", "S"), ("road", "R")):
        body = []
        for i, m in enumerate(MODES, 1):
            if (task, m) not in cv or (task, m) not in test:
                continue
            c, t = cv[task, m], test[task, m]
            V[f"{key}.cv.{m}"] = f(c["mean"], 4)
            V[f"{key}.sd.{m}"] = f(c["std"], 4)
            V[f"{key}.test.{m}"] = f(t["test"], 4)
            V[f"{key}.d.{m}"] = f(t["diff_vs_base"], 4)
            V[f"{key}.lo.{m}"] = f(t["diff_ci95_low"], 4)
            V[f"{key}.hi.{m}"] = f(t["diff_ci95_high"], 4)
            V[f"{key}.cvd.{m}"] = f(c["diff_vs_base_mean"], 4)
            V[f"{key}.p.{m}"] = "—" if m == "base" else pval(c["paired_t_p"])
            V[f"{key}.better.{m}"] = c["folds_better"] or "—"
            body.append(
                [
                    f"{i}. {LABEL[m]}",
                    f"{f(c['mean'], 4)} ± {f(c['std'], 4)}",
                    "—"
                    if m == "base"
                    else f"{f(c['diff_vs_base_mean'], 4)} (p = {pval(c['paired_t_p'])}, {c['folds_better']} из 5)",
                    f(t["test"], 4),
                    "—"
                    if m == "base"
                    else f"{f(t['diff_vs_base'], 4)} [{f(t['diff_ci95_low'], 4)}; {f(t['diff_ci95_high'], 4)}]",
                ]
            )
        T[f"{task}_scores"] = table(
            f"{task}_scores",
            f"{metric[task]} для шести вариантов обучающей выборки" + (" (F1 класса spam)" if task == "sms" else ""),
            [
                "Вариант",
                "Кросс-валидация, среднее ± σ",
                "Разность с вариантом 1 на кросс-валидации",
                "Тест",
                "Разность с вариантом 1 на тесте [95 % ДИ]",
            ],
            body,
            ["---", "---:", "---:", "---:", "---:"],
        )


def robustness_tokens(T, V):
    """Устойчивость к искажениям теста."""
    rob = {(r["task"], r["mode"], r["condition"]): r for r in rows("robustness.csv")}
    conditions = {
        "sms": {
            "adjacent_letter_swap_0.05": "перестановки 5 %",
            "adjacent_letter_swap_0.1": "перестановки 10 %",
            "case_inversion_0.5": "регистр 50 %",
        },
        "road": {
            "brightness_0.75": "яркость ×0,75",
            "brightness_0.50": "яркость ×0,5",
            "blur_sigma1": "размытие σ = 1",
            "blur_sigma2": "размытие σ = 2",
        },
    }
    for task, key in (("sms", "S"), ("road", "R")):
        cond = conditions[task]
        body = []
        for i, m in enumerate(MODES, 1):
            if (task, m, next(iter(cond))) not in rob:
                continue
            first = rob[task, m, next(iter(cond))]
            line = [f"{i}. {LABEL[m]}", f(first["clean"], 4)]
            for c in cond:
                r = rob[task, m, c]
                V[f"{key}.rob.{m}.{c}"] = f(r["distorted"], 4)
                V[f"{key}.drop.{m}.{c}"] = pct(abs(float(r["relative_drop"])))
                change = -float(r["relative_drop"])
                line.append(f"{f(r['distorted'], 4)} ({'+' if change > 0 else ''}{pct(change)})")
            body.append(line)
        T[f"{task}_robust"] = table(
            f"{task}_robust",
            "Качество на исходном и искажённом тесте (в скобках — относительное изменение)",
            ["Вариант", "Исходный тест", *cond.values()],
            body,
        )
    for task, key in (("sms", "S"), ("road", "R")):
        for c in conditions[task]:
            if (task, "base", c) in rob:
                V[f"{key}.changed.{c}"] = rob[task, "base", c]["changed"].replace("/", " из ")


def variants_tokens(T, V):
    """Состав шести вариантов обучающей выборки."""
    # состав шести вариантов
    size = {
        k: count_rows(k)
        for k in (
            "sms/real.csv",
            "road/real.csv",
            "sms/synthetic_final.csv",
            "road/synthetic_final.csv",
            "sms/synthetic_small_final.csv",
            "road/synthetic_small_final.csv",
        )
    }
    dev = {task: development_size(task) for task in ("sms", "road")}
    add = {
        "base": (0, 0),
        "real": (1, 0),
        "synthetic_small": (0, "small"),
        "combined_small": (1, "small"),
        "synthetic": (0, "full"),
        "combined": (1, "full"),
    }
    body = []
    assignment = {
        "base": "без обогащения",
        "real": "с ручным обогащением",
        "synthetic_small": "с искусственным обогащением в объёме ручных данных",
        "combined_small": "с ручным и искусственным обогащением в объёме ручных данных",
        "synthetic": "с искусственным обогащением в полном объёме",
        "combined": "полный набор: ручное и всё искусственное обогащение",
    }
    for i, m in enumerate(MODES, 1):
        real, syn = add[m]
        cells = []
        for task in ("sms", "road"):
            s = {0: 0, "small": size[f"{task}/synthetic_small_final.csv"], "full": size[f"{task}/synthetic_final.csv"]}[syn]
            cells.append(n(dev[task] + real * size[f"{task}/real.csv"] + s))
        body.append([str(i), assignment[m], f"`{m}`", *cells])
    T["variants"] = table(
        "variants",
        "Варианты обучающей выборки и их объём при итоговом обучении",
        ["№", "Вариант задания", "Режим", "Сообщений", "Кадров"],
        body,
        ["---:", "---", "---", "---:", "---:"],
    )
    V["sms.small_spam"] = str(sum(r["label"] == "spam" for r in rows("../manifests/sms/synthetic_small_final.csv")))


def costs_tokens(T, V):
    """Затраты времени и памяти."""
    # затраты
    body = []
    for r in rows("costs.csv"):
        body.append(
            [
                "SMS" if r["task"] == "sms" else "Детекция",
                f"{MODES.index(r['mode']) + 1}. {LABEL[r['mode']]}",
                f(r["mean_train_seconds"], 2 if r["task"] == "sms" else 0),
                n(r["max_peak_rss_mb"]),
                "—" if not r["max_peak_mps_mb"] else n(r["max_peak_mps_mb"]),
            ]
        )
        V[f"cost.{r['task']}.{r['mode']}"] = f(r["mean_train_seconds"], 2 if r["task"] == "sms" else 0)
    T["costs"] = table(
        "costs",
        "Время обучения и память (среднее по пяти разбиениям и итоговому запуску)",
        ["Задача", "Вариант", "Время обучения, с", "Память процесса, МБ", "Память GPU (MPS), МБ"],
        body,
    )


def model_choice_tokens(T, V):
    """Обоснование выбора моделей."""
    # выбор моделей
    if (R / "model_choice_sms.csv").exists():
        body = []
        for r in rows("model_choice_sms.csv"):
            V[f"choice.sms.{r['model']}"] = f(r["f1_mean"], 4)
            body.append(
                [
                    r["model"],
                    f"{f(r['f1_mean'], 4)} ± {f(r['f1_std'], 4)}",
                    f(r["fit_seconds"], 3),
                    "да" if r["probabilities"] == "True" else "нет",
                    "да" if r["partial_fit"] == "True" else "нет",
                ]
            )
        T["sms_choice"] = table(
            "sms_choice",
            "Сравнение классификаторов SMS на пяти разбиениях исходной выборки",
            ["Модель", "F1 spam, среднее ± σ", "Обучение, с", "Вероятности", "Пошаговое обучение"],
            body,
        )
    if (R / "model_choice_road.csv").exists():
        body = []
        for r in rows("model_choice_road.csv"):
            V[f"choice.road.{r['model']}.map"] = f(r["map50_95"], 4)
            V[f"choice.road.{r['model']}.epoch"] = n(r["seconds_per_epoch"])
            body.append(
                [
                    r["model"].upper(),
                    f(r["parameters_m"], 1),
                    f(r["map50_95"], 4),
                    f(r["map50"], 4),
                    n(r["seconds_per_epoch"]),
                    f(r["eval_ms_per_frame"], 1),
                ]
            )
        T["road_choice"] = table(
            "road_choice",
            "Сравнение YOLO11n и YOLO11s на первом разбиении (3 эпохи, 640 px)",
            ["Модель", "Параметров, млн", "mAP50–95", "mAP50", "Секунд на эпоху", "Оценка, мс/кадр"],
            body,
        )


def long_run_tokens(T, V):
    """Побочные эксперименты с большим бюджетом и Codex."""
    # расширенный запуск
    long = load("road_long.json")
    body = []
    for m in ("base", "real", "synthetic", "combined"):
        d = long[m]
        V[f"long.{m}"] = f(d["test"], 4)
        body.append(
            [
                f"{MODES.index(m) + 1}. {LABEL[m]}",
                f(d["test"], 4),
                "—" if m == "base" else f"{f(d['diff'], 4)} [{f(d['diff_ci'][0], 4)}; {f(d['diff_ci'][1], 4)}]",
                f(d["ap_by_class"]["car"], 3),
                f(d["ap_by_class"]["person"], 3),
                f(d["ap_by_class"]["traffic light"], 3),
                f(d["ap_by_class"]["traffic sign"], 3),
            ]
        )
    T["long"] = table(
        "long",
        "Итоговое разбиение: 15 эпох, вход 960 px (mAP50–95 на тесте и AP по классам)",
        ["Вариант", "mAP50–95", "Разность с вариантом 1 [95 % ДИ]", "car", "person", "traffic light", "traffic sign"],
        body,
    )
    codex = load("codex_experiment.json")
    V["codex.test"], V["codex.syn"] = f(codex["test_codex"], 4), f(codex["test_synthetic"], 4)
    V["codex.cv"] = f(codex["cv_diff_mean"], 4)
    V["codex.lo"], V["codex.hi"] = f(codex["cv_diff_ci95"][0], 4), f(codex["cv_diff_ci95"][1], 4)
    V["codex.p"] = pval(codex["paired_t_p"])


def agreement_tokens(T, V):
    """Согласие разметки участников с Qwen."""
    # согласие разметки
    a = load("sms_agreement.json")
    V["agr.sms.p"], V["agr.sms.k"], V["agr.sms.a"] = (
        pct(a["percent_agreement"]),
        f(a["cohen_kappa"], 3),
        f(a["krippendorff_alpha"], 3),
    )
    c = a["confusion"]
    T["sms_confusion"] = table(
        "sms_confusion",
        "Метки SMS (строки — общая разметка двух участников, столбцы — Qwen3:8B)",
        ["Участники", "spam", "ham", "Всего"],
        [
            ["spam", c["spam->spam"], c["spam->ham"], c["spam->spam"] + c["spam->ham"]],
            ["ham", c["ham->spam"], c["ham->ham"], c["ham->spam"] + c["ham->ham"]],
        ],
    )
    p = load("photo_agreement.json")
    V["agr.photo.f1"], V["agr.photo.p"], V["agr.photo.k"] = (
        f(p["box_f1_agreement_iou50"], 3),
        pct(p["presence_percent_agreement"]),
        f(p["presence_cohen_kappa"], 3),
    )
    V["agr.photo.alpha"], V["agr.photo.trunc"] = f(p["presence_krippendorff_alpha"], 3), str(p["truncated_answers"])
    body = [
        [k, v["manual_box_count"], v["qwen_box_count"], v["matched_iou50"], f(v["f1_agreement"], 3), f(v["mean_iou_matched"], 3)]
        for k, v in p["per_class"].items()
    ]
    T["photo_agreement"] = table(
        "photo_agreement",
        f"Согласие по рамкам на {p['frames']} кадрах (сопоставление при IoU ≥ 0,5)",
        ["Класс", "Рамок у участников", "Рамок у Qwen", "Совпало", "F1 согласия", "Средний IoU совпавших"],
        body,
    )
    names = {
        "missed_small": "Пропуск мелкого объекта (короткая сторона < 20 px)",
        "missed_large": "Пропуск крупного объекта",
        "boundary": "Сдвиг границ (IoU 0,1–0,5)",
        "class": "Другой класс",
        "extra": "Лишняя рамка Qwen",
    }
    d = {r["cls"]: r for r in rows("review/photo_disagreements.csv")}
    T["disagree"] = table(
        "disagree",
        "Типы расхождений в разметке кадров, число рамок",
        ["Тип", "car", "person", "traffic light", "traffic sign", "Всего"],
        [[names[t], *[d[c][t] for c in ("car", "person", "traffic light", "traffic sign", "всего")]] for t in names],
    )
    for t in names:
        V[f"dis.{t}"] = d["всего"][t]
    V["dis.extra_sign"] = d["traffic sign"]["extra"]
    sms_dis = rows("review/sms_disagreements.csv")
    T["sms_disagree"] = table(
        "sms_disagree",
        "Разногласия при разметке SMS и принятые решения",
        ["id", "Источник", "Участники", "Qwen3:8B", "Решение"],
        [[r["id"], r["source"], r["manual_label"], r["qwen_label"], r["training_label"]] for r in sms_dis],
        ["---", "---", "---", "---", "---"],
    )


def quality_tokens(T, V):
    """Качество синтетических данных."""
    # качество синтетики
    q = load("sms_synthetic_quality.json")
    s = q["samples"]
    body = [
        [
            name,
            n(s[k]["n"]),
            pct(s[k]["spam_share"]),
            f(s[k]["mean_chars"], 1),
            f(s[k]["perplexity_gpt2"], 1),
            f(s[k]["type_token_ratio"], 3),
            pct(s[k]["share_words_unseen_in_base"]),
        ]
        for name, k in (
            ("Исходные", "base"),
            ("Ручное дополнение", "real"),
            ("Сгенерированные, всего", "synthetic"),
            ("в т. ч. перефразирование", "synthetic:llm-paraphrase"),
            ("в т. ч. словарные замены", "synthetic:dictionary-edit"),
        )
    ]
    T["sms_quality"] = table(
        "sms_quality",
        "Характеристики выборок сообщений",
        [
            "Выборка",
            "Сообщений",
            "Доля spam",
            "Средняя длина, симв.",
            "Перплексия GPT-2",
            "Доля уникальных слов",
            "Слова вне словаря исходных",
        ],
        body,
    )
    for k in ("base", "real", "synthetic"):
        V[f"ppl.{k}"] = f(s[k]["perplexity_gpt2"], 1)
    tests = q["tests"]
    body = []
    for name, k in (("Исходные — ручное дополнение", "base_vs_real"), ("Исходные — сгенерированные", "base_vs_synthetic")):
        for feat, fname in (("chars", "длина"), ("text_perplexity", "перплексия")):
            t = tests[k][feat]
            body.append(
                [
                    name,
                    fname,
                    f(t["median_a"], 1),
                    f(t["median_b"], 1),
                    f(t["ks_stat"], 3),
                    pval(t["ks_p"]),
                    pval(t["mannwhitney_p"]),
                ]
            )
    rq = load("road_synthetic_quality.json")
    for name, k in (("Исходные — новые фото", "real"), ("Исходные — преобразованные", "synthetic")):
        for feat, fname in (("brightness", "яркость"), ("objects_per_frame", "объектов на кадре")):
            t = rq[feat][k]
            body.append(
                [
                    name,
                    fname,
                    f(t["median_a"], 1),
                    f(t["median_b"], 1),
                    f(t["ks_stat"], 3),
                    pval(t["ks_p"]),
                    pval(t["mannwhitney_p"]),
                ]
            )
    T["tests"] = table(
        "tests",
        "Сравнение распределений критериями Колмогорова — Смирнова и Манна — Уитни",
        ["Пара выборок", "Признак", "Медиана 1", "Медиана 2", "KS", "p (KS)", "p (Манн — Уитни)"],
        body,
        ["---", "---", "---:", "---:", "---:", "---:", "---:"],
    )
    V["fid.bb"], V["fid.bs"] = f(rq["fid_base_vs_base"], 2), f(rq["fid_base_vs_synthetic"], 2)
    V["fid.br"], V["fid.bb79"] = f(rq["fid_base_vs_real"], 2), f(rq["fid_base_vs_base_at_real_size"], 2)
    V["ks.ppl.p"] = pval(tests["base_vs_synthetic"]["text_perplexity"]["ks_p"])

    syn = load("sms_synthesis.json")
    rej = syn["rejected"]
    reasons = {
        "identical to parent": "совпадает с исходным",
        "number changed": "изменено число",
        "duplicate": "дубликат",
        "control token leaked": "служебный токен модели",
        "model commentary": "комментарий модели",
        "placeholder changed": "изменено обозначение контакта",
        "length out of range": "длина вне диапазона",
    }
    body = []
    for key, ru in reasons.items():
        body.append([ru, rej.get(f"llm-paraphrase: {key}", 0), rej.get(f"dictionary-edit: {key}", 0)])
    body.append(["**Принято в пул**", syn["accepted_pool"]["llm-paraphrase"], syn["accepted_pool"]["dictionary-edit"]])
    body.append(["Всего кандидатов", syn["candidates"]["llm-paraphrase"], syn["candidates"]["dictionary-edit"]])
    T["sms_filter"] = table(
        "sms_filter",
        "Отбор сгенерированных сообщений",
        ["Причина отказа", "Перефразирование", "Словарные замены"],
        [[a, n(b), n(c)] for a, b, c in body],
    )
    V["syn.llm"], V["syn.dict"] = n(syn["candidates"]["llm-paraphrase"]), n(syn["candidates"]["dictionary-edit"])
    V["syn.llm_ok"], V["syn.dict_ok"] = n(syn["accepted_pool"]["llm-paraphrase"]), n(syn["accepted_pool"]["dictionary-edit"])
    V["syn.near"] = n(syn["splits"]["fold1"]["near_duplicates_of_heldout"])
    llm = load("sms_llm_timing.json")
    V["llm.hours"] = f(llm["parents"] / llm["resumed_session_rate_msg_per_s"] / 3600, 1)
    rs = load("road_synthesis.json")
    V["road.redraws"], V["road.dropped"], V["road.gen_s"] = (
        n(rs["redraws"]),
        n(rs["dropped_boxes"]),
        f(rs["generation_wall_seconds"], 1),
    )


def eda_tokens(T, V):
    """Разведочный анализ данных."""
    # таблицы разведочного анализа
    audit = eda("sms_audit.csv")
    T["sms_audit"] = table(
        "sms_audit",
        "Очистка корпуса SMS Spam Collection",
        ["Этап", "Всего", "ham", "spam", "Доля spam"],
        [[r[0], n(r[1]), n(r[2]), n(r[3]), f(r[4], 2) + "\u00a0%"] for r in audit],
    )
    words = eda("sms_words.csv")[:8]
    T["sms_words"] = table(
        "sms_words",
        "Слова с наибольшей разницей встречаемости в классах (доля сообщений, %)",
        ["Слово", "ham", "spam"],
        [[f"`{w}`", f(a, 1), f(b, 1)] for w, a, b, _ in words],
    )
    sig = {r[0]: r[1:] for r in eda("sms_signals.csv")}
    for k, name in (("Цифры", "digits"), ("Восклицание", "excl"), ("Капс", "caps"), ("Вопрос", "q")):
        V[f"sig.{name}.ham"], V[f"sig.{name}.spam"] = f(sig[k][0], 1), f(sig[k][1], 1)
    light = eda("road_lighting.csv")
    scene = eda("road_scene.csv")
    T["road_conditions"] = table(
        "road_conditions",
        "Условия съёмки в выборке BDD100K",
        ["Признак", "Значение", "Кадров", "Разработка, %", "Тест, %", "Медиана рамок"],
        [["время суток", r[0], n(r[1]), f(r[2], 1), f(r[3], 1), f(r[4], 0)] for r in light]
        + [["сцена", r[0], n(r[1]), f(r[2], 1), f(r[3], 1), f(r[4], 0)] for r in scene[:4]],
        ["---", "---", "---:", "---:", "---:", "---:"],
    )
    cov = eda("road_coverage.csv")
    real = {r[0]: r for r in eda("road_real.csv")}
    boxes = real_boxes_per_class()
    T["road_classes"] = table(
        "road_classes",
        "Кадры с объектами каждого класса: исходная выборка и ручное дополнение",
        ["Класс", "Кадров BDD100K", "Доля, %", "Новых кадров", "Рамок на новых кадрах", "Доля после добавления, %"],
        [[r[0], n(r[1]), f(r[2], 1), real[r[0]][1], boxes[r[0]], f(real[r[0]][4], 1)] for r in cov],
    )


def tokens():
    T, V = {}, {}
    scores_tokens(T, V)
    robustness_tokens(T, V)
    variants_tokens(T, V)
    costs_tokens(T, V)
    model_choice_tokens(T, V)
    long_run_tokens(T, V)
    agreement_tokens(T, V)
    quality_tokens(T, V)
    eda_tokens(T, V)
    return T, V


# ---------------------------------------------------------------------------------------------------- text


def fill(text, T, V):
    def tab(m):
        return T[m.group(1)]

    def include(m):
        body = re.sub(r"^# .*\n", "", (ROOT / m.group(1)).read_text(encoding="utf-8"))
        return re.sub(r"^#{2,4} (.+)$", r"**\1**", body, flags=re.M).strip()

    text = re.sub(r"\{\{FILE:([\w./\-]+)\}\}", include, text)
    text = re.sub(r"\{\{TAB:([\w]+)\}\}", tab, text)
    missing = set()

    def val(m):
        if m.group(1) in ("PAGES", "FIGS", "TABS", "SRCS", "APPS"):
            return m.group(0)
        if m.group(1) not in V:
            missing.add(m.group(1))
            return "??"
        return V[m.group(1)]

    text = re.sub(r"\{\{([\w.\-]+)\}\}", val, text)
    if missing:
        print("missing tokens:", sorted(missing))
    return text


def esc(s):
    for a, b in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        s = s.replace(a, b)
    return s


def latexify(md):
    """Report conventions -> pandoc markdown with raw LaTeX pieces."""
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^Таблица: (.+?) \{#(tab:[\w]+)\}\s*$", line)
        if m:
            j = i + 1
            while j < len(lines) and not lines[j].startswith("|"):
                j += 1
            k = j
            while k < len(lines) and lines[k].startswith("|"):
                k += 1
            out += lines[j:k] + ["", f"Table: {m.group(1)} `\\label{{{m.group(2)}}}`{{=latex}}", ""]
            i = k
            continue
        m = re.match(r"^!\[(.*)\]\((.+?)\)\{#(fig:[\w]+)(?: w=([\d.]+))?\}\s*$", line)
        if m:
            w = m.group(4) or "1"
            cap = re.sub(r"\[\[TODO: (.+?)\]\]", r"\\todo{\1}", esc(m.group(1)))
            out += [
                "```{=latex}",
                "\\begin{figure}[!htbp]\\centering\\includegraphics[width=%s\\linewidth]{%s}\\caption{%s}\\label{%s}\\end{figure}"
                % (w, m.group(2), cap, m.group(3)),
                "```",
            ]
            i += 1
            continue
        out.append(line)
        i += 1
    md = "\n".join(out)
    md = re.sub(r"@((?:tab|fig|sec):[\w]+)", r"`\\ref{\1}`{=latex}", md)
    md = re.sub(r"\[\[TODO: (.+?)\]\]", lambda m: "`\\todo{" + esc(m.group(1)) + "}`{=latex}", md)
    return md.replace("\u202f", "\u00a0").replace("\u2011", "-")


# даты, идентификаторы кадров и имена авторов в печатном отчёте держим в отдельных столбцах
TABLE_WIDTHS = {
    ("Задача", "Вариант"): [12, 29, 18, 20, 21],
    ("Вариант", "mAP50–95"): [22, 12, 25, 9, 9, 12, 11],
    ("Дата", "Исполнитель"): [14, 17, 22, 13, 14, 20],
    ("Дата", "Этап"): [13, 17, 24, 23, 23],
    ("Кадр", "Тип расхождения"): [12, 16, 26, 23, 23],
    ("id", "Ситуация"): [9, 32, 10, 29, 20],
    ("Источник", "Адрес"): [17, 27, 15, 22, 19],
    ("Выборка", "Сообщений"): [23, 14, 9, 12, 14, 14, 14],
    ("№", "Вариант задания"): [7, 42, 21, 16, 14],
    ("Пример", "Исходное сообщение"): [12, 29, 30, 29],
}


def widen_tables(text):
    """Pipe-table column widths follow the dash counts of the separator line: make them follow content."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if re.fullmatch(r"\|(\s*:?-+:?\s*\|)+", line.strip()) and i > 0 and lines[i - 1].startswith("|"):
            j = i + 1
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in [lines[i - 1]] + lines[i + 1 : j]]
            seps = [c.strip() for c in line.strip().strip("|").split("|")]
            width = [min(max(max(len(r[k]) if k < len(r) else 0 for r in cells), 10), 45) for k in range(len(seps))]
            width = TABLE_WIDTHS.get(tuple(cells[0][:2]), width)
            lines[i] = (
                "|"
                + "|".join(
                    (":" if s.startswith(":") else "") + "-" * w + (":" if s.endswith(":") else "") for s, w in zip(seps, width)
                )
                + "|"
            )
    return "\n".join(lines)


def pandoc(md):
    r = subprocess.run(
        [
            "pandoc",
            "-f",
            "markdown-smart-citations+pipe_tables+raw_attribute+autolink_bare_uris+tex_math_dollars",
            "-t",
            "latex",
            "--wrap=none",
            "--top-level-division=section",
        ],
        input=widen_tables(md),
        capture_output=True,
        text=True,
        check=True,
    )
    tex = r.stdout

    def brk(m):
        return "\\texttt{" + re.sub(r"(/|\\_|\.|,|=|:|-)", r"\1\\allowbreak{}", m.group(1)) + "}"

    return re.sub(r"\\texttt\{((?:[^{}\\]|\\[^a-zA-Z])*)\}", brk, tex)


PREAMBLE_EXTRA = r"""
% ---------- added by delivery/build_latex.py ----------
\usepackage{longtable,array,calc,etoolbox,caption,newunicodechar,amsmath,xcolor}
\usepackage{xurl}
\graphicspath{{../../}}
\newcounter{none}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\IfFontExistsTF{Menlo}{\setmonofont[Scale=0.82]{Menlo}}{\setmonofont[Scale=0.82]{TeX Gyre Cursor}}
\newunicodechar{⌈}{\ensuremath{\lceil}}
\newunicodechar{⌉}{\ensuremath{\rceil}}
\newunicodechar{−}{\ensuremath{-}}
\newcommand{\todo}[1]{\textcolor{red}{[#1]}}
\captionsetup[table]{name=Таблица,labelsep=endash,justification=raggedright,singlelinecheck=false,font=normalsize}
\captionsetup[figure]{name=Рисунок,labelsep=endash,justification=centering,font=normalsize}
\AtBeginEnvironment{longtable}{\small\singlespacing}
\setlength{\emergencystretch}{3em}
\setcounter{secnumdepth}{2}
\sloppy
\urlstyle{same}
"""


def build(pages="XX"):
    T, V = tokens()
    md = fill(SRC.read_text(encoding="utf-8"), T, V)
    head, body = md.split("<!-- body -->")
    body, sources = body.split("<!-- sources -->")
    sources, apps = sources.split("<!-- appendices -->")
    n_fig = len(re.findall(r"^!\[", md, re.M))
    n_tab = len(re.findall(r"^Таблица: ", md, re.M))
    n_src = len(re.findall(r"^\d+\.\s", sources, re.M))
    n_app = len(re.findall(r"^# ПРИЛОЖЕНИЕ", apps, re.M))
    head = head.replace("{{PAGES}}", str(pages)).replace("{{FIGS}}", str(n_fig)).replace("{{TABS}}", str(n_tab))
    head = head.replace("{{SRCS}}", str(n_src)).replace("{{APPS}}", str(n_app))

    tpl = TEMPLATE.read_text(encoding="utf-8")
    top = tpl.split("% ============================================================\n% РЕФЕРАТ")[0]
    top = re.sub(
        r"\\vspace\{1cm\}\s*\\vspace\{1cm\}", lambda _: "\\vspace{1cm}\n\n\\textbf{" + TOPIC + "}\n\n\\vspace{1cm}", top, count=1
    )
    top = top.replace("\\begin{document}", PREAMBLE_EXTRA + "\n\\begin{document}", 1)
    front = pandoc(latexify(head))
    bib = [
        "\\bibitem{ref%d} %s" % (k + 1, pandoc(line).strip())
        for k, line in enumerate(re.findall(r"^\d+\.\s*(.+)$", sources, re.M))
    ]
    tex = [
        top,
        front.replace("\\section*", "\\newpage\n\\section*"),
        "\\newpage\n",
        pandoc(latexify(body)).replace("\\section{", "\\newpage\n\\section{"),
        "\\newpage\n\\addcontentsline{toc}{section}{СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ}\n"
        "\\renewcommand{\\refname}{СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ}\n\\begin{thebibliography}{99}\n"
        + "\n".join(bib)
        + "\n\\end{thebibliography}\n",
        pandoc(latexify(apps)).replace("\\section*", "\\clearpage\n\\section*"),
        "\\end{document}\n",
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "main.tex").write_text("\n".join(tex), encoding="utf-8")
    todos = re.findall(r"\\todo\{(.+?)\}", "\n".join(tex))
    (OUT / "todo.txt").write_text("".join(t + "\n" for t in todos), encoding="utf-8")
    return n_fig, n_tab, len(todos)


def find_xelatex():
    for c in [shutil.which("xelatex"), *sorted(Path.home().glob("Library/TinyTeX/bin/*/xelatex")), "/Library/TeX/texbin/xelatex"]:
        if c and Path(c).exists():
            return str(c)
    return None


def main():
    print("figures, tables, todo:", build())
    xe = find_xelatex()
    if not xe:
        print("xelatex not found: main.tex written, PDF not built")
        return
    env = {**os.environ, "PATH": str(Path(xe).parent) + ":" + os.environ["PATH"]}
    pages = "XX"
    for _ in range(3):
        r = subprocess.run(
            [xe, "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=OUT, env=env, capture_output=True, text=True
        )
        if r.returncode:
            print(r.stdout[-3000:])
            sys.exit(1)
        info = subprocess.run(["pdfinfo", str(OUT / "main.pdf")], capture_output=True, text=True).stdout
        pages = re.search(r"Pages:\s+(\d+)", info).group(1)
        build(pages)
    log = (OUT / "main.log").read_text(errors="ignore")
    undefined = re.findall(r"Reference `([^']+)' on page \d+ undefined", log)
    print(OUT / "main.pdf", pages, "pages; undefined refs:", sorted(set(undefined)) or "none")


if __name__ == "__main__":
    main()
