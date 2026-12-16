"""Values for the report: every table and inline number of delivery/report/*.md comes from results/ here.

fill_tokens() returns {TOKEN: markdown}. Inline numbers in the text are written as {{N:key}} and looked up
in numbers(); a missing key is an error at build time, so a number can never be typed into the report by hand.
"""
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODES = ["base", "real", "synthetic", "combined"]
RU_MODE = {"base": "base (без обогащения)", "real": "real (ручное)", "synthetic": "synthetic (синтетика)",
           "combined": "combined (оба)"}
CLASSES = ["car", "person", "traffic light", "traffic sign"]


def f(x, d=3):
    """Russian decimal comma, thin-space thousands."""
    if x is None or x == "":
        return "—"
    x = float(x)
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s.replace("-", "−")


def pct(x, d=1):
    return f(100 * float(x), d) + " %"


def pval(p):
    p = float(p)
    return "< 0,001" if p < 0.001 else f(p, 3)


def load(name):
    path = RES / name
    if not path.exists():
        return None
    if name.endswith(".json"):
        return json.loads(path.read_text())
    with path.open() as fh:
        # This report covers the original four modes. Later runs also include two smaller additions.
        return [row for row in csv.DictReader(fh) if "mode" not in row or row["mode"] in MODES]


def table(caption, header, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    out = [caption, "", "| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


class Numbered:
    """Tables are numbered in order of appearance; the report text before section 2.5 already has 1–4."""

    def __init__(self, first):
        self.n = first

    def __call__(self, title):
        cap = f"Таблица {self.n} — {title}"
        self.n += 1
        return cap


def agreement(T, N):
    sms, photo = load("sms_agreement.json"), load("photo_agreement.json")
    if not sms or not photo:
        return None
    N.update({"sms_kappa": f(sms["cohen_kappa"]), "sms_alpha": f(sms["krippendorff_alpha"]),
              "sms_agree": pct(sms["percent_agreement"]), "sms_items": str(sms["items"]),
              "sms_qwen_sec": f(sms["mean_qwen_seconds"], 2),
              "photo_box_f1": f(photo["box_f1_agreement_iou50"]), "photo_kappa": f(photo["presence_cohen_kappa"]),
              "photo_presence_agree": pct(photo["presence_percent_agreement"]),
              "photo_qwen_sec": f(photo["mean_qwen_seconds"], 1), "photo_frames": str(photo["frames"])})
    if "presence_krippendorff_alpha" in photo:
        N["photo_alpha"] = f(photo["presence_krippendorff_alpha"])
    c = sms["confusion"]
    out = ["## 2.5 Согласие ручной разметки с Qwen", ""]
    out.append(table(T("Согласие участников с Qwen на 200 SMS пула"), ["Показатель", "Значение"], [
        ["Процент согласия", pct(sms["percent_agreement"])],
        ["κ Коэна", f(sms["cohen_kappa"])],
        ["α Криппендорфа (номинальная)", f(sms["krippendorff_alpha"])],
        ["spam → spam / spam → ham", f'{c["spam->spam"]} / {c["spam->ham"]}'],
        ["ham → ham / ham → spam", f'{c["ham->ham"]} / {c["ham->spam"]}'],
        ["Среднее время ответа Qwen на сообщение, с", f(sms["mean_qwen_seconds"], 2)]]))
    rows = []
    for k in CLASSES:
        p = photo["per_class"][k]
        rows.append([k, p["manual_box_count"], p["qwen_box_count"], p["matched_iou50"],
                     pct(p["share_of_manual_matched"]), f(p["f1_agreement"]), f(p["mean_iou_matched"], 2)])
    out.append(table(T(f"Согласие рамок на {photo['frames']} реальных кадрах (сопоставление по IoU ≥ 0,5)"),
                     ["Класс", "Участники", "Qwen", "Совпало", "Доля рамок участников", "F1 согласия", "Средний IoU"], rows))
    pres = [["Пар «кадр × класс»", photo["presence_items"]],
            ["Согласие наличия класса на кадре", pct(photo["presence_percent_agreement"])],
            ["κ Коэна по наличию класса", f(photo["presence_cohen_kappa"])]]
    if "presence_krippendorff_alpha" in photo:
        pres.append(["α Криппендорфа по наличию класса", f(photo["presence_krippendorff_alpha"])])
    pres += [["F1 согласия рамок по всем классам", f(photo["box_f1_agreement_iou50"])],
             ["Среднее время ответа Qwen на кадр, с", f(photo["mean_qwen_seconds"], 1)]]
    out.append(table(T("Согласие по наличию классов на кадрах"), ["Показатель", "Значение"], pres))
    out.append("{{AGREEMENT_TEXT}}")
    return "\n".join(out)


def sms_synthesis(T, N):
    s = load("sms_synthesis.json")
    if not s:
        return None
    meth = sorted(s["candidates"])
    rows = [[m, s["candidates"][m], s["accepted_pool"].get(m, 0), pct(s["accepted_pool"].get(m, 0) / s["candidates"][m])]
            for m in meth]
    rows.append(["всего", sum(s["candidates"].values()), sum(s["accepted_pool"].values()),
                 pct(sum(s["accepted_pool"].values()) / sum(s["candidates"].values()))])
    N.update({"sms_llm_parents": str(s["llm_parents"]), "sms_pool": f(sum(s["accepted_pool"].values()), 0),
              "sms_candidates": f(sum(s["candidates"].values()), 0)})
    out = [table(T("Кандидаты синтетических SMS и прошедшие фильтры"), ["Метод", "Кандидатов", "Принято в пул", "Доля"], rows)]
    rej = {}
    for k, v in s["rejected"].items():
        reason = k.split(": ", 1)[1]
        rej[reason] = rej.get(reason, 0) + v
    out.append(table(T("Причины отсева кандидатов (оба метода)"), ["Причина", "Кандидатов"],
                     sorted(([k, v] for k, v in rej.items()), key=lambda r: -r[1])))
    rows = []
    for split, v in s["splits"].items():
        rows.append([split, v["eligible"], v["near_duplicates_of_heldout"], v["selected"],
                     f'{v["by_class"].get("spam", 0)} / {v["by_class"].get("ham", 0)}',
                     " / ".join(f'{v["by_method"].get(m, 0)}' for m in meth), v["parents"]])
    out.append(table(T("Синтетические SMS по разбиениям"),
                     ["Разбиение", "Допустимо", "Близки к проверке", "Выбрано", "spam / ham", " / ".join(meth), "Родителей"], rows))
    return "\n".join(out)


def road_synthesis(T, N):
    s = load("road_synthesis.json")
    rows = [[k, v["eligible"], v["selected"], v["parents"]] for k, v in s["splits"].items()]
    N.update({"road_redraws": str(s["redraws"]), "road_dropped": str(s["dropped_boxes"]),
              "road_gen_wall": f(s["generation_wall_seconds"], 1), "road_gen_cpu": f(s["generation_cpu_user_seconds"], 1)})
    return (f"Сгенерировано {f(s['generated'], 0)} производных кадров (по 2 на кадр разработки), все различны по "
            f"пикселям; повторных розыгрышей параметров — {s['redraws']}, удалено рамок объектов, ушедших за край, — "
            f"{s['dropped_boxes']}. Генерация всего пула заняла {f(s['generation_wall_seconds'], 1)} с "
            f"({f(s['generation_cpu_user_seconds'], 1)} с процессорного времени).\n\n"
            + table(T("Синтетические кадры по разбиениям"), ["Разбиение", "Допустимо", "Выбрано", "Разных родителей"], rows))


def describe_row(name, d):
    return [name, f(d["mean_a"], 1), f(d["mean_b"], 1), f(d["ks_stat"], 3), pval(d["ks_p"]), pval(d["mannwhitney_p"])]


def sms_quality(T, N):
    q = load("sms_synthetic_quality.json")
    if not q:
        return None, None
    rows = []
    for k, v in q["samples"].items():
        rows.append([k, v["n"], pct(v["spam_share"]), f(v["perplexity_gpt2"], 0), f(v["median_text_perplexity"], 0),
                     f(v["mean_chars"], 1), f(v["mean_words"], 1), f(v["type_token_ratio"]), pct(v["share_words_unseen_in_base"])])
        N[f"ppl_{k}"] = f(v["perplexity_gpt2"], 0)
        N[f"chars_{k}"] = f(v["mean_chars"], 1)
        N[f"ttr_{k}"] = f(v["type_token_ratio"])
        N[f"unseen_{k}"] = pct(v["share_words_unseen_in_base"])
    t1 = table(T("Статистики текстов: база, реальное дополнение, синтетика"),
               ["Выборка", "n", "Доля spam", "Перплексия", "Медиана по SMS", "Символов", "Слов", "TTR", "Слов вне словаря базы"], rows)
    rows = []
    for k, v in q["tests"].items():
        rows.append(describe_row(f"{k.replace('base_vs_', '')}: длина", v["chars"]))
        rows.append(describe_row(f"{k.replace('base_vs_', '')}: перплексия", v["text_perplexity"]))
    t2 = table(T("Сравнение с базой: средние, статистика KS и p-значения тестов KS и Манна — Уитни"),
               ["Выборка: признак", "База", "Выборка", "KS D", "p (KS)", "p (MW)"], rows)
    return t1, t2


def road_quality(T, N):
    q = load("road_synthetic_quality.json")
    if not q:
        return None
    for k in ("fid_base_vs_base", "fid_base_vs_synthetic", "fid_base_vs_real", "fid_base_vs_base_at_real_size"):
        N[k] = f(q[k], 1)
    rows = [["FID база — база (1 000 / 1 000)", f(q["fid_base_vs_base"], 1)],
            ["FID база — синтетика (1 000 / 1 000)", f(q["fid_base_vs_synthetic"], 1)],
            ["FID база — база (79 / 79)", f(q["fid_base_vs_base_at_real_size"], 1)],
            ["FID база — реальное дополнение (79 / 79)", f(q["fid_base_vs_real"], 1)]]
    for k in ("synthetic", "real"):
        b, o = q["brightness"][k], q["objects_per_frame"][k]
        rows.append([f"Средняя яркость: база / {k}, p (MW)", f"{f(b['mean_a'], 1)} / {f(b['mean_b'], 1)}, {pval(b['mannwhitney_p'])}"])
        rows.append([f"Объектов на кадр: база / {k}, p (MW)", f"{f(o['mean_a'], 1)} / {f(o['mean_b'], 1)}, {pval(o['mannwhitney_p'])}"])
        N[f"bright_{k}"] = f(b["mean_b"], 1); N["bright_base"] = f(b["mean_a"], 1)
        N[f"objects_{k}"] = f(o["mean_b"], 1); N["objects_base"] = f(o["mean_a"], 1)
    out = [table(T("Качество синтетических и реальных кадров относительно базы"), ["Показатель", "Значение"], rows)]
    rows = []
    for c in CLASSES:
        rows.append([c] + [f"{q['boxes_per_class'][k][c]} / {pct(q['box_area_share_median'][k][c] or 0, 2)}"
                           for k in ("base", "synthetic", "real")])
    out.append(table(T("Рамок класса и медианная доля площади кадра под рамкой"), ["Класс", "База", "Синтетика", "Реальные"], rows))
    return "\n".join(out)


def cv_tables(T, N):
    cv = load("cv_summary.csv")
    if not cv:
        return None, None
    out = []
    for task, name in (("sms", "F1 spam, SMS"), ("road", "mAP50–95, детектор")):
        rows = []
        for r in (r for r in cv if r["task"] == task):
            m = r["mode"]
            N[f"cv_{task}_{m}"] = f(r["mean"]); N[f"cv_{task}_{m}_sd"] = f(r["std"])
            row = [RU_MODE[m], f(r["mean"]), f(r["std"]), f"[{f(r['ci95_low'])}; {f(r['ci95_high'])}]"]
            if m == "base":
                row += ["—", "—", "—", "—"]
            else:
                N[f"cv_{task}_{m}_diff"] = f(r["diff_vs_base_mean"], 4 if task == "sms" else 3)
                N[f"cv_{task}_{m}_p"] = pval(r["paired_t_p"])
                N[f"cv_{task}_{m}_better"] = r["folds_better"]
                row += [f(r["diff_vs_base_mean"], 4), f"[{f(r['diff_ci95_low'], 4)}; {f(r['diff_ci95_high'], 4)}]",
                        pval(r["paired_t_p"]), f"{r['folds_better']}/5"]
            rows.append(row)
        out.append(table(T(f"Кросс-валидация, {name}"),
                         ["Режим", "Среднее", "SD", "95 % ДИ", "Δ с base", "95 % ДИ Δ", "p", "Лучше base"], rows))
    return out


def final_table(T, N):
    fin = load("final_test.csv")
    if not fin:
        return None
    rows = []
    for r in fin:
        t, m = r["task"], r["mode"]
        N[f"test_{t}_{m}"] = f(r["test"])
        N[f"test_{t}_{m}_ci"] = f"[{f(r['boot_ci95_low'])}; {f(r['boot_ci95_high'])}]"
        if m != "base":
            N[f"test_{t}_{m}_diff"] = f(r["diff_vs_base"], 4 if t == "sms" else 3)
            N[f"test_{t}_{m}_diff_ci"] = f"[{f(r['diff_ci95_low'], 4)}; {f(r['diff_ci95_high'], 4)}]"
            N[f"test_{t}_{m}_share"] = pct(r["share_boot_better"], 0)
        rows.append(["SMS, F1 spam" if t == "sms" else "Кадры, mAP50–95", RU_MODE[m], f(r["test"]),
                     f"[{f(r['boot_ci95_low'])}; {f(r['boot_ci95_high'])}]",
                     "—" if m == "base" else f(r["diff_vs_base"], 4),
                     "—" if m == "base" else f"[{f(r['diff_ci95_low'], 4)}; {f(r['diff_ci95_high'], 4)}]",
                     "—" if m == "base" else pct(r["share_boot_better"], 0)])
    return table(T("Отложенный тест: метрика, 95 % bootstrap-интервал, парная разность с base"),
                 ["Задача", "Режим", "Тест", "95 % ДИ", "Δ с base", "95 % ДИ Δ", "Доля повторов, где лучше"], rows,
                 ["---", "---", "---:", "---:", "---:", "---:", "---:"])


def road_by_class(T, N):
    rows = []
    for m in MODES:
        p = ROOT / f"runs/road/final/{m}/metrics.json"
        if not p.exists():
            return None
        c = json.loads(p.read_text())["clean"]
        rows.append([RU_MODE[m]] + [f(c["ap50_95_by_class"][k]) for k in CLASSES] + [f(c["map50"]), f(c["precision"]), f(c["recall"])])
        for k in CLASSES:
            N[f"ap_{m}_{k.replace(' ', '_')}"] = f(c["ap50_95_by_class"][k])
    return table(T("Детектор на отложенном тесте: AP50–95 по классам, mAP50, precision, recall"),
                 ["Режим"] + CLASSES + ["mAP50", "P", "R"], rows)


def robust_tables(T, N):
    rob = load("robustness.csv")
    if not rob:
        return None, None
    names = {"adjacent_letter_swap_0.05": "перестановка букв, 5 % слов", "adjacent_letter_swap_0.1": "перестановка букв, 10 % слов",
             "case_inversion_0.2": "инверсия регистра, 20 % слов", "case_inversion_0.5": "инверсия регистра, 50 % слов",
             "brightness_0.75": "яркость × 0,75", "brightness_0.50": "яркость × 0,50",
             "blur_sigma1": "размытие σ = 1", "blur_sigma2": "размытие σ = 2"}
    out = []
    for task, name in (("sms", "SMS, F1 spam"), ("road", "детектор, mAP50–95")):
        conds = list(dict.fromkeys(r["condition"] for r in rob if r["task"] == task))
        by = {(r["mode"], r["condition"]): r for r in rob if r["task"] == task}
        rows = []
        for c in conds:
            row = [names.get(c, c) + (f" ({by[('base', c)]['changed']} изм.)" if task == "sms" else "")]
            for m in MODES:
                r = by[(m, c)]
                drop = float(r["relative_drop"])
                shown = "0,0 %" if abs(drop) < 0.0005 else ("−" if drop > 0 else "+") + pct(abs(drop))
                row.append(f"{f(r['distorted'])} ({shown})")
                N[f"rob_{task}_{m}_{c}"] = pct(r["relative_drop"])
            rows.append(row)
        out.append(table(T(f"Устойчивость, {name}: метрика и относительное падение"), ["Искажение"] + MODES, rows))
    return out


def costs(T, N):
    c = load("costs.csv")
    if not c:
        return None
    rows = []
    for r in c:
        N[f"time_{r['task']}_{r['mode']}"] = f(r["mean_train_seconds"], 1)
        rows.append(["SMS" if r["task"] == "sms" else "Кадры", r["mode"], r["runs"], f(r["mean_train_seconds"], 1),
                     r["steps_per_run"].strip("[]"), f(r["mean_unique_train_examples"], 0), f(r["max_peak_rss_mb"], 0),
                     f(r["max_peak_mps_mb"], 0) if r["max_peak_mps_mb"] else "—"])
    return table(T("Затраты на обучение по режимам (среднее по 6 запускам)"),
                 ["Задача", "Режим", "Запусков", "Время, с", "Шагов", "Уникальных примеров", "Пик RSS, МиБ", "Пик MPS, МиБ"],
                 rows, ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"])


def data_costs(T, N):
    oi = json.loads((ROOT / "data/photos/openimages/manual_review.json").read_text())
    sms_s = load("sms_synthesis.json")
    llm = load("sms_llm_timing.json")
    ann_s, ann_p = load("sms_agreement.json"), load("photo_agreement.json")
    road_s = load("road_synthesis.json")
    rows = [["Реальные SMS: сбор", "сборщик, источники", "167 сообщений", "не хронометрировалось"],
            ["Разметка реальных SMS", "Оба участника", "200 сообщений", "не хронометрировалось"]]
    if ann_s:
        rows.append(["Независимая проверка SMS", "qwen3:8b", f"{ann_s['items']} сообщений",
                     f"{f(ann_s['mean_qwen_seconds'] * ann_s['items'] / 60, 1)} мин ({f(ann_s['mean_qwen_seconds'], 2)} с/шт.)"])
    rows.append(["Проверка черновиков Open Images", "Оба участника", "51 кадр",
                 f"{f(oi['review_seconds_total'] / 60, 1)} мин ({f(oi['review_seconds_total'] / 51, 1)} с/кадр)"])
    if ann_p:
        rows.append(["Независимая проверка кадров", "qwen2.5vl:7b", f"{ann_p['frames']} кадров",
                     f"{f(ann_p['mean_qwen_seconds'] * ann_p['frames'] / 60, 1)} мин ({f(ann_p['mean_qwen_seconds'], 1)} с/кадр)"])
    if llm:
        wall_per_parent = 1 / llm["resumed_session_rate_msg_per_s"]
        hours = llm["parents"] * wall_per_parent / 3600
        rows.append(["Синтетические SMS: генерация", "qwen3:8b, Ollama, 4 запроса параллельно",
                     f"{llm['parents']} родителей × 2 варианта",
                     f"около {f(hours, 1)} ч ({f(wall_per_parent, 1)} с/родитель)"])
        N["llm_hours"] = f(hours, 1)
        N["llm_sec_parent"] = f(wall_per_parent, 1)
    rows.append(["Синтетические кадры: генерация", "Pillow, CPU", f"{road_s['generated']} кадров",
                 f"{f(road_s['generation_wall_seconds'], 1)} с"])
    return table(T("Стоимость получения дополнительных данных"), ["Работа", "Кто / чем", "Объём", "Время"], rows,
                 ["---", "---", "---:", "---:"])


def long_table(T, N):
    d = load("road_long.json")
    if not d:
        return None
    rows = []
    for m in MODES:
        r = d[m]
        N[f"long_{m}"] = f(r["test"]); N[f"long_{m}_ci"] = f"[{f(r['ci'][0])}; {f(r['ci'][1])}]"
        N[f"long_{m}_map50"] = f(r["map50"])
        if m != "base":
            N[f"long_{m}_diff"] = f(r["diff"]); N[f"long_{m}_diff_ci"] = f"[{f(r['diff_ci'][0])}; {f(r['diff_ci'][1])}]"
        for k, v in r["ap_by_class"].items():
            N[f"long_ap_{m}_{k.replace(' ', '_')}"] = f(v)
        rows.append([RU_MODE[m], f(r["test"]), f"[{f(r['ci'][0])}; {f(r['ci'][1])}]", f(r["map50"]),
                     "—" if m == "base" else f(r["diff"]),
                     "—" if m == "base" else f"[{f(r['diff_ci'][0])}; {f(r['diff_ci'][1])}]"] +
                    [f(r["ap_by_class"][k]) for k in CLASSES] + [f(r["train_minutes"], 0)])
        for c, v in r["robust"].items():
            N[f"long_rob_{m}_{c}"] = pct(1 - v / r["test"])
    N["long_x_synth"] = f(d["synthetic"]["test"] / d["base"]["test"], 2)
    short = {r["mode"]: float(r["test"]) for r in load("final_test.csv") if r["task"] == "road"}
    N["short_x_synth"] = f(short["synthetic"] / short["base"], 2)
    N["long_base_minutes"] = f(sum(d[m]["train_minutes"] for m in MODES) / 4, 0)
    return table(T("Расширенный бюджет (15 эпох, вход 960 px), финальное разбиение: mAP50–95, 95 % bootstrap-интервал, "
                   "разность с base, AP50–95 по классам, время обучения"),
                 ["Режим", "mAP50–95", "95 % ДИ", "mAP50", "Δ с base", "95 % ДИ Δ"] + CLASSES + ["Мин"], rows)


def codex_table(T, N):
    d = load("codex_experiment.json")
    if not d:
        return None
    N.update(codex_generated=str(d["generated"]), codex_accepted=str(d["accepted"]), codex_kept=pct(d["boxes_kept_share"]),
             codex_cv=f(sum(d["cv_codex"]) / 5, 4), synth_cv=f(sum(d["cv_synthetic"]) / 5, 4),
             codex_diff=f(d["cv_diff_mean"], 4), codex_diff_ci=f"[{f(d['cv_diff_ci95'][0], 4)}; {f(d['cv_diff_ci95'][1], 4)}]",
             codex_p=pval(d["paired_t_p"]), codex_better=str(d["folds_better"]),
             codex_test=f(d["test_codex"], 4), synth_test=f(d["test_synthetic"], 4))
    rows = [[f"fold{i + 1}", f(a, 4), f(b, 4), f(a - b, 4)] for i, (a, b) in enumerate(zip(d["cv_codex"], d["cv_synthetic"]))]
    rows.append(["Отложенный тест", f(d["test_codex"], 4), f(d["test_synthetic"], 4), f(d["test_codex"] - d["test_synthetic"], 4)])
    return table(T("Побочный эксперимент: синтетика, часть которой заменена кадрами Codex, против обычной синтетики (mAP50–95)"),
                 ["Разбиение", "С кадрами Codex", "Обычная синтетика", "Разность"], rows)


def per_step(N):
    rows = load("metrics.csv")
    if not rows:
        return
    for task in ("sms", "road"):
        values = [float(r["train_seconds"]) / float(r["steps"]) for r in rows if r["task"] == task]
        N[f"{task}_ms_per_step"] = f(1000 * sum(values) / len(values), 0 if task == "road" else 1)
        N[f"{task}_hours_total"] = f(sum(float(r["train_seconds"]) for r in rows if r["task"] == task) / 3600,
                                     1 if task == "road" else 3)
        N[f"{task}_seconds_total"] = f(sum(float(r["train_seconds"]) for r in rows if r["task"] == task), 0)


def run_index(T, N):
    idx = load("run_index.csv")
    if not idx:
        return None
    shas = {r["protocol_sha256"] for r in idx}
    N["RUNS"] = str(len(idx))
    rows = [[r["task"], r["split"], r["mode"], f"`{r['run']}`"] for r in idx]
    return table(T("Перечень запусков серии"), ["Задача", "Разбиение", "Режим", "Каталог"], rows,
                 ["---", "---", "---", "---"]), shas


def codebook():
    text = (ROOT / "docs/annotation-codebook.md").read_text()
    text = re.sub(r"^# .*\n", "", text)
    return re.sub(r"^## ", "**", re.sub(r"^(## .+)$", r"\1**", text, flags=re.M), flags=re.M)


def ai_protocol():
    text = (ROOT / "delivery/ai-protocol.md").read_text()
    text = re.sub(r"^# .*\n", "", text)
    return re.sub(r"^## (.+)$", r"**\1**", text, flags=re.M)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


def provenance(T, N):
    a = load("audit.json")["sms"]
    rows = [[k, v.get("ham", 0), v.get("spam", 0)] for k, v in a["final_by_source"].items()]
    N["prov_disagree"] = str(a["disagreements"])
    return (f"Метка источника (ham для NUS, spam для SmishTank и Mendeley) разошлась с меткой участников "
            f"в {a['disagreements']} из {a['manual_annotations']} случаев; такие сообщения разобраны по codebook и оставлены "
            f"с меткой участников (`results/annotation_audit.csv`).\n\n"
            + table(T("Итоговые метки пула SMS по источникам"), ["Источник", "ham", "spam"], rows))


def synth_review(T, N):
    path = RES / "sms_synthetic_review.csv"
    rows = list(csv.DictReader(path.open()))
    verdicts = {"ok": "смысл и класс сохранены", "minor": "мелкие искажения, класс сохранён",
                "meaning-changed": "смысл заметно изменён, класс сохранён"}
    out = []
    for key, label in verdicts.items():
        n = {c: sum(r["verdict"] == key and r["label"] == c for r in rows) for c in ("spam", "ham")}
        N[f"review_{key.replace(chr(45), chr(95))}"] = str(n["spam"] + n["ham"])
        out.append([label, n["spam"], n["ham"], n["spam"] + n["ham"]])
    if sum(r[3] for r in out) != len(rows) or any(r["label_preserved"] != "yes" for r in rows):
        raise ValueError("review file has unexpected verdicts")
    N["review_n"] = str(len(rows))
    examples = [r for r in rows if r["id"] in {"syn-b54ed31ea11296234f74", "syn-7360514543169e0766df"}]
    if len(examples) != 2:
        raise ValueError("Missing SMS review examples")
    title = T(f"Оценка {len(rows)} пар исходных и сгенерированных SMS (финальное разбиение)")
    ex = table(T("Сохранение и изменение смысла при перефразировании SMS"), ["Класс", "Исходное", "Производное"],
               [[r["label"], r["parent"].strip().replace("<", "&lt;").replace("|", "/"),
                 r["synthetic"].strip().replace("<", "&lt;").replace("|", "/")] for r in examples], ["---", "---", "---"])
    return (table(title,
                  ["Вердикт", "spam", "ham", "Всего"], out) + "\n" + ex + "\n{{SYNTH_REVIEW_TEXT}}")


def repeat_check(N):
    a = ROOT / "runs/road/fold1-base-contaminated-timing/metrics.json"
    b = ROOT / "runs/road/fold1/base/metrics.json"
    if a.exists() and b.exists():
        a, b = json.loads(a.read_text()), json.loads(b.read_text())
        if a["clean"] != {**b["clean"], "eval_seconds": a["clean"]["eval_seconds"]}:
            raise ValueError("repeated detector run differs: update section 7.4")
        N.update(repeat_map=f(b["clean"]["map50_95"], 4), repeat_t1=f(a["train_seconds"], 1),
                 repeat_t2=f(b["train_seconds"], 1))
    r = load("sms_repeat.json")
    if r:
        N["sms_repeat"] = r["text"]


def fill_tokens(draft=False):
    tok, N = {}, {}
    repeat_check(N)
    T = Numbered(5)
    a = agreement(T, N)
    if a:
        tok["AGREEMENT"] = a
    s = sms_synthesis(T, N)
    if s:
        tok["SMS_SYNTHESIS_TABLE"] = s
    tok["ROAD_SYNTHESIS_TABLE"] = road_synthesis(T, N)
    tok["SMS_PROVENANCE"] = provenance(T, N)
    q1, q2 = sms_quality(T, N)
    if q1:
        tok["SMS_QUALITY_TABLE"], tok["SMS_QUALITY_TESTS"] = q1, q2
    rq = road_quality(T, N)
    if rq:
        tok["ROAD_QUALITY_TABLE"] = rq
    tok["SYNTH_REVIEW"] = synth_review(T, N)
    cv = cv_tables(T, N)
    if cv[0]:
        tok["CV_TABLE_SMS"], tok["CV_TABLE_ROAD"] = cv
    ft = final_table(T, N)
    if ft:
        bc = road_by_class(T, N)
        tok["FINAL_TABLE"] = ft + ("\n" + bc if bc else "")
    rb = robust_tables(T, N)
    if rb[0]:
        tok["ROBUST_TABLE_SMS"], tok["ROBUST_TABLE_ROAD"] = rb
    lt, ct = long_table(T, N), codex_table(T, N)
    if lt:
        tok["LONG_TABLE"], tok["CODEX_TABLE"] = lt, ct
    c = costs(T, N)
    if c:
        tok["COSTS_TABLE"] = c
    tok["DATA_COST_TABLE"] = data_costs(T, N)
    per_step(N)
    ri = run_index(T, N)
    if ri:
        tok["RUN_INDEX_TABLE"], shas = ri
        if len(shas) != 1:
            raise ValueError(f"runs used different protocol versions: {shas}")
    tok["CODEBOOK"] = codebook()
    tok["AI_PROTOCOL"] = ai_protocol()
    tok["PROTOCOL_SHA"] = next(iter(shas)) if ri else sha(ROOT / "configs/protocol.yaml")
    for name in ("sms", "road"):
        h = sha(ROOT / f"delivery/{name}.zip")
        if h:
            tok[f"{name.upper()}_ZIP_SHA"] = h
    for path in sorted((ROOT / "delivery/report/text").glob("*.md")):
        tok[path.stem] = path.read_text(encoding="utf-8")
    tok.update(N)  # RUNS etc. are also usable as plain tokens
    tok["_N"] = N
    return tok
