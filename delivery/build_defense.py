"""Собирает delivery/defense.html из delivery/defense_template.html.

{{img:путь}} — рисунок встраивается в файл (base64), чтобы HTML открывался без папки results.
{{averaging}} — таблицы эксперимента с усреднённой разметкой из results/label_averaging*.json.
{{built}} — дата сборки.
Запуск: .venv/bin/python delivery/build_defense.py
"""

import base64
import datetime
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "delivery/defense_template.html"
OUT = ROOT / "delivery/defense.html"
LABEL = {"real": "2 Ручное", "combined_small": "4 Совместное, объём ручного", "combined": "6 Полный набор"}
CLASS = {"car": "car", "person": "person", "traffic light": "traffic light", "traffic sign": "traffic sign"}


def num(x, digits=4, sign=False):
    text = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return text.replace(".", ",").replace("-", "−")


def image(match):
    path = ROOT / match.group(1)
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def averaging():
    labels = json.loads((ROOT / "results/label_averaging.json").read_text())
    summary_path = ROOT / "results/label_averaging_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    sms, road = labels["sms"], labels["road"]
    out = ["<h3>3.1 Что изменилось в разметке</h3>"]
    ids = ", ".join(d["id"] for d in sms["disputed"])
    out.append(
        f"<p><b>SMS.</b> Из {sms['messages']} принятых сообщений Qwen не согласился с участниками в "
        f"{len(sms['disputed'])} ({ids}): все они размечены участниками как ham, а Qwen отнёс их к spam. "
        f"Они получили метку 0,5, у остальных метки не изменились ({sms['messages'] - len(sms['disputed'])}).</p>"
    )
    out.append(
        "<table><tr><th>Класс</th><th class='n'>Рамок участников</th><th class='n'>Рамок Qwen</th>"
        "<th class='n'>Усреднено (пара)</th><th class='n'>Только участники (оставлены)</th>"
        "<th class='n'>Только Qwen (отброшены)</th><th class='n'>Средний IoU пары</th>"
        "<th class='n'>Сдвиг координаты, px</th></tr>"
    )
    for k, v in road["per_class"].items():
        out.append(
            f"<tr><td>{CLASS[k]}</td><td class='n'>{v['manual']}</td><td class='n'>{v['qwen']}</td>"
            f"<td class='n'>{v['averaged']}</td><td class='n'>{v['manual_only']}</td>"
            f"<td class='n'>{v['qwen_only_dropped']}</td><td class='n'>{num(v['mean_iou_averaged'], 2)}</td>"
            f"<td class='n'>{num(v['mean_coordinate_shift_px'], 1)}</td></tr>"
        )
    t = road["total"]
    out.append(
        f"<tr><td><b>Всего</b></td><td class='n'>{t['manual']}</td><td class='n'>{t['qwen']}</td>"
        f"<td class='n'>{t['averaged']}</td><td class='n'>{t['manual_only']}</td>"
        f"<td class='n'>{t['qwen_only_dropped']}</td><td></td>"
        f"<td class='n'>{num(t['mean_coordinate_shift_px'], 1)}</td></tr></table>"
    )
    out.append(
        f"<p><b>Кадры.</b> На {road['frames']} кадрах усреднено рамок: {t['averaged']} из {t['manual']}. "
        f"Сопоставленные рамки и так почти совпадали, поэтому координаты сместились в среднем на "
        f"{num(t['mean_coordinate_shift_px'], 1)} px. Основное различие двух разметок — в составе рамок: "
        f"только у участников рамок {t['manual_only']}, только у Qwen — {t['qwen_only_dropped']}.</p>"
    )
    if not summary:
        out.append("<p class='warn'>Результаты обучения ещё не посчитаны: запустите coursework/training/compare_averaged.py.</p>")
        return "\n".join(out)

    out.append("<h3>3.2 Обучение на усреднённой разметке: SMS</h3>")
    out.append(
        "<p>Спорные сообщения входят в выборку дважды, поэтому выборка удлиняется на 3 строки и меняется порядок "
        "перемешивания. Чтобы отделить эффект меток от эффекта порядка, сделан <b>контроль</b>: те же 170 строк "
        "и те же веса, но у обеих копий ручная метка. Чистый эффект усреднения — это разница «усреднённая − контроль».</p>"
    )
    out.append(
        "<table><tr><th>Вариант</th><th class='n'>F1 по фолдам: ручная</th><th class='n'>контроль</th>"
        "<th class='n'>усреднённая</th><th class='n'>Усредн. − ручная (p)</th><th class='n'>Усредн. − контроль (p)</th>"
        "<th class='n'>F1 на тесте: ручная / усредн.</th></tr>"
    )
    for mode, v in summary["sms"].items():
        a, c = v["averaged_vs_manual"], v["averaged_vs_control"]
        out.append(
            f"<tr><td>{LABEL[mode]}</td><td class='n'>{num(a['mean_a'])}</td><td class='n'>{num(c['mean_a'])}</td>"
            f"<td class='n'>{num(a['mean_b'])}</td><td class='n'>{num(a['diff'], sign=True)} ({num(a['p'], 3)})</td>"
            f"<td class='n'>{num(c['diff'], sign=True)} ({num(c['p'], 3)})</td>"
            f"<td class='n'>{num(v['test_f1']['manual'])} / {num(v['test_f1']['averaged'])}</td></tr>"
        )
    out.append("</table>")
    real = summary["sms"]["real"]
    out.append(
        f"<p>Для варианта 2 разница с исходной ручной разметкой выглядит значимой: "
        f"{num(real['averaged_vs_manual']['diff'], sign=True)}, p = {num(real['averaged_vs_manual']['p'], 3)}. "
        f"Но относительно контроля остаётся {num(real['averaged_vs_control']['diff'], sign=True)} "
        f"(p = {num(real['averaged_vs_control']['p'], 3)}). Разности по фолдам: "
        f"{', '.join(num(x, sign=True) for x in real['averaged_vs_control']['per_fold'])}. "
        f"По величине это одно сообщение в двух фолдах. Значит, половина видимого эффекта — "
        f"смена порядка батчей, а не метки. При 3 спорных сообщениях из 167 усреднение на SMS ничего не меняет.</p>"
    )

    out.append("<h3>3.3 Обучение на усреднённой разметке: детектор, вариант 2</h3>")
    r = summary["road"].get("real")
    if not r:
        out.append("<p class='warn'>Запуски детектора ещё не завершены.</p>")
        return "\n".join(out)
    d = r["averaged_vs_manual"]
    out.append(
        "<p>Порядок кадров у обеих разметок одинаковый: он зависит только от числа кадров. "
        "Поэтому контроль здесь не нужен, отличаются только файлы рамок ручных кадров.</p>"
    )
    out.append(
        "<table><tr><th>Разметка ручных кадров</th>"
        + "".join(f"<th class='n'>{f}</th>" for f in r["folds"])
        + "<th class='n'>Среднее</th></tr>"
    )
    out.append(
        "<tr><td>Ручная (mAP50-95)</td>"
        + "".join(f"<td class='n'>{num(x)}</td>" for x in r["manual"])
        + f"<td class='n'>{num(d['mean_a'])}</td></tr>"
    )
    out.append(
        "<tr><td>Усреднённая</td>"
        + "".join(f"<td class='n'>{num(x)}</td>" for x in r["averaged"])
        + f"<td class='n'>{num(d['mean_b'])}</td></tr>"
    )
    out.append(
        "<tr><td>Разность</td>"
        + "".join(f"<td class='n'>{num(x, sign=True)}</td>" for x in d["per_fold"])
        + f"<td class='n'>{num(d['diff'], sign=True)}"
        + (f" (p = {num(d['p'], 3)})" if d["p"] is not None else "")
        + "</td></tr></table>"
    )
    if "test" in r:
        names = {
            "clean": "чистый тест",
            "brightness_0.75": "яркость ×0,75",
            "brightness_0.50": "яркость ×0,5",
            "blur_sigma1": "размытие σ=1",
            "blur_sigma2": "размытие σ=2",
        }
        out.append("<table><tr><th>Тест, mAP50-95</th>" + "".join(f"<th class='n'>{v}</th>" for v in names.values()) + "</tr>")
        for k, label in (("manual", "Ручная"), ("averaged", "Усреднённая")):
            out.append(f"<tr><td>{label}</td>" + "".join(f"<td class='n'>{num(r['test'][k][c])}</td>" for c in names) + "</tr>")
        out.append("</table>")
    out.append(f"<p>{verdict(d)}</p>")
    return "\n".join(out)


def verdict(d):
    if d["p"] is None:
        return (
            f"Посчитан только первый фолд: разница {num(d['diff'], sign=True)} mAP50-95. Разброс этого варианта между "
            f"фолдами на ручной разметке — 0,0026 (стандартное отклонение по 5 фолдам), так что разница в пределах шума. "
            f"Ожидаемо: изменились только 79 кадров из 2 479, а координаты рамок сдвинулись в среднем на полтора пикселя. "
            f"Фолды 2–5 и финальный тест не запускались (около 40 минут: <code>train_road.py --mode real --labels averaged</code>)."
        )
    significant = d["p"] < 0.05
    direction = "выше" if d["diff"] > 0 else "ниже"
    if significant:
        return (
            f"Средний mAP50-95 по фолдам с усреднённой разметкой {direction} на {num(abs(d['diff']))}, p = {num(d['p'], 3)}. "
            f"Изменились 79 кадров из 2 479, поэтому эффект нужно оценивать вместе с разбросом между фолдами."
        )
    return (
        f"Разница {num(d['diff'], sign=True)} при p = {num(d['p'], 3)} в пределах шума. Ожидаемо: изменились только 79 кадров "
        f"из 2 479, а координаты рамок сдвинулись в среднем на полтора пикселя."
    )


def main():
    html = TEMPLATE.read_text(encoding="utf-8")
    html = re.sub(r"\{\{img:([^}]+)\}\}", image, html)
    html = html.replace("{{averaging}}", averaging())
    html = html.replace("{{built}}", datetime.date.today().strftime("%d.%m.%Y"))
    if "{{" in html:
        raise ValueError("в шаблоне остались незаполненные поля: " + ", ".join(set(re.findall(r"\{\{[^}]*\}\}", html))))
    OUT.write_text(html, encoding="utf-8")
    print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
