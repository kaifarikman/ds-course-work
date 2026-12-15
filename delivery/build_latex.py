"""Assemble delivery/latex/main.tex (and main.pdf, if XeLaTeX is available) in the structure of delivery/latex/template.tex.

The prose, tables and numbers are the same as in delivery/build_report.py: markdown chapters from delivery/report/ are
filled from results/ by fill_tokens(), cut into sections, and placed into the slots of the template. Text that exists
only for the template (terms, EDA, theory of metrics, appendices) is defined below.
"""
import csv
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "delivery"))
from report_tokens import fill_tokens  # noqa: E402
from build_report import widen_tables  # noqa: E402

SRC = ROOT / "delivery/report"
OUT = ROOT / "delivery/latex"
TEMPLATE = OUT / "template.tex"
REPO_URL = "https://github.com/kaifarikman/ds-course-work"
TOPIC = ("СРАВНИТЕЛЬНЫЙ АНАЛИЗ ВЛИЯНИЯ РУЧНОГО И ИСКУССТВЕННОГО ОБОГАЩЕНИЯ ДАННЫХ НА КАЧЕСТВО "
         "И УСТОЙЧИВОСТЬ ОБУЧЕНИЯ МОДЕЛЕЙ МАШИННОГО ОБУЧЕНИЯ")

# ----------------------------------------------------------------------------------------------------------------
# text that exists only in the template structure (old table / figure numbers continue the old numbering: 14+)
# ----------------------------------------------------------------------------------------------------------------
TERMS = """**Ручное обогащение** — добавление в обучающие данные новых реальных примеров, найденных, проверенных и размеченных людьми (или по правилам codebook).

**Искусственное (синтетическое) обогащение** — добавление производных примеров, порождённых из уже имеющихся (преобразования, перефразирование языковой моделью).

**Codebook** — письменная инструкция разметки: определения классов, примеры, правила разрешения спорных случаев.

**Аннотатор** — исполнитель, присваивающий метки или рамки примерам по codebook.

**Фолд** — одна из частей данных при k-кратной кросс-валидации; здесь k = 5, фолды групповые: близкие копии одного примера не попадают в разные части.

**Режим обучения** — вариант обучающего набора: `base`, `real`, `synthetic`, `combined`.

**Отложенный тест** — выборка, не участвующая ни в обучении, ни в выборе параметров; оценивается один раз."""

ABBR = """ИИ — искусственный интеллект; LLM (ЛЛМ) — большая языковая модель; EDA — разведочный анализ данных (exploratory data analysis); FID — расстояние Фреше между признаками Inception (Fréchet Inception Distance); IoU — отношение площади пересечения рамок к площади объединения; mAP50–95 — средняя по классам и порогам IoU 0,5–0,95 точность детектора; F1 — гармоническое среднее точности и полноты; TF-IDF — взвешивание слов по частоте и обратной частоте в документах; SGD — стохастический градиентный спуск; YOLO — семейство одностадийных детекторов; t-SNE — стохастическое вложение соседей с t-распределением; KS — критерий Колмогорова — Смирнова; CV — кросс-валидация; ДИ — доверительный интервал."""

INTRO_EXTRA = """**Цель работы** — сравнить, как ручное (реальные новые примеры) и искусственное (синтетические производные примеры) обогащение обучающих данных меняет качество, устойчивость к искажениям и вычислительные затраты моделей машинного обучения.

**Объект исследования** — два набора данных: англоязычные SMS с метками «спам / не спам» и дорожные кадры BDD100K с рамками четырёх классов. **Предмет исследования** — влияние состава обучающих данных (без обогащения, с ручным, с синтетическим, с совместным обогащением) на качество и устойчивость моделей.

**Методы исследования:** пятикратная групповая кросс-валидация и отложенный тест, парный bootstrap, оценка согласия аннотаторов (процент согласия, κ Коэна, α Криппендорфа), оценка синтетики (перплексия, FID, критерии Колмогорова — Смирнова и Манна — Уитни, t-SNE), контролируемые искажения тестовых данных, измерение времени и памяти.

**Структура отчёта.** В разделе§1 описаны наборы данных и разведочный анализ, в разделе§2 — ручной сбор, в разделе§3 — разметка и её качество, в разделе§4 — генерация и оценка синтетики, в разделе§5 — модели и протокол обучения, в разделе§6 — сравнение режимов, в разделе§7 — ограничения и рекомендации. В приложениях приведены codebook, журнал работ, скриншоты инструментов разметки, сведения о репозитории и протокол использования ИИ."""

CONCEPTS = """Обогащение данных — это расширение обучающей выборки без смены задачи и модели. **Ручное** обогащение добавляет новые реальные примеры: каждый нужно найти, проверить лицензию и разметить, зато он приносит новую информацию о распределении (другие формулировки, условия съёмки, источники). **Искусственное** обогащение порождает производные примеры из имеющихся: оно дёшево и масштабируется до любого объёма, но производные примеры наследуют смещения исходных и могут вносить артефакты. **Совместное** обогащение объединяет оба подхода.

Для изображений в литературе описаны геометрические и цветовые преобразования, CutMix, MixUp, RandAugment, AutoAugment и генеративные модели [15]; для текста — синонимическая замена, обратный перевод, вставка, удаление и замена слов, генерация языковыми моделями [16]. Обзор и выбор методов для этой работы приведены в разделе§4."""

JUSTIFY = """Набор SMS Spam Collection (5 572 сообщения, метки spam / ham, лицензия CC BY 4.0) удовлетворяет требованию к текстовому датасету: не менее 1 000 записей, чёткие метки, открытая лицензия. Набор BDD100K содержит кадры с рамками объектов: задача — детекция четырёх классов, а не только классификация изображений; выбрано 3 500 кадров, что выше порога в 3 000 экземпляров. Лицензия BDD100K допускает некоммерческое исследовательское использование, поэтому в архив сдачи входят только идентификаторы кадров и процедура получения.

Для обоих наборов взят небольшой фрагмент, а не весь корпус: на очень большом наборе эффект обогащения был бы незаметен."""

COLLECT_VOLUME = """Требование — от 50 до 100 новых экземпляров на каждый класс. Для текста собрано 167 SMS: 100 `ham` и 67 `spam`. Для кадров единица квоты — разный принятый кадр, содержащий класс; итог по классам приведён в таблице 4: от 50 до 66 кадров на каждый из четырёх классов, всего 79 кадров (25 собственных и 54 из Open Images)."""

METRICS_AGREEMENT = r"""Согласие двух аннотаторов измеряется четырьмя способами, из которых подходят первые три: метки категориальные, непрерывных оценок нет, поэтому коэффициент внутриклассовой корреляции (ICC) не применялся.

**Процент согласия** — доля экземпляров, получивших одинаковую метку: $P_o = \frac{1}{N}\sum_i [a_i = b_i]$.

**κ Коэна** учитывает случайное совпадение: $\kappa = \frac{P_o - P_e}{1 - P_e}$, где $P_e$ — ожидаемая доля совпадений при независимом выборе меток с наблюдаемыми частотами. Значения 0,61–0,80 считают хорошим согласием, выше 0,80 — почти полным.

**α Криппендорфа** работает с любым числом аннотаторов и пропусками: $\alpha = 1 - D_o / D_e$, где $D_o$ — наблюдаемое, $D_e$ — ожидаемое несовпадение; для двух аннотаторов и номинальной шкалы близка к κ.

Для рамок на кадрах рамки двух аннотаторов сопоставляются по IoU ≥ 0,5, по сопоставленным рассчитывается F1 согласия; отдельно считается согласие по наличию класса на кадре."""

TIME_NOTE = """Время разметки фиксировалось по аннотатору и этапу; затраты на получение данных, включая генерацию, приведены в таблице 28. Пробелы хронометража описаны в разделе 8.2."""

SYNTH_OVERVIEW = """**Изображения.** Геометрические преобразования (поворот, отражение, масштаб, сдвиг), цветовые (яркость, контраст, насыщенность), смешивание изображений (MixUp, CutMix), политики RandAugment и AutoAugment, генеративные модели (GAN, VAE). Для детекции преобразование должно точно пересчитывать рамки; смешивание сцен и генеративные модели требуют дополнительной разметки.

**Текст.** Синонимическая замена, обратный перевод, вставка, удаление и замена слов, генерация и перефразирование языковыми моделями. Для коротких разговорных SMS обратный перевод разрушает сокращения и смысл, а языковая модель сохраняет намерение сообщения.

**Табличные данные** (в работе не использовались): SMOTE, ADASYN, вариационные автоэнкодеры, шумовые преобразования."""

SYNTH_WHY = """Для кадров выбраны горизонтальное отражение, масштаб, сдвиг, яркость и контраст: рамки пересчитываются точно, метка не меняется, генерация занимает секунды. Повороты отвергнуты (рамка повёрнутого объекта становится неплотной), MixUp и CutMix смешивают сцены, генеративные модели требуют разметки сгенерированных кадров и вычислительного бюджета.

Для SMS по результатам двух пилотов выбраны перефразирование моделью qwen3:8b (основной объём и лексическое разнообразие) и словарные замены эквивалентных слов (надёжная часть, близкая к оригиналу); обратный перевод отвергнут (из 40 проверенных пар принято 10), а модель llama3.2:3b искажала сообщения. Подробности и числа приведены в подразделе «Реализация генерации»."""

METRICS_SYNTH = r"""**Перплексия** текста по языковой модели — $\mathrm{PPL} = \exp\!\big(-\frac{1}{n}\sum_i \log p(w_i \mid w_{<i})\big)$: чем она ниже, тем «типичнее» текст для модели. Для SMS со сленгом абсолютное значение высокое, поэтому сравнивается сдвиг относительно базы. Использована малая модель GPT-2 [11].

**FID** — расстояние Фреше между гауссовыми приближениями признаков InceptionV3 двух наборов изображений: $\mathrm{FID} = \lVert \mu_1-\mu_2\rVert^2 + \mathrm{Tr}\big(\Sigma_1+\Sigma_2-2(\Sigma_1\Sigma_2)^{1/2}\big)$ [10]. Значение зависит от размера выборки, поэтому за точку отсчёта берётся расстояние между двумя непересекающимися выборками базы.

**Критерий Колмогорова — Смирнова** сравнивает распределения двух выборок по максимальной разности эмпирических функций распределения, **критерий Манна — Уитни** — по рангам значений (сдвиг распределений). Применены к длине сообщения, перплексии, яркости кадра и числу объектов.

**t-SNE** [20] отображает признаки в плоскость, сохраняя соседство точек; используется для визуального сравнения базы, реального дополнения и синтетики. Метод UMAP не применялся."""

VARIANTS_NOTE = """Задание перечисляет шесть вариантов обучающего набора. Соответствие им режимов, выполненных в работе, показано в таблице 30. Варианты 3 и 6 в основной серии не запускались; результаты по ним в отчёте не приводятся."""

VARIANTS_TABLE = """Таблица 30 — Соответствие вариантов задания режимам обучения

| № | Вариант по заданию | Режим в работе | Состояние |
|---|---|---|---|
| 1 | без обогащения | `base` | выполнен |
| 2 | с ручным обогащением | `real` | выполнен |
| 3 | с синтетикой в объёме ручных данных (167 SMS, 79 кадров) | — | не запускался |
| 4 | с совместным обогащением | `combined` (ручное + полная синтетика) | выполнен |
| 5 | с синтетикой в полном объёме | `synthetic` | выполнен |
| 6 | «полный набор» | — | не запускался |
"""

HYPER_TABLE = """Таблица 31 — Единые гиперпараметры обучения

| Параметр | SMS | Детектор |
|---|---|---|
| Модель | TF-IDF (слова 1–2, символы 3–5) + SGDClassifier (log_loss) | YOLO11n, веса COCO |
| Оптимизатор | SGD, alpha = 1e-4 | AdamW, lr0 = 0,001, линейный спад, без прогрева |
| Размер пакета | 128 | 8 |
| Бюджет обучения | 3 прохода по самому большому режиму | 3 эпохи, длина эпохи равна размеру режима `combined` |
| Вход | — | 640 px |
| Онлайн-аугментации | — | отключены (mosaic, mixup, отражения, HSV, масштаб) |
| Порог классификации | 0,5 | — |
| Random seed | 42 | 42 |
| Основная метрика | F1 класса spam | mAP50–95 |
"""

SCREENSHOTS = [
    ("01-projects", "Label Studio: проекты разметки (SMS, собственные фото, Open Images)"),
    ("02-sms-config", "Label Studio: настройка интерфейса разметки SMS (классы spam и ham)"),
    ("03-sms-list", "Label Studio: список заданий проекта SMS"),
    ("04-sms-spam", "Label Studio: размеченное SMS класса spam"),
    ("05-sms-ham", "Label Studio: размеченное SMS класса ham"),
    ("06-photos-list", "Label Studio: список заданий проекта собственных фото"),
    ("07-own-1", "Label Studio: рамки четырёх классов на собственном кадре (1)"),
    ("07-own-2", "Label Studio: рамки четырёх классов на собственном кадре (2)"),
    ("07-own-3", "Label Studio: рамки четырёх классов на собственном кадре (3)"),
    ("08-openimages-1", "Label Studio: рамки на кадре Open Images (1)"),
    ("08-openimages-2", "Label Studio: рамки на кадре Open Images (2)"),
]


def eda_text():
    import pandas as pd
    sms = pd.read_csv(ROOT / "manifests/sms/base.csv")
    ln = sms["text"].str.len()
    n, spam = len(sms), int((sms.label == "spam").sum())
    med = {k: int(ln[sms.label == k].median()) for k in ("ham", "spam")}
    bdd = pd.read_csv(ROOT / "manifests/road/base.csv")
    light = bdd["lighting"].fillna("undefined").value_counts(normalize=True)
    scene = bdd["scene"].fillna("undefined").value_counts(normalize=True)
    f1 = lambda x: f"{x * 100:.1f}".replace(".", ",")
    nb = lambda x: f"{x:,}".replace(",", "\u00a0")
    return (
        f"**Текст.** После маскирования контактов и удаления точных повторов остаётся {nb(n)} уникальных сообщений "
        f"(`ham` — {nb(n - spam)}, `spam` — {nb(spam)}; доля спама {f1(spam / n)} %), пропусков в тексте и метках нет, "
        f"конфликтов меток у одинаковых текстов нет (таблица 1). Классы несбалансированы, поэтому основная метрика — F1 класса spam, "
        f"а не accuracy: постоянный ответ `ham` даёт около {(n - spam) / n * 100:.0f} %. Спам заметно длиннее обычных сообщений "
        f"(медиана {med['spam']} против {med['ham']} символов, рисунок 14); близкие шаблоны рассылок объединены в группы, "
        f"чтобы копии не попадали в обучение и проверку одновременно.\n\n"
        f"**Изображения.** В выборке 3 500 кадров: покадровые рамки четырёх классов, из них кадров с классом `car` — 3 468, "
        f"`traffic sign` — 2 888, `traffic light` — 1 959, `person` — 1 120 (таблица 2, рисунок 15). Выборка неоднородна по условиям: "
        f"дневных кадров {f1(light.get('daytime', 0))} %, ночных {f1(light.get('night', 0))} %; наиболее частые сцены — "
        + ", ".join(f"{k} ({f1(v)} %)" for k, v in scene.head(3).items())
        + ". Рамок на кадр в среднем "
        f"{bdd['boxes'].mean():.1f}".replace(".", ",") + ", распределение смещено вправо: большая часть объектов — мелкие. "
        "Именно поэтому светофоры и пешеходы труднее для детектора при входе 640 px.\n\n"
        "Сравнение распределений до и после обогащения (длины, перплексия, яркость, число объектов, t-SNE) приведено в разделе§4.\n\n"
        "![Рисунок 14 — Разведочный анализ SMS: баланс классов и распределение длины сообщения](results/figures/eda_sms.png){width=100%}\n\n"
        "![Рисунок 15 — Разведочный анализ BDD100K: классы, сцены, время суток, число рамок на кадр](results/figures/eda_road.png){width=100%}"
    )


# ----------------------------------------------------------------------------------------------------------------
# slots of the template: (title, [keys of markdown sections | ("md", text)])
# ----------------------------------------------------------------------------------------------------------------
def slots(eda):
    M = lambda t: ("md", t)
    return [
        ("Выбор и подготовка исходных датасетов (EDA)", [
            ("Понятийный аппарат: ручное и искусственное обогащение данных", [M(CONCEPTS)]),
            ("Описание табличного/текстового датасета", ["1.1"]),
            ("Описание датасета изображений/аудио/видео/3D", ["1.2"]),
            ("Разведочный анализ данных (EDA)", [M(eda)]),
            ("Обоснование выбора датасетов", [M(JUSTIFY)]),
        ]),
        ("Сбор дополнительных данных вручную", [
            ("Источники данных: URL, дата обращения, лицензия", ["2.1"]),
            ("Процедура сбора и фиксации источников", ["2.2"]),
            ("Объём собранных данных по классам", [M(COLLECT_VOLUME)]),
        ]),
        ("Разметка собранных данных", [
            ("Разработка схемы разметки (codebook)", ["2.3"]),
            ("Инструменты разметки и организация работы аннотаторов", ["2.4"]),
            ("Метрики качества разметки", [M(METRICS_AGREEMENT)]),
            ("Оценка согласованности аннотаторов", ["2.5", "5.1"]),
            ("Фиксация времени, затраченного на разметку", [M(TIME_NOTE), "7.2"]),
        ]),
        ("Генерация синтетических данных", [
            ("Обзор методов синтеза данных", [M(SYNTH_OVERVIEW)]),
            ("Обоснование выбора методов аугментации", [M(SYNTH_WHY)]),
            ("Реализация генерации", ["3.1", "3.2", "3.3"]),
            ("Метрики качества синтетических данных", [M(METRICS_SYNTH)]),
            ("Оценка качества синтетических данных", ["5.2", "5.3", "5.4"]),
        ]),
        ("Обучение моделей машинного обучения", [
            ("Архитектура / алгоритм модели", ["1.3"]),
            ("Единые гиперпараметры и фиксация random seed", ["4.2", M(HYPER_TABLE)]),
            ("Эксперименты на разных вариантах датасетов ", ["4.1", M(VARIANTS_NOTE), M(VARIANTS_TABLE)]),
            ("Протокол обучения и валидации", ["4.3", "4.4"]),
        ]),
        ("Сравнительный анализ качества и устойчивости обучения", [
            ("Метрики качества на каждом варианте датасета", ["6.2", "6.5", "6.6"]),
            ("Метрики устойчивости и разброс по фолдам", ["6.1"]),
            ("Кривые обучения", ["6.3"]),
            ("Тест на устойчивость к шуму и искажениям", ["6.4"]),
            ("Анализ вычислительных затрат", ["7.1", "7.3"]),
        ]),
        ("Обсуждение ограничений и рекомендации", [
            ("Возможные источники смещения и ограничения обобщения", ["8.2"]),
            ("Рекомендации по практическому применению", ["8.1", "8.3"]),
        ]),
    ]


def secmap(sl):
    """old markdown section key -> new number in the template structure."""
    m = {}
    for i, (_, subs) in enumerate(sl, 1):
        for j, (_, items) in enumerate(subs, 1):
            for it in items:
                if isinstance(it, str) and it not in m:
                    m[it] = f"{i}.{j}"
    m.update({"8": "7", "6": "6", "4": "5", "5": "4", "3": "4", "2": "2", "1": "1", "7": "6",
              "4.4": m["4.3"], "3.1": m["3.1"], "7.4": "Г"})
    return m


# ----------------------------------------------------------------------------------------------------------------
def filled_text(draft=False):
    parts = sorted(SRC.glob("[0-9][0-9]-*.md"))
    body = "\n\n".join(p.read_text(encoding="utf-8") for p in parts)
    tokens = fill_tokens(draft)
    values = {k: v for k, v in tokens.items() if k != "_N" and isinstance(v, str)}
    text = body.replace("{{TOC}}", "")
    for _ in range(2):
        for k, v in values.items():
            text = text.replace("{{" + k + "}}", v)
    text = re.sub(r"\{\{N:([\w.]+)\}\}", lambda m: tokens["_N"][m.group(1)], text)
    text = text.replace("p = < 0,001", "p < 0,001").replace("(p = < ", "(p < ").replace(" и < 0,001)", " и p < 0,001)")
    return text


def split_sections(text):
    secs, key, buf = {}, None, []
    def flush():
        if key is not None:
            secs[key] = "\n".join(buf).strip("\n")
    for line in text.split("\n"):
        m = re.match(r"^(#{1,2}) (.+)$", line)
        if m:
            flush()
            title = m.group(2).strip()
            n = re.match(r"^(\d+(?:\.\d+)?) ", title)
            if n:
                key = n.group(1)
            elif title.startswith("ПРИЛОЖЕНИЕ "):
                key = "П" + title.split()[1].rstrip(".")
            else:
                key = title
            buf = []
        else:
            buf.append(line)
    flush()
    return secs


def esc(s):
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def convert_captions(md, refs):
    """Tables: 'Таблица N — title' above a pipe table -> pandoc 'Table:' caption below; figures -> raw LaTeX.
    Records the old numbers in document order to renumber in-text references."""
    lines, out, i = md.split("\n"), [], 0
    while i < len(lines):
        m = re.match(r"^Таблица (\d+) — (.+)$", lines[i])
        if m and i + 2 < len(lines) and lines[i + 1] == "" and lines[i + 2].startswith("|"):
            refs["table"].append(int(m.group(1)))
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            out += lines[i + 2:j] + ["", "Table: " + m.group(2), ""]
            i = j
            continue
        f = re.match(r"^!\[Рисунок (\d+) — (.*?)\]\((.*?)\)(?:\{width=(\d+)%\})?\s*$", lines[i])
        if f:
            refs["figure"].append(int(f.group(1)))
            path = f.group(3).replace("../../", "")
            if path.startswith("screenshots/"):
                path = "delivery/report/" + path
            w = int(f.group(4) or 100) / 100
            out += ["```{=latex}",
                    r"\begin{figure}[htbp]\centering\includegraphics[width=%.2f\linewidth]{%s}\caption{%s}\end{figure}" % (w, path, esc(f.group(2))),
                    "```"]
            i += 1
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def pandoc(md):
    md = widen_tables(md)
    r = subprocess.run(["pandoc", "-f", "markdown-smart+pipe_tables+raw_attribute+autolink_bare_uris+tex_math_dollars",
                        "-t", "latex", "--wrap=none"], input=md, capture_output=True, text=True, check=True)
    tex = r.stdout

    def brk(m):
        return "\\texttt{" + re.sub(r"(/|\\_|\.|,|=|:)", r"\1\\allowbreak{}", m.group(1)) + "}"
    return re.sub(r"\\texttt\{((?:[^{}\\]|\\[^a-zA-Z])*)\}", brk, tex)


def sec_body(secs, key, stages_cut=None):
    t = secs[key]
    return t


PREAMBLE_EXTRA = r"""
% ---------- added by delivery/build_latex.py ----------
\usepackage{longtable,array,calc,etoolbox,caption,newunicodechar,amsmath}
\usepackage{xurl}
\graphicspath{{../../}}
\newcounter{none}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\IfFontExistsTF{Menlo}{\setmonofont[Scale=0.82]{Menlo}}{\setmonofont[Scale=0.82]{TeX Gyre Cursor}}
\newunicodechar{⌈}{\ensuremath{\lceil}}
\newunicodechar{⌉}{\ensuremath{\rceil}}
\captionsetup[table]{name=Таблица,labelsep=endash,justification=raggedright,singlelinecheck=false,font=normalsize}
\captionsetup[figure]{name=Рисунок,labelsep=endash,justification=centering,font=normalsize}
\AtBeginEnvironment{longtable}{\small\singlespacing}
\setlength{\emergencystretch}{3em}
\sloppy
\urlstyle{same}
"""


def renumber(text, refs, secm):
    tmap = {o: n for n, o in enumerate(refs["table"], 1)}
    fmap = {o: n for n, o in enumerate(refs["figure"], 1)}
    def tab(m):
        return m.group(1) + " " + str(tmap.get(int(m.group(2)), m.group(2)))
    def fig(m):
        return m.group(1) + " " + str(fmap.get(int(m.group(2)), m.group(2)))
    text = re.sub(r"(таблиц\w*) (\d+)", tab, text)
    text = re.sub(r"(рисунк\w*) (\d+)", fig, text)
    text = re.sub(r"((?:п\.|разделе|раздел|разделы|разделах)\s+)(\d+(?:\.\d+)?)",
                  lambda m: m.group(1) + secm.get(m.group(2), m.group(2)), text)
    text = text.replace("разделов 6–7", "разделов 4–6").replace("раздел Г", "приложение Г")
    text = re.sub(r"(приложени[а-я]+ )([АБВ])\b", lambda m: m.group(1) + {"А": "А", "Б": "Г", "В": "Д"}[m.group(2)], text)
    return text.replace("§", " ")


def build(pages="XX"):
    text = filled_text()
    secs = split_sections(text)
    sl = slots(eda_text())
    secm = secmap(sl)

    # appendix pieces
    ai = secs["ПВ"]
    m = re.search(r"\*\*Алгоритм разработки по этапам\*\*.*?(?=\n\*\*Решения участников)", ai, re.S)
    stages = m.group(0)
    ai = ai.replace(stages, "")
    roles = secs["8.4"]

    def items(keys):
        out = []
        for k in keys:
            out.append(k[1] if isinstance(k, tuple) else secs[k])
        return "\n\n".join(out)

    refs = {"table": [], "figure": []}
    body = []
    flat = []  # (kind, title, md)
    for i, (st, subs) in enumerate(sl, 1):
        flat.append(("section", st, None))
        for sub, keys in subs:
            flat.append(("subsection", sub, items(keys)))
    # appendices
    shots = "\n\n".join(f"![Рисунок {20 + i} — {cap}](screenshots/{name}.png){{width=100%}}"
                        for i, (name, cap) in enumerate(SCREENSHOTS, 1))
    shot_intro = ("Скриншоты сделаны в Label Studio 1.23.2 после импорта готовых экспортов разметки. "
                  "В проект SMS загружены 170 сообщений из 200: тексты SmishTank не воспроизводятся из-за условий распространения.")
    libs = [l.strip() for l in (ROOT / "requirements.lock").read_text().splitlines() if l.strip() and not l.startswith("#")]
    repo = (f"Репозиторий: <{REPO_URL}> (приватный; доступ предоставляется по запросу). В корне — `README.md` с описанием этапов, "
            "единая точка входа `run.py`, протокол `configs/protocol.yaml`, код этапов `scripts/`, сборщик SMS `sms_collector/`, "
            "манифесты данных `manifests/`, сводные результаты `results/`. Данные BDD100K и производные кадры в репозиторий не входят. "
            "Основные библиотеки и фреймворки: Python 3.12, PyTorch (MPS), Ultralytics YOLO11, scikit-learn, pandas, NumPy, SciPy, "
            "matplotlib, RapidFuzz, ImageHash, pytorch-fid, Label Studio, Ollama (qwen3:8b, qwen2.5vl:7b). Полный список версий:\n\n"
            + ", ".join(f"`{l}`" for l in libs) + ".\n\n" + secs["7.4"])
    apps = [
        ("Приложение А. Codebook разметки", secs["ПА"]),
        ("Приложение Б. Журнал учёта работ", "**Распределение работы в паре**\n\n" + roles + "\n\n" + stages),
        ("Приложение В. Скриншоты инструментов разметки", shot_intro + "\n\n" + shots),
        ("Приложение Г. Ссылка на репозиторий", repo + "\n\n" + secs["ПБ"]),
        ("Приложение Д. Протокол общения с ЛЛМ", ai),
    ]
    full_md = "\n\n".join([x[2] for x in flat if x[2]] + [a[1] for a in apps] + [secs["ЗАКЛЮЧЕНИЕ"], secs["ВВЕДЕНИЕ"]])
    # figure/table order for renumbering = order of appearance in the assembled report
    order_md = "\n\n".join([secs["ВВЕДЕНИЕ"]] + [x[2] for x in flat if x[2]] + [secs["ЗАКЛЮЧЕНИЕ"]] + [a[1] for a in apps])
    convert_captions(order_md, refs)
    refs_final = refs

    def conv(md):
        md = renumber(md, refs_final, secm)
        md = convert_captions(md, {"table": [], "figure": []})
        md = md.replace("\u202f", "\u00a0").replace("\u2011", "-")
        return pandoc(md)

    # introduction
    intro_paras = secs["ВВЕДЕНИЕ"].split("\n\n")
    intro_paras = [p.replace("описаны в разделе 8 и приложении В", "описаны в приложениях§Б и Д") for p in intro_paras]
    intro = "**Актуальность темы.** " + intro_paras[0] + "\n\n" + INTRO_EXTRA + "\n\n" + "\n\n".join(intro_paras[1:])
    # abstract
    abs_paras = [p for p in secs["РЕФЕРАТ"].split("\n\n") if p.strip()]
    keywords = next(p for p in abs_paras if p.isupper() or p.startswith("ОБОГАЩЕНИЕ"))
    abs_body = [p for p in abs_paras[2:] if p != keywords]
    n_fig, n_tab = len(set(refs["figure"])), len(set(refs["table"]))
    n_src = len(re.findall(r"^\d+\.\s", secs["СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ"], re.M))
    abstract = (f"Отчёт содержит {pages} с., {n_fig} рис., {n_tab} табл., {n_src} источников, 5 приложений.\n\n"
                + "\n\n".join(abs_body))

    tpl = TEMPLATE.read_text(encoding="utf-8")
    head = tpl.split("% ============================================================\n% РЕФЕРАТ")[0]
    head = re.sub(r"\\vspace\{1cm\}\s*\\vspace\{1cm\}",
                  lambda _: "\\vspace{1cm}\n\n\\textbf{" + TOPIC + "}\n\n\\vspace{1cm}", head, count=1)
    head = head.replace("\\begin{document}", PREAMBLE_EXTRA + "\n\\begin{document}", 1)

    def sect(title, star=True):
        return (f"\\section*{{{title}}}\n\\addcontentsline{{toc}}{{section}}{{{title}}}\n\n" if star else "")

    tex = [head]
    tex.append(sect("РЕФЕРАТ") + conv(abstract) + "\n\n\\noindent\\textbf{Ключевые слова:} " + esc(keywords.lower().capitalize().replace("sms", "SMS").replace("yolo11", "YOLO11").replace("tf-idf", "TF-IDF").replace("fid", "FID")) + ".\n\n\\newpage\n\\tableofcontents\n\\newpage\n")
    tex.append(sect("ТЕРМИНЫ И ОПРЕДЕЛЕНИЯ") + conv(TERMS) + "\n\n\\newpage\n")
    tex.append(sect("ПЕРЕЧЕНЬ СОКРАЩЕНИЙ И ОБОЗНАЧЕНИЙ") + conv(ABBR) + "\n\n\\newpage\n")
    tex.append(sect("ВВЕДЕНИЕ") + conv(intro) + "\n")
    for kind, title, md in flat:
        if kind == "section":
            tex.append(f"\\section{{{esc(title)}}}\n")
        else:
            tex.append(f"\\subsection{{{esc(title.strip())}}}\n" + conv(md) + "\n")
    tex.append(sect("ЗАКЛЮЧЕНИЕ") + conv(secs["ЗАКЛЮЧЕНИЕ"]) + "\n")
    bib = []
    for line in re.findall(r"^\d+\.\s*(.+)$", secs["СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ"], re.M):
        bib.append("\\bibitem{ref%d} %s" % (len(bib) + 1, pandoc(line).strip()))
    tex.append("\\addcontentsline{toc}{section}{СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ}\n\\begin{thebibliography}{99}\n"
               + "\n".join(bib) + "\n\\end{thebibliography}\n")
    tex.append(sect("ПРИЛОЖЕНИЯ"))
    for title, md in apps:
        tex.append(f"\\clearpage\n\\section*{{{esc(title)}}}\n\\addcontentsline{{toc}}{{section}}{{{esc(title)}}}\n" + conv(md) + "\n")
    tex.append("\\end{document}\n")
    OUT.mkdir(exist_ok=True)
    (OUT / "main.tex").write_text("\n".join(tex), encoding="utf-8")
    return len(refs["figure"]), len(refs["table"])


def find_xelatex():
    for c in [shutil.which("xelatex"), *sorted(Path.home().glob("Library/TinyTeX/bin/*/xelatex")),
              "/Library/TeX/texbin/xelatex"]:
        if c and Path(c).exists():
            return str(c)
    return None


def main():
    print("figures, tables:", build())
    xe = find_xelatex()
    if not xe:
        print("xelatex not found: main.tex written, PDF not built")
        return
    env_path = str(Path(xe).parent)
    import os
    env = {**os.environ, "PATH": env_path + ":" + os.environ["PATH"]}
    pages = "XX"
    for _ in range(3):
        r = subprocess.run([xe, "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=OUT, env=env,
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:])
            sys.exit(1)
        info = subprocess.run(["pdfinfo", str(OUT / "main.pdf")], capture_output=True, text=True).stdout
        pages = re.search(r"Pages:\s+(\d+)", info).group(1)
        build(pages)
    print(OUT / "main.pdf", pages, "pages")


if __name__ == "__main__":
    main()
