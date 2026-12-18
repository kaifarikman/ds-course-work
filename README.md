# Ручное и искусственное обогащение данных: SMS-спам и детекция дорожных объектов

Код курсовой работы «Сравнительный анализ влияния ручного и искусственного обогащения данных на качество и устойчивость обучения моделей машинного обучения». Итоговый отчёт — [delivery/latex/main.pdf](delivery/latex/main.pdf).

В работе две задачи. У каждой шесть вариантов обучающей выборки: без обогащения (`base`), с реальными новыми примерами (`real`), с синтетикой в объёме ручного дополнения (`synthetic_small`, `combined_small`) и с синтетикой полного объёма (`synthetic`, `combined`). Для каждой задачи выполнены пятикратная групповая кросс-валидация и оценка на отложенном тесте. Гиперпараметры у режимов общие, seed 42, число шагов оптимизатора одинаковое.

| Задача | Данные | Модель | Метрика |
|---|---|---|---|
| Классификация SMS: spam / ham | SMS Spam Collection, 5 572 SMS; +167 реальных SMS (NUS, Mendeley); +5 572 синтетических на разбиение | TF-IDF (слова 1–2, символы 3–5) + SGDClassifier | F1 класса spam |
| Детекция: car, person, traffic light, traffic sign | BDD100K, 3 000 + 500 кадров; +79 реальных кадров (собственные и Open Images); +3 500 синтетических на разбиение | YOLO11n, вход 640 | mAP50–95 |

## Быстрый старт

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.lock
uv pip install --python .venv/bin/python -e sms_collector

.venv/bin/python run.py                  # список этапов
.venv/bin/python run.py all --dry-run    # показать все команды, ничего не запуская
.venv/bin/python run.py train-sms summarize
```

Всё запускается одним файлом `run.py`. Он запускает модули пакета `coursework` по порядку (`python -m coursework.<подпакет>.<модуль>`). Если этап упал, исправьте причину и запустите его снова: уже готовые запуски обучения пропускаются.

## Этапы `run.py`

Звёздочка — входит в `python run.py all`.

| Этап | Что делает | Требует |
|---|---|---|
| `data-sms` * | аудит SMS, дедупликация, разбиения на фолды → `manifests/sms/` | данные из `data/sms/` |
| `data-bdd` * | выборка 3 000 + 500 кадров BDD100K, YOLO-метки → `manifests/road/`, `data/bdd/` | кадры BDD100K с официального сайта |
| `data-photos` * | собственные фото: проверка разметки → `manifests/road/own.csv` | `data/photos/` |
| `data-openimages` * | Open Images: кандидаты, черновая разметка YOLO11x, итоговые метки | сеть |
| `data-robust` * | тест с искажениями: яркость 0,75 и 0,5, размытие σ = 1 и 2 | — |
| `synth-road` * | геометрические преобразования кадров с пересчётом рамок | — |
| `synth-sms` * | генерация SMS моделью qwen3:8b, отбор, добавки | Ollama + qwen3:8b |
| `annotate` * | сравнение ручной разметки двух участников с ответами Qwen для SMS и фото | Ollama + qwen3:8b, qwen2.5vl:7b |
| `quality` * | перплексия, FID, распределения, t-SNE | — |
| `train-sms` * | 36 запусков SMS-модели (6 разбиений × 6 вариантов), минуты | — |
| `train-road` * | 36 запусков детектора, около 4,5 часа на Apple Silicon (MPS) | — |
| `model-choice` * | обоснование моделей: классификаторы SMS и YOLO11n против YOLO11s (читает отчёт) | `data-sms`, `data-bdd` |
| `summarize` * | сводные таблицы и рисунки из `runs/` → `results/` | — |
| `report` * | сборка `delivery/latex/main.pdf` | XeLaTeX, pdfinfo |
| `package` * | архивы `sms.zip`, `road.zip`, чистый репозиторий сдачи | — |
| `pilots` | технические пилоты до основной серии | Ollama |
| `extra-long` | побочный эксперимент: 15 эпох, вход 960 px, финальное разбиение | около 5 часов |
| `extra-codex` | побочный эксперимент: кадры, переделанные Codex | подписка и SDK Codex |

Побочные эксперименты не входят в основную серию и в отчёте вынесены в разделы 6.5 и 6.6.

## Что где лежит

```
run.py                  единая точка входа: этапы по порядку, проверка входных файлов
configs/protocol.yaml   параметры протокола: seed, эпохи, размеры, число кадров
coursework/             код этапов (пакет Python)
  common.py             пути, константы протокола, чтение и запись файлов, iou, YOLO-метки
  modes.py              подписи, цвета и маркеры шести вариантов обучения
  ollama.py             клиент локального Ollama
  prepare/              подготовка данных: SMS, BDD100K, собственные фото, Open Images, тест с искажениями
  synthesis/            синтетика: SMS (парафразы qwen3:8b + правки) и кадры (геометрия + пересчёт рамок)
  annotation/           независимая проверка ручной разметки Qwen и разбор расхождений
  training/             обучение SMS и YOLO11n, обоснование выбора моделей
  analysis/             сводные таблицы, рисунки, качество синтетики, EDA
  pilots/               технические пилоты и отвергнутые подходы (не входят в основную серию)
  experiments/          побочные эксперименты: кадры, переделанные Codex (не входят в основную серию)
sms_collector/          сборщик SMS: нормализация, дедупликация, пакет с тестами
data/sms/, data/photos/ исходные SMS, собственные фото и фото Open Images с разметкой
manifests/              списки данных по вариантам и фолдам (csv): что именно подаётся в каждый запуск
results/                сводные таблицы, JSON, рисунки; из них собирается отчёт
docs/                   правила разметки, описание датасетов, промпты агентам
delivery/               отчёт и комплект сдачи
  latex/main.tex        текст отчёта (правится напрямую)
  build_pdf.py          сборка отчёта в PDF; build_delivery.py и make_submission_repo.py — архивы и чистый репозиторий
notebooks/              разведочный анализ данных (EDA)
```

Этапы читают и пишут так: `prepare` → `manifests/` → `synthesis` → `manifests/` → `training` → `runs/` → `analysis` → `results/` → `delivery/latex/main.tex` → `delivery/build_pdf.py` → отчёт.

Не хранится в репозитории и создаётся при запуске (в `.gitignore`):

- `data/bdd/`, `data/derived/` — кадры BDD100K и все производные кадры;
- `runs/` — веса, предсказания, кривые обучения и `metrics.json` каждого запуска;
- `.cache/` — кеш ответов LLM, веса моделей.

### Как устроен запуск

Каждый запуск обучения сохраняет в `runs/<задача>/<разбиение>/<режим>/` применённый список данных, кривую обучения, веса, предсказания и `metrics.json` (время, память, число шагов, хеш протокола). `summarize.py` пересчитывает все таблицы из этих файлов без повторного обучения, а числа отчёта сверяются с `results/`. Протокол читается через `common.protocol()`.

## Проверка кода

```bash
uvx ruff check coursework delivery run.py     # ошибки: неопределённые и неиспользуемые имена, типичные баги
uvx ruff format coursework delivery run.py    # единый стиль, длина строки 130 (pyproject.toml)
```

## Одиночные команды

```bash
.venv/bin/python run.py train-sms                   # только SMS
.venv/bin/python -m coursework.training.train_road --split fold1 --mode synthetic
.venv/bin/python run.py report                      # пересобрать отчёт
.venv/bin/python coursework/annotation/qwen_check_sms.py --workers 4   # проверка Qwen с параллельными запросами (при OLLAMA_NUM_PARALLEL=4)
```

## Побочный эксперимент с Codex

`run.py extra-codex` отправляет кадры в Codex через его SDK, поэтому нужна подписка и отдельное окружение:

```bash
uv venv .cache/coursework/codex-venv && uv pip install --python .cache/coursework/codex-venv/bin/python openai-codex pillow
CODEX_PYTHON=.cache/coursework/codex-venv/bin/python <ваш способ запуска Codex-профиля> .venv/bin/python run.py extra-codex
```

Учётные данные хранятся в настройках самого Codex CLI, в проекте их нет. Кадры BDD100K при этом уходят во внешний сервис; переделанные кадры в архивы сдачи не входят.

## Данные и лицензии

- Тексты SmishTank не распространяются: в `sms.zip` они заменены пометкой. В этом репозитории они лежат в `data/sms/raw`, поэтому **не публикуйте его**.
- Кадры BDD100K и производные от них не распространяются, их нужно скачать с официального сайта.
- Фото Open Images используются с указанием авторов в `data/photos/openimages/attribution.csv`.
- Сами данные поставляются архивами `delivery/sms.zip` и `delivery/road.zip` (состав и контрольные суммы в `delivery/SHA256SUMS`).

## Что заполнить перед сдачей

Пропуски в отчёте заполнены; если появятся новые, искать `TODO` в `delivery/latex/main.tex`. Раздел «Участники» — в конце `delivery/ai-protocol.md`.

Дополнительная диагностика замедления и потерь на проверочных фолдах:

```bash
.venv/bin/python -m coursework.analysis.sms_diagnostics
.venv/bin/python -m coursework.analysis.sms_diagnostics --controls
.venv/bin/python -m coursework.analysis.synthetic_factors
.venv/bin/python -m coursework.analysis.summarize
.venv/bin/python -m delivery.check_plan_results
```

Контрольные эксперименты используют только часть разработки. Их таблицы — `results/synthetic_slowdown.csv`, `results/synthetic_similarity.csv`, `results/synthetic_shift.csv`, `results/synthetic_origin_auc.csv`, `results/road_timing_comparison.csv` и `results/loss_summary.csv`. Основные таблицы сравнения сохраняют зафиксированный протокол.

Реестр этапов работы с ИИ ведётся в `delivery/ai-protocol.md`. Команда `.venv/bin/python -m delivery.prompt_registry --export` выгружает тексты программных запросов из кода; обычная сборка отчёта сверяет экспорт и формирует приложения Д и Е.

Потом `.venv/bin/python run.py report package`.

Модели TF-IDF + SGD и YOLO11n выбраны парой без отдельного подтверждения преподавателя. Подробнее см. [протокол использования ИИ](delivery/ai-protocol.md).

## Кто размечал данные

Аннотатор № 1 — Амир Князев, аннотатор № 2 — Егор Барышников. Оба вручную разметили реальные SMS и фотографии. В файлах `manual_annotations.json` хранится их общая разметка для обучения. В `configs/protocol.yaml` их имена записаны в `annotation.manual`. Черновые рамки YOLO11x и Open Images участники проверили и исправили.

Для независимого сравнения те же примеры разметили Qwen3:8B (SMS) и Qwen2.5-VL:7B (кадры). В таблицах метки участников и модели обозначены как `manual_label` и `qwen_label`. Метрики показывают, насколько ответы Qwen совпали с общей разметкой участников. Согласие между самими участниками отдельно не измерялось. См. [итоги разметки](docs/annotation-summary.md).

Синтетические примеры проверяла модель Qwen. Сгенерированные SMS наследуют класс исходного сообщения. Для преобразованных кадров координаты рамок пересчитываются вместе с изображением.

После экспериментов в `configs/protocol.yaml` уточнили авторство разметки. В журналах запусков сохранён SHA-256 исходной версии протокола. Параметры обучения и сами метки не менялись.

## Разведочный анализ данных

Готовые отчёты открываются в браузере без запуска Python.

- [SMS](notebooks/01_eda_sms.html) — очистка, признаки текста, частоты слов и баланс классов до и после обогащения.
- [BDD100K](notebooks/02_eda_road.html) — сцены, освещение, совместная встречаемость классов и изменение числа рамок. Используются манифесты, исходные кадры для этого анализа не нужны.

Для пересчёта откройте одноимённые файлы .ipynb в Jupyter и выполните все ячейки (Python 3.12+, pandas, Matplotlib 3.8+, IPython). Графики PNG и таблицы CSV записываются в [results/eda](results/eda/). В обоих ноутбуках проверяется принадлежность исходных примеров для генерации обучающей части каждого разбиения.
