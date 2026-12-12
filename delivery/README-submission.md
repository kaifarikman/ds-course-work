# Ручное и искусственное обогащение данных: SMS-спам и детекция дорожных объектов

Код курсовой работы «Сравнительный анализ влияния ручного и искусственного обогащения данных на качество и устойчивость обучения моделей машинного обучения».

В работе две задачи, у каждой четыре режима обучения: без обогащения (`base`), с реальными новыми примерами (`real`), с синтетикой (`synthetic`) и с обоими дополнениями (`combined`). Для каждой задачи выполнены пятикратная групповая кросс-валидация и оценка на отложенном тесте. Гиперпараметры у режимов общие, seed 42, число шагов оптимизатора одинаковое.

| Задача | Данные | Модель | Метрика |
|---|---|---|---|
| Классификация SMS: spam / ham | SMS Spam Collection, 5 572 SMS; +167 реальных SMS (NUS, Mendeley); +5 572 синтетических на разбиение | TF-IDF (слова 1–2, символы 3–5) + SGDClassifier (log loss) | F1 класса spam |
| Детекция: car, person, traffic light, traffic sign | BDD100K, 3 000 + 500 кадров; +79 реальных кадров (собственные и Open Images); +3 500 синтетических на разбиение | YOLO11n, вход 640 | mAP50–95 |

Сами данные в репозиторий не входят. Они поставляются архивами `sms.zip` и `road.zip`, их состав описан в `SHA256SUMS` и в README внутри архивов. Отчёт лежит в `report.pdf`.

## Библиотеки и фреймворки

Python 3.12, PyTorch 2.15 (MPS / CUDA / CPU), Ultralytics 8.4, scikit-learn 1.8, NumPy, pandas, SciPy, RapidFuzz, Pillow, ImageHash, Matplotlib, transformers (GPT-2 для перплексии), pytorch-fid (Inception для FID), python-docx. Локальные LLM запускаются в Ollama: qwen3:8b генерирует SMS и выступает вторым аннотатором SMS, qwen2.5vl:7b — второй аннотатор рамок. Разметка ведётся в формате Label Studio. Точные версии зафиксированы в `requirements.lock`, параметры протокола — в `configs/protocol.yaml`.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.lock
uv pip install --python .venv/bin/python -e sms_collector   # нормализация текста и сборщик SMS
export PYTHONPATH=scripts:sms_collector/src
```

## Воспроизведение

Распакуйте `sms.zip` и `road.zip`, разложите их содержимое по путям, указанным в README архивов. Кадры BDD100K скачайте с официального сайта. Все команды выполняются из корня репозитория.

| Шаг | Команда | Входы → выходы |
|---|---|---|
| Аудит и разбиения SMS | `python scripts/prepare_sms.py` | `data/sms/raw`, экспорт разметки → `manifests/sms/{base,real,splits,excluded}.csv` |
| Выборка BDD100K, YOLO-метки | `python scripts/prepare_bdd.py` | официальные метки и JPEG → `manifests/road/{base,splits,pilot}.csv`, `data/bdd/` |
| Собственные фото | `python scripts/prepare_photos.py` | `data/photos/raw`, экспорт → `data/derived/own`, `manifests/road/own.csv` |
| Open Images | `python scripts/openimages_candidates.py`, `prelabel_openimages.py`, `prepare_openimages.py` | метаданные OI → кандидаты, черновики, итоговые метки, `manifests/road/real.csv` |
| Синтез кадров | `python scripts/synthesize_road.py` | `data/bdd` → `data/derived/road_synth`, `manifests/road/synthetic_*.csv` |
| Синтез SMS | `python scripts/generate_sms_llm.py` (нужен Ollama с qwen3:8b), затем `python scripts/build_sms_synthetic.py` и `sms_synthesis_extras.py` | база → кеш LLM → `manifests/sms/synthetic_*.csv` |
| Вторые аннотаторы | `python scripts/second_annotator_sms.py`, `python scripts/second_annotator_photos.py` | экспорты → `results/*_agreement.json` |
| Качество синтетики | `python scripts/synthetic_quality.py sms` и `... road` | манифесты → перплексия, FID, распределения, t-SNE |
| Тест с искажениями | `python scripts/prepare_robustness.py` | 500 тестовых кадров → `data/derived/robust/` |
| Обучение SMS (один запуск) | `python scripts/train_sms.py --split fold1 --mode base` | манифесты → `runs/sms/fold1/base/` |
| Обучение детектора (один запуск) | `python scripts/train_road.py --split fold1 --mode base` | манифесты, кадры → `runs/road/fold1/base/` |
| Вся серия детектора | `scripts/run_road_series.sh` | 24 запуска |
| Расширенный бюджет (побочный) | `scripts/run_road_long.sh` | финальное разбиение, 15 эпох, 960 px → `runs/road_long/` |
| Кадры Codex (побочный) | `edit_frames_codex.py`, `check_codex_frames.py`, `prepare_codex_frames.py`, `train_road.py --mode codex` | нужен Codex SDK и учётная запись; результат `results/codex_experiment.json` |
| Сводка | `python scripts/summarize.py` | `runs/` → `results/{metrics,cv_summary,final_test,robustness,costs,run_index}.csv`, `results/figures/` |
| Архивы | `python scripts/build_delivery.py` | → `delivery/{sms,road}.zip`, `SHA256SUMS` |

Каждый запуск сохраняет в `runs/<task>/<split>/<mode>/` применённый список данных, кривую обучения, веса, предсказания или покадровую статистику и `metrics.json`, где записаны время, память, число шагов и хеш протокола. `summarize.py` пересчитывает все таблицы из этих файлов без повторного обучения.

Тексты SmishTank не распространяются (условия передачи не указаны): в архиве они заменены пометкой. В рабочую выборку эти сообщения не входят, готовые манифесты разбиений лежат в `sms.zip`, поэтому обучение воспроизводится без них. Повторять аудит `prepare_sms.py` с нуля нужно с исходным снимком, который не передаётся.

Протокол использования ИИ — `delivery/ai-protocol.md`; он же приложен к отчёту (приложение В).

## Анализ данных до и после обогащения

- `results/sms_audit.json`, `results/bdd_audit.json` — состав исходных наборов.
- `results/sms_synthetic_quality.json`, `results/figures/sms_*.png` — длины, перплексия GPT-2, словарь, t-SNE для базы, реального дополнения и синтетики.
- `results/road_synthetic_quality.json`, `results/figures/road_*.png` — FID, яркость, объекты на кадр, размеры рамок, t-SNE признаков Inception.
- `results/sms_agreement.json`, `results/photo_agreement.json` — согласие двух аннотаторов.

## Структура

```
configs/protocol.yaml     параметры протокола
scripts/                  подготовка, синтез, обучение, оценка, сводка
sms_collector/            сборщик дополнительных SMS (пакет с тестами)
docs/                     codebook, сведения о датасетах, планы
results/                  сводные таблицы, JSON и рисунки
```
