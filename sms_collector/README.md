# sms_collector

Пакетный модуль сбора дополнительных SMS для ручного обогащения текстового датасета
(`codesignal/sms-spam-collection`). Выдаёт слепой пул для разметки в Label Studio и закрытую
таблицу происхождения. ML-часть читает только файлы из `data/sms/`, импорта этого пакета в ней нет.

## Архитектура (порты и адаптеры)

```
domain.py / ports.py / pipeline.py / filters.py / normalize.py   ядро, не знает про источники
adapters/sources/    smishtank, nus_xml, mendeley_csv            реализуют MessageSource
adapters/reference/  uci_csv                                     базовый корпус для дедупликации
adapters/sinks/      jsonl, label_studio                         реализуют CandidateSink
cli.py                                                           единственное место сборки адаптеров
```

Источник работает в два шага: `fetch_raw` (сеть → `data/sms/raw/<источник>/<время>/`, неизменяемые снимки
с `.sha256`) и `read` (`data/sms/raw` → сообщения, без сети). Поэтому `build-pool` воспроизводим офлайн.

## Запуск

```bash
# локально
uv venv .venv && uv pip install -e ".[dev]" && .venv/bin/pytest
.venv/bin/sms-collector --config sources.yaml --data-dir ../data/sms run

# в Docker
docker build -t sms-collector sms_collector
docker run --rm -v "$PWD/data/sms:/data" sms-collector run          # fetch + build-pool
docker run --rm --network none -v "$PWD/data/sms:/data" sms-collector build-pool   # только по raw/
```

Команды: `fetch` (скачать в `raw/`), `build-pool` (фильтры → дедупликация → выборка → слепой пул),
`run` (обе). Лента SmishTank скользящая: повторный `fetch` через неделю добавляет новый снимок,
`read` объединяет все снимки без повторов.

## Результат (`data/sms/`)

| Файл | Что внутри |
|---|---|
| `annotation/pool.json` | задачи для Label Studio: только `pool_id` и текст (с маскировкой), без источника и метки |
| `annotation/label_config.xml` | шаблон разметки spam/ham |
| `annotation/provenance.csv` | `pool_id` → источник, URL, дата обращения, лицензия, цитата, оригинальный текст |
| `collected/candidates.jsonl` | все кандидаты после фильтров и дедупликации |
| `collected/funnel.json` | воронка по источникам: скачано → отсеяно по причинам → дубли → в пуле |

`provenance.csv` не показывать аннотаторам: колонка `prior_label` выдаёт подсказку источника.

## Что делают фильтры и дедупликация

- Фильтры: длина 10–500 символов, кодировка (`�`), доля букв, «только ссылка», OCR-шум, язык
  (латиница + `langdetect` для текстов от 5 слов; короче — по английским служебным словам).
  Язык определяется грубо, окончательный отсев остаётся за разметчиками.
- Дедупликация по нормализованному тексту (регистр, цифры, знаки, ссылки не влияют): точная и
  нечёткая (`rapidfuzz.fuzz.ratio ≥ 90`) против базового датасета, между источниками и внутри источника.
- Маскировка телефонов, ссылок и email выполняется после дедупликации; оригинал остаётся в
  `provenance.csv` и `candidates.jsonl`.

## Библиотеки

`requests`, `pyyaml`, `rapidfuzz`, `langdetect`; тесты — `pytest`. Python ≥ 3.11 (образ — 3.12).

## Ограничения

- SmishTank: недокументированный endpoint, отдельной лицензии нет (по условиям сайта нужно цитировать
  Timko & Rahman, 2023, 2024); отдаются только последние 100 сообщений. Часть текстов получена OCR со скриншотов.
- Для NUS хеш архива в `sources.yaml` пока `null`: после первой загрузки впишите значение из
  `data/sms/raw/nus/*/corpus.zip.sha256`.
- Влияние порога `max_chars` и языковых фильтров на состав пула смотрите в `funnel.json`.
