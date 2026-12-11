# Комплект сдачи

| Файл | Что это |
|---|---|
| `report.pdf`, `report.docx` | отчёт; пересобирается `python delivery/build_report.py` |
| `sms.zip`, `road.zip`, `SHA256SUMS` | архивы датасетов; `python scripts/build_delivery.py` |
| `ai-protocol.md` | протокол использования ИИ (также приложение В отчёта) |
| `../../ds-course-work-submission/` | чистый репозиторий без данных; `python scripts/make_submission_repo.py` |

## Заполнить участникам перед сдачей

1. Титульный лист — `report/title.md`: вуз, факультет, кафедра, дисциплина, группа, ФИО, руководитель, город.
2. Раздел 8.4 — `report/text/ROLES_TEXT.md`: распределение работы в паре.
3. `ai-protocol.md`, раздел «Участники».

После правок: `PYTHONPATH=scripts python delivery/build_report.py && python scripts/make_submission_repo.py`.

## Проверить у преподавателя

Оба аннотатора — модели ИИ; модели (TF-IDF + SGD, YOLO11n) выбраны парой без отдельного подтверждения.
