# ПРИЛОЖЕНИЕ А. Инструкция разметки (выдержка)

{{CODEBOOK}}

# ПРИЛОЖЕНИЕ Б. Перечень запусков и команды воспроизведения

Протокол: `configs/protocol.yaml`, SHA-256 `{{PROTOCOL_SHA}}`. Архивы данных: `sms.zip` (SHA-256 `{{SMS_ZIP_SHA}}`), `road.zip` (SHA-256 `{{ROAD_ZIP_SHA}}`).

```
PYTHONPATH=scripts python scripts/train_sms.py --split <fold1..fold5|final> --mode <base|real|synthetic|combined>
PYTHONPATH=scripts python scripts/train_road.py --split <fold1..fold5|final> --mode <base|real|synthetic|combined>
PYTHONPATH=scripts python scripts/summarize.py
```

{{RUN_INDEX_TABLE}}

# ПРИЛОЖЕНИЕ В. Протокол использования ИИ

{{AI_PROTOCOL}}
