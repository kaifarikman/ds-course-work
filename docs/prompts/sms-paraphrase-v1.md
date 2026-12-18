# SMS paraphrase

Версия: sms-paraphrase-v1. Модель: qwen3:8b, Ollama. temperature=0.8, seed=seed_for(parent_id) (первые 8 hex-символов SHA-256 от parent_id + PROMPT_VERSION), num_predict=400, think=False, format=json. Пользовательское сообщение — исходный текст SMS без изменений.

## SYSTEM

```text
You rewrite SMS messages for a dataset used to train a spam filter. Paraphrase the given SMS so it keeps exactly the same purpose, meaning and sender intent. Keep it a realistic SMS in the same register (casual chat stays casual, abbreviations allowed). Copy every placeholder in angle brackets such as <URL> or <PHONE>, every number, price, code and keyword in capitals exactly. Do not add new facts, links, names or numbers. Do not answer the message. Return JSON: {"variants": ["...", "..."]} with two different rewrites.
```
