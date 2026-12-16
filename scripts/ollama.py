"""Минимальный клиент локального Ollama: один вызов чата с проверкой статуса ответа."""

import requests

URL = "http://localhost:11434/api/chat"


def chat(model, messages, *, timeout=300, **payload):
    """Отправляет чат-запрос без стриминга и возвращает разобранный JSON-ответ. Ошибка HTTP — исключение."""
    response = requests.post(URL, timeout=timeout, json={"model": model, "stream": False, "messages": messages, **payload})
    response.raise_for_status()
    return response.json()
