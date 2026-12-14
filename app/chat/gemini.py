"""
Клієнт Gemini API (REST generateContent) з циклом виклику інструментів.

Цикл: надсилаємо історію + опис інструментів -> якщо модель просить
інструменти (functionCall), виконуємо їх і повертаємо результати
(functionResponse) -> повторюємо, доки модель не дасть текстову відповідь
або не скінчиться ліміт кроків.

Безкоштовний тариф часто відповідає 503 («high demand») або 429, тож
моделі перебираються за списком CHAT_MODELS з короткими повторами. Після
першої успішної відповіді лишаємось на тій самій моделі до кінця циклу:
Gemini 3 підписує свої виклики інструментів (thoughtSignature), і чужа
модель такий підпис не прийме.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import requests

log = logging.getLogger(__name__)

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODELS = "gemini-flash-lite-latest,gemini-3.1-flash-lite"
TIMEOUT = 60
RETRY_STATUSES = {429, 500, 503}
RETRIES_PER_MODEL = 2
RETRY_DELAY = 2.0
MAX_STEPS = 6  # кроків «модель -> інструменти»: вистачає на 2-3 раунди викликів


class LLMError(Exception):
    """Модель недоступна або повернула помилку - показати користувачу."""


class LLMBusy(LLMError):
    """Усі моделі перевантажені чи вичерпано ліміт - спробувати пізніше."""


def api_key() -> Optional[str]:
    key = os.getenv("GEMINI_API_KEY", "").strip().strip("'\"")
    return key or None


def models() -> list[str]:
    raw = os.getenv("CHAT_MODELS") or DEFAULT_MODELS
    return [m.strip() for m in raw.split(",") if m.strip()]


@dataclass
class Result:
    text: str
    model: str
    tool_calls: list[dict] = field(default_factory=list)  # [{'name', 'args'}] у порядку викликів


def _post(model: str, body: dict, key: str) -> dict:
    resp = requests.post(
        API.format(model=model), json=body, timeout=TIMEOUT,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
    )
    if resp.status_code == 200:
        return resp.json()
    try:
        message = resp.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = resp.text[:200] or resp.reason
    if resp.status_code in RETRY_STATUSES:
        raise LLMBusy(f"{model}: HTTP {resp.status_code} {message}")
    raise LLMError(f"{model}: HTTP {resp.status_code} {message}")


def _generate(body: dict, key: str, candidates: list[str]) -> tuple[str, dict]:
    """(модель, відповідь) - перша модель зі списку, що відповіла."""
    last: Optional[Exception] = None
    for model in candidates:
        for attempt in range(RETRIES_PER_MODEL):
            try:
                return model, _post(model, body, key)
            except LLMBusy as e:
                last = e
                log.info("chat: %s (attempt %d)", e, attempt + 1)
                if attempt + 1 < RETRIES_PER_MODEL:
                    time.sleep(RETRY_DELAY * (attempt + 1))
            except requests.RequestException as e:  # таймаут, обрив з'єднання
                last = e
                log.info("chat: %s network error: %s", model, e)
                break
            except LLMError as e:  # 400/404: модель не підходить - пробуємо наступну
                last = e
                log.warning("chat: %s", e)
                break
    if isinstance(last, LLMBusy) or isinstance(last, requests.RequestException):
        raise LLMBusy(str(last))
    raise LLMError(str(last) if last else "No chat models configured")


def run(system: str, contents: list[dict], declarations: list[dict],
        execute: Callable[[str, dict], dict], max_steps: int = MAX_STEPS) -> Result:
    """Цикл із інструментами. contents - історія у форматі Gemini
    ([{'role': 'user'|'model', 'parts': [...]}]), останнім - питання."""
    key = api_key()
    if not key:
        raise LLMError("GEMINI_API_KEY is not set")

    contents = list(contents)
    candidates = models()
    tool_calls: list[dict] = []
    for step in range(max_steps):
        body = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"function_declarations": declarations}],
        }
        model, data = _generate(body, key, candidates)
        candidates = [model]  # далі - та сама модель (див. docstring модуля)

        candidate = (data.get("candidates") or [{}])[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            if not text:
                reason = candidate.get("finishReason") or data.get("promptFeedback", {}).get("blockReason")
                raise LLMError(f"{model}: empty answer (finish reason: {reason})")
            return Result(text=text, model=model, tool_calls=tool_calls)

        # Відповідь моделі - у історію як є (разом із thoughtSignature).
        contents.append({"role": "model", "parts": parts})
        responses = []
        for call in calls:
            name, args = call.get("name", ""), call.get("args") or {}
            tool_calls.append({"name": name, "args": args})
            log.info("chat: step %d tool %s %s", step + 1, name, args)
            response = {"name": name, "response": execute(name, args)}
            if call.get("id"):
                response["id"] = call["id"]
            responses.append({"functionResponse": response})
        contents.append({"role": "user", "parts": responses})

    raise LLMError(f"No answer after {max_steps} tool steps")
