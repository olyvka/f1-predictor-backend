"""
Звіт про гонку з англійської Вікіпедії (MediaWiki API, без ключа).

Статті про Гран-прі мають стандартні розділи (Race report, Qualifying
report, Sprint report) з поясненнями, яких немає в таймінгу: чому виїхав
сейфті-кар, за що дали штраф, навіщо був ранній піт-стоп. Беремо чистий
текст статті, ріжемо за заголовками розділів і кешуємо на диск на добу -
статті про минулі гонки майже не змінюються.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.parse
from typing import Optional

import requests

from app import fastf1_client

API = "https://en.wikipedia.org/w/api.php"
# Правила Вікіпедії вимагають осмислений User-Agent для ботів.
USER_AGENT = "f1-predictor-student-project/0.1 (educational race Q&A bot)"
TIMEOUT = 20
CACHE_TTL = 24 * 3600
MAX_CHARS = 12000  # ~3 тис. токенів: вистачає на вступ і звіт про гонку

_CACHE_DIR = os.path.join(fastf1_client.CACHE_DIR, "wikipedia")

# Розділи, що пояснюють події вікенду. Ключ - те, що просить модель.
SECTIONS = {
    "race": ("Race report", "Race"),
    "qualifying": ("Qualifying report", "Qualifying"),
    "sprint": ("Sprint report", "Sprint"),
}

_HEADING = re.compile(r"^(={2,})\s*(.+?)\s*\1\s*$", re.M)


class WikiError(Exception):
    pass


def page_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))


def title_from_url(url: str) -> str:
    """'http://en.wikipedia.org/wiki/2019_Australian_Grand_Prix' -> назва статті."""
    return urllib.parse.unquote(url.rsplit("/wiki/", 1)[-1]).replace("_", " ")


def _api(params: dict) -> dict:
    resp = requests.get(
        API,
        params={**params, "format": "json", "formatversion": 2},
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def _cache_path(title: str) -> str:
    return os.path.join(_CACHE_DIR, hashlib.sha1(title.encode()).hexdigest() + ".json")


def fetch_article(title: str) -> dict:
    """{'title', 'url', 'text'} - чистий текст статті з заголовками
    розділів у вікі-форматі ('== Race report =='). Кеш на диску - добу."""
    path = _cache_path(title)
    try:
        with open(path, encoding="utf-8") as f:
            cached = json.load(f)
        if time.time() - cached.get("fetched_at", 0) < CACHE_TTL:
            return cached
    except (OSError, ValueError):
        pass

    data = _api({"action": "query", "prop": "extracts", "explaintext": 1, "titles": title, "redirects": 1})
    page = (data.get("query", {}).get("pages") or [{}])[0]
    if page.get("missing") or not page.get("extract"):
        raise WikiError(f"Wikipedia article '{title}' not found")

    article = {
        "title": page["title"],
        "url": page_url(page["title"]),
        "text": page["extract"],
        "fetched_at": time.time(),
    }
    os.makedirs(_CACHE_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(article, f, ensure_ascii=False)
    return article


def search_title(query: str) -> Optional[str]:
    hits = _api({"action": "query", "list": "search", "srsearch": query, "srlimit": 1})
    found = hits.get("query", {}).get("search") or []
    return found[0]["title"] if found else None


def split_sections(text: str) -> tuple[str, dict[str, str]]:
    """(вступ, {заголовок: текст}). Текст розділу - до наступного
    заголовка будь-якого рівня, тож у «Race» лише вступ до розділу, а сам
    звіт - у підрозділі «Race report»."""
    matches = list(_HEADING.finditer(text))
    intro = text[: matches[0].start()].strip() if matches else text.strip()
    sections: dict[str, str] = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[m.group(2)] = text[m.end():end].strip()
    return intro, sections


def race_report(title: str, part: str = "race") -> dict:
    """Вступ статті + розділ про потрібну частину вікенду (race /
    qualifying / sprint). Порожні підрозділи (таблиці класифікації в
    чистому тексті зникають) не повертаємо."""
    try:
        article = fetch_article(title)
    except WikiError:
        found = search_title(title)
        if not found:
            raise
        article = fetch_article(found)

    intro, sections = split_sections(article["text"])
    wanted = SECTIONS.get(part, SECTIONS["race"])
    body = ""
    for name in wanted:
        if sections.get(name):
            body = sections[name]
            break

    text = intro if not body else f"{intro}\n\n== {wanted[0]} ==\n{body}"
    return {
        "title": article["title"],
        "url": article["url"],
        "available_sections": [name for name, content in sections.items() if content],
        "text": text[:MAX_CHARS],
        "truncated": len(text) > MAX_CHARS,
    }
