"""
Інструменти чат-бота: модель викликає їх, коли потрібні факти про гонку.

Кожен інструмент повертає компактний JSON (рядки замість вкладених
об'єктів, лише потрібний пілот і вікно кіл), щоб відповідь не з'їдала
контекст моделі. Дані:
- OpenF1 (з сезону 2023): race control, піт-стопи, стінти з шинами;
- FastF1 / CSV-датасет: результати сесій, піт-стопи старших сезонів;
- Вікіпедія: текстовий звіт про гонку з поясненнями (wiki.py).

Рік і етап за замовчуванням - зі сторінки, де відкрито чат (context), але
модель може запитати й іншу гонку.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Optional

from app import csv_data, fastf1_client, openf1_client
from app.chat import wiki

log = logging.getLogger(__name__)

MAX_LINES = 160  # race control гонки - зазвичай 80-150 повідомлень
# Звичайний проїзд піт-лейну - 18-35 с; хвилини означають, що машина стояла
# в піт-лейні (червоний прапор), а не повільний піт-стоп.
LONG_PIT_LANE_S = 120
JUST_AFTER = timedelta(seconds=60)


class ToolError(Exception):
    """Помилка, яку варто показати моделі (немає даних, невідомий пілот)."""


@dataclass
class Context:
    """Сторінка, з якої питають: рік, етап, сесія (код FastF1: R, Q, S...)."""
    year: int
    round: int
    session: str = "R"
    sources: list[dict] = field(default_factory=list)

    def add_source(self, title: str, url: str) -> None:
        if not any(s["url"] == url for s in self.sources):
            self.sources.append({"title": title, "url": url})


OPENF1_SOURCE = ("OpenF1", "https://openf1.org")
FASTF1_SOURCE = ("FastF1", "https://docs.fastf1.dev")
CSV_SOURCE = ("Kaggle Formula 1 dataset", "https://www.kaggle.com/datasets/jtrotman/formula-1-race-data")


# ---------------------------------------------------------------------------
# допоміжне
# ---------------------------------------------------------------------------

def _openf1_session(year: int, round_number: int, session: str) -> dict:
    try:
        return openf1_client.find_session(year, round_number, session)
    except openf1_client.OpenF1Unavailable as e:
        raise ToolError(str(e)) from e


def _driver_codes(sess: dict) -> dict[int, str]:
    return {
        d["driver_number"]: (d.get("name_acronym") or str(d["driver_number"]))
        for d in openf1_client.session_data(sess, "drivers")
    }


def _driver_number(driver: Optional[str], codes: dict[int, str]) -> Optional[int]:
    """'HAM' / 'ham' / '44' -> 44; None -> None (усі пілоти)."""
    if not driver:
        return None
    wanted = str(driver).strip().upper()
    for number, code in codes.items():
        if wanted in (code.upper(), str(number)):
            return number
    known = ", ".join(sorted(codes.values()))
    raise ToolError(f"Unknown driver '{driver}' in this session. Known drivers: {known}")


def _clock(value: Optional[str]) -> str:
    """'2024-11-03T16:02:11+00:00' -> '16:02:11Z' (UTC)."""
    when = openf1_client.parse_date(value) if value else None
    return when.strftime("%H:%M:%SZ") if isinstance(when, datetime) else "?"


def neutralisations(race_control: list[dict]) -> list[dict]:
    """Періоди SC / VSC / червоного прапора з повідомлень race control:
    [{'kind', 'lap', 'start', 'end'}], час - datetime (end=None - до кінця
    даних). Сейфті-кар заїжджає в кінці кола після «IN THIS LAP», тож
    період подовжуємо на ~коло; VSC знімається за секунди після «ENDING».
    Червоний прапор закриває SC/VSC; його кінець з повідомлень не
    визначити надійно, тож він триває до наступного SC/VSC."""
    periods: list[dict] = []
    current: Optional[dict] = None

    def close(at: datetime) -> None:
        nonlocal current
        if current is not None:
            current["end"] = at
            current = None

    def open_(kind: str, at: datetime, lap) -> None:
        nonlocal current
        close(at)
        current = {"kind": kind, "lap": lap, "start": at, "end": None}
        periods.append(current)

    rows = [(openf1_client.parse_date(m.get("date")), m) for m in race_control]
    for at, m in sorted((r for r in rows if r[0]), key=lambda r: r[0]):
        text = (m.get("message") or "").upper()
        lap = m.get("lap_number")
        if m.get("flag") == "RED":
            open_("RED FLAG", at, lap)
        elif m.get("category") != "SafetyCar":
            continue
        elif "VIRTUAL SAFETY CAR DEPLOYED" in text:
            open_("VSC", at, lap)
        elif "VIRTUAL SAFETY CAR ENDING" in text:
            if current and current["kind"] == "VSC":
                close(at + timedelta(seconds=20))
        elif "SAFETY CAR DEPLOYED" in text:
            open_("SC", at, lap)
        elif "SAFETY CAR IN THIS LAP" in text:
            if current and current["kind"] in ("SC", "RED FLAG"):
                close(at + timedelta(seconds=150))
    return periods


def _period_at(periods: list[dict], when: Optional[datetime]) -> Optional[str]:
    """SC чи VSC у момент `when`. Червоний прапор не враховуємо: його кінця
    не знаємо (стопи під ним видно з довгого часу в піт-лейні)."""
    if when is None:
        return None
    for p in periods:
        if p["kind"] != "RED FLAG" and p["start"] <= when and (p["end"] is None or when <= p["end"]):
            return p["kind"]
    # Рішення заїхати ухвалюють під SC/VSC, а до піт-лейну доїжджають уже
    # після його кінця - такі стопи теж пов'язані з нейтралізацією.
    for p in periods:
        if p["kind"] != "RED FLAG" and p["end"] is not None and p["end"] < when <= p["end"] + JUST_AFTER:
            return f"just after {p['kind']} ended"
    return None


def _describe_periods(periods: list[dict]) -> list[str]:
    out = []
    for p in periods:
        span = _clock(p["start"].isoformat())
        if p["kind"] != "RED FLAG" and p["end"] is not None:
            span += "-" + _clock(p["end"].isoformat())
        out.append(f"{p['kind']} from lap {p['lap']} ({span})")
    return out


def _in_laps(lap: Optional[int], lap_from: Optional[int], lap_to: Optional[int]) -> bool:
    if lap is None:
        return lap_from is None and lap_to is None
    return (lap_from is None or lap >= lap_from) and (lap_to is None or lap <= lap_to)


# ---------------------------------------------------------------------------
# інструменти
# ---------------------------------------------------------------------------

def get_race_control(ctx: Context, year: Optional[int] = None, round: Optional[int] = None,
                     session: Optional[str] = None, lap_from: Optional[int] = None,
                     lap_to: Optional[int] = None, driver: Optional[str] = None) -> dict:
    year, rnd, session = year or ctx.year, round or ctx.round, (session or ctx.session).upper()
    sess = _openf1_session(year, rnd, session)
    codes = _driver_codes(sess)
    number = _driver_number(driver, codes)

    lines = []
    for m in openf1_client.session_data(sess, "race_control"):
        if not _in_laps(m.get("lap_number"), lap_from, lap_to):
            continue
        # Пілота в тексті race control пишуть як «81 (PIA)» - і в «CAR 81 (PIA)»,
        # і в «CARS 81 (PIA) AND 30 (LAW)».
        if number is not None and m.get("driver_number") != number \
                and f"{number} ({codes.get(number, '')})" not in (m.get("message") or ""):
            continue
        tag = "/".join(str(x) for x in (m.get("category"), m.get("flag"), m.get("scope")) if x)
        who = f" {codes.get(m['driver_number'], m['driver_number'])}" if m.get("driver_number") else ""
        lines.append(f"L{m.get('lap_number') or '-'} {_clock(m.get('date'))} [{tag}]{who} {m.get('message', '')}")

    ctx.add_source(*OPENF1_SOURCE)
    return {
        "race": f"{year} round {rnd} {session}",
        "messages": lines[:MAX_LINES],
        "truncated": len(lines) > MAX_LINES,
        "note": "L = lap number; times are UTC.",
    }


def get_pit_stops(ctx: Context, driver: Optional[str] = None, year: Optional[int] = None,
                  round: Optional[int] = None, session: Optional[str] = None) -> dict:
    year, rnd, session = year or ctx.year, round or ctx.round, (session or ctx.session).upper()
    if year < openf1_client.FIRST_YEAR:
        return _csv_pit_stops(ctx, year, rnd, driver)

    sess = _openf1_session(year, rnd, session)
    codes = _driver_codes(sess)
    number = _driver_number(driver, codes)
    stints = [s for s in openf1_client.session_data(sess, "stints") if number in (None, s["driver_number"])]

    def stint_around(num: int, lap: int):
        mine = sorted((s for s in stints if s["driver_number"] == num), key=lambda s: s["stint_number"])
        before = next((s for s in mine if (s.get("lap_start") or 0) <= lap <= (s.get("lap_end") or 10**3)), None)
        after = next((s for s in mine if before and s["stint_number"] == before["stint_number"] + 1), None)
        return before, after

    def tyre(s) -> str:
        if not s:
            return "?"
        return f"{s.get('compound') or '?'} (age {s.get('tyre_age_at_start', '?')} at fit)"

    periods = neutralisations(openf1_client.session_data(sess, "race_control"))

    stops = []
    for p in sorted(openf1_client.session_data(sess, "pit"), key=lambda p: (p.get("lap_number") or 0)):
        if number is not None and p["driver_number"] != number:
            continue
        before, after = stint_around(p["driver_number"], p.get("lap_number") or 0)
        lane = p.get("lane_duration") or p.get("pit_duration")
        stop = {
            "driver": codes.get(p["driver_number"], str(p["driver_number"])),
            "lap": p.get("lap_number"),
            "time": _clock(p.get("date")),
            "stationary_s": p.get("stop_duration"),
            "pit_lane_s": lane,
            "tyres": f"{tyre(before)} -> {tyre(after)}",
            "under": _period_at(periods, openf1_client.parse_date(p.get("date"))) or "green flag",
        }
        if isinstance(lane, (int, float)) and lane > LONG_PIT_LANE_S:
            stop["under"] = "red flag"
            stop["note"] = "Very long pit lane time: the car waited in the pit lane during a red flag stoppage."
        stops.append(stop)

    ctx.add_source(*OPENF1_SOURCE)
    return {
        "race": f"{year} round {rnd} {session}",
        "pit_stops": stops,
        "neutralised_periods": _describe_periods(periods),
        "note": "'under' tells whether the stop was made under a safety car (SC), virtual safety car (VSC), "
                "red flag or green flag racing.",
    }


def _csv_pit_stops(ctx: Context, year: int, rnd: int, driver: Optional[str]) -> dict:
    try:
        rows = csv_data.get_pit_stops(year, rnd)
    except ValueError as e:
        raise ToolError(str(e)) from e
    wanted = (driver or "").strip().upper()
    stops = [
        {"driver": r["code"], "lap": r["lap"], "stop": r["stop"], "pit_lane_s": r["duration"]}
        for r in rows
        if not wanted or wanted in (str(r.get("code", "")).upper(), str(r.get("driver_number")))
    ]
    ctx.add_source(*CSV_SOURCE)
    return {
        "race": f"{year} round {rnd} R",
        "pit_stops": stops,
        "note": "Seasons before 2023: tyre compounds and race control messages are not available.",
    }


def get_tyre_stints(ctx: Context, driver: Optional[str] = None, year: Optional[int] = None,
                    round: Optional[int] = None, session: Optional[str] = None) -> dict:
    year, rnd, session = year or ctx.year, round or ctx.round, (session or ctx.session).upper()
    sess = _openf1_session(year, rnd, session)
    codes = _driver_codes(sess)
    number = _driver_number(driver, codes)

    by_driver: dict[str, list[str]] = {}
    for s in sorted(openf1_client.session_data(sess, "stints"), key=lambda s: (s["driver_number"], s["stint_number"])):
        if number is not None and s["driver_number"] != number:
            continue
        code = codes.get(s["driver_number"], str(s["driver_number"]))
        by_driver.setdefault(code, []).append(
            f"{s.get('compound') or '?'} laps {s.get('lap_start')}-{s.get('lap_end')} "
            f"(tyre age {s.get('tyre_age_at_start', '?')} at fit)"
        )

    ctx.add_source(*OPENF1_SOURCE)
    return {"race": f"{year} round {rnd} {session}", "stints": by_driver}


def get_results(ctx: Context, year: Optional[int] = None, round: Optional[int] = None,
                session: Optional[str] = None) -> dict:
    year, rnd, session = year or ctx.year, round or ctx.round, (session or ctx.session).upper()
    lines = []
    try:
        for r in fastf1_client.get_session_results(year, rnd, session):
            pos = r.get("ClassifiedPosition") or r.get("Position")
            grid = r.get("GridPosition")
            lines.append(
                f"P{pos} {r.get('Abbreviation')} ({r.get('TeamName')})"
                + (f" grid {int(grid)}" if isinstance(grid, (int, float)) and grid else "")
                + f" {r.get('Status') or ''}"
                + (f" {r['Points']:g} pts" if isinstance(r.get("Points"), (int, float)) else "")
            )
        ctx.add_source(*FASTF1_SOURCE)
    except Exception as e:  # FastF1 без кешу (401 з жовтня 2026) - падаємо на CSV
        log.info("chat: FastF1 results unavailable (%s), using CSV", e)
        try:
            rows = csv_data.get_session_results(year, rnd, session)
        except ValueError as csv_error:
            raise ToolError(str(csv_error)) from csv_error
        for r in rows:
            lines.append(
                f"P{r.get('position_text') or r.get('position')} {r.get('code')} ({r.get('team')})"
                + (f" grid {r['grid']}" if r.get("grid") else "")
                + f" {r.get('status') or ''}"
                + (f" {r['points']:g} pts" if isinstance(r.get("points"), (int, float)) else "")
            )
        ctx.add_source(*CSV_SOURCE)
    return {"race": f"{year} round {rnd} {session}", "results": lines}


def event_name(year: int, rnd: int) -> Optional[str]:
    try:
        for e in fastf1_client.get_season_schedule(year):
            if e.get("RoundNumber") == rnd:
                return e.get("EventName")
    except Exception as e:
        log.info("chat: schedule unavailable (%s)", e)
    return None


def _wiki_title(year: int, rnd: int) -> str:
    """Назва статті: з CSV-календаря (там є посилання на Вікіпедію), інакше
    «<рік> <назва етапу>» - так названі статті про всі Гран-прі."""
    try:
        race = next((r for r in csv_data.get_season_races(year) if r.get("round") == rnd), None)
        if race and race.get("url"):
            return wiki.title_from_url(race["url"])
    except Exception as e:
        log.info("chat: CSV calendar unavailable (%s)", e)
    name = event_name(year, rnd)
    if not name:
        raise ToolError(f"Unknown event: {year} round {rnd}")
    return f"{year} {name}"


def get_wikipedia_report(ctx: Context, part: str = "race", year: Optional[int] = None,
                         round: Optional[int] = None) -> dict:
    year, rnd = year or ctx.year, round or ctx.round
    try:
        report = wiki.race_report(_wiki_title(year, rnd), part)
    except Exception as e:  # WikiError, мережа, невідомий етап
        raise ToolError(f"Wikipedia report unavailable: {e}") from e
    ctx.add_source(f"Wikipedia: {report['title']}", report["url"])
    return report


# ---------------------------------------------------------------------------
# опис інструментів для моделі (підмножина OpenAPI-схеми, яку приймає Gemini)
# ---------------------------------------------------------------------------

_RACE_PARAMS = {
    "year": {"type": "integer", "description": "Season. Omit to use the race the user is viewing."},
    "round": {"type": "integer", "description": "Round number in the season. Omit to use the current race."},
    "session": {
        "type": "string",
        "description": "Session code: R (race), Q (qualifying), S (sprint), SQ, FP1-FP3. Omit for the current one.",
    },
}
_DRIVER = {"type": "string", "description": "Driver code (HAM, VER) or car number. Omit for all drivers."}

DECLARATIONS = [
    {
        "name": "get_race_control",
        "description": (
            "Official race control messages for a session (2023+): flags, safety car / VSC deployments and "
            "endings, red flags, incidents noted or under investigation, penalties with their short reason, "
            "track limits. Each line starts with the lap number. Use it for questions about safety cars, "
            "crashes, flags and penalties, and to see what was happening around a given lap."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                **_RACE_PARAMS,
                "lap_from": {"type": "integer", "description": "First lap to include."},
                "lap_to": {"type": "integer", "description": "Last lap to include."},
                "driver": _DRIVER,
            },
        },
    },
    {
        "name": "get_pit_stops",
        "description": (
            "Pit stops: lap, UTC time, stationary and pit lane time, tyre compound before -> after "
            "('age 0 at fit' means new tyres), and whether the stop was made under a safety car, VSC, red "
            "flag or green flag (2023+). Also lists all safety car / VSC / red flag periods of the session. "
            "Use for questions about a specific stop or pit strategy."
        ),
        "parameters": {"type": "object", "properties": {"driver": _DRIVER, **_RACE_PARAMS}},
    },
    {
        "name": "get_tyre_stints",
        "description": "Tyre stints per driver (2023+): compound, first and last lap, tyre age when fitted.",
        "parameters": {"type": "object", "properties": {"driver": _DRIVER, **_RACE_PARAMS}},
    },
    {
        "name": "get_results",
        "description": "Classification of a session: position, driver, team, grid slot, status (DNF reason), points.",
        "parameters": {"type": "object", "properties": dict(_RACE_PARAMS)},
    },
    {
        "name": "get_wikipedia_report",
        "description": (
            "The English Wikipedia article about the Grand Prix: summary plus the narrative report of the race, "
            "qualifying or sprint. Explains WHY things happened: causes of safety cars and crashes, reasons for "
            "penalties, strategy calls. Use it when the timing data shows what happened but not why."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "part": {"type": "string", "enum": ["race", "qualifying", "sprint"],
                         "description": "Which part of the weekend. Default: race."},
                "year": _RACE_PARAMS["year"],
                "round": _RACE_PARAMS["round"],
            },
        },
    },
]

FUNCTIONS: dict[str, Callable[..., dict]] = {
    "get_race_control": get_race_control,
    "get_pit_stops": get_pit_stops,
    "get_tyre_stints": get_tyre_stints,
    "get_results": get_results,
    "get_wikipedia_report": get_wikipedia_report,
}

_ALLOWED_ARGS = {d["name"]: set(d["parameters"]["properties"]) for d in DECLARATIONS}


def execute(ctx: Context, name: str, args: Optional[dict]) -> dict:
    """Виконати інструмент на прохання моделі. Помилки повертаються моделі
    як {'error': ...}, щоб вона могла пояснити користувачу, чого бракує."""
    fn = FUNCTIONS.get(name)
    if fn is None:
        return {"error": f"Unknown tool '{name}'"}
    clean = {k: v for k, v in (args or {}).items() if k in _ALLOWED_ARGS[name] and v not in (None, "")}
    for key in ("year", "round", "lap_from", "lap_to"):
        if key in clean:
            try:
                clean[key] = int(clean[key])
            except (TypeError, ValueError):
                return {"error": f"'{key}' must be an integer"}
    try:
        return fn(ctx, **clean)
    except ToolError as e:
        return {"error": str(e)}
    except Exception as e:  # мережа, неочікуваний формат даних
        log.warning("chat tool %s failed: %s", name, e, exc_info=True)
        return {"error": f"{name} failed: {e}"}
