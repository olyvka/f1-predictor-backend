"""
Чат-бот по гонці (app/chat). Мережа не потрібна: OpenF1, Вікіпедія і
Gemini замокано.
"""
import pytest

from app import main, openf1_client
from app.chat import agent, gemini, tools, wiki


# ---------------------------------------------------------------------------
# дані OpenF1 для фейкової гонки
# ---------------------------------------------------------------------------

def _rc(time, message, category="Other", lap=1, flag=None, driver=None):
    return {"date": f"2024-11-03T{time}+00:00", "message": message, "category": category,
            "lap_number": lap, "flag": flag, "scope": None, "driver_number": driver}


RACE_CONTROL = [
    _rc("16:00:00", "GREEN LIGHT - PIT EXIT OPEN", "Flag", 1, "GREEN"),
    _rc("16:27:07", "TURN 1 INCIDENT INVOLVING CARS 81 (PIA) AND 30 (LAW) NOTED - CAUSING A COLLISION", lap=27),
    _rc("16:28:21", "VIRTUAL SAFETY CAR DEPLOYED", "SafetyCar", 28),
    _rc("16:29:50", "VIRTUAL SAFETY CAR ENDING", "SafetyCar", 28),
    _rc("16:31:07", "FIA STEWARDS: 10 SECOND TIME PENALTY FOR CAR 81 (PIA) - CAUSING A COLLISION", lap=29),
    _rc("16:32:53", "SAFETY CAR DEPLOYED", "SafetyCar", 30),
    _rc("16:37:22", "RED FLAG", "Flag", 32, "RED"),
    _rc("17:13:14", "SAFETY CAR DEPLOYED", "SafetyCar", 39),
    _rc("17:18:04", "SAFETY CAR IN THIS LAP", "SafetyCar", 41),
]

DATA = {
    "drivers": [
        {"driver_number": 44, "name_acronym": "HAM"},
        {"driver_number": 4, "name_acronym": "NOR"},
        {"driver_number": 81, "name_acronym": "PIA"},
    ],
    "race_control": RACE_CONTROL,
    "pit": [
        {"driver_number": 44, "lap_number": 27, "date": "2024-11-03T16:29:21+00:00",
         "stop_duration": 2.7, "lane_duration": 25.2},
        {"driver_number": 4, "lap_number": 28, "date": "2024-11-03T16:30:26+00:00",
         "stop_duration": 2.5, "lane_duration": 24.9},
        {"driver_number": 44, "lap_number": 32, "date": "2024-11-03T17:02:51+00:00",
         "stop_duration": None, "lane_duration": 1425.7},
        {"driver_number": 4, "lap_number": 15, "date": "2024-11-03T16:10:00+00:00",
         "stop_duration": 2.4, "lane_duration": 23.0},
    ],
    "stints": [
        {"driver_number": 44, "stint_number": 1, "lap_start": 1, "lap_end": 27, "compound": "INTERMEDIATE", "tyre_age_at_start": 0},
        {"driver_number": 44, "stint_number": 2, "lap_start": 28, "lap_end": 32, "compound": "WET", "tyre_age_at_start": 0},
        {"driver_number": 44, "stint_number": 3, "lap_start": 33, "lap_end": 69, "compound": "INTERMEDIATE", "tyre_age_at_start": 3},
    ],
}


@pytest.fixture
def openf1(monkeypatch):
    monkeypatch.setattr(openf1_client, "find_session", lambda y, r, s: {"session_key": 1, "year": y})
    monkeypatch.setattr(openf1_client, "session_data", lambda sess, endpoint: DATA[endpoint])


def _ctx():
    return tools.Context(year=2024, round=21, session="R")


# ---------------------------------------------------------------------------
# періоди SC / VSC / червоного прапора
# ---------------------------------------------------------------------------

def test_neutralisations_from_race_control():
    periods = tools.neutralisations(RACE_CONTROL)
    assert [(p["kind"], p["lap"]) for p in periods] == [("VSC", 28), ("SC", 30), ("RED FLAG", 32), ("SC", 39)]
    # червоний прапор закриває сейфті-кар, «IN THIS LAP» - теж
    assert periods[1]["end"] == periods[2]["start"]
    assert periods[3]["end"] is not None


def test_pit_stops_are_tagged_with_neutralisation_and_tyres(openf1):
    result = tools.get_pit_stops(_ctx(), driver="ham")
    first, second = result["pit_stops"]
    assert first["lap"] == 27 and first["under"] == "VSC"
    assert first["tyres"] == "INTERMEDIATE (age 0 at fit) -> WET (age 0 at fit)"
    assert first["time"] == "16:29:21Z"
    assert second["under"] == "red flag" and "red flag" in second["note"]
    assert any(p.startswith("VSC from lap 28") for p in result["neutralised_periods"])


def test_stop_right_after_vsc_and_green_flag_stop(openf1):
    stops = {s["lap"]: s for s in tools.get_pit_stops(_ctx(), driver="NOR")["pit_stops"]}
    assert stops[28]["under"] == "just after VSC ended"
    assert stops[15]["under"] == "green flag"


def test_race_control_filters_by_laps_and_driver(openf1):
    lines = tools.get_race_control(_ctx(), lap_from=27, lap_to=29)["messages"]
    assert len(lines) == 4 and lines[0].startswith("L27 16:27:07Z")
    pia = tools.get_race_control(_ctx(), driver="PIA")["messages"]
    assert len(pia) == 2 and all("81 (PIA)" in line for line in pia)


def test_execute_reports_errors_to_the_model(openf1):
    ctx = _ctx()
    assert "Unknown driver 'XYZ'" in tools.execute(ctx, "get_pit_stops", {"driver": "XYZ"})["error"]
    assert "Unknown tool" in tools.execute(ctx, "drop_tables", {})["error"]
    assert "integer" in tools.execute(ctx, "get_race_control", {"lap_from": "abc"})["error"]
    # невідомі аргументи моделі відкидаються, а не ламають виклик
    assert "messages" in tools.execute(ctx, "get_race_control", {"lap_from": 28, "lap_to": 28, "colour": "red"})
    assert ctx.sources == [{"title": "OpenF1", "url": "https://openf1.org"}]


def test_older_seasons_use_csv_pit_stops(monkeypatch):
    monkeypatch.setattr(tools.csv_data, "get_pit_stops", lambda y, r: [
        {"code": "HAM", "driver_number": 44, "lap": 20, "stop": 1, "duration": 22.1},
        {"code": "VER", "driver_number": 33, "lap": 21, "stop": 1, "duration": 21.9},
    ])
    result = tools.get_pit_stops(tools.Context(year=2019, round=1), driver="HAM")
    assert result["pit_stops"] == [{"driver": "HAM", "lap": 20, "stop": 1, "pit_lane_s": 22.1}]
    assert "before 2023" in result["note"]


# ---------------------------------------------------------------------------
# Вікіпедія
# ---------------------------------------------------------------------------

ARTICLE = """The 2024 São Paulo Grand Prix was a Formula One race.

== Background ==
Some background.

== Race ==

=== Race report ===
On lap 27, Nico Hülkenberg spun off. Hülkenberg's incident triggered a virtual safety car on lap 28.

=== Race classification ===

== References =="""


def test_split_sections_keeps_intro_and_subsections():
    intro, sections = wiki.split_sections(ARTICLE)
    assert intro.startswith("The 2024 São Paulo Grand Prix")
    assert "virtual safety car" in sections["Race report"]
    assert sections["Race classification"] == ""


def test_race_report_returns_intro_and_wanted_part(monkeypatch):
    monkeypatch.setattr(wiki, "fetch_article", lambda title: {
        "title": title, "url": wiki.page_url(title), "text": ARTICLE})
    report = wiki.race_report("2024 São Paulo Grand Prix", "race")
    assert report["text"].startswith("The 2024 São Paulo Grand Prix")
    assert "== Race report ==" in report["text"] and "Hülkenberg" in report["text"]
    assert report["url"] == "https://en.wikipedia.org/wiki/2024_S%C3%A3o_Paulo_Grand_Prix"
    assert "Race classification" not in report["available_sections"]


def test_wiki_title_comes_from_csv_calendar(monkeypatch):
    monkeypatch.setattr(tools.csv_data, "get_season_races", lambda y: [
        {"round": 1, "url": "http://en.wikipedia.org/wiki/2019_Australian_Grand_Prix"}])
    assert tools._wiki_title(2019, 1) == "2019 Australian Grand Prix"


# ---------------------------------------------------------------------------
# цикл Gemini
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload
        self.text, self.reason = "", ""

    def json(self):
        return self._payload


def _call(name, args):
    return {"candidates": [{"content": {"role": "model", "parts": [
        {"functionCall": {"name": name, "args": args, "id": "c1"}, "thoughtSignature": "sig"}]}}]}


def _text(text):
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}]}


@pytest.fixture
def fake_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("CHAT_MODELS", "model-a,model-b")
    monkeypatch.setattr(gemini, "RETRY_DELAY", 0)
    sent = []

    def install(*responses):
        queue = list(responses)

        def post(url, json, timeout, headers):
            sent.append({"model": url.split("/models/")[1].split(":")[0], "body": json})
            return queue.pop(0)

        monkeypatch.setattr(gemini.requests, "post", post)
    return sent, install


def test_tool_loop_runs_tools_and_keeps_the_model(fake_gemini):
    sent, install = fake_gemini
    install(
        _Resp(503, {"error": {"message": "high demand"}}),  # model-a, спроба 1
        _Resp(503, {"error": {"message": "high demand"}}),  # model-a, спроба 2
        _Resp(200, _call("get_pit_stops", {"driver": "HAM"})),  # model-b
        _Resp(200, _text("Під VSC.")),
    )
    executed = []
    result = gemini.run("system", [{"role": "user", "parts": [{"text": "чому?"}]}], [],
                       lambda name, args: executed.append((name, args)) or {"ok": True})

    assert result.text == "Під VSC." and result.model == "model-b"
    assert executed == [("get_pit_stops", {"driver": "HAM"})]
    assert [s["model"] for s in sent] == ["model-a", "model-a", "model-b", "model-b"]
    last = sent[-1]["body"]["contents"]
    assert last[1]["parts"][0]["thoughtSignature"] == "sig"  # хід моделі повернуто як є
    assert last[2]["parts"][0]["functionResponse"] == {"name": "get_pit_stops", "response": {"ok": True}, "id": "c1"}


def test_all_models_busy_raises_llm_busy(fake_gemini):
    _, install = fake_gemini
    install(*[_Resp(429, {"error": {"message": "quota"}})] * 4)
    with pytest.raises(gemini.LLMBusy):
        gemini.run("system", [{"role": "user", "parts": [{"text": "?"}]}], [], lambda n, a: {})


def test_history_is_converted_and_starts_with_user():
    contents = agent._history_contents([
        {"role": "assistant", "text": "Привіт! Чим допомогти?"},
        {"role": "user", "text": "Чи був SC?"},
        {"role": "assistant", "text": "Так, на 30-му колі."},
    ])
    assert [c["role"] for c in contents] == ["user", "model"]


# ---------------------------------------------------------------------------
# ендпоінт
# ---------------------------------------------------------------------------

def test_chat_endpoint_without_key_returns_503(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    resp = client.post("/api/chat?lang=en", json={"question": "Safety cars?", "year": 2024, "round": 21})
    assert resp.status_code == 503 and "GEMINI_API_KEY" in resp.json()["detail"]


def test_chat_endpoint_returns_answer(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = {}

    def fake_answer(question, year, round_number, session, history, lang):
        calls.update(question=question, year=year, round=round_number, session=session, history=history, lang=lang)
        return {"answer": "Так.", "sources": [], "tools": [], "model": "m"}

    monkeypatch.setattr(main.chat_agent, "answer", fake_answer)
    resp = client.post("/api/chat?lang=uk", json={
        "question": "Чи був SC?", "year": 2024, "round": 21, "session": "S",
        "history": [{"role": "user", "text": "Привіт"}],
    })
    assert resp.status_code == 200 and resp.json()["answer"] == "Так."
    assert calls == {"question": "Чи був SC?", "year": 2024, "round": 21, "session": "S",
                     "history": [{"role": "user", "text": "Привіт"}], "lang": "uk"}


def test_chat_endpoint_maps_busy_model_to_503(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def busy(*args, **kwargs):
        raise gemini.LLMBusy("503")

    monkeypatch.setattr(main.chat_agent, "answer", busy)
    resp = client.post("/api/chat", json={"question": "?", "year": 2024, "round": 21})
    assert resp.status_code == 503


def test_chat_endpoint_validates_input(client):
    assert client.post("/api/chat", json={"question": "", "year": 2024, "round": 21}).status_code == 422
    assert client.post("/api/chat", json={"question": "x" * 501, "year": 2024, "round": 21}).status_code == 422
