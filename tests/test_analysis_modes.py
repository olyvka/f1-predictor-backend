"""Перехід між двома моделями прогнозу (app/analysis.py): прогноз до
кваліфікації в кеші має замінюватись прогнозом основної моделі, щойно
кваліфікація з'являється в даних. _compute підмінений - без датасету й
тренування, як юніт-тест."""
import json

import pytest

from app import analysis


def _result(mode, source, generated_at="2026-11-01T10:00:00+00:00"):
    return {
        "race": {"year": 2026, "round": 22},
        "generated_at": generated_at,
        "data": {"stage": "post_quali", "source": source, "quali_available": mode == "post_quali", "notes": []},
        "model": {"version": analysis.MODEL_VERSION, "mode": mode, "metrics": {}},
        "predictions": [{"driver": "A", "team": "T", "predicted_position": 1, "actual_position": None,
                         "p_dnf": 0.1, "quali_estimate": 1, "explanation": {"factors": []}}],
        "feature_importance": {},
    }


@pytest.fixture
def cache(tmp_path, monkeypatch):
    path = tmp_path / "2026_22.json"
    monkeypatch.setattr(analysis, "_cache_path", lambda y, r: str(path))
    monkeypatch.setattr(analysis, "_last_upgrade_try", {})
    monkeypatch.setattr(analysis, "_quali_should_be_done", lambda y, r: True)
    return path


def _calls(monkeypatch, result):
    calls = []

    def fake_compute(year, round_number):
        calls.append((year, round_number))
        return result
    monkeypatch.setattr(analysis, "_compute", fake_compute)
    return calls


def test_pre_quali_cache_is_upgraded_once_quali_is_available(cache, monkeypatch):
    cache.write_text(json.dumps(_result("pre_quali", "live_no_quali")))
    _calls(monkeypatch, _result("post_quali", "live_fastf1_quali", "2026-11-02T10:00:00+00:00"))

    out = analysis.analyze_race(2026, 22)

    assert out["model"]["mode"] == "post_quali"
    assert json.loads(cache.read_text())["model"]["mode"] == "post_quali"


def test_pre_quali_cache_kept_while_quali_still_missing_and_retries_are_throttled(cache, monkeypatch):
    cache.write_text(json.dumps(_result("pre_quali", "live_no_quali")))
    calls = _calls(monkeypatch, _result("pre_quali", "live_no_quali", "2026-11-02T10:00:00+00:00"))

    first = analysis.analyze_race(2026, 22)
    second = analysis.analyze_race(2026, 22)

    assert first["generated_at"] == second["generated_at"] == "2026-11-01T10:00:00+00:00"
    assert len(calls) == 1  # друга спроба - не раніше ніж за UPGRADE_RETRY_S


def test_pre_quali_cache_not_recomputed_before_quali_date(cache, monkeypatch):
    cache.write_text(json.dumps(_result("pre_quali", "live_no_quali")))
    monkeypatch.setattr(analysis, "_quali_should_be_done", lambda y, r: False)
    calls = _calls(monkeypatch, _result("post_quali", "live_fastf1_quali"))

    assert analysis.analyze_race(2026, 22)["model"]["mode"] == "pre_quali"
    assert calls == []


def test_post_quali_cache_is_served_without_recompute(cache, monkeypatch):
    cache.write_text(json.dumps(_result("post_quali", "live_fastf1_quali")))
    calls = _calls(monkeypatch, _result("post_quali", "live_fastf1_quali", "later"))

    assert analysis.analyze_race(2026, 22)["generated_at"] == "2026-11-01T10:00:00+00:00"
    assert calls == []


def test_status_hides_pre_quali_prediction_made_before_the_separate_model(cache):
    """Старий кеш без model.mode і без кваліфікації - прогноз основної моделі
    на порожніх фічах; на лендінгу його не показуємо, поки не перераховано."""
    stale = _result("pre_quali", "live_no_quali")
    del stale["model"]["mode"]
    cache.write_text(json.dumps(stale))
    assert analysis.analysis_status(2026, 22)["ready"] is False
