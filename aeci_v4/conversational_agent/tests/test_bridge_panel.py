"""The 'Older AECI analysis' dashboard panel renders for every bridge state and stays out of the way when off."""
import os
import sys

import pytest

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LATEST = {"emergency_type": "personal_safety", "severity": "high", "recommended_services": ["police"],
          "risk": {"name": "Incident Evidence Strength", "score": 55.5, "band": "Moderate"}, "location": "28 first main road",
          "implicit_help": {"level": "none"}, "distress": {"level": "possible"},
          "protocols": [{"protocol_id": "VIO-DV-01", "title": "Active Violence", "priority": "critical"}],
          "next_questions": {"next": [{"text": "Are you in immediate danger?"}]}, "dispatcher_support": ["Suggested service: POLICE"],
          "errors": ["a warning"]}


def _app(bridge, summary):
    import os
    import sys
    import streamlit as st
    ROOT = os.environ["AECI_TEST_ROOT"]
    sys.path[:0] = [ROOT, os.path.join(ROOT, "dashboard")]
    import components as ui
    ui.older_analysis({"bridge": bridge, "summary": summary})
    st.write("rendered")


def run(bridge, summary=None):
    os.environ["AECI_TEST_ROOT"] = ROOT
    at = AppTest.from_function(_app, args=(bridge, summary or {}), default_timeout=20)
    at.run()
    assert not at.exception, at.exception
    return at


def test_off_renders_nothing_extra():
    at = run({"enabled": False, "status": "disabled"})
    assert not at.markdown or all("Older AECI analysis" not in m.value for m in at.markdown)


def test_each_status_and_empty_result_render():
    for st_name in ("connecting", "up", "degraded", "down", "stopped"):
        at = run({"enabled": True, "status": st_name, "latest": None, "turns_sent": 0, "turns_rules_only": 0,
                  "turns_withheld": 0, "turns_pending": 0, "recent_turns": [], "events": []})
        assert any("Older AECI analysis" in m.value for m in at.markdown)


def test_result_is_shown_with_service_and_ies():
    at = run({"enabled": True, "status": "up", "latest": LATEST, "turns_sent": 2, "turns_rules_only": 0, "turns_withheld": 1,
              "turns_pending": 0, "last_latency_s": 7.5,
              "recent_turns": [{"seq": 1, "mode": "bridge", "latency_s": 7.5, "asr_confidence": 0.9, "text": "hi", "error": None}],
              "events": [{"t": 0, "kind": "status", "text": "up"}]}, {"service_recommendation": {"recommendations": []}})
    text = " ".join(m.value for m in at.markdown)
    assert "police" in text and "55.5 (Moderate)" in text and "Are you in immediate danger?" in text
    assert any("older system recommends police" in (b.value if hasattr(b, 'value') else '') for b in at.markdown)


def _bridge(distress):
    return {"enabled": True, "status": "up", "latest": None, "turns_sent": 0, "turns_rules_only": 0, "turns_withheld": 0,
            "turns_pending": 0, "recent_turns": [], "events": [], "distress": distress}


SCREAM = {"seq": 2, "mode": "bridge", "duration_s": 3.1, "level": "possible", "points": 3, "text": "",
          "cues": [{"id": "distress_sound", "strength": "strong", "detail": "Sound classifier heard Screaming (peak probability 0.85)"},
                   {"id": "rapid_speech", "strength": "weak", "detail": "Fast speech: about 5.2 words per second"}],
          "context": [{"id": "whispered_or_quiet_speech", "detail": "Speech looks whispered or very quiet."}],
          "caveats": ["Absence of a cue does not mean the caller is safe."], "error": None}


def test_voice_distress_cues_are_shown():
    d = {"enabled": True, "available": True, "clips": 2, "analysed": 2, "skipped": 0, "rules_only": 0, "pending": 0,
         "latest": SCREAM, "peak": {"status": "ok", "data": {"level": "possible", "peak_turn": 2, "turns_assessed": 2}},
         "recent": [SCREAM]}
    text = " ".join(m.value for m in run(_bridge(d)).markdown)
    assert "Voice distress cues" in text and "Possible distress indicators" in text
    assert "Distress sound (scream / cry / wail)" in text and "Fast speech" in text and "Whispered / very quiet speech" in text
    assert "peak at utterance 2" in text


def test_voice_distress_states_render():
    for d in (None, {"enabled": False},
              {"enabled": True, "available": False, "clips": 1},
              {"enabled": True, "available": None, "clips": 0},
              {"enabled": True, "available": True, "clips": 1, "analysed": 0, "pending": 1, "skipped": 0, "rules_only": 0,
               "latest": None, "peak": None, "recent": [{"seq": 1, "mode": "queued", "duration_s": 2.0}]},
              {"enabled": True, "available": True, "clips": 1, "analysed": 0, "pending": 0, "skipped": 0, "rules_only": 1,
               "latest": None, "peak": None, "recent": [{"seq": 1, "mode": "rules_only", "duration_s": 2.0, "error": "bridge down"}]},
              {"enabled": True, "available": True, "clips": 1, "analysed": 1, "pending": 0, "skipped": 0, "rules_only": 0,
               "latest": {"seq": 1, "mode": "bridge", "level": "none_detected", "cues": [], "context": [], "duration_s": 2.0},
               "peak": {"status": "ok", "data": {"level": "none_detected", "peak_turn": 1, "turns_assessed": 1}}, "recent": []}):
        run(_bridge(d))                                   # run() asserts there is no exception


def test_none_detected_never_says_safe():
    d = {"enabled": True, "available": True, "clips": 1, "analysed": 1, "pending": 0, "skipped": 0, "rules_only": 0,
         "latest": {"seq": 1, "mode": "bridge", "level": "none_detected", "cues": [], "context": [], "duration_s": 2.0},
         "peak": {"status": "ok", "data": {"level": "none_detected", "peak_turn": 1, "turns_assessed": 1}}, "recent": []}
    text = " ".join(m.value for m in run(_bridge(d)).markdown)
    assert "does not mean the caller is safe" in text


def test_drive_mode_panel_renders_with_wait_banner():
    b = _bridge({"enabled": True, "available": True, "clips": 0})
    b["latest"] = {"emergency_type": "personal_safety", "severity": "high", "recommended_services": ["police"],
                   "next_questions": {"mode": "normal", "next": [{"text": "Is anyone hurt?"}]}}
    snap = {"bridge": b, "summary": {}, "driver": {"enabled": True, "waiting": True, "waiting_s": 12.3,
                                                   "old_questions": 2, "fallbacks": 0, "stale_skipped": 0}}

    def app(s):
        import sys
        sys.path.insert(0, "dashboard")
        import components as ui
        ui.older_analysis(s)
    at = AppTest.from_function(app, args=(snap,)).run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(i.value for i in at.info) + " ".join(c.value for c in at.caption)
    assert "drives this call" in text and "12.3 s" in text and "the top one is spoken" in text


def _real_agents():
    """Agents section built by the bridge's summarise() from a real older-AECI result saved on 10 Nov (LLM on, GPU)."""
    import json
    path = os.path.join(os.path.dirname(__file__), "data", "older_result_breakin.json")
    if not os.path.exists(path):
        pytest.skip("saved older result not present")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bridge"))
    import aeci_bridge as B
    return B.summarise(json.load(open(path, encoding="utf-8")))


def _agents_app(s):
    import sys
    sys.path.insert(0, "dashboard")
    import components as ui
    ui.agents_panel(s)


def test_agents_panel_shows_every_model_from_a_real_older_result():
    latest = _real_agents()
    snap = {"bridge": {"enabled": True, "latest": latest, "distress": {"clips": 1, "latest": {
                "level": "possible", "points": 2, "cues": [{"id": "loudness_variation"}], "context": []}}},
            "summary": {"emergency_type": "unspecified_emergency", "confidence": 0.74, "classification": "likely_emergency",
                        "risk_level": "critical"},
            "last_asr": {"text": "Someone is trying to break into my house", "confidence": 0.81, "seconds": 2.4,
                         "audio_s": 3.1, "model": "medium.en", "device": "cpu", "error": None},
            "top_labels": [("Speech", 0.9)], "events": [{"group": "scream", "confidence": 0.6}]}
    at = AppTest.from_function(_agents_app, args=(snap,), default_timeout=20).run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    for must in ("Speech recognition", "Whisper medium.en", "Sound events", "Voice distress", "Built-in rules",
                 "Incident extractor", "Qwen2.5-1.5B-Instruct", "personal_safety", "Service recommender", "**police** (96%)",
                 "Severity", "Implicit-help detector", "none 97%", "Conversation analyser", "Protocol retrieval",
                 "VIO-DV-01", "Incident Evidence Strength", "**49.0/100**", "Agent agreement", "all agents agree",
                 "Question planner + generator", "SER"):
        assert must in text, must


def test_agents_panel_before_any_older_result_and_without_bridge():
    for b in ({"enabled": True, "latest": None}, {"enabled": False}):
        snap = {"bridge": b, "summary": {}, "last_asr": None, "top_labels": [], "events": []}
        at = AppTest.from_function(_agents_app, args=(snap,), default_timeout=20).run()
        assert not at.exception, at.exception
