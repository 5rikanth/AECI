"""Speech-prosody cues in distress_agent (loudness_variation, pitch_agitation). Constructed measurements + real prosody on synthetic voices."""
import os
import sys

import numpy as np
import pytest

import distress_agent as D
import prosody

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from test_distress_and_vram import acoustic, ev  # noqa: E402


def pros(db_range=10.0, f0_delta=0.1, db_std=3.0):
    return {"db_range": db_range, "db_std": db_std, "f0_delta_st": f0_delta}


def ids(r):
    return [c["id"] for c in r["data"]["cues"]]


def test_calm_prosody_adds_no_cue():
    r = D.assess(acoustic(), "", pros())
    assert ids(r) == [] and r["data"]["level"] == "none_detected"


def test_wide_loudness_swing_is_one_weak_cue():
    r = D.assess(acoustic(), "", pros(db_range=30.0, db_std=9.0))
    c = r["data"]["cues"][0]
    assert ids(r) == ["loudness_variation"] and c["strength"] == "weak" and c["value"]["db_range"] == 30.0
    assert r["data"]["points"] == 1 and r["data"]["level"] == "none_detected"      # one weak cue alone never raises a level


def test_both_speech_cues_together_make_possible():
    r = D.assess(acoustic(), "", pros(db_range=30.0, f0_delta=0.4))
    assert set(ids(r)) == {"loudness_variation", "pitch_agitation"} and r["data"]["points"] == 2 and r["data"]["level"] == "possible"


def test_thresholds_are_inclusive_and_documented():
    assert D.DB_RANGE_HIGH == 24.7 and D.F0_DELTA_HIGH == 0.218
    assert "loudness_variation" in ids(D.assess(acoustic(), "", pros(db_range=24.7)))
    assert "loudness_variation" not in ids(D.assess(acoustic(), "", pros(db_range=24.69)))
    assert "pitch_agitation" in ids(D.assess(acoustic(), "", pros(f0_delta=0.218)))
    assert "pitch_agitation" not in ids(D.assess(acoustic(), "", pros(f0_delta=0.2179)))


def test_db_std_is_not_counted_a_second_time():
    r = D.assess(acoustic(), "", pros(db_range=30.0, db_std=20.0))
    assert ids(r).count("loudness_variation") == 1 and "db_std" not in ids(r)


def test_missing_or_partial_prosody_is_ignored_safely():
    for p in (None, {}, {"db_range": None, "f0_delta_st": None}, {"db_range": "bad"}):
        assert D.assess(acoustic(), "", p)["status"] in ("ok", "unavailable")
    assert D.assess(acoustic(), "", None)["data"]["cues"] == []


def test_scream_plus_loudness_swing_is_indicated_and_reasons_are_listed():
    r = D.assess(acoustic([ev(score=0.6)]), "", pros(db_range=30.0))
    assert r["data"]["level"] == "indicated" and r["data"]["points"] == 4
    assert [c["id"] for c in r["data"]["cues"]] == ["distress_sound", "loudness_variation"]


def test_prosody_never_rescues_a_clip_with_no_acoustic_data():
    assert D.assess(None, "x", pros(db_range=40.0))["status"] == "unavailable"


def test_measure_prosody_never_raises():
    assert D.measure_prosody(None, {}) is None
    assert D.measure_prosody("definitely/missing.wav", {}) is None


def test_measure_prosody_on_a_real_wav_uses_vad_spans(tmp_path):
    import soundfile as sf
    sr = 16000
    t = np.arange(sr * 3) / sr
    x = 0.3 * np.sin(2 * np.pi * 150 * t) * (1 + 0.9 * np.sin(2 * np.pi * 3 * t)) / 1.9
    p = str(tmp_path / "v.wav")
    sf.write(p, x.astype(np.float32), sr)
    ac = {"silence": {"status": "ok", "data": {"speech_segments": [{"start_time": 0.0, "end_time": 3.0}]}}}
    m = D.measure_prosody(p, ac)
    assert m and m["db_std"] > 2 and "f0_delta_st" in m


def test_session_uses_prosody_from_the_clip(monkeypatch):
    from test_distress_and_vram import _session
    monkeypatch.setattr(D, "measure_prosody", lambda path, ac: pros(db_range=40.0, f0_delta=0.5))
    s = _session(monkeypatch, acoustic())
    r = s.add_caller_audio({"master_path": "x.wav"})
    assert set(c["id"] for c in r["turn"]["distress"]["data"]["cues"]) == {"loudness_variation", "pitch_agitation"}
    assert s.result["final"]["distress_evidence"]["data"]["level"] == "possible"


def test_prosody_cues_do_not_change_type_severity_service_or_crcs(monkeypatch):
    from test_distress_and_vram import _session
    a = _session(monkeypatch, acoustic())
    monkeypatch.setattr(D, "measure_prosody", lambda path, ac: None)
    a.add_caller_audio({"master_path": "x.wav"})
    b = _session(monkeypatch, acoustic())
    monkeypatch.setattr(D, "measure_prosody", lambda path, ac: pros(db_range=40.0, f0_delta=0.5))
    b.add_caller_audio({"master_path": "x.wav"})
    for k in ("emergency_type", "severity", "recommended_services"):
        assert a.result["final"].get(k) == b.result["final"].get(k)
    assert a.result["risk"] == b.result["risk"]
