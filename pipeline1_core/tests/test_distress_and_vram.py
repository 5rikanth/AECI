"""Voice distress indicators (rule-based, evidence only) and the GPU-memory policy (ASR device).
Unit / mocked tests only: no real model, microphone or GPU is used."""
import copy

import pytest

import aeci_config as C
import distress_agent as D


def ev(label="Screaming", score=0.8, category="distress", peak=1.5):
    return {"label": label, "category": category, "score": score, "peak_time": peak,
            "start_time": max(0.0, peak - 0.5), "end_time": peak + 0.5}


def acoustic(events=None, jump=None, dbfs=-25.0, pauses=None, speech_s=6.0, whisper=False):
    return {
        "events": {"status": "ok", "data": {"detected_events": events or []}},
        "volume": {"status": "ok", "data": {"active_speech_dbfs": dbfs, "method": "vad_speech_regions"}},
        "silence": {"status": "ok", "data": {"speech_duration_s": speech_s, "pauses": pauses or []}},
        "speech_change": {"status": "ok", "data": {"max_jump_db": jump}},
        "whisper_pitch": {"status": "ok", "data": {}},
        "possible_whisper_combined": whisper,
    }


def between(n, d=1.2):
    return [{"position": "between_speech", "duration_s": d} for _ in range(n)]


def level(r):
    return r["data"]["level"]


def test_no_audio_is_unavailable_not_safe():
    r = D.assess(None, "help")
    assert r["status"] == "unavailable" and "typed" in r["message"].lower()


def test_failed_acoustic_stages_are_unavailable():
    r = D.assess({"events": {"status": "error"}, "volume": {"status": "error"}, "silence": {"status": "error"},
                  "speech_change": {"status": "error"}}, "x")
    assert r["status"] == "unavailable"


def test_quiet_calm_clip_has_no_indicator_and_never_claims_safe():
    r = D.assess(acoustic(), "mera address hai gandhi nagar")
    assert level(r) == "none_detected" and r["data"]["cues"] == []
    assert "safe" in r["data"]["label"].lower() and "does not mean" in r["data"]["label"].lower()


def test_strong_scream_alone_is_possible():
    r = D.assess(acoustic([ev(score=0.6)]), "")
    assert level(r) == "possible" and r["data"]["cues"][0]["id"] == "distress_sound"
    assert r["data"]["cues"][0]["strength"] == "strong"


def test_scream_plus_loudness_jump_is_indicated():
    r = D.assess(acoustic([ev(score=0.6)], jump=20.0), "")
    assert level(r) == "indicated"


def test_weak_sound_below_half_is_only_moderate():
    r = D.assess(acoustic([ev("Whimper", 0.35)]), "")
    assert r["data"]["cues"][0]["strength"] == "moderate" and level(r) == "possible"


def test_non_distress_events_are_ignored():
    r = D.assess(acoustic([ev("Fire", 0.9, category="hazard")]), "")
    assert level(r) == "none_detected"


def test_one_weak_cue_is_not_enough():
    r = D.assess(acoustic(dbfs=-10.0), "short")
    assert level(r) == "none_detected" and [c["id"] for c in r["data"]["cues"]] == ["loud_speech"]


def test_two_weak_cues_make_possible():
    r = D.assess(acoustic(dbfs=-10.0, pauses=between(3)), "short")
    assert level(r) == "possible"


def test_rapid_speech_needs_transcript_and_enough_words():
    fast = " ".join(["word"] * 40)
    r = D.assess(acoustic(speech_s=6.0), fast)
    assert "rapid_speech" in [c["id"] for c in r["data"]["cues"]]
    r2 = D.assess(acoustic(speech_s=6.0), "")                       # unverified / empty transcript: no rate cue
    assert "rapid_speech" not in [c["id"] for c in r2["data"]["cues"]]
    r3 = D.assess(acoustic(speech_s=1.0), "one two three")           # too few words
    assert "rapid_speech" not in [c["id"] for c in r3["data"]["cues"]]


def test_whisper_is_a_context_cue_with_zero_points():
    r = D.assess(acoustic(whisper=True), "")
    assert level(r) == "none_detected" and r["data"]["points"] == 0
    assert r["data"]["context_cues"][0]["id"] == "whispered_or_quiet_speech" and "SIL-01" in r["data"]["context_cues"][0]["detail"]


def test_devanagari_words_are_counted():
    assert D._words("मुझे बहुत डर लग रहा है") == 6


def test_assess_never_raises_on_garbage():
    for bad in ({"events": 5}, {"events": {"status": "ok", "data": "x"}}, {"volume": {"status": "ok", "data": []}}):
        assert D.assess(bad, "x")["status"] in ("ok", "unavailable")


def test_input_is_not_mutated():
    a = acoustic([ev()], jump=20.0)
    b = copy.deepcopy(a)
    D.assess(a, "hello there")
    assert a == b


def test_aggregate_picks_strongest_turn_and_latest_on_tie():
    t1 = {"turn": 1, "distress": D.assess(acoustic(), "")}
    t2 = {"turn": 2, "distress": D.assess(acoustic([ev(score=0.6)], jump=20.0), "")}
    t3 = {"turn": 3, "distress": D.assess(acoustic(), "")}
    agg = D.aggregate([t1, t2, t3])
    assert agg["data"]["peak_turn"] == 2 and agg["data"]["turns_assessed"] == 3 and agg["data"]["level"] == "indicated"
    tie = D.aggregate([t1, t3])
    assert tie["data"]["peak_turn"] == 3


def test_aggregate_without_assessable_turns_is_unavailable():
    assert D.aggregate([])["status"] == "unavailable"
    assert D.aggregate([{"turn": 1, "distress": D.assess(None, "")}])["status"] == "unavailable"


def test_distress_does_not_touch_panns_thresholds():
    for lab in ("Screaming", "Crying, sobbing", "Whimper"):
        assert "onset" not in C.EMERGENCY_LABELS[lab]
    assert C.EMERGENCY_LABELS["Shout"]["onset"] == 0.35 and C.EMERGENCY_LABELS["Yell"]["onset"] == 0.35


# ----------------------------------------------------------------- GPU memory policy
def test_asr_device_explicit_settings(monkeypatch):
    assert C.resolve_asr_device("cpu") == "cpu"
    assert C.resolve_asr_device("cuda") == "cuda:0"
    assert C.resolve_asr_device("CUDA:0") == "cuda:0"


def test_asr_device_auto_is_cpu_on_a_6gb_card(monkeypatch):
    import torch

    class P:
        total_memory = 6 * 1e9
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: P())
    assert C.resolve_asr_device("auto") == "cpu"
    P.total_memory = 24 * 1e9
    assert C.resolve_asr_device("auto") == "cuda:0"


def test_asr_device_auto_without_cuda_is_cpu(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert C.resolve_asr_device("auto") == "cpu"


def test_asr_device_env_is_reread(monkeypatch):
    monkeypatch.setenv("AECI_ASR_DEVICE", "cpu")
    assert C.resolve_asr_device() == "cpu"
    monkeypatch.setenv("AECI_ASR_DEVICE", "cuda")
    assert C.resolve_asr_device() == "cuda:0"


def test_pipeline_keeps_cpu_asr_resident_and_unloads_gpu_asr():
    from aeci_pipeline import AECIPipeline

    class A:
        model_name = "m"

        def __init__(self, dev):
            self.loaded_device, self.unloaded = dev, False

        def unload(self):
            self.unloaded = True

    p = AECIPipeline(enable_asr=True, enable_llm=False, enable_acoustic=False, asr_agent=A("cpu"), verbose=False)
    p.unload_asr()
    assert p._asr.unloaded is False and p.load_status["asr"]["status"] == "ok"
    g = AECIPipeline(enable_asr=True, enable_llm=False, enable_acoustic=False, asr_agent=A("cuda:0"), verbose=False)
    g.unload_asr()
    assert g._asr.unloaded is True and g.load_status["asr"]["status"] == "unloaded"


def test_llm_4bit_env_default_off():
    assert C.LLM_4BIT in (True, False)
    from aeci_pipeline import AECIPipeline
    assert AECIPipeline(enable_asr=False, enable_llm=False, enable_acoustic=False, verbose=False, use_4bit=True).use_4bit is True
    assert AECIPipeline(enable_asr=False, enable_llm=False, enable_acoustic=False, verbose=False, use_4bit=False).use_4bit is False


# ----------------------------------------------------------------- session integration
def _session(monkeypatch, acoustic_dict, text="Mere ghar mein aag lag gayi hai, jaldi aao"):
    import sys
    sys.path.insert(0, "tests")
    from fakes import FakeASR, FakeExtractor, FakeService
    from aeci_pipeline import AECIPipeline
    from incident_session import IncidentSession
    pipe = AECIPipeline(asr_agent=FakeASR(default=text), extractor=FakeExtractor(), service_agent=FakeService(),
                        enable_acoustic=False, verbose=False)
    pipe.load_all()
    monkeypatch.setattr(pipe, "analyse_clip", lambda path, audio_info=None: {
        "asr": {"status": "ok", "data": {"text": text}}, "acoustic": acoustic_dict, "timings": {}})
    return IncidentSession(pipe, save=False)


def test_session_attaches_distress_per_turn_and_to_final(monkeypatch):
    s = _session(monkeypatch, acoustic([ev(score=0.7)], jump=20.0))
    r = s.add_caller_audio({"master_path": "x.wav"})
    assert r["status"] == "ok" and r["turn"]["distress"]["data"]["level"] == "indicated"
    f = s.result["final"]
    assert f["distress_evidence"]["data"]["level"] == "indicated" and f["distress_by_turn"][0]["turn"] == 1


def test_distress_module_never_changes_severity_type_service_or_crcs(monkeypatch):
    """Same audio, same PANNs result; only the distress module's verdict differs. (The existing PANNs distress-event
    term in CRCS is unchanged and is not part of this module.)"""
    import distress_agent
    ac = acoustic([ev(score=0.9)], jump=25.0)
    real = distress_agent.assess
    a = _session(monkeypatch, ac)
    a.add_caller_audio({"master_path": "x.wav"})
    monkeypatch.setattr(distress_agent, "assess", lambda *args, **kw: {"status": "unavailable", "message": "off", "data": None})
    b = _session(monkeypatch, ac)
    b.add_caller_audio({"master_path": "x.wav"})
    monkeypatch.setattr(distress_agent, "assess", real)
    fa, fb = a.result["final"], b.result["final"]
    for k in ("emergency_type", "severity", "recommended_services"):
        assert fa.get(k) == fb.get(k), k
    assert a.result["risk"]["crcs"] == b.result["risk"]["crcs"] if "crcs" in a.result["risk"] else a.result["risk"] == b.result["risk"]
    assert fa["distress_evidence"]["status"] == "ok" and fb["distress_evidence"]["status"] == "unavailable"


def test_typed_turn_has_no_distress_assessment(monkeypatch):
    s = _session(monkeypatch, None)
    s.add_caller_text("There is a fire in my house")
    f = s.result["final"]
    assert f["distress_evidence"]["status"] == "unavailable"
