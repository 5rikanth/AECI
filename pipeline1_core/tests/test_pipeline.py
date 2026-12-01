"""Test 16: complete end-to-end pipeline (+ GUI smoke test).

Real: audio preparation, Silero VAD, dBFS, level change, conversation
lexicons, protocol retrieval, scoring, fusion, result saving, Streamlit app.
Stand-ins (tests/fakes.py): ASR text, extractor JSON, service JSON, PANNs.
"""

import json
import os

import pytest

import audio_io as A
from aeci_pipeline import AECIPipeline
from acoustic_agent import AcousticAgent
from fakes import FakeASR, FakeExtractor, FakeService, oracle_tagging_model

SAFETY = {"emergency_type": "personal_safety", "severity": "high", "required_service": "police",
          "location": None, "injuries": None, "people_involved": "caller", "additional_information": None}


def make_pipe(labels, schedule=None, asr=None, extractor=None, acoustic=None):
    ac = acoustic or AcousticAgent(verbose=False, labels=labels,
                                   tagging_model=oracle_tagging_model(labels, schedule or []))
    return AECIPipeline(verbose=False, asr_agent=asr or FakeASR(default="There is someone outside, please help me"),
                        extractor=extractor or FakeExtractor(SAFETY), service_agent=FakeService("police"),
                        acoustic_agent=ac)


def test_end_to_end_audio_file(labels, audio_dir, manifest, tmp_rec):
    prep = A.prepare_master_from_file(os.path.join(audio_dir, "G_speech_siren_glass_alarm.wav"))
    assert prep["status"] == "ok"
    t = manifest["G"]["event_windows"]
    pipe = make_pipe(labels, [("Siren", *t["siren"], 0.82), ("Glass", *t["glass/breaking"], 0.76)])
    r = pipe.run_audio(prep["data"]["master_path"], audio_info=prep["data"], save=True)

    assert r["errors"] == []
    st = r["stages"]
    assert st["asr"]["status"] == "ok" and st["extraction"]["status"] == "ok"
    assert st["acoustic"]["status"] == "ok"
    comp = r["risk"]["composite"]
    assert comp["evidence_coverage"] == 100.0
    assert 0 <= comp["score"] <= 100
    assert sum(x["contribution"] for x in comp["rows"]) == pytest.approx(comp["score"], abs=0.2)
    f = r["final"]
    assert f["recommended_service"] == "police"
    assert f["severity"] == "high"
    assert any("Siren" in n for n in f["acoustic_notes"]) and any("Glass" in n for n in f["acoustic_notes"])
    assert f["dispatcher_support"][-1].startswith("Decision: HUMAN DISPATCHER")
    # evidence log written and valid JSON; original preserved
    saved = json.load(open(r["saved_to"]))
    assert saved["call_id"] == r["call_id"]
    assert os.path.exists(r["input"]["original_path"])


def test_end_to_end_without_panns_checkpoint(labels, audio_dir, tmp_rec, tmp_path, monkeypatch):
    """The realistic state on a fresh machine: PANNs weights missing."""
    import aeci_config as C
    monkeypatch.setattr(C, "PANNS_TAGGING_CKPT", str(tmp_path / "missing.pth"))
    pipe = make_pipe(labels, acoustic=AcousticAgent(verbose=False))
    prep = A.prepare_master_from_file(os.path.join(audio_dir, "B_speech_siren.wav"))
    r = pipe.run_audio(prep["data"]["master_path"], audio_info=prep["data"], save=False)
    assert any(e["stage"] == "acoustic.events" and e["status"] == "unavailable" for e in r["errors"])
    comp = r["risk"]["composite"]
    assert comp["score"] is not None
    assert comp["evidence_coverage"] < 100
    ac_row = {x["component"]: x for x in comp["rows"]}["acoustic"]
    assert ac_row["status"] == "ok" and ac_row["coverage"] < 1.0
    assert any("unavailable" in n.lower() for n in r["final"]["acoustic_notes"])


def test_asr_crash_does_not_kill_pipeline(labels, audio_dir, tmp_rec):
    pipe = make_pipe(labels, asr=FakeASR(fail=True))
    prep = A.prepare_master_from_file(os.path.join(audio_dir, "A_speech_only.wav"))
    r = pipe.run_audio(prep["data"]["master_path"], audio_info=prep["data"], save=False)
    assert r["stages"]["asr"]["status"] == "error" and "simulated ASR crash" in r["stages"]["asr"]["message"]
    assert r["stages"]["extraction"]["status"] == "unavailable"
    comps = r["risk"]["components"]
    assert comps["text"]["status"] == "unavailable" and comps["asr"]["status"] == "error"
    assert comps["acoustic"]["status"] == "ok"
    assert r["risk"]["composite"]["score"] is not None


def test_silent_call_path(labels, tmp_rec, tmp_path):
    """Near-silent line with faint breathing-level noise: no transcript, but
    the silent-call pattern and protocol SIL-01 must surface."""
    import numpy as np
    x = np.random.default_rng(0).normal(0, 0.003, 16000 * 10).astype("float32")
    prep = A.prepare_master_from_array(x, 16000)
    assert prep["status"] == "ok"
    pipe = make_pipe(labels, asr=FakeASR(default=""))
    r = pipe.run_audio(prep["data"]["master_path"], audio_info=prep["data"], save=False)
    impl = {c["cue"] for c in r["final"]["implicit_cues"]}
    assert "silent_call_pattern" in impl
    assert "SIL-01" in {m["protocol_id"] for m in r["final"]["protocol_matches"]}
    comps = r["risk"]["components"]
    assert comps["text"]["status"] == "unavailable" and comps["implicit_help"]["score"] > 0


def test_typed_dialogue_path(labels):
    pipe = make_pipe(labels, extractor=FakeExtractor(SAFETY, cue_json={
        "implicit_help_seeking": True, "implicit_quotes": ["I'd like a large pizza"], "contradiction": False,
        "contradiction_quotes": [], "context_change": False, "context_change_quotes": []}))
    r = pipe.run_transcript("D: Emergency, what is your address?\nC: I'd like a large pizza\n"
                            "D: Are you able to talk freely?\nC: no")
    impl = {c["cue"] for c in r["final"]["implicit_cues"]}
    assert {"coded_request", "llm_implicit_help_supported"} <= impl
    assert r["stages"]["conversation"]["data"]["deterministic"]["question_answer"]["status"] == "ok"
    assert any("yes/no" in l for l in r["final"]["dispatcher_support"])


def test_llm_disabled_pipeline(labels, audio_dir, tmp_rec):
    pipe = AECIPipeline(verbose=False, enable_llm=False, asr_agent=FakeASR(default="aag lagi hai"),
                        acoustic_agent=AcousticAgent(verbose=False, labels=labels,
                                                     tagging_model=oracle_tagging_model(labels, [])))
    prep = A.prepare_master_from_file(os.path.join(audio_dir, "A_speech_only.wav"))
    r = pipe.run_audio(prep["data"]["master_path"], audio_info=prep["data"], save=False)
    assert r["stages"]["extraction"]["status"] == "skipped"
    assert r["risk"]["components"]["text"]["status"] == "skipped"
    assert r["stages"]["conversation"]["status"] == "ok"
    assert r["stages"]["conversation"]["data"]["llm"]["status"] == "unavailable"


def test_gui_smoke_fake_mode(monkeypatch, tmp_path):
    """Runs gui_app.py headless (Streamlit AppTest) in UI TEST MODE and
    analyses a bundled sample end to end."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("AECI_FAKE_MODELS", "1")
    monkeypatch.setenv("AECI_RECORDINGS_DIR", str(tmp_path))
    import aeci_config
    monkeypatch.setattr(aeci_config, "RECORDINGS_DIR", str(tmp_path))     # the env var is read at import time; this run must not write into recordings/
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    at = AppTest.from_file(os.path.join(root, "gui_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    at.radio[0].set_value("Sample call").run()
    sample = [s for s in at.selectbox if s.label == "Sample"][0]
    sample.set_value("B_speech_siren.wav").run()
    at.button(key="an_sample").click().run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    # headings as rendered by gui_app.py ("Emergency analysis" / "Acoustic evidence" never existed in the GUI)
    for heading in ("Transcript", "Incident summary", "Composite confidence score", "Component contributions",
                    "Acoustic signals", "Background / non-verbal events", "Conversational cues",
                    "Implicit help-seeking", "Protocol / RAG evidence", "Final dispatcher support",
                    "Technical details / debug"):
        assert heading in text, heading
    assert "UI TEST MODE" in text


def test_contextual_social_evasion_is_projected_into_crcs_implicit_component():
    """The CRCS implicit-help row uses ConversationAgent's auditable cues;
    the separate contextual-help display score remains outside CRCS."""
    from conversation_agent import ConversationAgent
    import risk_scoring

    transcript = (
        "D: 112, kya emergency hai?\n"
        "C: Hello Rahul! Bahut din ho gaye baat kiye hue. Kya kar rahe ho?\n"
        "D: Ma'am, can you tell me what is happening around you?\n"
        "C: Haan main ghar mein hoon. Tum aaj ghar aa rahe ho kya?\n"
        "D: Are you able to speak freely?\n"
        "C: Haan haan, sab normal hai. Waise tum kab aa rahe ho?\n"
        "D: What is your location?\n"
        "C: Second block, third cross, house number 28.\n"
        "D: Is anyone with you?\n"
        "C: Haan, woh yahin hain. Tum jaldi aa jaana, main bahar nahi aa sakti."
    )
    stage = ConversationAgent().analyze(transcript, use_llm=False)
    impl = stage["data"]["implicit_cues"]
    names = {c["cue"] for c in impl}
    assert "apparent_other_person_conversation" in names
    assert "repeated_evasion" in names
    scored = risk_scoring.score_implicit(stage, transcript)
    assert scored["status"] == "ok" and scored["score"] > 0
