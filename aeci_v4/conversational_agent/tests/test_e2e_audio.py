"""End-to-end AUDIO tests: spoken caller audio (a real human recording, and Windows SAPI voices for scripted lines)
mixed with real event recordings -> acoustic detector + faster-whisper ASR -> dialogue manager / live engine.

These avoid relying only on hardcoded transcripts. SAPI speech is synthetic (clean, American English), so ASR accuracy
here is optimistic compared with real callers.
"""
import os
import time

import numpy as np
import pytest

from conftest import CLIPS, MIX, SPEECH_EN, need
from aeci_agent.audio.io import load_audio, resample

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def tts():
    from aeci_agent.tts.speaker import SapiTTS
    t = SapiTTS("David", 170)
    try:
        t.synthesize("test")
    except Exception as e:
        pytest.skip(f"SAPI TTS unavailable: {e}")
    return t


def spoken(tts, text, sr=32000):
    y, s = tts.synthesize(text)
    return resample(y, s, sr) * 0.6


def mix_after(speech32, event32, gap_s=0.3, rel_db=0.0):
    e = event32 / (np.sqrt(np.mean(event32 ** 2)) + 1e-9) * np.sqrt(np.mean(speech32 ** 2)) * 10 ** (rel_db / 20)
    out = np.concatenate([speech32, np.zeros(int(gap_s * 32000), np.float32), e, np.zeros(16000, np.float32)])
    return np.clip(out, -1, 1).astype(np.float32)


def caller_turn(asr, analyzer, m, audio32):
    events = analyzer.analyze(audio32).events
    res = asr.transcribe(resample(audio32, 32000, 16000))
    return m.handle_caller_utterance(res.text, res.confidence, events=events), res, events


def test_asr_real_human_recording(asr):
    res = asr.transcribe(load_audio(need(SPEECH_EN), 16000))
    t = res.text.lower()
    assert "railway station" in t and "following me" in t
    assert res.confidence and res.confidence > 0.5


def test_asr_speech_with_rain_background(asr):
    """Item 8: speech with background noise (real rain, equal level) is still understood."""
    res = asr.transcribe(load_audio(need(os.path.join(MIX, "speech_rain_snr+0.wav")), 16000))
    assert "railway station" in res.text.lower() or "help" in res.text.lower()


def test_e2e_pizza_coded_audio(asr, analyzer, manager, tts):
    m = manager()
    t, res, _ = caller_turn(asr, analyzer, m, spoken(tts, "I need a pizza. The address is House number 681, "
                                                          "Bengaluru. There are two of us."))
    assert "pizza" in res.text.lower()
    assert t.question_id == "coded_check", (res.text, t.text)
    t, res, _ = caller_turn(asr, analyzer, m, spoken(tts, "I am somewhere unsafe."))
    assert m.state.classification == "likely_emergency" and m.state.emergency_type == "coded_distress"


def test_e2e_normal_order_audio(asr, analyzer, manager, tts):
    m = manager()
    t, res, events = caller_turn(asr, analyzer, m, spoken(tts, "I want to order two pizzas to my house."))
    assert not events or not any(e.category in ("violence", "distress") for e in events)
    assert m.state.classification == "no_emergency_indicated", res.text
    assert t.question_id == "non_emergency_check"


def test_e2e_gunfire_audio(asr, analyzer, manager, tts):
    shot = load_audio(need(os.path.join(CLIPS, "gunshot_9mm_commons.wav")), 32000)
    audio = mix_after(spoken(tts, "I am at home. I don't know what is happening."), shot)
    m = manager()
    t, res, events = caller_turn(asr, analyzer, m, audio)
    assert any(e.group == "gunshot" for e in events)
    assert t.question_id == "acoustic_gunshot", (res.text, [(e.group, e.confidence) for e in events])
    t, _, _ = caller_turn(asr, analyzer, m, spoken(tts, "Yes."))
    assert m.state.immediate_danger.value is True and m.state.emergency_type == "gunfire"


def test_e2e_everything_fine_with_glass_audio(asr, analyzer, manager, tts):
    import csv
    from conftest import ESC
    rows = [r for r in csv.DictReader(open(need(os.path.join(ESC, "meta", "esc50.csv"))))
            if r["category"] == "glass_breaking"]
    glass = load_audio(os.path.join(ESC, "audio", rows[0]["filename"]), 32000)
    audio = mix_after(spoken(tts, "Everything is fine. I just need someone to come quickly."), glass)
    m = manager()
    t, res, events = caller_turn(asr, analyzer, m, audio)
    assert any(e.group == "glass_breaking" for e in events)
    assert t.question_id == "acoustic_violence" and "glass" in t.text


def test_live_engine_on_real_recording(settings, analyzer, asr, tmp_path):
    """The full live engine (VAD turn-taking, ASR, dialogue, session saving) on a real human recording."""
    from aeci_agent.engine.live_engine import file_engine
    s = dict(settings)
    s["storage"] = {"sessions_dir": str(tmp_path)}
    eng = file_engine(need(SPEECH_EN), s, speed=0.0, speak=False, analyzer=analyzer, asr=asr)
    eng.start()
    deadline = time.time() + 120
    while eng.status == "running" and time.time() < deadline:
        time.sleep(0.2)
    eng.stop(save=True)
    st = eng.manager.state
    callers = [t.text.lower() for t in st.transcript if t.speaker == "caller"]
    assert any("railway station" in c for c in callers), callers
    agent = [t for t in st.transcript if t.speaker == "agent"]
    assert len(agent) >= 2                                   # greeting + a question
    assert st.classification in ("possible_emergency", "likely_emergency")
    assert (tmp_path / st.session_id / "incident_summary.json").exists()
    assert (tmp_path / st.session_id / "recording_32k.wav").exists()


def test_tts_and_interruptible_playback(tts):
    from aeci_agent.tts.speaker import Player
    y, sr = tts.synthesize("Are you in immediate danger?")
    assert len(y) / sr > 0.8
    p = Player()
    quiet = (y * 0.05).astype(np.float32)
    t0 = time.time()
    p.play(np.tile(quiet, 4), sr)
    time.sleep(0.3)
    p.stop()
    p.wait(2)
    if p.error:
        pytest.skip(f"no audio output device: {p.error}")
    assert p.interrupted and time.time() - t0 < 1.5


def test_full_flow_audio_to_dashboard(settings, analyzer, asr, tts, tmp_path):
    """Audio -> detection -> conversation -> incident extraction -> service recommendation -> dashboard.
    Caller speech (SAPI) followed by real synthetic smoke-alarm beeps, through the live engine (VAD + ASR)."""
    import soundfile as sf
    from streamlit.testing.v1 import AppTest
    from conftest import FIX, ROOT
    from aeci_agent.engine.live_engine import file_engine
    alarm = load_audio(need(os.path.join(FIX, "E2_speech_smoke_alarm_synth.wav")), 32000)[int(8 * 32000):int(14 * 32000)]
    speech = spoken(tts, "There is a fire in my kitchen and there is smoke everywhere.")
    audio = np.concatenate([speech, np.zeros(16000, np.float32), alarm, np.zeros(32000, np.float32)])
    path = str(tmp_path / "fire_call.wav")
    sf.write(path, audio, 32000)
    s = dict(settings)
    s["storage"] = {"sessions_dir": str(tmp_path / "sessions")}
    eng = file_engine(path, s, speed=0.0, speak=False, analyzer=analyzer, asr=asr)
    eng.start()
    deadline = time.time() + 120
    while eng.status == "running" and time.time() < deadline:
        time.sleep(0.2)
    snap = eng.snapshot()
    assert any(e["group"] == "smoke_fire_alarm" for e in snap["events"])             # detection
    assert any("fire" in t["text"].lower() for t in snap["transcript"] if t["speaker"] == "caller")   # ASR
    rec = snap["summary"]["service_recommendation"]                                  # recommendation
    assert rec["primary"] == "fire_rescue", rec
    at = AppTest.from_file(os.path.join(ROOT, "dashboard", "app.py"), default_timeout=120)
    at.session_state["engine"] = eng
    at.run()
    assert not at.exception
    text = " ".join(str(m.value) for m in at.markdown)
    assert "Fire and Rescue" in text and "awaiting human confirmation" in text.lower()   # dashboard card
    eng.stop(save=False)
