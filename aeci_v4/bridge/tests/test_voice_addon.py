"""AECI v3: Pipeline 2 voice add-on inside the bridge's /distress path (fakes only: no models, no GPU)."""
import base64
import io
import os
import sys

import numpy as np
import pytest
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import aeci_bridge as B  # noqa: E402
from voice_addon import fusion  # noqa: E402
from voice_addon.scorer import VoiceScorer, call_level, load_settings  # noqa: E402


def wav_b64(seconds=2.0, sr=16000):
    y = (0.1 * np.sin(2 * np.pi * 200 * np.arange(int(seconds * sr)) / sr)).astype("float32")
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


class FakeStress:
    def __init__(self, p):
        self.p = p

    def predict(self, wav):
        return {"status": "ok", "prob": self.p, "threshold": 0.39, "high_threshold": 0.8,
                "stressed": self.p >= 0.39, "strongly_stressed": self.p >= 0.8}


class FakeEmotion:
    def __init__(self, fear):
        self.fear = fear

    def analyze_array(self, wav, sr):
        return {"status": "ok", "data": {"scores": {"fear": self.fear, "anger": 0.0, "sad": 0.0}, "top_label": "fear"}}


def acoustic(scream=None):
    ev = [{"category": "distress", "label": "Screaming", "score": scream, "start_time": 0, "end_time": 1}] if scream else []
    return {"events": {"status": "ok", "data": {"detected_events": ev}}, "possible_whisper_combined": False,
            "speech_change": {"status": "ok", "data": {"max_jump_db": 2.0}}}


def test_settings_load_and_whisper_weight():
    cfg = load_settings()
    assert cfg["fusion"]["weights"]["whisper"] == 0.25
    assert cfg["stress_model_dir"].endswith("models")


def test_scorer_calm_and_distressed(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, np.zeros(16000, np.float32), 16000)
    calm = VoiceScorer(load_settings(), log=lambda *a: None, stress_model=FakeStress(0.1), emotion_agent=FakeEmotion(0.05))
    r = calm.score(str(p), acoustic())
    assert r["status"] == "ok" and r["decision"] == fusion.NO_ACTION
    hot = VoiceScorer(load_settings(), log=lambda *a: None, stress_model=FakeStress(0.95), emotion_agent=FakeEmotion(0.9))
    r2 = hot.score(str(p), acoustic(scream=0.7))
    assert r2["decision"] == fusion.ESCALATE and r2["triggers"]


def test_scorer_never_raises_on_bad_file():
    s = VoiceScorer(load_settings(), log=lambda *a: None, stress_model=FakeStress(0.5), emotion_agent=FakeEmotion(0.1))
    assert s.score("/no/such/file.wav", {})["status"] == "error"


class FakeProvider3:
    def __init__(self):
        self.p = [0.1, 0.95, 0.2]

    def __call__(self, path, transcript):
        p = self.p.pop(0)
        dec = fusion.ESCALATE if p > 0.9 else fusion.NO_ACTION
        voice = {"status": "ok", "voice_score": 90.0 if p > 0.9 else 5.0, "decision": dec, "reasons": ["x"],
                 "triggers": [], "action": fusion.ACTIONS[dec]}
        return {"status": "ok", "data": {"level": "possible"}}, {"status": "ok"}, voice


def test_distress_endpoint_returns_voice_and_call_level():
    c = B.BridgeCore(lambda: None, distress_provider=FakeProvider3(), voice_status=lambda: {"loaded": True})
    r1 = c.distress("s", 1, wav_b64(), None)
    assert r1["voice"]["decision"] == fusion.NO_ACTION and r1["voice_call"]["decision"] == fusion.NO_ACTION
    r2 = c.distress("s", 2, wav_b64(), None)
    r3 = c.distress("s", 3, wav_b64(), None)
    assert r3["voice"]["decision"] == fusion.NO_ACTION
    assert r3["voice_call"]["decision"] == fusion.ESCALATE and r3["voice_call"]["per_turn_scores"] == [5.0, 90.0, 5.0]
    assert c.distress("s", 2, wav_b64(), None)["duplicate"] is True
    assert c.health()["voice"] == {"loaded": True}


def test_old_two_value_provider_still_works():
    c = B.BridgeCore(lambda: None, distress_provider=lambda p, t: ({"status": "ok", "data": {}}, {"status": "ok"}))
    r = c.distress("s", 1, wav_b64(), None)
    assert "voice" not in r and r["ok"]


def test_call_level_ignores_errors():
    assert call_level([{"status": "error"}]) is None
    a = call_level([{"status": "ok", "decision": fusion.MONITOR, "voice_score": 40},
                    {"status": "error"}])
    assert a["decision"] == fusion.MONITOR


# ---------------------------------------------------------------- 14 Nov 2026: fine-tuned PANNs, add-only evidence
def ft(scores, th=0.5):
    return {"status": "ok", "data": {"scores": scores, "thresholds": {c: th for c in scores},
                                     "times": {c: [1.0, 3.0] for c in scores}}}


def _cue(cues, name):
    return next(c for c in cues if c["name"] == name)


def test_fine_tuned_panns_raises_hazard_cue_when_original_missed_it():
    cues = fusion.extract_cues(None, None, acoustic(), load_settings(), hazard_ft=ft({"fire": 0.8, "scream_cry": 0.1}))
    hz = _cue(cues, "background_hazard")
    assert hz["strength"] == 0.8 and "fine-tuned PANNs: fire" in hz["detail"]
    assert _cue(cues, "scream_or_cry")["strength"] == 0.0          # below its threshold: no change


def test_fine_tuned_panns_never_lowers_an_original_detection():
    base = fusion.extract_cues(None, None, acoustic(scream=0.9), load_settings())
    withft = fusion.extract_cues(None, None, acoustic(scream=0.9), load_settings(),
                                 hazard_ft=ft({"scream_cry": 0.6, "fire": 0.0}))
    assert _cue(withft, "scream_or_cry")["strength"] == _cue(base, "scream_or_cry")["strength"] == 0.9
    assert fusion.voice_score(withft) >= fusion.voice_score(base)


def test_unavailable_fine_tuned_model_changes_nothing():
    a = fusion.extract_cues(None, None, acoustic(scream=0.4), load_settings())
    for bad in (None, {"status": "unavailable", "message": "no model"}, {"status": "error", "message": "x"}):
        b = fusion.extract_cues(None, None, acoustic(scream=0.4), load_settings(), hazard_ft=bad)
        assert a == b


def test_scorer_runs_without_the_fine_tuned_model(tmp_path):
    cfg = load_settings()
    cfg["hazard_ft"] = {"enabled": True, "model": str(tmp_path / "missing.pt")}
    s = VoiceScorer(cfg, log=lambda *a: None, stress_model=FakeStress(0.1), emotion_agent=FakeEmotion(0.05))
    p = tmp_path / "a.wav"
    sf.write(p, np.zeros(16000, np.float32), 16000)
    r = s.score(str(p), acoustic())
    assert r["status"] == "ok" and r["decision"] == fusion.NO_ACTION and r["hazard_ft"] is None


# ---------------------------------------------------------------- 15 Nov 2026: no stress / emotion on near-silent clips
def _wav(tmp_path, amp, name):
    t = np.arange(32000) / 16000
    p = tmp_path / name
    sf.write(p, (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 16000)
    return str(p)


def _no_speech(ac):
    return dict(ac, silence={"status": "ok", "data": {"speech_duration_s": 0}})


def test_quiet_clip_with_no_speech_does_not_run_stress_or_emotion(tmp_path):
    s = VoiceScorer(load_settings(), log=lambda *a: None, stress_model=FakeStress(0.99), emotion_agent=FakeEmotion(0.9))
    r = s.score(_wav(tmp_path, 0.005, "quiet.wav"), _no_speech(acoustic()))       # about -49 dBFS, no speech found
    assert r["status"] == "ok" and r["decision"] == fusion.NO_ACTION
    assert r["speech_gate"]["usable"] is False and "microphone" in r["speech_gate"]["reason"]
    stress = next(c for c in r["cues"] if c["name"] == "vocal_stress")
    assert not stress["available"] and "microphone" in stress["detail"]


def test_quiet_clip_still_escalates_on_a_scream(tmp_path):
    s = VoiceScorer(load_settings(), log=lambda *a: None, stress_model=FakeStress(0.99), emotion_agent=FakeEmotion(0.9))
    r = s.score(_wav(tmp_path, 0.005, "quiet2.wav"), _no_speech(acoustic(scream=0.8)))
    assert r["decision"] == fusion.ESCALATE                                       # PANNs evidence is not gated


def test_normal_level_clip_is_scored_even_if_vad_missed_it(tmp_path):
    s = VoiceScorer(load_settings(), log=lambda *a: None, stress_model=FakeStress(0.99), emotion_agent=FakeEmotion(0.9))
    r = s.score(_wav(tmp_path, 0.3, "loud.wav"), _no_speech(acoustic()))           # about -13 dBFS
    assert r["speech_gate"]["usable"] is True and r["decision"] == fusion.ESCALATE
