"""CPU-only tests: no GPU, no model downloads, no datasets needed."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from p2 import datasets as D          # noqa: E402
from p2 import fusion as F            # noqa: E402
from p2 import stress_model as SM     # noqa: E402
from p2.audio import windows          # noqa: E402
from p2.config import DEFAULTS        # noqa: E402
from p2.location import LocationStep, extract_location, parse_yes_no  # noqa: E402
from p2.scoring import fuse_with_ies  # noqa: E402

CFG = DEFAULTS


# ---------------------------------------------------------------- dataset parsing / labels
def test_cremad_parse():
    r = D.parse_cremad("1001_DFA_ANG_XX.wav")
    assert r["emotion"] == "anger" and r["label"] == 1 and r["speaker"] == "1001"
    assert D.parse_cremad("1002_IEO_NEU_XX.wav")["label"] == 0
    assert D.parse_cremad("1003_IEO_SAD_HI.wav")["label"] is None      # ambiguous: excluded from training
    assert D.parse_cremad("readme.wav") is None


def test_ravdess_parse():
    assert D.parse_ravdess("03-01-06-02-01-01-12.wav")["label"] == 1   # fearful
    assert D.parse_ravdess("03-01-02-01-01-01-12.wav")["label"] == 0   # calm
    assert D.parse_ravdess("03-01-04-01-01-01-12.wav")["label"] is None  # sad
    assert D.parse_ravdess("03-02-06-01-01-01-12.wav") is None         # song channel


def test_asvp_parse():
    scream = D.parse_asvp("03-02-06-02-01-110-02-02-02-16.wav")
    assert scream["kind"] == "nonverbal" and scream["label"] == 1 and scream["variant"] == "16"
    assert D.parse_asvp("03-02-04-01-01-110-02-02-02-14.wav")["label"] == 1      # crying
    assert D.parse_asvp("03-01-04-01-01-110-02-02-02-14.wav")["label"] is None   # sad speech
    assert D.parse_asvp("03-01-05-01-01-110-02-02-01-15.wav") is None            # Chinese speech
    assert D.parse_asvp("03-02-03-01-01-110-04-02-01-13.wav") is None            # baby
    assert D.parse_asvp("03-02-13-01-01-110-02-02-02-13.wav")["label"] is None   # breath: ambiguous
    assert D.parse_asvp("03-02-11-01-01-7-02-02-03-00.wav")["label"] == 1         # pain, any language


def test_split_is_speaker_level_and_stable():
    assert D.stable_split("cremad", "1001") == D.stable_split("cremad", "1001")
    splits = [D.stable_split("cremad", str(s)) for s in range(1001, 1092)]
    assert {"train", "val", "test"} <= set(splits)
    assert splits.count("train") > splits.count("test")


def test_manifest_on_fake_tree(tmp_path):
    cre = tmp_path / "cre"; cre.mkdir()
    for n in ["1001_DFA_ANG_XX", "1001_DFA_NEU_XX", "1002_DFA_SAD_XX"]:
        (cre / f"{n}.wav").write_bytes(b"")
    rav = tmp_path / "rav"; (rav / "Actor_01").mkdir(parents=True); (rav / "sub" / "Actor_01").mkdir(parents=True)
    for d in (rav / "Actor_01", rav / "sub" / "Actor_01"):
        (d / "03-01-05-01-01-01-01.wav").write_bytes(b"")
    rows, rep = D.build_manifest({"cremad": str(cre), "ravdess": str(rav), "asvp": str(tmp_path / "missing")})
    assert rep["cremad"]["usable"] == 3 and rep["cremad"]["stressed"] == 1
    assert rep["ravdess"]["files"] == 1                 # duplicate copy in the subfolder is ignored
    assert rep["asvp"]["status"] == "missing"
    p = tmp_path / "m.csv"
    D.write_manifest(rows, str(p))
    back = D.read_manifest(str(p))
    assert [r["label"] for r in back] == [r["label"] for r in rows]


def test_windows():
    assert windows(16000 * 3) == [(0, 48000)]
    w = windows(16000 * 20, max_s=8.0)
    assert w[0] == (0, 128000) and w[-1][1] == 320000


# ---------------------------------------------------------------- stress model training on synthetic features
def _synthetic(n, seed, layers=4, hidden=16):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, layers, hidden)).astype(np.float32)
    X[:, 2, 0] += 2.5 * y                                # only layer 2 carries the signal
    return X, y


def test_select_fit_save_load(tmp_path):
    X_tr, y_tr = _synthetic(300, 1)
    X_va, y_va = _synthetic(120, 2)
    (v, spec, C, clf), table = SM.select_and_fit(X_tr, y_tr, X_va, y_va, Cs=(0.1, 1.0), log=lambda *a: None)
    assert v > 0.85 and spec in (("layer", 2), ("mean_all", None), ("mean_mid", None))
    p_va = clf.predict_proba(SM.apply_spec(X_va, spec))[:, 1]
    th = {"balanced": SM.youden_threshold(y_va, p_va), "high_precision": SM.threshold_at_fpr(y_va, p_va, 0.05)}
    assert 0 <= th["balanced"] <= 1 and th["high_precision"] >= th["balanced"] - 1e-9
    SM.save_model(str(tmp_path), clf, spec, "fake/backbone", 8.0, th, {}, table, "note")
    b = SM.load_bundle(str(tmp_path))
    assert b["spec"] == tuple(spec)
    assert 0 <= SM.predict_from_embedding(b, X_va[0]) <= 1


def test_stress_model_wrapper_with_fake_embedder(tmp_path):
    X_tr, y_tr = _synthetic(200, 3)
    X_va, y_va = _synthetic(80, 4)
    (v, spec, C, clf), table = SM.select_and_fit(X_tr, y_tr, X_va, y_va, Cs=(1.0,), log=lambda *a: None)
    SM.save_model(str(tmp_path), clf, spec, "fake", 8.0, {"balanced": 0.5, "high_precision": 0.9}, {}, table, "n")

    class FakeEmb:
        def load(self): return self
        def unload(self): pass
        def embed(self, wav): return X_va[int(np.argmax(y_va))]       # a stressed example

    r = SM.StressModel(str(tmp_path), embedder=FakeEmb()).predict(np.zeros(16000, np.float32))
    assert r["status"] == "ok" and r["stressed"] is True


def test_extract_all_is_resumable(tmp_path):
    from p2.features import extract_all, load_features
    rows = [{"path": f"/x/{i}.wav", "dataset": "cremad"} for i in range(5)]
    calls = []

    class FakeEmb:
        def embed_file(self, p):
            calls.append(p)
            if p.endswith("3.wav"):
                raise IOError("broken file")
            return np.ones((2, 3))

    idf = lambda r: os.path.basename(r["path"])  # noqa: E731
    failed = extract_all(rows, FakeEmb(), str(tmp_path), idf, log=lambda *a: None)
    assert len(failed) == 1 and len(calls) == 5
    calls.clear()
    extract_all(rows, FakeEmb(), str(tmp_path), idf, log=lambda *a: None)
    assert calls == ["/x/3.wav"]                         # only the missing one is retried
    X, kept = load_features(rows, str(tmp_path), idf)
    assert X.shape == (4, 2, 3) and len(kept) == 4


# ---------------------------------------------------------------- fusion / decision
def _acoustic(scream=None, hazard=None, whisper=False, jump=None):
    ev = []
    if scream is not None:
        ev.append({"category": "distress", "label": "Screaming", "score": scream, "start_time": 1.0, "end_time": 2.0})
    if hazard is not None:
        ev.append({"category": "hazard", "label": "Gunshot, gunfire", "score": hazard, "start_time": 0.5, "end_time": 1.0})
    return {"events": {"status": "ok", "data": {"detected_events": ev}}, "possible_whisper_combined": whisper,
            "speech_change": {"status": "ok", "data": {"max_jump_db": jump}}}


def _stress(p, th=0.5, high=0.85):
    return {"status": "ok", "prob": p, "threshold": th, "high_threshold": high, "stressed": p >= th,
            "strongly_stressed": p >= high}


def _emotion(fear=0.0, anger=0.0, sad=0.0):
    return {"status": "ok", "data": {"scores": {"fear": fear, "anger": anger, "sad": sad, "neutral": 1 - fear - anger - sad},
                                     "top_label": "fear" if fear > 0.5 else "neutral"}}


def test_calm_call_no_action():
    cues = F.extract_cues(_stress(0.2), _emotion(0.05, 0.05), _acoustic(), CFG)
    d = F.decide(cues, CFG, _stress(0.2))
    assert d["decision"] == F.NO_ACTION and d["voice_score"] == 0.0


def test_scream_is_hard_trigger():
    cues = F.extract_cues(_stress(0.2), _emotion(), _acoustic(scream=0.7), CFG)
    d = F.decide(cues, CFG, _stress(0.2))
    assert d["decision"] == F.ESCALATE and any("Screaming" in t for t in d["triggers"])


def test_gunshot_is_hard_trigger():
    d = F.decide(F.extract_cues(None, None, _acoustic(hazard=0.6), CFG), CFG)
    assert d["decision"] == F.ESCALATE


def test_stress_plus_emotion_escalates_and_stress_alone_monitors():
    s = _stress(0.95)
    d = F.decide(F.extract_cues(s, _emotion(fear=0.8), _acoustic(), CFG), CFG, s)
    assert d["decision"] == F.ESCALATE
    s2 = _stress(0.75)
    d2 = F.decide(F.extract_cues(s2, _emotion(), _acoustic(), CFG), CFG, s2)
    assert d2["decision"] == F.MONITOR and "stressed voice" in d2["reasons"][0]


def test_unavailable_models_do_not_crash_or_count():
    cues = F.extract_cues({"status": "unavailable", "message": "not trained"}, None, {}, CFG)
    d = F.decide(cues, CFG)
    assert d["decision"] == F.NO_ACTION and "vocal_stress" in d["unavailable"] and "scream_or_cry" in d["unavailable"]


def test_noisy_or_math():
    cues = [{"name": "a", "available": True, "strength": 1.0, "weight": 0.5, "label": "a", "detail": ""},
            {"name": "b", "available": True, "strength": 1.0, "weight": 0.5, "label": "b", "detail": ""}]
    assert F.voice_score(cues) == 75.0


def test_aggregate_turns_takes_most_severe():
    t = [{"decision": F.MONITOR, "voice_score": 40}, {"decision": F.ESCALATE, "voice_score": 65},
         {"decision": F.NO_ACTION, "voice_score": 5}]
    a = F.aggregate_turns(t)
    assert a["decision"] == F.ESCALATE and a["per_turn_scores"] == [40, 65, 5]
    assert F.aggregate_turns([]) is None


# ---------------------------------------------------------------- integration with Pipeline 1's score
def test_fuse_with_ies():
    r = fuse_with_ies(40.0, 50.0, CFG)                  # 1 - 0.6*0.7 = 0.58
    assert r["fused_score"] == 58.0 and r["pipeline1_decision"] == F.MONITOR and r["fused_decision"] == F.ESCALATE
    assert fuse_with_ies(80.0, 0.0, CFG)["fused_score"] == 80.0      # calm voice never lowers clear text evidence
    assert fuse_with_ies(None, 100.0, CFG)["fused_score"] == 60.0
    assert fuse_with_ies(None, None, CFG)["fused_score"] is None


# ---------------------------------------------------------------- location step
@pytest.mark.parametrize("said,expected", [
    ("I am at MG Road near the metro station", "MG Road near the metro station"),
    ("Um, my address is 12 Church Street, Bangalore.", "12 Church Street, Bangalore"),
    ("We're outside Forum Mall please", "Forum Mall"),
    ("main Koramangala 5th block pe hoon", "Koramangala 5th block"),
    ("uh", None), ("", None),
])
def test_extract_location(said, expected):
    assert extract_location(said) == expected


@pytest.mark.parametrize("said,expected", [
    ("yes", True), ("Yes that's right", True), ("haan sahi hai", True), ("no", False),
    ("that's not right", False), ("nahi galat hai", False), ("hmm", None), ("", None)])
def test_yes_no(said, expected):
    assert parse_yes_no(said) is expected


class FakeASR:
    def __init__(self, answers, fail_on=None):
        self.answers, self.loaded, self.unloaded, self.fail_on = list(answers), 0, 0, fail_on

    def load(self):
        self.loaded += 1
        return {"status": "ok"}

    def transcribe(self, wav_path=None):
        if self.fail_on and wav_path == self.fail_on:
            raise RuntimeError("ASR crashed")
        return {"status": "ok", "data": {"text": self.answers.pop(0)}}

    def unload(self):
        self.unloaded += 1


def _step(asr, attempts=2):
    said = []
    n = {"i": 0}

    def listen(tag):
        n["i"] += 1
        return f"{tag}{n['i']}.wav"
    return LocationStep(lambda: asr, said.append, listen, max_attempts=attempts, log=lambda *a: None), said


def test_location_confirmed_and_asr_unloaded_once():
    asr = FakeASR(["I am at MG Road metro", "yes"])
    step, said = _step(asr)
    r = step.run()
    assert r["location"] == "MG Road metro" and r["confirmed"] and r["attempts"] == 1
    assert asr.loaded == 1 and asr.unloaded == 1 and r["asr"]["unloaded"]
    assert any("MG Road metro" in s for s in said)


def test_location_retry_after_no():
    asr = FakeASR(["I am at MG Road", "no", "Brigade Road", "yes"])
    r = _step(asr)[0].run()
    assert r["location"] == "Brigade Road" and r["confirmed"] and r["attempts"] == 2 and asr.loaded == 1


def test_location_asr_unloaded_even_on_crash():
    asr = FakeASR(["x"], fail_on="location1.wav")
    with pytest.raises(RuntimeError):
        _step(asr)[0].run()
    assert asr.unloaded == 1


def test_config_yaml_parses():
    from p2.config import load_config
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    assert cfg["datasets"]["cremad"].endswith("AudioWAV")
    assert set(cfg["fusion"]["weights"]) == set(F.CUE_TEXT)
    json.dumps(cfg)


def test_remap_state_dict():
    from p2.features import remap_state_dict
    model_keys = ["encoder.pos_conv_embed.conv.parametrizations.weight.original0",
                  "encoder.pos_conv_embed.conv.parametrizations.weight.original1", "feature_projection.projection.weight"]
    sd = {"wavlm.encoder.pos_conv_embed.conv.weight_g": 1, "wavlm.encoder.pos_conv_embed.conv.weight_v": 2,
          "wavlm.feature_projection.projection.weight": 3, "lm_head.weight": 4}
    out = remap_state_dict(sd, model_keys)
    assert out == {model_keys[0]: 1, model_keys[1]: 2, model_keys[2]: 3}


def test_fused_decision_is_most_severe():
    r = fuse_with_ies(0.0, 70.0, CFG, voice_decision=F.ESCALATE)       # no verbal emergency, very distressed voice
    assert r["fused_score_decision"] == F.MONITOR and r["fused_decision"] == F.ESCALATE
    r2 = fuse_with_ies(80.0, 0.0, CFG, voice_decision=F.NO_ACTION)     # clear verbal report, calm voice
    assert r2["fused_decision"] == F.ESCALATE


def test_rescore_p2_from_cache_applies_new_weights():
    sys.path.insert(0, os.path.join(ROOT, "compare"))
    import compare_pipelines as CP
    rec = {"cues": {"vocal_stress": 0.0, "emotion_distress": 0.0, "scream_or_cry": 0.0, "background_hazard": 0.0,
                    "whisper": 1.0, "loudness_jump": None}, "stress_prob": 0.2, "stress_thresholds": [0.39, 0.8]}
    cfg = json.loads(json.dumps(CFG))
    assert CP.rescore_p2(rec, cfg)["decision"] == F.MONITOR          # whisper alone, weight 0.4 -> score 40
    cfg["fusion"]["weights"]["whisper"] = 0.2
    out = CP.rescore_p2(rec, cfg)
    assert out["decision"] == F.NO_ACTION and out["voice_score"] == 20.0
    assert CP.rescore_p2({"error": "x"}, cfg) == {"error": "x"}


def test_apply_whisper_weight(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "compare"))
    import retune_fusion as RT
    p = tmp_path / "c.yaml"
    p.write_text(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8").read(), encoding="utf-8")
    RT.apply_weight(str(p), 0.2)
    from p2.config import load_config
    c = load_config(str(p))
    assert c["fusion"]["weights"]["whisper"] == 0.2 and c["fusion"]["weights"]["loudness_jump"] == 0.3
    assert "was 0.40" in p.read_text(encoding="utf-8")


@pytest.mark.parametrize("text,ok", [
    ("MG Road near the metro station", True), ("12 Church Street, Bangalore", True), ("Koramangala", True),
    ("Koramangala 5th block", True), ("Forum Mall", True),
    ("Okay! I bro i don't think the why is everything. Bro, I think I am panicking and can not do anything about it now", False),
    ("please help me someone is here", False), ("I don't know", False)])
def test_looks_like_location(text, ok):
    from p2.location import looks_like_location
    assert looks_like_location(text) is ok


def test_live_session_replay_rejects_panic_as_location():
    """Replays the 13 Nov live test: a panic sentence, then an unrelated (Hindi) confirmation, then a real place."""
    asr = FakeASR(["Okay! I bro i don't think the why is everything. Bro, I think I am panicking and can not do anything about it now.",
                   "I am at Koramangala 5th block near Forum Mall", "हमारे पास एक सरलता है", ])
    r = _step(asr, attempts=2)[0].run()
    assert r["location"] == "Koramangala 5th block near Forum Mall" and not r["confirmed"]
    assert r["transcripts"][0].get("rejected") and asr.unloaded == 1


def test_unclear_confirmation_asks_again():
    asr = FakeASR(["MG Road", "hmm", "MG Road metro", "yes"])
    r = _step(asr, attempts=2)[0].run()
    assert r["confirmed"] and r["location"] == "MG Road metro" and r["attempts"] == 2


@pytest.mark.parametrize("said,expected", [
    ("the mg road metro station please hurry up", "mg road metro station"),
    ("I am at Brigade Road, come fast", "Brigade Road"),
    ("Indiranagar 100 feet road jaldi aao", "Indiranagar 100 feet road")])
def test_extract_location_strips_urgency(said, expected):
    assert extract_location(said) == expected
