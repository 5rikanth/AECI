"""Tests for the /distress path of aeci_bridge.py.

* Fake-provider tests: protocol (idempotency, validation, errors, temp-file cleanup, aggregate peak, HTTP route).
* Real-code tests: the OLDER AcousticAgent + distress_agent run unchanged on real recordings from the older
  project (VAD / loudness / pitch / prosody are real). PANNs weights are NOT in the sandbox, so the scream / crying
  cue is tested with a PANNs STAND-IN (the older project's own test technique); that proves the wiring and the
  rule, not PANNs accuracy. Skipped when the older folder is not found (set AECI_OLD_DIR).
"""
import base64
import glob
import io
import json
import os
import sys
import urllib.request

import numpy as np
import pytest
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import aeci_bridge as B  # noqa: E402

OLD_DIR = os.environ.get("AECI_OLD_DIR") or "/home/claude/r3/aeci_fixed_merged"
HAVE_OLD = os.path.exists(os.path.join(OLD_DIR, "acoustic_agent.py"))


def wav_b64(seconds=2.0, sr=16000, amp=0.1):
    y = (amp * np.sin(2 * np.pi * 200 * np.arange(int(seconds * sr)) / sr)).astype("float32")
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


class FakeProvider:
    def __init__(self):
        self.calls, self.paths, self.level = [], [], "possible"

    def __call__(self, path, transcript):
        assert os.path.exists(path)
        self.paths.append(path)
        self.calls.append(transcript)
        if transcript == "BOOM":
            raise RuntimeError("acoustic exploded")
        data = {"level": self.level, "label": "x", "points": 2, "cues": [{"id": "rapid_speech", "strength": "weak"}],
                "context_cues": [], "caveats": []}
        return {"status": "ok", "data": data}, {"status": "ok", "volume": {"status": "ok", "data": {"active_speech_dbfs": -20.0}}}


@pytest.fixture
def core():
    fp = FakeProvider()
    c = B.BridgeCore(lambda: None, distress_provider=fp)
    c.fp = fp
    return c


def test_distress_returns_level_and_cleans_temp_file(core):
    r = core.distress("s1", 1, wav_b64(), "help help")
    assert r["distress"]["data"]["level"] == "possible"
    assert r["acoustic"]["active_speech_dbfs"] == -20.0
    assert core.fp.calls == ["help help"]
    assert not os.path.exists(core.fp.paths[0])


def test_empty_transcript_is_passed_as_none(core):
    core.distress("s1", 1, wav_b64(), "   ")
    assert core.fp.calls == [None]


def test_same_seq_is_not_analysed_twice(core):
    a = core.distress("s1", 1, wav_b64(), "x")
    b = core.distress("s1", 1, wav_b64(), "x")
    assert b["duplicate"] is True and len(core.fp.calls) == 1 and a["distress"] == b["distress"]


@pytest.mark.parametrize("bad,code", [("!!!notbase64", 400), ("", 400), (base64.b64encode(b"x" * 200).decode(), 400)])
def test_bad_audio_is_rejected(core, bad, code):
    with pytest.raises(B.BridgeError) as e:
        core.distress("s1", 1, bad, "x")
    assert e.value.code == code and core.fp.calls == []


def test_bad_seq_and_session(core):
    for sid, seq in [("", 1), ("s", 0), ("s", "1")]:
        with pytest.raises(B.BridgeError) as e:
            core.distress(sid, seq, wav_b64(), "x")
        assert e.value.code == 400


def test_no_provider_is_503():
    c = B.BridgeCore(lambda: None)
    with pytest.raises(B.BridgeError) as e:
        c.distress("s", 1, wav_b64(), None)
    assert e.value.code == 503 and e.value.kind == "distress_unavailable"


def test_provider_error_is_500_not_cached_and_file_removed(core):
    with pytest.raises(B.BridgeError) as e:
        core.distress("s1", 1, wav_b64(), "BOOM")
    assert e.value.code == 500
    assert not os.path.exists(core.fp.paths[0])
    r = core.distress("s1", 1, wav_b64(), "fine")        # the same seq can be retried after a failure
    assert r["distress"]["status"] == "ok"


@pytest.mark.skipif(not HAVE_OLD, reason="older project not found")
def test_peak_is_the_strongest_utterance_via_real_aggregate():
    fp = FakeProvider()
    c = B.BridgeCore(lambda: None, distress_provider=fp)
    B.add_old_project_to_path(OLD_DIR)
    fp.level = "none_detected"
    c.distress("s", 1, wav_b64(), "a")
    fp.level = "indicated"
    c.distress("s", 2, wav_b64(), "b")
    fp.level = "possible"
    r = c.distress("s", 3, wav_b64(), "c")
    assert r["peak"]["data"]["level"] == "indicated" and r["peak"]["data"]["peak_turn"] == 2
    assert r["peak"]["data"]["turns_assessed"] == 3


def test_distress_does_not_wait_for_the_incident_model_lock(core):
    with core.lock:                                       # a slow incident turn is running
        r = core.distress("s1", 1, wav_b64(), "x")
    assert r["ok"]


def test_http_route_and_health():
    fp = FakeProvider()
    c = B.BridgeCore(lambda: None, distress_provider=fp)
    srv = B.BridgeServer(c, "127.0.0.1", 0)
    srv.start_background()
    try:
        base = f"http://127.0.0.1:{srv.port}"
        h = json.load(urllib.request.urlopen(base + "/health"))
        assert h["distress"] is True
        req = urllib.request.Request(base + "/distress", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"session_id": "s", "seq": 1, "wav_b64": wav_b64(), "transcript": "hi"}).encode())
        d = json.load(urllib.request.urlopen(req))
        assert d["ok"] and d["distress"]["data"]["level"] == "possible"
    finally:
        srv.shutdown()


# ------------------------------------------------------------------------- the OLDER code, unchanged
REC = sorted(glob.glob(os.path.join(OLD_DIR, "recordings", "*master16k.wav")))
REC = [f for f in REC if 3 < sf.info(f).duration < 25][:2]


def _b64_file(path):
    return base64.b64encode(open(path, "rb").read()).decode()


@pytest.mark.skipif(not (HAVE_OLD and REC), reason="older project / recordings not found")
def test_real_older_code_on_real_recording():
    c = B.BridgeCore(lambda: None, distress_provider=B.make_distress_provider(OLD_DIR))
    r = c.distress("s", 1, _b64_file(REC[0]), "help there is a man in my house please come fast")
    assert r["distress"]["status"] == "ok"
    assert r["distress"]["data"]["level"] in ("none_detected", "possible", "indicated")
    assert r["acoustic"]["speech_duration_s"] and r["acoustic"]["speech_duration_s"] > 0.5
    assert r["acoustic"]["active_speech_dbfs"] is not None


@pytest.mark.skipif(not (HAVE_OLD and REC), reason="older project / recordings not found")
def test_scream_cue_fires_with_panns_stand_in():
    B.add_old_project_to_path(OLD_DIR)
    from acoustic_agent import AcousticAgent, read_labels
    sys.path.insert(0, os.path.join(OLD_DIR, "tests"))
    from fakes import oracle_tagging_model
    labels = read_labels()
    dur = sf.info(REC[0]).duration
    sched = [("Screaming", 0.5, min(dur, 3.0), 0.85)]
    agent = AcousticAgent(verbose=False, tagging_model=oracle_tagging_model(labels, sched), labels=labels)
    c = B.BridgeCore(lambda: None, distress_provider=B.make_distress_provider(OLD_DIR, agent=agent))
    r = c.distress("s", 1, _b64_file(REC[0]), None)
    data = r["distress"]["data"]
    ids = [x["id"] for x in data["cues"]]
    assert "distress_sound" in ids, (ids, r["acoustic"])
    sound = next(x for x in data["cues"] if x["id"] == "distress_sound")
    assert sound["strength"] == "strong" and "Screaming" in sound["value"]["labels"]
    assert data["points"] >= 3 and data["level"] in ("possible", "indicated")   # the older rule: >=2 possible, >=4 indicated
    assert r["peak"]["data"]["level"] == data["level"]
