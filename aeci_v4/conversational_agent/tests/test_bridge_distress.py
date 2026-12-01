"""Voice-distress channel of BridgeLink against the fake bridge (no older project, GPU or model needed)."""
import threading
import time

import numpy as np
import pytest

from aeci_agent.bridge import BridgeClient, BridgeLink
from test_bridge_link import FakeBridge


def audio(sec=2.0, sr=16000):
    return (0.1 * np.sin(2 * np.pi * 200 * np.arange(int(sec * sr)) / sr)).astype("float32")


def wait(cond, t=5.0):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def fb():
    b = FakeBridge()
    yield b
    b.stop()


def mk(fb, **cfg):
    link = BridgeLink(BridgeClient(fb.url, 1.0, 5.0), {"retry_after_s": 0.2, "retry_backoff_s": 0.01, **cfg})
    link.start("s1")
    assert wait(lambda: link.status == "up")
    return link


def test_clip_is_analysed_and_shown(fb):
    fb.levels = {1: "indicated"}
    link = mk(fb)
    rec = link.submit_utterance_audio(audio(), "help", 0.9)
    assert rec["seq"] == 1
    assert wait(lambda: link.snapshot()["distress"]["analysed"] == 1)
    d = link.snapshot()["distress"]
    assert d["latest"]["level"] == "indicated" and d["peak"]["data"]["level"] == "indicated"
    assert d["latest"]["cues"][0]["id"] == "distress_sound"
    assert "_wav_b64" not in str(d)                       # the audio is not kept in the view
    link.finish()


def test_utterance_without_words_is_still_analysed(fb):
    link = mk(fb)
    link.submit_utterance_audio(audio(), "", None)
    assert wait(lambda: link.snapshot()["distress"]["analysed"] == 1)
    assert fb.distress_calls[0]["transcript"] is None
    link.finish()


def test_low_confidence_text_is_not_sent_as_transcript_but_audio_is(fb):
    link = mk(fb)
    link.submit_utterance_audio(audio(), "mumble mumble", 0.1)
    assert wait(lambda: link.snapshot()["distress"]["analysed"] == 1)
    assert fb.distress_calls[0]["transcript"] is None
    link.submit_utterance_audio(audio(), "a good transcript", 0.9)
    assert wait(lambda: link.snapshot()["distress"]["analysed"] == 2)
    assert fb.distress_calls[1]["transcript"] == "a good transcript"
    link.finish()


def test_short_clip_skipped(fb):
    link = mk(fb)
    rec = link.submit_utterance_audio(audio(0.2), "uh", 0.9)
    assert rec["mode"] == "skipped_short" and not getattr(fb, "distress_calls", [])
    link.finish()


def test_long_clip_is_cut(fb):
    link = mk(fb, distress_max_s=3.0)
    link.submit_utterance_audio(audio(10.0), "x", 0.9)
    assert wait(lambda: link.snapshot()["distress"]["analysed"] == 1)
    import base64
    import io
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(base64.b64decode(fb.distress_calls[0]["wav_b64"])))
    assert sr == 16000 and len(y) == 3 * 16000
    link.finish()


def test_peak_keeps_the_strongest_utterance(fb):
    fb.levels = {1: "none_detected", 2: "indicated", 3: "possible"}
    link = mk(fb)
    for _ in range(3):
        link.submit_utterance_audio(audio(), "x", 0.9)
    assert wait(lambda: link.snapshot()["distress"]["analysed"] == 3)
    assert link.snapshot()["distress"]["peak"]["data"]["level"] == "indicated"
    assert link.snapshot()["distress"]["latest"]["seq"] == 3
    link.finish()


def test_does_not_block_the_caller_thread(fb):
    link = mk(fb)
    fb.delay = 0.5
    t0 = time.time()
    for _ in range(3):
        link.submit_utterance_audio(audio(), "x", 0.9)
    assert time.time() - t0 < 0.3
    link.finish()


def test_bridge_down_marks_rules_only_and_does_not_raise(fb):
    link = mk(fb)
    fb.stop()
    for _ in range(4):
        link.submit_utterance_audio(audio(), "x", 0.9)
    assert wait(lambda: link.snapshot()["distress"]["rules_only"] >= 1)
    link.submit_utterance_audio(audio(), "x", 0.9)       # still must not raise
    link.finish()
    fb.__init__()                                        # restore for the fixture's stop()


def test_bridge_without_provider_is_reported(fb):
    fb.distress_status = 503
    link = mk(fb)
    link.submit_utterance_audio(audio(), "x", 0.9)
    assert wait(lambda: link.snapshot()["distress"]["available"] is False)
    rec = link.submit_utterance_audio(audio(), "x", 0.9)
    assert rec["mode"] == "rules_only"
    link.finish()


def test_queue_overflow_skips_newest_and_says_so(fb):
    fb.delay = 0.4
    link = mk(fb, distress_queue=2)
    modes = [link.submit_utterance_audio(audio(), "x", 0.9)["mode"] for _ in range(8)]
    assert "skipped_busy" in modes
    link.finish()


def test_disabled_by_config(fb):
    link = mk(fb, distress=False)
    assert link.submit_utterance_audio(audio(), "x", 0.9) is None
    assert link.snapshot()["distress"]["enabled"] is False


def test_export_has_clips_without_audio(fb):
    link = mk(fb)
    link.submit_utterance_audio(audio(), "x", 0.9)
    assert wait(lambda: link.snapshot()["distress"]["analysed"] == 1)
    ex = link.export()
    assert ex["distress"]["clips"][0]["level"] == "none_detected" and "_wav_b64" not in str(ex)
    link.finish()


# ------------------------------------------------------------------------------------------------- engine hook
def test_engine_sends_every_utterance_audio_even_when_asr_heard_nothing(fb, tmp_path):
    import json

    import numpy as np
    from test_bridge_link import _Res, _engine, wait_for
    fb.levels = {1: "indicated"}
    eng, scripted = _engine(fb.url, tmp_path)
    eng.bridge.start(eng.manager.state.session_id)
    assert wait_for(lambda: eng.bridge.status == "up")
    eng.running = True
    scripted += [_Res("", None), _Res("there is a fire in my kitchen", 0.9)]
    for _ in range(2):
        eng.asr_q.put((audio(2.0), 0.0))
    th = threading.Thread(target=eng._asr_loop, daemon=True)
    th.start()
    assert wait_for(lambda: eng.asr_q.empty() and not eng.asr_busy, 10)
    eng.running = False
    th.join(timeout=3)
    assert wait_for(lambda: eng.bridge.snapshot()["distress"]["analysed"] == 2)
    assert [b["seq"] for b in fb.distress_calls] == [1, 2]
    assert fb.distress_calls[0]["transcript"] is None
    # the words-only path is untouched: only the utterance with words became an incident turn
    assert [b["caller_text"] for p, b in fb.requests if p == "/turn"] == ["there is a fire in my kitchen"]
    snap = eng.snapshot()
    assert snap["bridge"]["distress"]["peak"]["data"]["level"] == "indicated"
    eng.save()
    saved = json.load(open(f"{tmp_path}/{eng.manager.state.session_id}/extra.json", encoding="utf-8"))
    assert len(saved["bridge"]["distress"]["clips"]) == 2
