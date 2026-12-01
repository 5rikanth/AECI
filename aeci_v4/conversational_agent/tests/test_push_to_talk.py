"""Hold-to-talk: key state endpoint, auto-release, and the engine's recording window (no microphone or model needed)."""
import json
import threading
import time
import types
import urllib.request

import numpy as np
import pytest

from aeci_agent.audio import ptt as P


def chunk(sec=0.1, amp=0.05):
    return (amp * np.sin(np.arange(int(16000 * sec)) / 3)).astype(np.float32)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_state_press_release_and_auto_release():
    c = Clock()
    s = P.PushToTalk(stale_s=1.5, clock=c)
    assert not s.is_down()
    s.press()
    assert s.is_down() and s.presses == 1
    c.t = 1.0
    s.press()                                          # heartbeat while held
    c.t = 2.4
    assert s.is_down()
    c.t = 2.6                                          # no heartbeat for >1.5 s -> released by itself
    assert not s.is_down()
    s.press()
    s.release()
    assert not s.is_down() and s.presses == 2


def test_http_endpoint_toggles_state_and_allows_the_page():
    st = P.PushToTalk()
    srv = P.ThreadingHTTPServer(("127.0.0.1", 0), P._handler(st))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/ptt"
    try:
        def post(b):
            r = urllib.request.urlopen(urllib.request.Request(url, data=b.encode(), method="POST",
                                                              headers={"Content-Type": "text/plain"}))
            assert r.headers["Access-Control-Allow-Origin"] == "*"
            return json.load(r)
        assert post("down")["down"] is True and st.is_down()
        assert json.load(urllib.request.urlopen(url))["down"] is True
        assert post("up")["down"] is False and not st.is_down()
        with pytest.raises(urllib.error.HTTPError):
            post("sideways")
    finally:
        srv.shutdown()


def test_page_script_targets_the_port_and_key():
    js = P.page_script(9999, "T")
    assert "http://127.0.0.1:9999/ptt" in js and 'KEY = "t"' in js and "typing(e)" in js and "keepalive" in js


def test_ensure_server_is_reused():
    ok1, _ = P.ensure_server(0)
    ok2, msg = P.ensure_server(P._server_port)
    assert ok1 and ok2 and "listening" in msg


# ------------------------------------------------------------------------------------------------- engine
def _engine(**ptt):
    from aeci_agent.audio.capture import MicCapture
    from aeci_agent.config import load_settings
    from aeci_agent.engine.live_engine import LiveEngine
    cfg = load_settings({"tts": {"enabled": False}, "services": {"model": {"enabled": False}},
                         "acoustic": {"enabled": False}, "bridge": {"enabled": False},
                         "audio": {"push_to_talk": {"enabled": True, **ptt}}})
    src = MicCapture.__new__(MicCapture)                # a MicCapture that never opens a device
    src.status, src.device_name = "running", "stub"
    src.start = src.stop = lambda: None
    src.read = lambda timeout=0.5: None
    analyzer = types.SimpleNamespace(tagger=types.SimpleNamespace(load=lambda: None), window_s=2.0, hop_s=0.5)
    asr = types.SimpleNamespace(name="stub", load=lambda: None, transcribe=lambda a: None)
    eng = LiveEngine(cfg, source=src, speak=False, analyzer=analyzer, asr=asr)
    eng.ptt = P.PushToTalk(stale_s=ptt.get("stale_s", 1.5))   # own state per test
    return eng


def feed(eng, n, sec=0.1):
    for _ in range(n):
        eng._ptt_step(chunk(sec))


def test_records_only_while_held_with_pre_and_post_roll():
    eng = _engine()
    feed(eng, 10)                                        # 1 s of audio before the key: not sent
    assert eng.asr_q.empty() and not eng._ptt_on
    eng.ptt.press()
    feed(eng, 20)                                        # 2 s held
    assert eng._ptt_on and eng.caller_speaking and eng.asr_q.empty()
    eng.ptt.release()
    feed(eng, 2)                                         # still inside the 0.3 s post-roll
    assert eng.asr_q.empty()
    feed(eng, 3)
    audio, _ = eng.asr_q.get_nowait()
    dur = len(audio) / 16000
    assert 2.4 <= dur <= 2.8, dur                        # 0.3 pre + 2.0 held + ~0.3-0.4 post
    assert not eng._ptt_on and not eng.caller_speaking
    feed(eng, 10)
    assert eng.asr_q.empty()                             # nothing after release


def test_vad_is_not_used_in_push_to_talk_mode():
    eng = _engine()
    called = []
    eng.segmenter.push = lambda x: called.append(len(x)) or []
    eng.source.status = "running"
    eng._process(np.zeros(3200, np.float32))
    assert all(n == 0 for n in called)


def test_short_tap_is_ignored():
    eng = _engine(min_s=0.8, pre_roll_s=0.0, post_roll_s=0.0)
    eng.ptt.press()
    feed(eng, 2)
    eng.ptt.release()
    feed(eng, 2)
    assert eng.asr_q.empty() and not eng._ptt_on
    assert any("too short" in l["text"] for l in eng.log)


def test_long_hold_is_sent_in_parts():
    eng = _engine(max_s=1.0)
    eng.ptt.press()
    feed(eng, 25)
    assert eng.asr_q.qsize() == 2 and eng._ptt_on       # 2 full parts sent, still recording


def test_key_press_interrupts_the_agent():
    eng = _engine()
    hit = []
    eng.speaker.interrupt = lambda: hit.append(1)
    eng.agent_speaking = True
    eng.ptt.press()
    feed(eng, 1)
    assert hit and eng.barged_in


def test_stuck_key_releases_itself():
    eng = _engine(stale_s=0.2)
    eng.ptt.press()
    feed(eng, 3)
    time.sleep(0.3)                                      # page stopped sending "down"
    feed(eng, 5)
    assert not eng._ptt_on and eng.asr_q.qsize() == 1


def test_file_mode_never_uses_push_to_talk(tmp_path):
    import soundfile as sf
    from aeci_agent.config import load_settings
    from aeci_agent.engine.live_engine import file_engine
    p = tmp_path / "a.wav"
    sf.write(p, np.zeros(32000, np.float32), 32000)
    cfg = load_settings({"tts": {"enabled": False}, "services": {"model": {"enabled": False}},
                         "audio": {"push_to_talk": {"enabled": True}}})
    analyzer = types.SimpleNamespace(tagger=types.SimpleNamespace(load=lambda: None), window_s=2.0, hop_s=0.5)
    eng = file_engine(str(p), cfg, analyzer=analyzer, asr=types.SimpleNamespace(name="none"))
    assert eng.ptt is None


def test_snapshot_reports_push_to_talk():
    eng = _engine()
    eng.ptt_status = "ready"
    eng.ptt.press()
    feed(eng, 1)
    p = eng.snapshot()["ptt"]
    assert p == {"enabled": True, "status": "ready", "recording": True, "key": "T", "port": 8766}


def test_conversation_panel_shows_the_hint_and_recording_state():
    from streamlit.testing.v1 import AppTest

    def app(snap):
        import sys
        sys.path.insert(0, "dashboard")
        import components as ui
        ui.conversation(snap)

    eng = _engine()
    for recording, text in ((False, "Hold T to talk"), (True, "Recording - release T to send")):
        snap = eng.snapshot()
        snap["ptt"]["recording"] = recording
        at = AppTest.from_function(app, args=(snap,)).run()
        assert not at.exception, at.exception
        assert any(text in m.value for m in at.markdown)


def test_push_to_talk_mode_does_not_load_the_vad_model():
    eng = _engine()
    assert type(eng.segmenter).__name__ == "_NoVAD" and eng.segmenter.push(chunk()) == []
    assert eng.snapshot()["vad_prob"] == 0.0


def test_memory_readout_and_warning():
    from aeci_agent.engine.live_engine import memory_status
    m = memory_status()
    assert m is None or (m["process_mb"] > 0 and m["system_total_mb"] >= m["system_available_mb"])
    from streamlit.testing.v1 import AppTest

    def app(snap):
        import sys
        sys.path.insert(0, "dashboard")
        import components as ui
        ui.memory_line(snap)
    low = {"memory": {"process_mb": 3000, "system_total_mb": 8192, "system_available_mb": 700, "system_percent": 91},
           "bridge": {"health": {"memory": {"process_mb": 2500}}}}
    at = AppTest.from_function(app, args=(low,)).run()
    assert not at.exception and at.warning and "computer free 0.7 of 8.0 GB" in at.warning[0].value
    ok = dict(low, memory=dict(low["memory"], system_available_mb=4000))
    at = AppTest.from_function(app, args=(ok,)).run()
    assert not at.warning and "bridge 2,500 MB" in at.caption[0].value
    assert not AppTest.from_function(app, args=({"memory": None},)).run().exception
