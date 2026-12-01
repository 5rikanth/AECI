"""Bridge link + client + engine hook, tested against a fake HTTP server that behaves like bridge/aeci_bridge.py.
No older project, GPU or model is needed.  Run:  python -m pytest -q tests/test_bridge_link.py
"""
import json
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from aeci_agent.bridge import BridgeClient, BridgeError, BridgeLink, build_bridge_link


class FakeBridge:
    """Same protocol as aeci_bridge.py: contiguous seq, idempotent turns, replay, 409 for unknown session / bad seq."""

    def __init__(self):
        self.sessions = {}                       # sid -> {"last": int, "cache": {}, "events": []}
        self.requests = []                       # (path, body)
        self.delay = 0.0
        self.mode = "ok"                         # ok | garbage | http500 | drop
        self.lock = threading.Lock()
        fb = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code, obj, raw=None):
                body = raw if raw is not None else json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    return self._send(200, {"ok": True, "schema": 1})
                self._send(404, {"ok": False})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                with fb.lock:
                    fb.requests.append((self.path, body))
                if fb.mode == "garbage":
                    return self._send(200, None, raw=b"<html>not json</html>")
                if fb.mode == "http500":
                    return self._send(500, {"ok": False, "error": "internal", "message": "boom"})
                if fb.mode == "drop":
                    self.close_connection = True
                    return
                time.sleep(fb.delay)
                if self.path == "/session":
                    return self._send(*fb.create(body))
                if self.path == "/turn":
                    return self._send(*fb.turn(body))
                if self.path == "/distress":
                    return self._send(*fb.distress(body))
                if self.path == "/finish":
                    return self._send(200, {"ok": True, "assessment": {"emergency_type": "final"}})
                self._send(404, {"ok": False})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def distress(self, b):
        """Fake /distress: level comes from `self.levels[seq]` (default none_detected); `self.distress_status` can force 503."""
        if getattr(self, "distress_status", 200) == 503:
            return 503, {"ok": False, "error": "distress_unavailable", "message": "no provider"}
        with self.lock:
            self.distress_calls = getattr(self, "distress_calls", [])
            self.distress_calls.append(b)
            lv = getattr(self, "levels", {}).get(b["seq"], "none_detected")
            data = {"level": lv, "label": lv, "points": {"indicated": 4, "possible": 2}.get(lv, 0),
                    "cues": [{"id": "distress_sound", "strength": "strong", "detail": "heard Screaming"}] if lv != "none_detected" else [],
                    "context_cues": [], "caveats": ["c"]}
            self.dpeak = max(getattr(self, "dpeak", (0, "none_detected", b["seq"])),
                             ({"none_detected": 0, "possible": 1, "indicated": 2}[lv], lv, b["seq"]))
            peak = {"status": "ok", "data": {"level": self.dpeak[1], "peak_turn": self.dpeak[2], "turns_assessed": b["seq"]}}
        return 200, {"ok": True, "session_id": b["session_id"], "seq": b["seq"], "elapsed_s": 0.1,
                     "distress": {"seq": b["seq"], "status": "ok", "message": None, "data": data}, "peak": peak,
                     "acoustic": {"status": "ok", "active_speech_dbfs": -20.0}}

    def create(self, body):
        with self.lock:
            rep = body.get("replay") or []
            n = sum(1 for t in rep if t["speaker"] == "caller")
            self.sessions[body["session_id"]] = {"last": n, "cache": {}, "events": list(rep)}
        return 200, {"ok": True, "replayed_caller_turns": n, "assessment": {"emergency_type": "replayed", "n": n}}

    def turn(self, b):
        with self.lock:
            s = self.sessions.get(b["session_id"])
            if s is None:
                return 409, {"ok": False, "error": "unknown_session", "message": "unknown"}
            if b["seq"] in s["cache"]:
                return 200, dict(s["cache"][b["seq"]], duplicate=True)
            if b["seq"] != s["last"] + 1:
                return 409, {"ok": False, "error": "bad_seq", "message": "bad"}
            s["last"] = b["seq"]
            s["events"] += [{"speaker": "agent", "text": a} for a in b["agent_texts"]] + [{"speaker": "caller", "text": b["caller_text"]}]
            r = {"ok": True, "seq": b["seq"], "duplicate": False, "bridge_elapsed_s": 0.1,
                 "assessment": {"emergency_type": "personal_safety", "seq": b["seq"], "recommended_services": ["police"],
                                "next_questions": getattr(self, "next_q", {}).get(b["seq"]),
                                **getattr(self, "extra", {})}}
            if b["seq"] in getattr(self, "fail_seqs", ()):
                return 500, {"ok": False, "error": "pipeline_error", "message": "boom"}
            s["cache"][b["seq"]] = r
            return 200, r


@pytest.fixture
def fb():
    f = FakeBridge()
    yield f
    f.stop()


def make_link(url, **kw):
    cfg = {"enabled": True, "url": url, "connect_timeout_s": 1.0, "turn_timeout_s": 3.0, "retries": 1,
           "retry_after_s": 0.3, "retry_backoff_s": 0.05, "max_failures": 2}
    cfg.update(kw)
    return BridgeLink(BridgeClient(cfg["url"], cfg["connect_timeout_s"], cfg["turn_timeout_s"]), cfg)


def wait_for(cond, timeout=8.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def settle(link, n):
    assert wait_for(lambda: all(r["mode"] != "queued" for r in link.records[:n]) and len(link.records) >= n), link.records


# ---------------------------------------------------------------------------------------------------- happy path
def test_turns_are_sent_in_order_with_the_agent_questions_attached_once(fb):
    link = make_link(fb.url)
    link.start("S1")
    assert wait_for(lambda: link.status == "up")
    link.note_agent_turn("greeting", "Emergency assistance. Tell me what is happening.")
    link.submit_caller_turn("someone is breaking into my house", 0.9)
    link.note_agent_turn("question", "Are you in immediate danger?")
    link.note_agent_turn("clarify", "Sorry, I didn't catch that.")            # not a send kind
    link.note_agent_turn("silence", "Are you still there?")                    # not a send kind
    link.submit_caller_turn("yes", 0.8)
    settle(link, 2)
    turns = [b for p, b in fb.requests if p == "/turn"]
    assert [t["seq"] for t in turns] == [1, 2]
    assert turns[0]["agent_texts"] == ["Emergency assistance. Tell me what is happening."]
    assert turns[1]["agent_texts"] == ["Are you in immediate danger?"]
    assert [r["mode"] for r in link.records] == ["bridge", "bridge"]
    assert link.snapshot()["latest"]["recommended_services"] == ["police"] and link.latest_seq == 2
    link.finish()
    assert any(p == "/finish" for p, _ in fb.requests)


def test_submit_never_blocks_the_caller_thread(fb):
    fb.delay = 1.0
    link = make_link(fb.url)
    link.start("S2")
    assert wait_for(lambda: link.status == "up")
    t0 = time.time()
    link.submit_caller_turn("help", 0.9)
    link.note_agent_turn("question", "Where are you?")
    assert time.time() - t0 < 0.1
    settle(link, 1)


def test_low_confidence_text_is_withheld_not_sent_and_not_in_replay_history(fb):
    link = make_link(fb.url)
    link.start("S3")
    assert wait_for(lambda: link.status == "up")
    rec = link.submit_caller_turn("troubles, knife", 0.2)
    assert rec["mode"] == "withheld_low_confidence" and rec["seq"] is None
    link.submit_caller_turn("there is a knife", 0.9)
    settle(link, 2)
    assert [b["seq"] for p, b in fb.requests if p == "/turn"] == [1]            # the withheld turn consumed no sequence number
    assert all("troubles" not in h["text"] for h in link.history)
    assert link.snapshot()["turns_withheld"] == 1


def test_confidence_none_is_sent(fb):
    link = make_link(fb.url)
    link.start("S4")
    assert wait_for(lambda: link.status == "up")
    link.submit_caller_turn("typed or unknown confidence", None)
    settle(link, 1)
    assert link.records[0]["mode"] == "bridge"


# ------------------------------------------------------------------------------------------------------ failures
def test_bridge_down_at_start_then_recovers_with_full_replay():
    # nothing listening: the link goes to "down" and the agent turns are marked rules_only
    link = make_link("http://127.0.0.1:9", retry_after_s=0.3)
    link.start("S5")
    assert wait_for(lambda: link.status == "down")
    link.note_agent_turn("greeting", "Tell me what is happening.")
    r1 = link.submit_caller_turn("fire in my kitchen", 0.9)
    link.note_agent_turn("question", "Is anyone hurt?")
    r2 = link.submit_caller_turn("no", 0.9)
    assert r1["mode"] == r2["mode"] == "rules_only"
    # the bridge appears later on that port
    fbr = FakeBridge()
    try:
        link.client.base = fbr.url
        assert wait_for(lambda: link.status == "up", 6)
        creates = [b for p, b in fbr.requests if p == "/session"]
        assert creates and creates[-1]["replay"] == [
            {"speaker": "agent", "text": "Tell me what is happening."}, {"speaker": "caller", "text": "fire in my kitchen"},
            {"speaker": "agent", "text": "Is anyone hurt?"}, {"speaker": "caller", "text": "no"}]
        assert [r["mode"] for r in link.records] == ["bridge_replayed", "bridge_replayed"]
        link.submit_caller_turn("it is spreading", 0.9)
        settle(link, 3)
        assert [b["seq"] for p, b in fbr.requests if p == "/turn"] == [3]        # continues at seq 3, nothing re-sent
    finally:
        fbr.stop()


@pytest.mark.parametrize("mode", ["garbage", "http500", "drop"])
def test_bad_replies_mark_turns_rules_only_then_down(fb, mode):
    link = make_link(fb.url, max_failures=2)
    link.start("S6")
    assert wait_for(lambda: link.status == "up")
    fb.mode = mode
    link.submit_caller_turn("one", 0.9)
    settle(link, 1)
    assert link.records[0]["mode"] == "rules_only" and link.records[0]["error"]
    assert link.status == "degraded"
    link.submit_caller_turn("two", 0.9)
    settle(link, 2)
    assert link.status == "down"
    r3 = link.submit_caller_turn("three", 0.9)
    assert r3["mode"] == "rules_only"
    fb.mode = "ok"                                                         # bridge heals: probe replays everything
    assert wait_for(lambda: link.status == "up", 6)
    assert wait_for(lambda: all(r["mode"] == "bridge_replayed" for r in link.records), 6)


def test_timeout_then_retry_uses_the_same_seq_and_adds_the_turn_once(fb):
    link = make_link(fb.url, turn_timeout_s=0.7, retries=2, max_failures=5)
    link.start("S7")
    assert wait_for(lambda: link.status == "up")
    fb.delay = 1.5                                                         # every turn now takes longer than the client waits
    link.submit_caller_turn("robbers in my house", 0.9)
    assert wait_for(lambda: link.records[0]["mode"] in ("bridge", "rules_only"), 15)
    seqs = [b["seq"] for p, b in fb.requests if p == "/turn"]
    assert set(seqs) == {1} and len(seqs) >= 2                             # the SAME sequence number each time
    assert fb.sessions["S7"]["last"] == 1                                  # added once on the server side
    assert [e for e in fb.sessions["S7"]["events"] if e["speaker"] == "caller"] == [{"speaker": "caller", "text": "robbers in my house"}]


def test_bridge_restart_409_rebuilds_session_then_retries_the_turn(fb):
    link = make_link(fb.url)
    link.start("S8")
    assert wait_for(lambda: link.status == "up")
    link.note_agent_turn("greeting", "Tell me what is happening.")
    link.submit_caller_turn("break in", 0.9)
    settle(link, 1)
    fb.sessions.clear()                                                    # the bridge restarted: it forgot the session
    link.note_agent_turn("question", "Are you in danger?")
    link.submit_caller_turn("yes", 0.9)
    settle(link, 2)
    assert link.records[1]["mode"] == "bridge"
    creates = [b for p, b in fb.requests if p == "/session"]
    assert creates[-1]["replay"] == [{"speaker": "agent", "text": "Tell me what is happening."},
                                     {"speaker": "caller", "text": "break in"}]
    assert fb.sessions["S8"]["last"] == 2


def test_client_error_kinds(fb):
    c = BridgeClient(fb.url, 1.0, 1.0)
    assert c.health()["ok"]
    with pytest.raises(BridgeError) as e:
        c.turn("nope", 5, "x", [], None)
    assert e.value.kind == "conflict" and e.value.error == "unknown_session"
    with pytest.raises(BridgeError) as e:
        BridgeClient("http://127.0.0.1:9", 0.5, 0.5).health()
    assert e.value.kind == "down"
    fb.mode = "garbage"
    with pytest.raises(BridgeError) as e:
        c.create_session("x")
    assert e.value.kind == "bad_response"
    fb.mode, fb.delay = "ok", 1.0
    with pytest.raises(BridgeError) as e:
        BridgeClient(fb.url, 1.0, 0.3).create_session("y")
    assert e.value.kind == "timeout"


def test_disabled_by_default_and_unaffected_when_off():
    from aeci_agent.config import load_settings
    cfg = load_settings()
    assert cfg["bridge"]["enabled"] is False
    assert build_bridge_link(cfg) is None
    assert build_bridge_link({}) is None


# ------------------------------------------------------------------------------------------------- engine hook
class _Res:
    def __init__(self, text, confidence=0.9):
        self.text, self.confidence, self.error = text, confidence, None


def _engine(fb_url, tmp_path, enabled=True):
    from aeci_agent.config import load_settings
    from aeci_agent.engine.live_engine import LiveEngine
    cfg = load_settings({"tts": {"enabled": False}, "services": {"model": {"enabled": False}},
                         "storage": {"sessions_dir": str(tmp_path)},
                         "bridge": {"enabled": enabled, "url": fb_url, "retry_after_s": 0.3, "retry_backoff_s": 0.05,
                                    "turn_timeout_s": 3.0}})
    analyzer = types.SimpleNamespace(tagger=types.SimpleNamespace(load=lambda: None), window_s=2.0, hop_s=0.5)
    scripted = []
    asr = types.SimpleNamespace(name="stub", load=lambda: None, transcribe=lambda audio: scripted.pop(0))
    eng = LiveEngine(cfg, source=types.SimpleNamespace(status="running", start=lambda: None, stop=lambda: None, read=lambda timeout=0.5: None,
                                                        device_name="stub"), speak=False, analyzer=analyzer, asr=asr)
    return eng, scripted


def _run_asr_loop(eng, scripted, utterances):
    import numpy as np
    eng.running = True
    for u in utterances:
        scripted.append(u)
        eng.asr_q.put((np.zeros(1600, np.float32), 0.0))
    th = threading.Thread(target=eng._asr_loop, daemon=True)
    th.start()
    assert wait_for(lambda: eng.asr_q.empty() and not eng.asr_busy, 10)
    eng.running = False
    th.join(timeout=3)


def test_engine_sends_caller_turns_with_the_question_that_was_asked_and_keeps_its_own_logic(fb, tmp_path):
    eng, scripted = _engine(fb.url, tmp_path)
    eng.bridge.start(eng.manager.state.session_id)
    assert wait_for(lambda: eng.bridge.status == "up")
    eng._agent(eng.manager.start())                                       # greeting is noted for the bridge
    _run_asr_loop(eng, scripted, [_Res("Someone is trying to break in to my house"), _Res("yes"), _Res("troubles, knife", 0.2)])
    assert wait_for(lambda: all(r["mode"] != "queued" for r in eng.bridge.records))
    sent = [b for p, b in fb.requests if p == "/turn"]
    assert [s["caller_text"] for s in sent] == ["Someone is trying to break in to my house", "yes"]
    assert sent[0]["agent_texts"] == ["Emergency assistance. I am listening. Tell me what is happening."]
    assert len(sent[1]["agent_texts"]) == 1 and sent[1]["agent_texts"][0].endswith("?") or sent[1]["agent_texts"]
    assert eng.bridge.records[-1]["mode"] == "withheld_low_confidence"
    # the agent's own transcript/state is exactly what the manager produced: the bridge changed nothing
    assert [t["speaker"] for t in eng.snapshot()["transcript"]][0] == "agent"
    snap = eng.snapshot()
    assert snap["bridge"]["enabled"] and snap["bridge"]["status"] == "up" and snap["bridge"]["turns_sent"] == 2
    eng.save()
    saved = json.load(open(f"{tmp_path}/{eng.manager.state.session_id}/extra.json", encoding="utf-8"))
    assert saved["bridge"]["session_id"] == eng.manager.state.session_id and len(saved["bridge"]["turns"]) == 3


def test_engine_with_bridge_off_is_unchanged(tmp_path):
    eng, scripted = _engine("http://127.0.0.1:9", tmp_path, enabled=False)
    assert eng.bridge is None
    _run_asr_loop(eng, scripted, [_Res("there is a fire in my kitchen")])
    snap = eng.snapshot()
    assert snap["bridge"] == {"enabled": False, "status": "disabled"}
    assert any(t["speaker"] == "caller" for t in snap["transcript"])
    eng.save()
    assert "bridge" not in json.load(open(f"{tmp_path}/{eng.manager.state.session_id}/extra.json", encoding="utf-8"))


def test_engine_keeps_working_when_the_bridge_is_down(tmp_path):
    eng, scripted = _engine("http://127.0.0.1:9", tmp_path)
    eng.bridge.start(eng.manager.state.session_id)
    assert wait_for(lambda: eng.bridge.status == "down")
    _run_asr_loop(eng, scripted, [_Res("robbers are in my house"), _Res("yes")])
    snap = eng.snapshot()
    assert [t["speaker"] for t in snap["transcript"] if t["speaker"] == "caller"] == ["caller", "caller"]
    assert snap["summary"]["emergency_type"] is not None or snap["summary"]["classification"] != "unknown"
    assert snap["bridge"]["turns_rules_only"] == 2 and snap["bridge"]["status"] == "down"


def test_turn_submitted_before_the_first_probe_is_covered_by_the_replay_and_sent_once(fb):
    link = make_link(fb.url)
    link.start("S9")
    link.submit_caller_turn("fire", 0.9)                                    # may arrive before the bridge is probed
    settle(link, 1)
    sent = [b for p, b in fb.requests if p == "/turn"]
    assert len(sent) <= 1
    assert link.records[0]["mode"] in ("bridge", "bridge_replayed")
    assert fb.sessions["S9"]["last"] == 1 and len([e for e in fb.sessions["S9"]["events"] if e["speaker"] == "caller"]) == 1
