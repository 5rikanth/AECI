"""Tests for aeci_bridge.py.  Run (older env or any env with pytest):  python -m pytest -q bridge/tests

* FakeSession tests: deterministic checks of the protocol (idempotency, ordering, replay, errors, locking).
* Real IncidentSession tests (language model switched off, so no GPU/model is needed): prove the older project's
  own session code receives the right caller/agent turns through the bridge. They are skipped when the older
  project folder is not found (set AECI_OLD_DIR).  They do NOT exercise the language-model stages.
"""
import json
import os
import sys
import threading
import time
import urllib.request

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import aeci_bridge as B  # noqa: E402

OLD_DIR = os.environ.get("AECI_OLD_DIR") or "/home/claude/r3/aeci_fixed_merged"
HAVE_OLD = os.path.exists(os.path.join(OLD_DIR, "incident_session.py"))


class FakeSession:
    def __init__(self):
        self.turns, self.result, self.finished = [], None, False
        self.delay = 0.0

    def add_dispatcher_turn(self, text, source="custom"):
        self.turns.append(("D", text, source))

    def add_caller_text(self, text, label="typed", progress=None):
        time.sleep(self.delay)
        if "BOOM" in text:
            raise RuntimeError("model exploded")
        self.turns.append(("C", text, label))
        self.result = {"call_id": "x", "final": {"emergency_type": "fire", "severity": "high", "turn_count": len(self.turns),
                                                 "recommended_services": ["fire_brigade"],
                                                 "risk_confidence": {"score": 40.0, "band": "Weak"},
                                                 "next_questions": {"status": "ok", "next": [{"slot": "location", "text": "Where?"}]}},
                       "errors": [], "model_calls": {"extraction": len(self.turns)}}
        return {"status": "ok"}

    def add_typed_dialogue(self, text, progress=None):
        for line in text.split("\n"):
            self.turns.append((line[0], line[3:], "typed"))
        self.result = {"final": {"emergency_type": "fire", "turn_count": len(self.turns)}, "errors": []}
        return {"status": "ok"}

    def finish(self):
        self.finished = True


@pytest.fixture
def core():
    made = []

    def factory():
        s = FakeSession()
        made.append(s)
        return s
    c = B.BridgeCore(factory)
    c.made = made
    return c


def test_first_turn_creates_session_and_records_agent_then_caller(core):
    r = core.add_turn("a", 1, "there is a fire", ["Emergency assistance. Tell me what is happening."], 0.9)
    assert r["ok"] and r["seq"] == 1 and not r["duplicate"]
    assert core.made[0].turns == [("D", "Emergency assistance. Tell me what is happening.", "agent"),
                                  ("C", "there is a fire", "conversational_agent")]
    assert r["assessment"]["emergency_type"] == "fire"
    assert r["assessment"]["recommended_services"] == ["fire_brigade"]


def test_duplicate_seq_is_idempotent_and_never_adds_a_turn_twice(core):
    core.add_turn("a", 1, "fire", [])
    n = len(core.made[0].turns)
    d = core.add_turn("a", 1, "fire", [])
    assert d["duplicate"] is True and len(core.made[0].turns) == n


def test_gap_and_unknown_session_are_409(core):
    with pytest.raises(B.BridgeError) as e:
        core.add_turn("zzz", 3, "hello", [])
    assert e.value.code == 409 and e.value.kind == "unknown_session"
    core.add_turn("a", 1, "x", [])
    with pytest.raises(B.BridgeError) as e:
        core.add_turn("a", 3, "y", [])
    assert e.value.code == 409 and e.value.kind == "bad_seq"


def test_bad_requests(core):
    for args in [("a", 0, "x"), ("a", "1", "x"), ("a", 1, "   ")]:
        with pytest.raises(B.BridgeError) as e:
            core.add_turn(*args)
        assert e.value.code == 400


def test_pipeline_exception_is_a_500_and_session_stays_usable(core):
    core.add_turn("a", 1, "fine", [])
    with pytest.raises(B.BridgeError) as e:
        core.add_turn("a", 2, "BOOM", [])
    assert e.value.code == 500
    r = core.add_turn("a", 2, "ok again", [])          # the failed seq was not consumed
    assert r["ok"] and r["seq"] == 2


def test_replay_rebuilds_the_conversation_in_one_refresh(core):
    r = core.create_session("b", replay=[{"speaker": "agent", "text": "Tell me what is happening."},
                                         {"speaker": "caller", "text": "robbers in my house"},
                                         {"speaker": "agent", "text": "Are you in danger?"},
                                         {"speaker": "caller", "text": "yes"}])
    assert r["replayed_caller_turns"] == 2
    assert [t[0] for t in core.made[0].turns] == ["D", "C", "D", "C"]
    nxt = core.add_turn("b", 3, "28 first main road", ["Where are you?"])
    assert nxt["seq"] == 3


def test_finish_and_no_turns_after_finish(core):
    core.add_turn("a", 1, "x", [])
    f = core.finish("a")
    assert f["ok"] and core.made[0].finished
    with pytest.raises(B.BridgeError) as e:
        core.add_turn("a", 2, "late", [])
    assert e.value.kind == "finished"


def test_model_work_is_serialised_but_health_never_waits(core):
    def factory():
        s = FakeSession()
        s.delay = 0.4
        return s
    c = B.BridgeCore(factory)
    c.create_session("s1")
    c.create_session("s2")
    t0 = time.time()
    th = [threading.Thread(target=c.add_turn, args=(s, 1, "x", [])) for s in ("s1", "s2")]
    [t.start() for t in th]
    time.sleep(0.1)
    h0 = time.time()
    assert c.health()["busy"] is True
    assert time.time() - h0 < 0.2                      # /health answered while a model call was running
    [t.join() for t in th]
    assert time.time() - t0 >= 0.75                    # two 0.4 s calls did not overlap


# --------------------------------------------------------------------------------------------------- over real HTTP
def _post(url, body, timeout=10):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_roundtrip_and_error_codes(core):
    srv = B.BridgeServer(core, "127.0.0.1", 0).start_background()
    base = f"http://127.0.0.1:{srv.port}"
    try:
        h = json.loads(urllib.request.urlopen(base + "/health", timeout=5).read())
        assert h["ok"] and h["schema"] == B.SCHEMA_VERSION
        code, r = _post(base + "/turn", {"session_id": "h", "seq": 1, "caller_text": "fire", "agent_texts": ["hello"]})
        assert code == 200 and r["assessment"]["emergency_type"] == "fire"
        code, r = _post(base + "/turn", {"session_id": "h", "seq": 5, "caller_text": "x"})
        assert code == 409 and r["error"] == "bad_seq"
        req = urllib.request.Request(base + "/turn", data=b"{not json", headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/nope", timeout=5)
        assert e.value.code == 404
        code, r = _post(base + "/finish", {"session_id": "h"})
        assert code == 200
    finally:
        srv.shutdown()


def test_bridge_refuses_non_local_host():
    with pytest.raises(SystemExit):
        B.main(["--host", "0.0.0.0", "--old-dir", OLD_DIR if HAVE_OLD else "."])


# ------------------------------------------------------------------------ the older project's real IncidentSession
@pytest.mark.skipif(not HAVE_OLD, reason="older project folder not found (set AECI_OLD_DIR)")
def test_real_incident_session_receives_agent_and_caller_turns(tmp_path, monkeypatch):
    monkeypatch.setenv("AECI_RECORDINGS_DIR", str(tmp_path))
    c = B.build_core(OLD_DIR, llm=False, lora=False)
    r1 = c.add_turn("real", 1, "Someone is trying to break into my house. I need help!",
                    ["Emergency assistance. I am listening. Tell me what is happening."], 0.9)
    r2 = c.add_turn("real", 2, "yes I am in danger", ["Are you in immediate danger?"])
    sess = c.sessions["real"].session
    seq = [(t["speaker"], t["text"]) for t in sess.turns]
    assert seq == [("dispatcher", "Emergency assistance. I am listening. Tell me what is happening."),
                   ("caller", "Someone is trying to break into my house. I need help!"),
                   ("dispatcher", "Are you in immediate danger?"),
                   ("caller", "yes I am in danger")]
    assert r2["assessment"]["turn_count"] == 4
    assert r1["assessment"]["incident_id"] == sess.id
    assert isinstance(r2["assessment"]["next_questions"]["next"], list)
    assert r2["assessment"]["risk"]["name"] == "Incident Evidence Strength"
    # the older project wrote its own audit file, as the GUI does
    assert any(p.name.endswith("_incident.json") for p in tmp_path.iterdir())
    dup = c.add_turn("real", 2, "yes I am in danger", [])
    assert dup["duplicate"] and len(sess.turns) == 4


@pytest.mark.skipif(not HAVE_OLD, reason="older project folder not found (set AECI_OLD_DIR)")
def test_real_replay_matches_incremental(tmp_path, monkeypatch):
    monkeypatch.setenv("AECI_RECORDINGS_DIR", str(tmp_path))
    c = B.build_core(OLD_DIR, llm=False, lora=False)
    c.create_session("rp", replay=[{"speaker": "agent", "text": "Tell me what is happening."},
                                   {"speaker": "caller", "text": "robbers in my house"},
                                   {"speaker": "agent", "text": "Are you in danger?"},
                                   {"speaker": "caller", "text": "yes"}])
    sess = c.sessions["rp"].session
    assert [(t["speaker"], t["text"]) for t in sess.turns] == [("dispatcher", "Tell me what is happening."),
                                                                ("caller", "robbers in my house"),
                                                                ("dispatcher", "Are you in danger?"),
                                                                ("caller", "yes")]
    assert c.sessions["rp"].last_seq == 2


def test_client_disconnect_does_not_crash_the_server():
    """A dashboard that closes the connection mid-turn (WinError 10054 on Windows) must not kill or spam the bridge."""
    import socket
    import threading
    import time

    gate = threading.Event()

    class SlowSession:
        def __init__(self, *a, **k):
            self.result = {"final": {}}

    core = B.BridgeCore(lambda: SlowSession())
    core.health = (lambda orig: (lambda: (gate.wait(1.0), orig())[1]))(core.health)
    srv = B.BridgeServer(core, "127.0.0.1", 0)
    srv.start_background()
    try:
        s = socket.create_connection(("127.0.0.1", srv.port))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
        s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
        s.close()                                            # hang up before the answer (RST)
        gate.set()
        time.sleep(0.3)
        import urllib.request
        assert json.load(urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/health"))["ok"] is True
    finally:
        srv.shutdown()
