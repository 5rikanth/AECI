"""Stability (11 Nov 2026): a GPU out-of-memory error on a turn must not kill the bridge or lose the call.

Real bridge code (BridgeCore + HTTP server) with a stand-in older session that runs out of memory once, and the
agent's real BridgeLink: the turn is retried after the session is rebuilt from the conversation (replay).
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the build folder
sys.path.insert(0, os.path.join(ROOT, "bridge"))
import aeci_bridge as B  # noqa: E402

from aeci_agent.bridge.client import BridgeClient  # noqa: E402
from aeci_agent.bridge.link import BridgeLink  # noqa: E402


class FakeSession:
    """Stand-in for the older IncidentSession. `oom_on` = caller texts that raise CUDA OOM the first time."""
    oom_on: set = set()
    seen_oom: set = set()

    def __init__(self):
        self.caller, self.result = [], None

    def _done(self):
        self.result = {"final": {"emergency_type": "personal_safety", "services": ["police"]},
                       "caller_turns": list(self.caller)}

    def add_dispatcher_turn(self, text, source=None):
        pass

    def add_caller_text(self, text, label=None):
        self.caller.append(text)                        # like the real one: the turn is appended, THEN processed
        if text in FakeSession.oom_on and text not in FakeSession.seen_oom:
            FakeSession.seen_oom.add(text)
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
        self._done()
        return {"status": "ok"}

    def add_typed_dialogue(self, text):
        self.caller = [ln[3:] for ln in text.splitlines() if ln.startswith("C: ")]
        self._done()
        return {"status": "ok"}


def wait_for(cond, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_core_survives_oom_and_asks_for_a_rebuild():
    FakeSession.oom_on, FakeSession.seen_oom = {"boom"}, set()
    core = B.BridgeCore(FakeSession)
    core.add_turn("S", 1, "someone broke in")
    try:
        core.add_turn("S", 2, "boom")
        raise AssertionError("expected gpu_oom")
    except B.BridgeError as e:
        assert e.code == 503 and e.kind == "gpu_oom"
    assert core.oom_recovered == 1 and "S" not in core.sessions          # dropped, not left half-processed
    assert core.health()["ok"] and "resources" in core.health()
    try:                                                                   # the next call is told to rebuild
        core.add_turn("S", 2, "boom")
        raise AssertionError("expected unknown_session")
    except B.BridgeError as e:
        assert e.code == 409
    r = core.create_session("S", replay=[{"speaker": "caller", "text": "someone broke in"}])
    assert r["replayed_caller_turns"] == 1
    assert core.add_turn("S", 2, "boom")["ok"]                             # the OOM was one-off: retry works
    assert core.sessions["S"].session.caller == ["someone broke in", "boom"]   # no duplicated turn


def test_non_oom_errors_are_still_reported_as_pipeline_errors():
    class Bad(FakeSession):
        def add_caller_text(self, text, label=None):
            raise ValueError("bad input")
    core = B.BridgeCore(Bad)
    try:
        core.add_turn("S", 1, "x")
    except B.BridgeError as e:
        assert e.code == 500 and e.kind == "pipeline_error"
    assert core.oom_recovered == 0


def test_link_rebuilds_and_retries_the_turn_after_oom():
    FakeSession.oom_on, FakeSession.seen_oom = {"he has a knife"}, set()
    srv = B.BridgeServer(B.BridgeCore(FakeSession), port=0).start_background()
    try:
        cfg = {"enabled": True, "url": f"http://127.0.0.1:{srv.port}", "connect_timeout_s": 1.0, "turn_timeout_s": 5.0,
               "retries": 1, "retry_after_s": 0.3, "retry_backoff_s": 0.05, "max_failures": 2}
        link = BridgeLink(BridgeClient(cfg["url"], 1.0, 5.0), cfg)
        link.start("CALL1")
        assert wait_for(lambda: link.status == "up")
        link.note_agent_turn("greeting", "Tell me what is happening.")
        link.submit_caller_turn("someone broke in", 0.9)
        assert wait_for(lambda: link.records and link.records[0]["mode"] == "bridge")
        link.note_agent_turn("question", "Are they armed?")
        link.submit_caller_turn("he has a knife", 0.9)                    # this turn runs out of GPU memory once
        assert wait_for(lambda: len(link.records) > 1 and link.records[1]["mode"] != "queued")
        assert link.records[1]["mode"] == "bridge", link.records[1]      # recovered, not rules-only
        assert link.status == "up"
        assert any(ev.get("kind") == "oom" for ev in link.events)
        assert srv.core.sessions["CALL1"].session.caller == ["someone broke in", "he has a knife"]
        link.finish(wait_s=1.0)
    finally:
        srv.shutdown()


def test_distress_is_skipped_when_ram_is_nearly_full(monkeypatch):
    monkeypatch.setattr(B, "LOW_RAM_MB", 10**9)                          # pretend the computer is out of RAM
    monkeypatch.setattr(B, "_resources", lambda: {"ram_free_mb": 300})
    core = B.BridgeCore(FakeSession, distress_provider=lambda p, t: (_ for _ in ()).throw(AssertionError("ran")))
    import base64
    import io

    import numpy as np
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.zeros(16000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    try:
        core.distress("S", 1, base64.b64encode(buf.getvalue()).decode())
        raise AssertionError("expected low_memory")
    except B.BridgeError as e:
        assert e.code == 503 and e.kind == "low_memory"


def test_log_file_gets_printed_lines(tmp_path):
    old_out, old_err = sys.stdout, sys.stderr
    try:
        path = B.start_log(str(tmp_path))
        print("[bridge] hello log")
    finally:
        import faulthandler
        faulthandler.disable()
        sys.stdout, sys.stderr = old_out, old_err
    assert path and "hello log" in open(path, encoding="utf-8").read()
