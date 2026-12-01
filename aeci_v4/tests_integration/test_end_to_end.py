"""End-to-end over real HTTP:  new agent's BridgeLink  ->  aeci_bridge.py  ->  the OLDER project's real IncidentSession.

What this proves: caller turns and the agent's questions reach the older session in the right order, once, with the
right speaker; the assessment comes back and is shown; failures fall back to rules; recovery rebuilds the session.
What it does NOT prove: the language-model stages. The older pipeline is built with the language model OFF here
(no GPU in the sandbox), so emergency type / services are not classified. Run bridge/run_measure.bat on the laptop
for the real model.

    set AECI_OLD_DIR=D:\\aeci_distress_vram\\aeci_fixed_merged
    python -m pytest -q -o addopts="" tests_integration            (from AECI_Integrated, in an env that has pytest)
"""
import os
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bridge"))
sys.path.insert(0, os.path.join(ROOT, "conversational_agent"))
OLD_DIR = os.environ.get("AECI_OLD_DIR") or "/home/claude/r3/aeci_fixed_merged"
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(OLD_DIR, "incident_session.py")),
                                reason="older project folder not found (set AECI_OLD_DIR)")

import aeci_bridge as B  # noqa: E402
from aeci_agent.bridge import BridgeClient, BridgeLink  # noqa: E402


def wait_for(cond, timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def stack(tmp_path, monkeypatch):
    monkeypatch.setenv("AECI_RECORDINGS_DIR", str(tmp_path))
    core = B.build_core(OLD_DIR, llm=False, lora=False)
    srv = B.BridgeServer(core, "127.0.0.1", 0).start_background()
    url = f"http://127.0.0.1:{srv.port}"

    def link(**kw):
        cfg = {"enabled": True, "url": url, "turn_timeout_s": 30.0, "retry_after_s": 0.3, "retry_backoff_s": 0.05, "max_failures": 2}
        cfg.update(kw)
        return BridgeLink(BridgeClient(url, 2.0, cfg["turn_timeout_s"]), cfg)
    yield core, srv, link
    srv.shutdown()


GREETING = "Emergency assistance. I am listening. Tell me what is happening."
SCENARIOS = {
    "residential_break_in": [("Someone is trying to break into my house. I need help!", "Are you in immediate danger?"),
                             ("Yes, he is at the front door.", "Please tell me the address, or a landmark nearby."),
                             ("28 first main road Mandirgatta", "Is anyone injured?")],
    "medical": [("My father fell down and he is not breathing", "Is the injured person awake and breathing?"),
                ("No he is not responding", "Please tell me the address, or a landmark nearby.")],
    "fire": [("There is a fire in the kitchen and smoke everywhere", "Is everyone out of the building?"),
             ("No my mother is still inside", "Please tell me the address.")],
    "road_accident": [("Two cars crashed on the highway near the toll", "Is anyone injured?"),
                      ("Yes one driver is bleeding", "Is the injured person awake and breathing?")],
    "trapped_inside": [("I am stuck inside the building and cannot get out", "Is anyone injured?"),
                       ("No but the door is blocked", "Where are you?")],
    "no_location": [("Help someone is following me", "Can you safely tell me your location?"),
                    ("I cannot say", "Are you in immediate danger?")],
}


def run(link, script):
    link.start("E2E")
    assert wait_for(lambda: link.status == "up")
    link.note_agent_turn("greeting", GREETING)
    for caller, next_q in script:
        link.submit_caller_turn(caller, 0.9)
        link.note_agent_turn("question", next_q)
    assert wait_for(lambda: all(r["mode"] != "queued" for r in link.records))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_turns_reach_the_older_session_in_order_and_once(stack, name):
    core, srv, mk = stack
    link = mk()
    script = SCENARIOS[name]
    run(link, script)
    sess = core.sessions["E2E"].session
    expect = [("dispatcher", GREETING)]
    for i, (caller, _next) in enumerate(script):
        expect.append(("caller", caller))
        if i + 1 < len(script):
            expect.append(("dispatcher", script[i][1]))
    assert [(t["speaker"], t["text"]) for t in sess.turns] == expect
    assert all(r["mode"] == "bridge" for r in link.records)
    last = link.snapshot()["latest"]
    assert last["incident_id"] == sess.id and last["risk"]["name"] == "Incident Evidence Strength"
    assert last["next_questions"]["status"] == "ok" and last["next_questions"]["next"]
    link.finish()
    assert core.sessions["E2E"].finished


def test_low_confidence_asr_is_not_in_the_older_session(stack):
    core, srv, mk = stack
    link = mk()
    link.start("E2E")
    assert wait_for(lambda: link.status == "up")
    link.note_agent_turn("greeting", GREETING)
    link.submit_caller_turn("troubles, knife", 0.2)
    link.submit_caller_turn("there is a man with a knife", 0.9)
    assert wait_for(lambda: all(r["mode"] != "queued" for r in link.records))
    assert [t["text"] for t in core.sessions["E2E"].session.turns if t["speaker"] == "caller"] == ["there is a man with a knife"]
    assert link.records[0]["mode"] == "withheld_low_confidence"


def test_many_consecutive_turns_one_incident_no_duplicates(stack):
    core, srv, mk = stack
    link = mk()
    link.start("E2E")
    assert wait_for(lambda: link.status == "up")
    for i in range(1, 9):
        link.note_agent_turn("question", f"Question {i}?")
        link.submit_caller_turn(f"answer number {i}", 0.9)
    assert wait_for(lambda: all(r["mode"] != "queued" for r in link.records))
    s = core.sessions["E2E"]
    assert s.last_seq == 8
    assert [t["text"] for t in s.session.turns if t["speaker"] == "caller"] == [f"answer number {i}" for i in range(1, 9)]
    assert s.session.result["final"]["turn_count"] == 16
    assert len({r["assessment"]["incident_id"] for r in link.records}) == 1


def test_bridge_unavailable_then_available_rebuilds_the_whole_conversation(stack):
    core, srv, mk = stack
    dead = BridgeLink(BridgeClient("http://127.0.0.1:9", 0.5, 2.0),
                      {"enabled": True, "url": "x", "retry_after_s": 0.3, "retry_backoff_s": 0.05, "max_failures": 2})
    dead.start("E2E")
    assert wait_for(lambda: dead.status == "down")
    dead.note_agent_turn("greeting", GREETING)
    r = dead.submit_caller_turn("robbers in my house", 0.9)
    assert r["mode"] == "rules_only"
    dead.note_agent_turn("question", "Are you in danger?")
    dead.submit_caller_turn("yes", 0.9)
    dead.client.base = f"http://127.0.0.1:{srv.port}"            # the bridge comes up
    assert wait_for(lambda: dead.status == "up")
    sess = core.sessions["E2E"].session
    assert [(t["speaker"], t["text"]) for t in sess.turns] == [("dispatcher", GREETING), ("caller", "robbers in my house"),
                                                              ("dispatcher", "Are you in danger?"), ("caller", "yes")]
    assert dead.snapshot()["latest"]["turn_count"] == 4


# ------------------------------------------------------------------------------------------ voice distress, end to end
def _real_clips():
    import glob

    import soundfile as sf
    fs = [f for f in sorted(glob.glob(os.path.join(OLD_DIR, "recordings", "*master16k.wav"))) if 3 < sf.info(f).duration < 25]
    return fs[:2]


@pytest.mark.skipif(not _real_clips(), reason="no recordings in the older project")
def test_distress_over_http_with_the_older_acoustic_and_distress_code(stack):
    import soundfile as sf
    core, srv, link = stack
    lk = link()
    lk.start("D1")
    assert wait_for(lambda: lk.status == "up")
    for f in _real_clips():
        y, sr = sf.read(f, dtype="float32")
        assert sr == 16000
        lk.submit_utterance_audio(y, "please help me", 0.9, sr=sr)
    assert wait_for(lambda: lk.snapshot()["distress"]["analysed"] == 2, 60)
    d = lk.snapshot()["distress"]
    assert d["latest"]["level"] in ("none_detected", "possible", "indicated")
    assert d["peak"]["data"]["turns_assessed"] == 2
    assert d["latest"]["acoustic"]["speech_duration_s"] > 0.5            # real VAD ran on the real clip
    assert d["skipped"] == 0 and d["rules_only"] == 0
    lk.finish()


@pytest.mark.skipif(not _real_clips(), reason="no recordings in the older project")
def test_scream_sound_reaches_the_dashboard_view_with_a_panns_stand_in(stack):
    """PANNs weights are not available in the sandbox, so a stand-in 'hears' a scream: this proves the wiring and the
    older rule end to end, not PANNs accuracy."""
    import soundfile as sf
    core, srv, link = stack
    sys.path.insert(0, os.path.join(OLD_DIR, "tests"))
    from acoustic_agent import AcousticAgent, read_labels
    from fakes import oracle_tagging_model
    labels = read_labels()
    agent = AcousticAgent(verbose=False, tagging_model=oracle_tagging_model(labels, [("Screaming", 0.5, 3.0, 0.85)]), labels=labels)
    core.distress_provider = B.make_distress_provider(OLD_DIR, agent=agent)
    lk = link()
    lk.start("D2")
    assert wait_for(lambda: lk.status == "up")
    y, sr = sf.read(_real_clips()[0], dtype="float32")
    lk.submit_utterance_audio(y, "", None, sr=sr)                          # no words: only the sound is there
    assert wait_for(lambda: lk.snapshot()["distress"]["analysed"] == 1, 60)
    last = lk.snapshot()["distress"]["latest"]
    assert "distress_sound" in [c["id"] for c in last["cues"]] and last["level"] in ("possible", "indicated")
    lk.finish()


def test_distress_clip_survives_a_bridge_without_provider(stack):
    core, srv, link = stack
    core.distress_provider = None
    lk = link()
    lk.start("D3")
    assert wait_for(lambda: lk.status == "up")
    import numpy as np
    lk.submit_utterance_audio((0.1 * np.sin(np.arange(32000) / 5)).astype("float32"), "x", 0.9)
    assert wait_for(lambda: lk.snapshot()["distress"]["available"] is False)
    lk.finish()


# ------------------------------------------------------------------- "older AECI asks everything" mode, end to end
def test_older_aeci_drives_the_spoken_questions(stack, tmp_path):
    """Live engine (drive mode) -> real HTTP -> the older project's real IncidentSession (language model OFF in the
    sandbox, so its rule-based planner chooses the questions). Checks the older system's question is what is spoken."""
    import threading
    import types

    import numpy as np
    from aeci_agent.config import load_settings
    from aeci_agent.engine.live_engine import LiveEngine
    core, srv, _ = stack
    cfg = load_settings({"tts": {"enabled": False}, "services": {"model": {"enabled": False}},
                         "storage": {"sessions_dir": str(tmp_path)},
                         "bridge": {"enabled": True, "drive": True, "url": f"http://127.0.0.1:{srv.port}",
                                    "distress": False}})
    scripted = []
    eng = LiveEngine(cfg, source=types.SimpleNamespace(status="running", start=lambda: None, stop=lambda: None,
                                                       read=lambda timeout=0.5: None, device_name="stub"),
                     speak=False, analyzer=types.SimpleNamespace(tagger=types.SimpleNamespace(load=lambda: None),
                                                                 window_s=2.0, hop_s=0.5),
                     asr=types.SimpleNamespace(name="stub", load=lambda: None, transcribe=lambda a: scripted.pop(0)))
    eng.bridge.start(eng.manager.state.session_id)
    assert wait_for(lambda: eng.bridge.status == "up")
    eng._agent(eng.manager.start())
    eng.running = True
    threading.Thread(target=eng._asr_loop, daemon=True).start()
    stop = threading.Event()
    threading.Thread(target=lambda: [eng.driver.tick() or time.sleep(0.02) for _ in iter(lambda: stop.is_set(), True)],
                     daemon=True).start()

    class R:
        def __init__(self, t):
            self.text, self.confidence, self.error = t, 0.9, None
    scripted.append(R("Someone is trying to break into my house, please help"))
    eng.asr_q.put((np.zeros(1600, np.float32), 0.0))
    assert wait_for(lambda: eng.driver.view()["old_questions"] + eng.driver.view()["fallbacks"] >= 1, 60)
    spoken = [l["text"] for l in eng.log if l["kind"] == "agent"]
    latest = eng.bridge.snapshot()["latest"]
    nq = (latest or {}).get("next_questions") or {}
    nexts = [x for i in nq.get("next") or [] for x in (i.get("text"), i.get("closed")) if x]
    stop.set()
    eng.running = False
    assert spoken[1].endswith("One moment.")
    assert eng.driver.view()["old_questions"] == 1, (spoken, nexts)
    assert spoken[2] in nexts                                    # what was spoken is the older planner's question
    first = (nq.get("next") or [{}])[0]
    assert spoken[2] == (first.get("closed") if nq.get("mode") == "closed_only" and first.get("closed") else first.get("text"))
    print("older AECI asked:", spoken[2])
