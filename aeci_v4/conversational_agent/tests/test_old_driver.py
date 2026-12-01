""""Older AECI asks everything" mode (bridge.drive) against the fake bridge: what is spoken, when, and the fallbacks."""
import threading
import time
import types

import numpy as np
import pytest

from test_bridge_link import FakeBridge, _Res, wait_for


def nq(*texts, closed=None, mode="normal"):
    return {"status": "ok", "mode": mode, "next": [{"slot": "x", "text": t, "closed": (closed or {}).get(t)} for t in texts]}


@pytest.fixture
def fb():
    b = FakeBridge()
    yield b
    b.stop()


def make(fb, tmp_path, **bridge):
    from aeci_agent.config import load_settings
    from aeci_agent.engine.live_engine import LiveEngine
    cfg = load_settings({"tts": {"enabled": False}, "services": {"model": {"enabled": False}},
                         "storage": {"sessions_dir": str(tmp_path)},
                         "bridge": {"enabled": True, "drive": True, "url": fb.url, "retry_after_s": 0.3,
                                    "retry_backoff_s": 0.05, "turn_timeout_s": 3.0, "distress": False, **bridge}})
    analyzer = types.SimpleNamespace(tagger=types.SimpleNamespace(load=lambda: None), window_s=2.0, hop_s=0.5)
    scripted = []
    asr = types.SimpleNamespace(name="stub", load=lambda: None, transcribe=lambda audio: scripted.pop(0))
    src = types.SimpleNamespace(status="running", start=lambda: None, stop=lambda: None, read=lambda timeout=0.5: None,
                                device_name="stub")
    eng = LiveEngine(cfg, source=src, speak=False, analyzer=analyzer, asr=asr)
    eng.bridge.start(eng.manager.state.session_id)
    assert wait_for(lambda: eng.bridge.status == "up")
    eng._agent(eng.manager.start())
    eng.manager.state.add_turn  # noqa: B018
    eng.running = True
    th = threading.Thread(target=eng._asr_loop, daemon=True)
    th.start()
    stop = threading.Event()

    def ticker():                       # stands in for the audio loop
        while not stop.is_set():
            eng.driver.tick()
            time.sleep(0.02)
    threading.Thread(target=ticker, daemon=True).start()
    eng._stop_test = lambda: (stop.set(), setattr(eng, "running", False))
    return eng, scripted


def say(eng, scripted, text, conf=0.9):
    scripted.append(_Res(text, conf))
    eng.asr_q.put((np.zeros(1600, np.float32), 0.0))


def spoken(eng):
    return [l["text"] for l in eng.log if l["kind"] == "agent"]


def agent_lines(eng):
    return [(t.kind, t.text) for t in eng.manager.state.transcript if t.speaker == "agent"]


def test_old_question_is_spoken_after_a_holding_line_and_rules_question_is_not(fb, tmp_path):
    fb.next_q = {1: nq("Is the intruder still inside the house?")}
    eng, sc = make(fb, tmp_path)
    say(eng, sc, "Someone is trying to break into my house")
    assert wait_for(lambda: "Is the intruder still inside the house?" in spoken(eng))
    s = spoken(eng)
    assert s[0].startswith("Emergency assistance")
    assert s[1] == "Okay, noting that. One moment."
    assert s[2] == "Is the intruder still inside the house?" and len(s) == 3     # the rules' question was not spoken
    kinds = [k for k, _ in agent_lines(eng)]
    assert kinds == ["greeting", "older_holding", "older_question"]
    # the older session is told the question it asked, with the caller's next answer
    fb.next_q[2] = nq("Is anyone hurt?")
    say(eng, sc, "yes he is still inside")
    assert wait_for(lambda: "Is anyone hurt?" in spoken(eng))
    sent = [b for p, b in fb.requests if p == "/turn"]
    assert sent[1]["agent_texts"] == ["Is the intruder still inside the house?"]      # holding line not sent
    assert eng.driver.view()["old_questions"] == 2
    eng._stop_test()


def test_closed_wording_when_the_older_planner_says_so(fb, tmp_path):
    fb.next_q = {1: nq("Where are you?", closed={"Where are you?": "Are you at home?"}, mode="closed_only")}
    eng, sc = make(fb, tmp_path)
    say(eng, sc, "help")
    assert wait_for(lambda: "Are you at home?" in spoken(eng))
    eng._stop_test()


def test_low_confidence_turn_uses_the_built_in_question_immediately(fb, tmp_path):
    eng, sc = make(fb, tmp_path)
    say(eng, sc, "mumble mumble", 0.1)
    assert wait_for(lambda: len(spoken(eng)) >= 2)
    s = spoken(eng)
    assert "One moment" not in s[1]                  # no holding line: the agent answered itself
    assert not eng.driver.waiting and eng.driver.view()["fallbacks"] == 1
    eng._stop_test()


def test_bridge_error_falls_back_to_the_built_in_question(fb, tmp_path):
    fb.fail_seqs = {1}
    eng, sc = make(fb, tmp_path)
    say(eng, sc, "there is a fire in my kitchen")
    assert wait_for(lambda: len(spoken(eng)) >= 3, 10)
    s = spoken(eng)
    assert s[1].endswith("One moment.") and s[2] != s[1]
    assert eng.driver.view()["fallbacks"] == 1
    assert agent_lines(eng)[-1][0] != "older_question"               # transcript keeps the rules question id
    eng._stop_test()


def test_only_the_newest_turn_is_answered(fb, tmp_path):
    fb.next_q = {1: nq("OLD question one?"), 2: nq("Newest question?")}
    fb.delay = 0.6
    eng, sc = make(fb, tmp_path)
    say(eng, sc, "there is a man outside")
    time.sleep(0.2)
    say(eng, sc, "he has a knife")
    assert wait_for(lambda: "Newest question?" in spoken(eng), 10)
    assert "OLD question one?" not in spoken(eng)
    assert eng.driver.view()["stale_skipped"] == 1
    eng._stop_test()


def test_same_question_not_asked_three_times_in_a_row(fb, tmp_path):
    fb.next_q = {i: nq("What is the address?", "Is anyone hurt?") for i in (1, 2, 3)}
    eng, sc = make(fb, tmp_path)
    for i, t in enumerate(["help", "I don't know", "I can't say"]):
        say(eng, sc, t)
        assert wait_for(lambda: eng.driver.view()["old_questions"] == i + 1)
    qs = [t for t in spoken(eng) if t in ("What is the address?", "Is anyone hurt?")]
    assert qs == ["What is the address?", "What is the address?", "Is anyone hurt?"]
    eng._stop_test()


def test_no_silence_prompts_while_waiting_and_old_question_is_repeated_after(fb, tmp_path):
    fb.next_q = {1: nq("Is anyone hurt?")}
    fb.delay = 0.5
    eng, sc = make(fb, tmp_path)
    say(eng, sc, "help me")
    assert wait_for(lambda: eng.driver.waiting)
    assert eng._idle() is False
    assert wait_for(lambda: "Is anyone hurt?" in spoken(eng))
    prompt = "Are you still there? If you cannot talk, you can just say yes or no. Is anyone hurt?"
    eng.driver.silence()
    assert prompt not in spoken(eng)                 # not yet 12 s
    eng.driver.q_spoken_at -= 13
    eng.driver.silence()
    eng.driver.silence()                             # once per threshold
    assert spoken(eng).count(prompt) == 1
    eng.driver.q_spoken_at -= 20                     # 33 s: second and last prompt
    eng.driver.silence()
    eng.driver.q_spoken_at -= 100
    eng.driver.silence()
    assert spoken(eng).count(prompt) == 2
    eng._stop_test()


def test_display_only_mode_is_unchanged(fb, tmp_path):
    from test_bridge_link import _engine
    eng, _ = _engine(fb.url, tmp_path)
    assert eng.driver is None and eng.snapshot()["driver"] == {"enabled": False}


# ------------------------------------------------------------------ 12 Nov 2026: location first, no "which service?" questions
def nqs(*items, mode="closed_only"):
    """next_questions as the older planner sends them: (slot, closed wording)."""
    return {"status": "ok", "mode": mode, "next": [{"slot": s, "text": t, "closed": t} for s, t in items]}


CHECK = ("emergency_check", "Are you in danger or do you need help right now? A yes or a no is enough.")
POLICE = ("service_police", "Do you need the police? A yes or a no is fine.")
MEDICAL = ("service_medical", "Is anyone hurt or do you need an ambulance? A yes or a no is fine.")
FREE = ("free_to_talk", "Can you talk freely right now? A yes or a no is enough.")


def test_coded_pizza_call_asks_location_and_never_asks_which_service(fb, tmp_path):
    """Replays the 12 Nov 09:21 call: the older planner (yes/no-only mode) offered service questions and never the
    location, then nothing at all, so the agent wrapped up without an address."""
    from aeci_agent.engine.old_driver import CODED_CLOSING, LOCATION_CLOSED
    fb.next_q = {1: nqs(CHECK, FREE), 2: nqs(POLICE, MEDICAL, FREE), 3: nqs(POLICE, MEDICAL, FREE),
                 4: nqs(MEDICAL, FREE), 5: nqs(FREE), 6: nqs()}
    eng, sc = make(fb, tmp_path)
    try:
        for i, (text, expect) in enumerate([
                ("I would like to order a pizza.", CHECK[1]),
                ("Yes, that's right.", LOCATION_CLOSED),                     # help confirmed -> location first
                ("near the city bus stand on MG road", "Is someone there who is threatening you or hurting you? "
                                                      "A yes or a no is fine."),
                ("yes", CODED_CLOSING)], start=1):          # 14 Nov: coded calls stop after 3 questions
            say(eng, sc, text)
            assert wait_for(lambda: spoken(eng)[-1] == expect, timeout=10), (i, spoken(eng)[-3:])
        s = " | ".join(spoken(eng))
        assert "Do you need the police" not in s and "do you need an ambulance" not in s
        assert s.index(LOCATION_CLOSED) < s.index(CODED_CLOSING)
        assert eng.driver.stats["location_asks"] == 1
    finally:
        eng._stop_test()


def test_location_is_asked_at_most_twice_then_the_call_can_wrap_up(fb, tmp_path):
    from aeci_agent.engine.old_driver import CODED_CLOSING_NO_LOCATION, LOCATION_CLOSED
    fb.next_q = {1: nqs(CHECK), 2: nqs(FREE), 3: nqs(FREE), 4: nqs(), 5: nqs()}
    eng, sc = make(fb, tmp_path)
    try:
        for text, expect in [("I want to order a pizza", CHECK[1]), ("yes", LOCATION_CLOSED), ("no", FREE[1]),
                             ("no", LOCATION_CLOSED), ("no", CODED_CLOSING_NO_LOCATION)]:
            say(eng, sc, text)
            assert wait_for(lambda: spoken(eng)[-1] == expect, timeout=10), spoken(eng)[-3:]
        assert eng.driver.stats["location_asks"] == 2
    finally:
        eng._stop_test()


def test_no_location_question_before_the_caller_confirms_help(fb, tmp_path):
    from aeci_agent.engine.old_driver import LOCATION_CLOSED, LOCATION_OPEN
    fb.next_q = {1: nqs(CHECK), 2: nqs()}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "I would like to order a pizza.")
        assert wait_for(lambda: spoken(eng)[-1] == CHECK[1], timeout=10)
        say(eng, sc, "no, wrong number, sorry")
        assert wait_for(lambda: len(spoken(eng)) >= 5, timeout=10)
        assert LOCATION_CLOSED not in spoken(eng) and LOCATION_OPEN not in spoken(eng)
    finally:
        eng._stop_test()


def test_open_call_keeps_the_older_planners_order_but_never_wraps_up_without_location(fb, tmp_path):
    from aeci_agent.engine.old_driver import LOCATION_OPEN, NOTHING_LEFT
    fb.next_q = {1: nqs(("intruder", "Is the intruder still inside?"), mode="normal"), 2: nqs(mode="normal"),
                 3: nqs(mode="normal")}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "Someone is trying to break into my house")
        assert wait_for(lambda: spoken(eng)[-1] == "Is the intruder still inside?", timeout=10)   # planner first
        say(eng, sc, "yes he is inside")
        assert wait_for(lambda: spoken(eng)[-1] == LOCATION_OPEN, timeout=10)                   # before wrap-up
        say(eng, sc, "house number 12, 4th cross road, Jayanagar, Bangalore")
        assert wait_for(lambda: spoken(eng)[-1] == NOTHING_LEFT, timeout=10)
        assert eng.driver.stats["location_asks"] == 1
    finally:
        eng._stop_test()


def test_nothing_more_after_wrap_up_ends_the_call(fb, tmp_path):
    """12 Nov 09:57 call: after "Is there anything else I should know?" the caller said "Thank you That's it" and
    the agent asked the same question again (its own completion question means the opposite)."""
    from aeci_agent.dialogue import question_bank as QB
    from aeci_agent.engine.old_driver import NOTHING_LEFT
    fb.next_q = {1: nqs(mode="normal"), 2: nqs(mode="normal")}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "There is a fire in my kitchen at house number 12, 4th cross road, Jayanagar, Bangalore")
        assert wait_for(lambda: spoken(eng)[-1] == NOTHING_LEFT, timeout=10), spoken(eng)[-3:]
        say(eng, sc, "Thank you That's it")
        assert wait_for(lambda: spoken(eng)[-1] == QB.CLOSING_ACCEPTED, timeout=10), spoken(eng)[-3:]
        st = eng.manager.state
        assert st.status == "completed" and st.end_reason == "caller had nothing more to add"
        assert spoken(eng).count(NOTHING_LEFT) == 1
    finally:
        eng._stop_test()


def test_more_information_after_wrap_up_keeps_the_call_going(fb, tmp_path):
    from aeci_agent.dialogue import question_bank as QB
    from aeci_agent.engine.old_driver import NOTHING_LEFT
    fb.next_q = {1: nqs(mode="normal"), 2: nqs(("x", "Is the fire spreading?"), mode="normal")}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "There is a fire in my kitchen at house number 12, 4th cross road, Jayanagar, Bangalore")
        assert wait_for(lambda: spoken(eng)[-1] == NOTHING_LEFT, timeout=10)
        say(eng, sc, "yes my grandmother is still upstairs and cannot walk")
        assert wait_for(lambda: spoken(eng)[-1] == "Is the fire spreading?", timeout=10), spoken(eng)[-3:]
        assert eng.manager.state.status != "completed" and QB.CLOSING_ACCEPTED not in spoken(eng)
    finally:
        eng._stop_test()


@pytest.mark.parametrize("text", ["There's nothing else", "I think that's all", "I don't have anything else",
                                  "That's everything", "Nothing else, please just send someone fast"])
def test_nothing_else_anywhere_in_the_reply_ends_the_call(fb, tmp_path, text):
    from aeci_agent.dialogue import question_bank as QB
    from aeci_agent.engine.old_driver import NOTHING_LEFT
    fb.next_q = {1: nqs(mode="normal"), 2: nqs(mode="normal")}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "There is a fire in my kitchen at house number 12, 4th cross road, Jayanagar, Bangalore")
        assert wait_for(lambda: spoken(eng)[-1] == NOTHING_LEFT, timeout=10)
        say(eng, sc, text)
        assert wait_for(lambda: spoken(eng)[-1] == QB.CLOSING_ACCEPTED, timeout=10), spoken(eng)[-3:]
        assert eng.manager.state.status == "completed"
    finally:
        eng._stop_test()


@pytest.mark.parametrize("text", ["no", "No thanks", "nothing else", "that's all", "bas", "kuch nahi", "नहीं"])
def test_done_phrases(text):
    from aeci_agent.engine.old_driver import _DONE
    from aeci_agent.nlu.yesno import read_yes_no
    assert _DONE.search(text) or read_yes_no(text).value == "no"


def test_answer_is_filed_under_the_question_actually_spoken(fb, tmp_path):
    """14 Nov 2026 session 20261114T082404: the older AECI asked "Is anyone hurt?" while the rules' unspoken question was
    "Is the person who is threatening you still nearby?"; the caller's "Yes or no is fine. No. No." was stored as
    "threat still nearby" (wrong question AND the echoed "yes or no" read as yes)."""
    o = dict(mode="normal")                       # open call: the coded-call question cap does not apply
    fb.next_q = {1: nqs(CHECK, **o), 2: nqs(POLICE, **o), 3: nqs(MEDICAL, **o), 4: nqs(FREE, **o), 5: nqs(FREE, **o)}
    eng, sc = make(fb, tmp_path)
    try:
        for text, expect in [("Someone is outside my door shouting", CHECK[1]),
                             ("Yes, that's right.", "Is someone there who is threatening you or hurting you? "
                                                    "A yes or a no is fine."),
                             ("Yes, that's right.", "Is anyone hurt? A yes or a no is fine.")]:
            say(eng, sc, text)
            assert wait_for(lambda: spoken(eng)[-1] == expect, timeout=10), spoken(eng)[-3:]
        st = eng.manager.state
        assert st.immediate_danger.value is True                 # "threatening you?" -> yes = in danger
        say(eng, sc, "Yes or no is fine. No. No.")
        assert wait_for(lambda: st.injuries.value is not None, timeout=10)
        assert st.injuries.value in (False, "no", 0)              # filed under injuries, read as NO
        assert st.threat_nearby.value is None                     # never asked, so never answered
    finally:
        eng._stop_test()


def test_coded_call_is_kept_short_then_closed(fb, tmp_path):
    """14 Nov 2026: a coded call asked 7 questions (danger, location, threat, hurt, talk freely, anything else x2).
    Now: at most 3 questions once the call is flagged coded (location always included), then a short closing."""
    from aeci_agent.engine.old_driver import CODED_CLOSING, LOCATION_CLOSED
    THREAT = "Is someone there who is threatening you or hurting you? A yes or a no is fine."
    fb.next_q = {1: nqs(CHECK), 2: nqs(POLICE, MEDICAL, FREE), 3: nqs(POLICE, MEDICAL, FREE), 4: nqs(MEDICAL, FREE),
                 5: nqs(FREE)}
    eng, sc = make(fb, tmp_path)
    try:
        for text, expect in [("I would like to order a pizza.", CHECK[1]), ("Yes, that's right.", LOCATION_CLOSED),
                             ("House 28, 1st Main Road, Anjanapura", THREAT), ("yes", CODED_CLOSING)]:
            say(eng, sc, text)
            assert wait_for(lambda: spoken(eng)[-1] == expect, timeout=10), spoken(eng)[-3:]
        st = eng.manager.state
        assert wait_for(lambda: st.status == "completed", timeout=5)
        assert "coded call kept short" in (st.end_reason or "")
        assert eng.driver.coded_asked == 3
        assert LOCATION_CLOSED in spoken(eng)
    finally:
        eng._stop_test()


def test_normal_call_is_not_limited(fb, tmp_path):
    fb.next_q = {i: nq(f"Question {i}?") for i in range(1, 6)}
    eng, sc = make(fb, tmp_path)
    try:
        for i in range(1, 6):
            say(eng, sc, "There is a fire in my kitchen and smoke everywhere" if i == 1 else "yes")
            assert wait_for(lambda: spoken(eng)[-1] == f"Question {i}?", timeout=10), spoken(eng)[-3:]
        assert eng.driver.coded is False
    finally:
        eng._stop_test()


def test_intruder_call_gets_no_patient_questions_and_no_service_menu(fb, tmp_path):
    """14 Nov 2026 session 20261114T110056: 'someone is in my house with a gun' was followed by 'Do you need the police,
    an ambulance or the fire service?', then 'Are you awake?' and 'Is the person in the house breathing?'."""
    from aeci_agent.engine.old_driver import EMERGENCY_CHECK
    o = dict(mode="normal")
    menu = ("emergency_check", "Is there an emergency, or are you in any danger right now? Do you need the police, "
                               "an ambulance or the fire service?")
    fb.next_q = {1: nqs(menu, **o), 2: nqs(("conscious", "Are you awake and able to respond?"),
                                        ("breathing", "Is the person in the house breathing?"), FREE, **o),
                 3: nqs(FREE, **o)}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "Hi, I need help. Can you please send help?")
        assert wait_for(lambda: spoken(eng)[-1] == EMERGENCY_CHECK, timeout=10), spoken(eng)[-3:]
        say(eng, sc, "yes, somebody is in my house and they have a gun")
        assert wait_for(lambda: spoken(eng)[-1] == FREE[1], timeout=10), spoken(eng)[-3:]
        s = " | ".join(spoken(eng))
        assert "ambulance or the fire service" not in s and "awake" not in s and "breathing" not in s
    finally:
        eng._stop_test()


def test_patient_questions_still_asked_in_a_medical_call(fb, tmp_path):
    o = dict(mode="normal")
    fb.next_q = {1: nqs(("conscious", "Is he awake and responding when you speak to him?"), **o)}
    fb.extra = {"emergency_type": "medical_emergency"}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "my father collapsed and someone is injured")
        assert wait_for(lambda: spoken(eng)[-1] == "Is he awake and responding when you speak to him?", timeout=10), \
            spoken(eng)[-3:]
    finally:
        eng._stop_test()


# ---------------------------------------------------------------- 14 Nov 2026: no call goes on indefinitely
def test_normal_call_wraps_up_after_the_question_budget_then_closes(fb, tmp_path, monkeypatch):
    from aeci_agent.dialogue import question_bank as QB
    from aeci_agent.engine import old_driver as OD
    monkeypatch.setattr(OD, "MAX_QUESTIONS", 3)
    fb.next_q = {i: nq(f"Question {i}?") for i in range(1, 10)}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "There is a fire in my kitchen at house number 12, 4th cross road, Jayanagar, Bangalore")
        for i in range(1, 4):
            if i > 1:
                say(eng, sc, "yes")
            assert wait_for(lambda: spoken(eng)[-1] == f"Question {i}?", timeout=10), spoken(eng)[-3:]
        say(eng, sc, "yes")
        assert wait_for(lambda: spoken(eng)[-1] == OD.NOTHING_LEFT, timeout=10), spoken(eng)[-3:]
        say(eng, sc, "my neighbour's car is also parked outside")       # more info, but the budget is spent
        assert wait_for(lambda: spoken(eng)[-1] == QB.CLOSING_ACCEPTED, timeout=10), spoken(eng)[-3:]
        st = eng.manager.state
        assert wait_for(lambda: st.status == "completed", timeout=5)
        assert "question limit" in st.end_reason
        assert "Question 4?" not in spoken(eng)
    finally:
        eng._stop_test()


def test_implicit_help_call_has_a_smaller_budget(fb, tmp_path, monkeypatch):
    from aeci_agent.engine import old_driver as OD
    monkeypatch.setattr(OD, "IMPLICIT_MAX_QUESTIONS", 2)
    ih = {"implicit_help": {"level": "moderate"}}
    fb.next_q = {i: nq(f"Question {i}?") for i in range(1, 10)}
    fb.extra = ih
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "Someone is outside my door at house 12, 4th cross, Jayanagar, I am scared")
        assert wait_for(lambda: spoken(eng)[-1] == "Question 1?", timeout=10), spoken(eng)[-3:]
        say(eng, sc, "yes")
        assert wait_for(lambda: spoken(eng)[-1] == "Question 2?", timeout=10), spoken(eng)[-3:]
        say(eng, sc, "yes")
        assert wait_for(lambda: spoken(eng)[-1] == OD.NOTHING_LEFT, timeout=10), spoken(eng)[-3:]
        assert eng.driver.implicit and not eng.driver.coded
    finally:
        eng._stop_test()


def test_hard_backstop_closes_a_call_that_keeps_going(fb, tmp_path, monkeypatch):
    from aeci_agent.engine import old_driver as OD
    monkeypatch.setattr(OD, "MAX_CALLER_TURNS", 3)
    fb.next_q = {i: nq(f"Question {i}?") for i in range(1, 10)}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "There is a fire in my kitchen and smoke everywhere")
        assert wait_for(lambda: spoken(eng)[-1] == "Question 1?", timeout=10)
        say(eng, sc, "yes")
        assert wait_for(lambda: spoken(eng)[-1] == "Question 2?", timeout=10)
        say(eng, sc, "yes")
        st = eng.manager.state
        assert wait_for(lambda: st.status == "completed", timeout=10), spoken(eng)[-3:]
        assert "3 caller turns" in st.end_reason
        time.sleep(0.5)
        assert "Question 3?" not in spoken(eng)
    finally:
        eng._stop_test()


def test_hard_backstop_on_call_length(fb, tmp_path):
    fb.next_q = {i: nq(f"Question {i}?") for i in range(1, 10)}
    eng, sc = make(fb, tmp_path)
    try:
        eng.manager.state.started_at -= 11 * 60
        say(eng, sc, "There is a fire in my kitchen and smoke everywhere")
        st = eng.manager.state
        assert wait_for(lambda: st.status == "completed", timeout=10), spoken(eng)[-3:]
        assert "minute limit" in st.end_reason
    finally:
        eng._stop_test()


def test_silent_caller_call_is_closed_after_the_two_prompts(fb, tmp_path):
    from aeci_agent.engine.old_driver import SILENT_CLOSING
    fb.next_q = {1: nq("Is anyone hurt?")}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "help me")
        assert wait_for(lambda: "Is anyone hurt?" in spoken(eng), timeout=10)
        eng.driver.q_spoken_at -= 13
        eng.driver.silence()
        eng.driver.q_spoken_at -= 20
        eng.driver.silence()
        eng.driver.silence()
        assert SILENT_CLOSING not in spoken(eng)
        eng.driver.q_spoken_at -= 60
        eng.driver.silence()
        st = eng.manager.state
        assert spoken(eng)[-1] == SILENT_CLOSING and st.status == "completed"
        n = len(spoken(eng))
        eng.driver.silence()                                  # nothing more after the close
        assert len(spoken(eng)) == n
    finally:
        eng._stop_test()


def test_silent_caller_mode_in_drive_mode(fb, tmp_path):
    """15 Nov 2026: heavy breathing / sounds with no clear words for 3 turns -> the agent stops asking to repeat."""
    from aeci_agent.dialogue import question_bank as QB
    fb.next_q = {i: nq(f"Question {i}?") for i in range(1, 10)}
    eng, sc = make(fb, tmp_path)
    try:
        for i in range(3):
            say(eng, sc, "", conf=0.1)
            assert wait_for(lambda: len([s for s in spoken(eng) if s.startswith(QB.UNCLEAR_PREFIX)
                                         or s.startswith(QB.SILENT_CALLER[:20])]) >= i + 1, timeout=10), spoken(eng)[-3:]
        assert wait_for(lambda: spoken(eng)[-1] == QB.SILENT_CALLER, timeout=10), spoken(eng)[-3:]
        assert eng.manager.state.human_review_required
        say(eng, sc, "", conf=0.1)
        assert wait_for(lambda: spoken(eng)[-1] == QB.SILENT_CALLER_AGAIN, timeout=10), spoken(eng)[-3:]
    finally:
        eng._stop_test()


def test_agent_voice_echo_is_not_treated_as_the_caller(fb, tmp_path):
    """15 Nov 2026: 'tell me what is happening' is the agent's own greeting picked up by the microphone."""
    from aeci_agent.dialogue import question_bank as QB
    fb.next_q = {1: nq("Is anyone hurt?")}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "Tell me what is happening.", conf=0.8)
        assert wait_for(lambda: any(s.startswith(QB.UNCLEAR_PREFIX) for s in spoken(eng)), timeout=10), spoken(eng)[-3:]
        assert any("removed the agent's own voice" in l["text"] for l in eng.log)
        assert all(t.text != "Tell me what is happening." for t in eng.manager.state.transcript if t.speaker == "caller")
    finally:
        eng._stop_test()
