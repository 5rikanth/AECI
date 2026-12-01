"""Conversation scenarios (brief items 9-17). Acoustic evidence comes from the real detector run on real audio
(ESC-50 / Commons clips mixed under a real speech recording), not from hand-made events."""
import os

from conftest import MIX
from aeci_agent.dialogue.question_bank import COMPLETION_QUESTION


def talk(m, lines, events=None):
    out = []
    for line in lines:
        t = m.handle_caller_utterance(line, events=events)
        out.append(t)
        if t.end_conversation:
            break
    return out


def asked(turns, qid):
    return [t for t in turns if t.question_id == qid]


# 9 ------------------------------------------------------------ implicit pizza-order distress
def test_implicit_pizza_distress(manager):
    m = manager()
    t = m.handle_caller_utterance("I need a pizza. The address is House No. 681, Bengaluru. There are two of us.")
    assert t.question_id == "coded_check"
    assert "normal food order" in t.text and "unsafe" in t.text
    assert m.state.hypotheses.get("coded_distress", 0) >= 0.3
    assert m.state.classification == "possible_emergency"
    t = m.handle_caller_utterance("I am somewhere unsafe")
    assert m.state.classification == "likely_emergency"
    assert m.state.emergency_type == "coded_distress"
    assert m.state.can_speak_freely.value is False          # switches to yes/no questions
    assert "yes or no" in t.text.lower()
    assert m.state.escalation_recommended and not m.state.escalation_confirmed_by_human


# 10 ----------------------------------------------------------- normal pizza order
def test_normal_pizza_order(manager):
    m = manager()
    t = m.handle_caller_utterance("I want to order two pizzas to my house.")
    assert m.state.classification == "no_emergency_indicated"
    assert m.state.emergency_type is None
    assert t.question_id == "non_emergency_check"
    t = m.handle_caller_utterance("no")
    assert t.question_id == "completion" and t.text == COMPLETION_QUESTION
    assert not m.state.human_review_required


# 11 ----------------------------------------------------------- caller confirms immediate danger (gunfire audio)
def test_caller_confirms_danger_with_gunfire(manager, analyze):
    events = analyze(os.path.join(MIX, "speech_gunshot_snr+0.wav")).events
    assert any(e.group == "gunshot" for e in events)
    m = manager()
    t = m.handle_caller_utterance("I am at home. I don't know what is happening.", events=events)
    assert t.question_id == "acoustic_gunshot"
    assert "may be hearing gunshots" in t.text and "immediate danger" in t.text   # never "definitely"
    t = m.handle_caller_utterance("yes", events=events)
    st = m.state
    assert st.immediate_danger.value is True and st.immediate_danger.source == "answer"
    assert st.emergency_type == "gunfire" and st.classification == "likely_emergency"
    assert st.escalation_recommended
    assert "flagging this as urgent for a human operator" in t.text


# 12 ----------------------------------------------------------- caller denies emergency
def test_caller_denies_emergency_quiet(manager):
    m = manager()
    m.handle_caller_utterance("Hello, I think I dialled the wrong number.")
    t = m.handle_caller_utterance("no")                      # do you need emergency help? no
    assert m.state.needs_help.value is False
    assert t.question_id == "completion"
    assert m.state.classification == "no_emergency_indicated"


def test_caller_denies_but_glass_and_shouting_audio(manager, analyze):
    """Denial does not erase acoustic evidence: the agent asks once and flags human review."""
    events = analyze(os.path.join(MIX, "speech_glass_snr+0.wav")).events
    assert any(e.group == "glass_breaking" for e in events)
    m = manager()
    t = m.handle_caller_utterance("Everything is fine. I just need someone to come quickly.", events=events)
    assert t.question_id == "acoustic_violence" and "glass breaking" in t.text
    t = m.handle_caller_utterance("yes", events=events)      # "yes, I'm safe"
    assert m.state.immediate_danger.value is False
    # denial path continues to the end but keeps the evidence and review
    for line in ["no", "no", "yes"]:
        if m.ended:
            break
        t = m.handle_caller_utterance(line, events=events)
    assert m.state.acoustic_events, "acoustic evidence must be preserved"
    assert m.state.human_review_required


# 13 ----------------------------------------------------------- injuries (accident + real siren audio)
def test_caller_reports_injuries(manager, analyze):
    events = analyze(os.path.join(MIX, "speech_siren_snr-6.wav")).events
    m = manager()
    t = m.handle_caller_utterance("There has been an accident. Someone is injured.", events=events)
    st = m.state
    assert st.injuries.value is True and st.emergency_type == "accident"
    assert "someone is hurt" in t.text
    # only missing critical details are asked; injuries are not asked again
    turns = talk(m, ["near the bus stand on Hosur Road, Bengaluru", "yes", "no", "three of us"], events)
    assert not asked(turns, "injuries")
    assert any(t.question_id == "victim_conscious" for t in turns)
    assert st.people_count.value == 3


# 14 ----------------------------------------------------------- location given gradually
def test_location_gradually(manager):
    m = manager()
    m.handle_caller_utterance("Someone broke into my house, there is an intruder")
    m.handle_caller_utterance("yes")                          # in danger
    t = m.state.last_agent_turn()
    assert t.kind == "location_can"
    t = m.handle_caller_utterance("yes")
    assert t.question_id == "location_open"
    t = m.handle_caller_utterance("I'm on MG Road")
    assert m.state.location.completeness == "partial"
    assert t.question_id == "location_city"
    t = m.handle_caller_utterance("Bengaluru, near the metro station")
    assert m.state.location.completeness == "full"
    assert "MG Road".lower() in m.state.location.text().lower() and "Bengaluru" in m.state.location.text()
    assert t.question_id not in ("location_city", "location_street", "location_open", "location_can")


# 15 ----------------------------------------------------------- caller answers only yes/no
def test_yes_no_only_caller_reaches_completion(manager, analyze):
    events = analyze(os.path.join(MIX, "speech_gunshot_snr+0.wav")).events
    m = manager()
    m.handle_caller_utterance("help", events=events)
    turns, guard = [], 0
    while not m.ended and guard < 25:
        last = m.state.last_agent_turn()
        reply = "yes" if guard % 2 == 0 else "no"
        if last.kind == "completion":
            reply = "yes"
        turns.append(m.handle_caller_utterance(reply, events=events))
        guard += 1
    assert m.ended, "a yes/no-only caller must still reach completion"
    assert m.state.completion_answer == "accepted"
    # every question asked was answerable with yes/no, or had a yes/no fallback
    open_qs = [t for t in turns if t.question_id in ("location_open", "people_count_open", "situation_open",
                                                       "location_city", "location_street")]
    assert len(open_qs) <= 2
    assert m.state.human_review_required          # e.g. exact location unknown


# 16 ----------------------------------------------------------- completion question asked when sufficient
def test_completion_question_and_accept(manager):
    m = manager()
    t = m.handle_caller_utterance("My father collapsed, he is unconscious. We are at 22 Brigade Road, Bengaluru.")
    turns = [t] + talk(m, ["yes", "no", "two of us"])
    comp = [t for t in turns if t.question_id == "completion"]
    assert comp and comp[0].text == COMPLETION_QUESTION
    assert m.state.sufficient_information and m.state.completion_asked
    t = m.handle_caller_utterance("yes")
    assert t.end_conversation and m.state.status == "completed"
    assert m.state.completion_answer == "accepted"
    assert m.state.end_reason == "caller accepted completion"


def test_never_ends_by_turn_count(manager):
    """Unclear replies forever never end the conversation."""
    m = manager()
    m.handle_caller_utterance("There is a fire in my building")
    for _ in range(30):
        t = m.handle_caller_utterance("hmm")
        assert not t.end_conversation
    assert m.state.status != "completed"


# 17 ----------------------------------------------------------- caller rejects completion
def test_caller_rejects_completion(manager):
    m = manager()
    m.handle_caller_utterance("I want to order two pizzas to my house.")
    t = m.handle_caller_utterance("no")
    assert t.question_id == "completion"
    t = m.handle_caller_utterance("no")
    assert m.state.completion_answer == "rejected" and m.state.status == "active"
    assert t.question_id == "after_reject"
    assert "additional assistance or information" in t.text
    t = m.handle_caller_utterance("Actually my neighbour is lying on the road, he is bleeding")
    assert m.state.injuries.value is True
    assert m.state.status == "active" and t.question_id != "completion"


def test_new_critical_info_during_completion_reopens(manager):
    m = manager()
    m.handle_caller_utterance("I want to order two pizzas to my house.")
    m.handle_caller_utterance("no")
    t = m.handle_caller_utterance("yes but he is still here and he has a knife")
    assert m.state.status == "active" and not t.end_conversation
    assert m.state.immediate_danger.value is True


def test_unclear_speech_asks_to_repeat(manager):
    m = manager()
    m.handle_caller_utterance("There has been an accident")
    t = m.handle_caller_utterance("", asr_confidence=None)
    assert t.kind == "clarify" and t.text.startswith("Sorry, I didn't catch that.")
    t = m.handle_caller_utterance("something", asr_confidence=0.1)
    # second unclear reply to the same question: the agent records "no clear answer" and moves on
    assert t.text.startswith("Sorry, I didn't catch that.")
    assert not t.end_conversation


def test_one_question_per_turn(manager):
    m = manager()
    turns = [m.handle_caller_utterance("There has been an accident. Someone is injured.")]
    turns += talk(m, ["12 Park Street, Kolkata", "yes", "no", "two", "no"])
    for t in turns:
        assert t.text.count("?") <= 1, t.text


def test_no_question_repeated_after_clear_answers(manager, analyze):
    events = analyze(os.path.join(MIX, "speech_gunshot_snr+0.wav")).events
    m = manager()
    turns = [m.handle_caller_utterance("I am at home. I don't know what is happening.", events=events)]
    turns += talk(m, ["yes", "House number 22, MG Road, Bengaluru", "yes", "no", "no", "yes"], events)
    ids = [t.question_id for t in turns if t.question_id and t.question_id != "completion"]
    assert len(ids) == len(set(ids)), ids
    assert m.ended


def test_volunteered_information_is_not_asked(manager):
    m = manager()
    m.handle_caller_utterance("My friend fell off his bike on 5th Cross Road, Mysuru. He is bleeding, "
                              "there are two of us and we are safe.")
    turns = talk(m, ["yes", "yes"])
    asked_ids = {t.question_id for t in turns} | {m.state.transcript[2].kind}
    assert not asked_ids & {"location_can", "location_open", "injuries", "people_others", "danger"}, asked_ids


# 15 Nov 2026 ------------------------------------------------- silent caller: sound but no clear words
def test_silent_caller_mode_after_three_unclear_turns(manager):
    from aeci_agent.dialogue import question_bank as QB
    m = manager()
    m.handle_caller_utterance("There has been an accident")
    t1 = m.handle_caller_utterance("", asr_confidence=None)
    t2 = m.handle_caller_utterance("hhh", asr_confidence=0.1)
    assert t1.text.startswith(QB.UNCLEAR_PREFIX) and t2.text.startswith(QB.UNCLEAR_PREFIX)
    t3 = m.handle_caller_utterance("", asr_confidence=None)
    assert t3.text == QB.SILENT_CALLER and t3.question_id == "silent_caller" and not t3.end_conversation
    assert m.state.human_review_required
    assert any("silent caller" in r for r in m.state.human_review_reasons)
    t4 = m.handle_caller_utterance("", asr_confidence=None)
    assert t4.text == QB.SILENT_CALLER_AGAIN                      # no repeats of the long line, no "say that again"
    t5 = m.handle_caller_utterance("yes he is hurt", asr_confidence=0.9)   # clear words again: normal questions resume
    assert not m.silent_caller_mode and t5.question_id != "silent_caller"
