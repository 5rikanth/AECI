"""Regression tests for the NLU / dialogue fixes of 11 Nov 2026.

Each case comes from a real failure: the saved session 20261110T144016_0a751f (break-in with a gun), plus the
robber and Hinglish fire calls replayed through ConversationManager. No audio or model files are needed.
"""
import pytest

from aeci_agent.nlu.slots import (extract_danger, extract_injuries, extract_people, extract_service_request,
                                  extract_types)
from aeci_agent.nlu.text import normalize
from aeci_agent.nlu.yesno import read_yes_no


# ---------------------------------------------------------------- text normalisation
@pytest.mark.parametrize("raw, want", [
    ("Nobody's injured", "nobody is injured"),
    ("No one's hurt", "no one is hurt"),
    ("कोई घायल नहीं है", "koi ghayal nahi hai"),
    ("पुलिस भेजो।", "police bhejo ."),
    ("जल्दी आओ", "जल्दी आओ"),                 # whole words only: जल inside जल्दी is NOT rewritten
    ("he's here", "he's here"),               # other contractions untouched (patterns rely on them)
])
def test_normalize(raw, want):
    assert normalize(raw) == want


# ---------------------------------------------------------------- yes / no
@pytest.mark.parametrize("text, want", [
    ("haan", "yes"), ("haan ji", "yes"), ("ji haan", "yes"), ("theek hai", "yes"), ("हाँ", "yes"),
    ("nahi", "no"), ("ji nahi", "no"), ("bilkul nahi", "no"), ("नहीं", "no"),
    ("pata nahi", "unsure"), ("mujhe nahi pata", "unsure"), ("shayad", "unsure"),
    ("nobody's injured", "no"), ("no one's hurt", "no"),
    ("yes", "yes"), ("no", "no"), ("not sure", "unsure"),
])
def test_yes_no(text, want):
    assert read_yes_no(text).value == want


# ---------------------------------------------------------------- injuries
@pytest.mark.parametrize("text, want", [
    ("I'm still here. Nobody's injured.", False),
    ("no one's hurt", False),
    ("koi ghayal nahi hai", False),
    ("kisi ko chot nahi lagi", False),
    ("कोई घायल नहीं है", False),
    ("mera bhai ghayal hai", True),
    ("he is bleeding", True),
    ("woh behosh hai", True),
])
def test_injuries(text, want):
    assert extract_injuries(text)[0] is want


# ---------------------------------------------------------------- incident type
@pytest.mark.parametrize("text, want", [
    ("a robber is in my house", "break_in"),
    ("there are robbers downstairs", "break_in"),
    ("mere ghar mein chor ghus gaya hai", "break_in"),
    ("i think he has a gun", "violence"),
    ("Yes, I think he might be armed.", "violence"),
    ("woh mujhe maar raha hai", "violence"),
    ("uske paas chaku hai", "violence"),
    ("mere ghar mein aag lag gayi hai", "fire"),
    ("मेरे घर में आग लग गई है", "fire"),
    ("bahut dhuan hai", "fire"),
    ("bike ki takkar ho gayi", "accident"),
    ("papa behosh ho gaye", "medical"),
])
def test_types(text, want):
    assert want in extract_types(text)


@pytest.mark.parametrize("text", ["aag nahi lagi", "koi chor nahi hai", "there is no fire"])
def test_types_negated(text):
    assert extract_types(text) == {}


def test_danger_hinglish():
    assert extract_danger("bachao, woh andar ghus gaya")[0] is True
    assert extract_danger("uske paas bandook hai")[0] is True


def test_people_alone_hinglish():
    assert extract_people("main akeli hoon")[:2] == (1, "alone")


# ---------------------------------------------------------------- explicit service requests
@pytest.mark.parametrize("text, want", [
    ("no i need police", ["police"]),         # leading "no" answers the previous question
    ("send police", ["police"]),
    ("police!", ["police"]),
    ("please send an ambulance", ["ambulance"]),
    ("ambulance chahiye jaldi", ["ambulance"]),
    ("police bhejo", ["police"]),
    ("पुलिस भेजो", ["police"]),
    ("call the fire brigade", ["fire_rescue"]),
    ("we need police and an ambulance", ["ambulance", "police"]),
    ("i need a doctor", ["ambulance"]),
    ("don't call the police", []),
    ("police mat bulao", []),
    ("no need for an ambulance", []),
    ("my husband is a police officer", []),
    ("the police station is near my house", []),
])
def test_service_request(text, want):
    assert sorted(extract_service_request(text)[0]) == sorted(want)


# ---------------------------------------------------------------- whole conversations
def _run(manager, lines):
    m = manager()
    turns = [m.handle_caller_utterance(t, 0.9, []) for t in lines]
    return m, turns


def test_nov10_session_no_more_unclear_and_police_recorded(manager):
    lines = ["Someone is trying to break out and I need help.", "I have to post.", "Yes, I think he might be armed.",
             "I live at house number 28, third main road, first cross Anjanapura.",
             "I'm still here. Nobody's injured.", "i think he has a gun", "no", "no i need police", "send police"]
    m, turns = _run(manager, lines)
    st = m.state
    assert st.emergency_type == "violence"                    # was unspecified_emergency
    assert st.injuries.value is False                         # "Nobody's injured" understood
    assert "police" in st.requested_services
    assert all("didn't catch" not in t.text for t in turns)   # was asked to repeat twice
    assert "asking for the police" in turns[-1].text          # repeated request is acknowledged, not "unclear"
    rec = st.service_recommendation
    assert rec.get("primary") == "police"


def test_robber_call_typed_as_break_in(manager):
    m, turns = _run(manager, ["a robber is in my house"])
    assert m.state.emergency_type == "break_in"
    assert "what is happening" not in turns[0].text.lower()  # was asked again right after saying it


def test_hinglish_fire_call(manager):
    lines = ["mere ghar mein aag lag gayi hai", "haan", "nahi", "house number 5, MG road, Bangalore",
             "koi ghayal nahi hai", "haan"]
    m, turns = _run(manager, lines)
    st = m.state
    assert st.emergency_type == "fire"
    assert st.everyone_out.value is not None                  # "haan" understood
    assert st.injuries.value is False
    assert all("didn't catch" not in t.text for t in turns)
    assert st.service_recommendation.get("primary") == "fire_rescue"


def test_request_alone_gives_a_service_card(manager):
    m, _ = _run(manager, ["please send an ambulance"])
    rec = m.state.service_recommendation
    assert rec["primary"] == "ambulance"
    assert any(r["service"] == "ambulance" and "asked" in " ".join(r["evidence"]) for r in rec["recommendations"])
