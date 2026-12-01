"""Language understanding: yes/no in context, slots, implicit cues."""
import pytest

from aeci_agent.nlu.analyzer import analyze_utterance
from aeci_agent.nlu.implicit_cues import extract_implicit
from aeci_agent.nlu.yesno import read_yes_no


@pytest.mark.parametrize("text,val", [
    ("yes", "yes"), ("Yeah.", "yes"), ("yep", "yes"), ("mm-hm", "yes"), ("uh huh", "yes"), ("correct", "yes"),
    ("I am", "yes"), ("yes please send someone", "yes"),
    ("no", "no"), ("Nope", "no"), ("nah", "no"), ("no no", "no"), ("I'm not hurt", "no"), ("I can't", "no"),
    ("I don't know", "unsure"), ("not sure", "unsure"), ("maybe", "unsure"),
    ("I'm scared", "unclear"), ("there is a fire in the kitchen", "unclear"), ("", "unclear"),
])
def test_yes_no(text, val):
    assert read_yes_no(text).value == val


def test_location_full_and_partial():
    a = analyze_utterance("I need a pizza. The address is House No. 681, Bengaluru. There are two of us.")
    assert a.location.house_number == "681" and a.location.city == "Bengaluru"
    assert a.location.completeness == "full"
    assert a.people_count == 2
    p = analyze_utterance("I am on MG Road")
    assert p.location.completeness == "partial" and p.location.missing_part() == "city"


def test_location_merges_gradually():
    from aeci_agent.nlu.slots import LocationInfo
    loc = LocationInfo()
    loc.merge(analyze_utterance("I'm on MG Road").location)
    assert loc.completeness == "partial"
    loc.merge(analyze_utterance("it is in Bangalore").location)
    assert loc.completeness == "full" and "Bangalore" in loc.text()


def test_people_counts():
    assert analyze_utterance("me and my two kids are hiding").people_count == 3
    assert analyze_utterance("I am alone").people_count == 1
    assert analyze_utterance("there are three of us").people_count == 3


def test_injuries_and_negation():
    assert analyze_utterance("Someone is injured").injuries is True
    assert analyze_utterance("Nobody is hurt").injuries is False
    assert analyze_utterance("he is bleeding badly").injuries is True


def test_danger_and_threat():
    a = analyze_utterance("He is still here, he has a knife")
    assert a.immediate_danger is True and a.threat_nearby is True
    b = analyze_utterance("I'm safe now, he left")
    assert b.immediate_danger is False and b.threat_nearby is False


def test_implicit_cues_pizza_vs_genuine():
    coded = extract_implicit("I need a pizza. The address is House No. 681, Bengaluru. There are two of us.")
    assert coded.pretext and not coded.order_details and coded.people_in_request
    genuine = extract_implicit("I want to order two pizzas to my house.")
    assert genuine.pretext and genuine.order_details


def test_cannot_speak_freely():
    assert analyze_utterance("I can't talk right now").can_speak_freely is False
