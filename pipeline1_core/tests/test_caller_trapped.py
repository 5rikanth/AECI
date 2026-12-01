"""Regression for the Jaipur fire call: the CALLER is the trapped victim ('main bahar nahi nikal pa raha')."""
import incident_facts as IF
import question_planner as QP

TURNS = [
    {"speaker": "caller", "text": "मेरे घर में आग लगी है और मैं बाहर नहीं निकल पा रहा हो, मुझे help चाहिए।\""},
    {"speaker": "dispatcher", "text": "What is the address or the nearest landmark? Include the building, floor and any gate or entrance."},
    {"speaker": "caller", "text": "मैं जयपुर में हूँ 9th phase bds second block first cross house number twenty eight मेरा हूँ और यहाँ "
                                  "कीठ्ठी के पास खड़ा हूँ और मैं बाहर नहीं निकल पा रहा हूँ क्योंकि door क"},
]
EXT = {"emergency_type": "fire", "location": "house number twenty eight, 9th phase bds second block",
       "affected_people": [{"description": "the caller", "evidence": "मेरे घर में आग लगी है", "conditions": [],
                            "possibly_trapped": {"evidence": "door क"}}],
       "required_services": [{"service": "fire_brigade", "evidence": "मैं बाहर नहीं निकल पा रहा हूँ", "reason": "fire"}]}


def _out():
    return IF.reconcile_incident(EXT, TURNS)


def test_caller_is_marked_trapped_and_is_the_caller():
    p = _out()["affected_people"][0]
    assert p["is_caller"] is True and p["possibly_trapped"] and p["entrapment_status"] == "reported"


def test_fire_brigade_supported_by_the_callers_fire_statement():
    o = _out()
    assert [s["service"] for s in o["required_services"]] == ["fire_brigade"]
    assert "आग" in o["required_services"][0]["evidence"]


def test_rescue_is_flagged_to_assess_not_recommended():
    o = _out()
    assert any(t["service"] == "rescue" and t["status"] == "to_assess" for t in o["services_to_assess"])
    assert "rescue" not in [s["service"] for s in o["required_services"]]


def test_door_is_not_far_away():
    assert not IF._AWAY.search("kyunki door band hai")
    assert not IF._AWAY.search("the door is jammed")
    assert IF._AWAY.search("yahan se door hoon") and IF._AWAY.search("थोड़ा दूर")
    assert _out()["location_details"]["caller_position"]["relation"] != "away_from_incident"


POSITIVE = ["मेरे घर में आग लगी है और मैं बाहर नहीं निकल पा रहा हो", "I am trapped inside the building", "I can't get out", "main andar phasa hoon",
            "We cannot exit the room", "I'm stuck", "हम अंदर फंसे हुए हैं", "मैं कमरे में फँसा हूँ", "मैं बाहर नहीं जा सकता",
            "दरवाज़ा नहीं खुल रहा, मैं अंदर हूँ", "main flat mein phas gayi hoon", "mai bahar nahi nikal sakta", "hum lift mein atke hue hain",
            "mujhse bahar nahi nikla ja raha", "I'm locked in the bathroom", "I cannot leave the room, the door won't open",
            "we are stuck on the third floor", "I am unable to get out", "मैं और मेरी बेटी अंदर फंसे हैं", "मैं अंदर बंद हूँ",
            "I am stuck and my wife is with me", "kamre mein band hoon main", "main bahar nahi aa pa raha", "I'm pinned under the beam",
            "there is no way out for us, we can't leave"]
NEGATIVE = ["I am not stuck, I am outside", "He is stuck in the lift", "main bahar khada hoon", "my friend is trapped",
            "main bahar hoon, sab theek hai", "mere papa andar phase hain", "I got out safely", "the lift is stuck", "main phasa nahi hoon",
            "mere papa aur bhai andar phase hain", "main bata raha hoon papa andar phase hain", "she can't get out",
            "woh bahar nahi nikal pa raha", "I can get out", "main bahar nikal gaya", "we are not trapped", "मेरे पापा अंदर फंसे हैं",
            "मैं बाहर खड़ा हूँ", "papa kamre mein band hain, main bahar hoon"]


def test_self_trapped_positive_phrasings():
    assert [t for t in POSITIVE if not IF.self_trapped_evidence(t)] == []


def test_self_trapped_negations_and_other_people_do_not_match():
    assert [t for t in NEGATIVE if IF.self_trapped_evidence(t)] == []


def test_evidence_is_a_verbatim_substring():
    for t in POSITIVE:
        assert IF.self_trapped_evidence(t) in t


def test_planner_asks_the_caller_not_about_the_caller_in_third_person():
    o = _out()
    fin = dict(o, followup=None)
    fin["location_details"] = dict(o["location_details"])
    r = QP.plan(fin, TURNS)
    allq = r["next"] + r["later"]
    slots = [q["slot"] for q in allq]
    assert "caller_where" in slots and "caller_breathing" in slots
    assert not any("the caller" in q["text"] for q in allq)
    assert "conscious" not in slots and "age" not in slots
