import question_planner as QP

T = lambda *a: [{"speaker": s, "text": t} for s, t in a]
FIRE = {"emergency_type": "fire", "hazard_status": {"fire_status": "confirmed"},
        "affected_people": [{"description": "person inside", "possibly_trapped": {"evidence": "stuck"},
                             "conditions": [{"condition": "unconscious"}], "consciousness": {"status": "unconscious"}}]}
SAID = ("caller", "There is a fire, someone is stuck inside and is unconscious")


def slots(r):
    return [q["slot"] for q in r["next"]]


def test_no_caller_input_gives_no_questions():
    assert QP.plan({}, [])["status"] == "no_caller_input"


def test_fire_example_asks_location_and_breathing_first():
    r = QP.plan(FIRE, T(SAID))
    assert r["scenario"] == "fire" and "location" in slots(r) and "breathing" in slots(r)
    assert "conscious" not in slots(r)                       # already stated, not asked again


def test_works_without_extraction_from_caller_words():
    r = QP.plan({"emergency_type": "unknown"}, T(SAID))
    assert r["scenario"] == "fire" and slots(r)[0] == "location"


def test_answered_question_is_not_asked_again():
    r = QP.plan(dict(FIRE, location="12 MG Road"), T(SAID, ("dispatcher", "What is your address?"), ("caller", "12 MG Road")))
    assert "location" not in slots(r)


def test_unanswered_question_is_asked_again():
    r = QP.plan(FIRE, T(SAID, ("dispatcher", "What is your address?")))
    assert "location" in slots(r)


def test_bare_home_is_not_an_address():
    r = QP.plan(dict(FIRE, location="home"), T(SAID))
    assert r["next"][0]["slot"] == "location" and "home" in r["next"][0]["text"]


def test_closed_mode_only_yes_no_wording():
    r = QP.plan(dict(FIRE, followup={"level": "strong"}), T(SAID))
    assert r["mode"] == "closed_only" and r["next"]
    assert all(q["hinglish"] is None for q in r["next"]) and all("Why" not in q["text"] for q in r["next"])
    assert all(q["slot"] not in ("trapped_where", "age", "description") for q in r["next"] + r["later"])


def test_never_more_than_limit_and_priority_sorted():
    r = QP.plan(FIRE, T(SAID), max_next=2)
    assert len(r["next"]) == 2 and [q["priority"] for q in r["next"]] == sorted(q["priority"] for q in r["next"])


def test_crime_asks_threat_and_weapon():
    r = QP.plan({"emergency_type": "personal_safety", "location": "5 Park St"}, T(("caller", "Someone is attacking me")))
    assert {"suspect", "weapon"} <= set(slots(r) + [q["slot"] for q in r["later"]])


def test_never_raises_on_garbage():
    assert QP.plan({"affected_people": "x"}, [{"speaker": "caller", "text": "fire"}])["status"] in ("ok", "unavailable")


def test_no_instructions_in_wording():
    for q in QP.Q.values():
        assert "CPR" not in q["text"] and "go back" not in q["text"].lower()


def _fallback(text):
    r = QP.plan({}, T(("caller", text)))
    return r["scenario"], [q["slot"] for q in r["next"]] + [q["slot"] for q in r["later"]]


def test_hinglish_fire_trapped_unconscious_not_reasked():
    sc, sl = _fallback("Mere ghar mein aag lag gayi hai, ek aadmi andar phasa hai aur behosh hai")
    assert sc == "fire" and "location" in sl and "trapped" not in sl and "conscious" not in sl


def test_hinglish_medical_does_not_ask_what_was_said():
    sc, sl = _fallback("Mere papa gir gaye hain aur behosh hain, saans nahi aa rahi")
    assert sc == "medical_emergency" and "breathing" not in sl and "conscious" not in sl


def test_hinglish_follow_and_devanagari_fire():
    assert _fallback("Ek aadmi mujhe follow kar raha hai")[0] == "personal_safety"
    assert _fallback("आग लग गई है, कोई अंदर फंसा है")[0] == "fire"


# ---- regression: the caller already said "smoke" and "trouble breathing" (Jaipur-style call, turn 5) -----------------------------
CALLER_FIRE = {
    "emergency_type": "fire", "location": "bds second > block (as heard by ASR, unverified)",
    "hazard_status": {"fire_status": "confirmed", "smoke": True},
    "emergency_validation": {"grounded_evidence": {"medical": ['breathing_difficulty: "सांस लेने में"']}},
    "affected_people": [{"description": "the caller", "is_caller": True, "possibly_trapped": {"evidence": "फँसा हु"},
                         "entrapment_status": "reported", "conditions": [{"condition": "smoke"}]}],
    "location_details": {"incident_location": {"components": [{"label": "bds second > block", "status": "current"}],
                                               "uncertain_components": ["bds second > block"]}},
}
CALLER_TURNS = T(("caller", "मेरे घर में आग लगी है और मैं मेरे room में फँसा हु"),
                 ("dispatcher", "What is the address or the nearest landmark?"), ("caller", "मैं bds second block में हो"),
                 ("dispatcher", "Which room or floor are you in right now? Is the door or the way out blocked?"),
                 ("caller", "मैं first floor में हो और balcony के पास खड़ा हुआ। यहाँ पर बहुत smoke है और मुझे सांस लेने में तकल"))


def test_smoke_and_breathing_already_stated_are_not_asked_again():
    r = QP.plan(CALLER_FIRE, CALLER_TURNS)
    txt = " ".join(q["text"] for q in r["next"] + r["later"]).lower()
    assert "smoke" not in txt and "breathing" not in txt
    assert "caller_where" not in slots(r)                       # asked and answered


def test_only_the_missing_half_is_asked():
    f = dict(CALLER_FIRE, emergency_validation={})
    f["affected_people"] = [dict(CALLER_FIRE["affected_people"][0], conditions=[])]
    r = QP.plan(f, T(("caller", "fire, I am trapped, there is smoke")))
    txt = [q["text"] for q in r["next"] + r["later"]]
    assert "Are you having any trouble breathing?" in txt and not any("Is there smoke" in t for t in txt)


def test_others_inside_wording_for_a_trapped_caller():
    r = QP.plan(CALLER_FIRE, CALLER_TURNS)
    assert any(q["text"] == "Is anyone else in the house or building with you?" for q in r["next"] + r["later"])
    assert not any("hurt or in danger" in q["text"] for q in r["next"] + r["later"])


PIZZA = ("caller", "मुझे एक pizza order करना था।")


def test_non_emergency_call_gets_the_safety_check_before_routine_questions():
    r = QP.plan({"emergency_type": "unknown"}, T(PIZZA))
    assert slots(r)[:2] == ["emergency_check", "free_to_talk"]
    assert "location" not in slots(r) and "location" in [q["slot"] for q in r["later"]]   # routine questions wait until an emergency is confirmed


def test_safety_check_is_not_repeated_once_asked():
    r = QP.plan({"emergency_type": "unknown"},
                T(PIZZA, ("dispatcher", "Is there an emergency, or are you in any danger right now?"), ("caller", "No")))
    assert "emergency_check" not in slots(r)


def test_real_emergency_does_not_get_the_safety_check():
    assert "emergency_check" not in slots(QP.plan(FIRE, T(SAID)))
