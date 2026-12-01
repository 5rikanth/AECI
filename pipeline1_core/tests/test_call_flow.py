import call_flow as CF

D, C = "dispatcher", "caller"
F = {"location": "3507 35th Street", "protocol_matches": [{"protocol_id": "MED-01", "dispatcher_actions": ["Follow agency fall protocol"]}],
     "next_questions": {"scenario": "medical_emergency", "next": [{"slot": "breathing", "text": "Is he breathing?"}], "later": []}}


def t(*p):
    return [{"speaker": a, "text": b} for a, b in p]


def st(r):
    return {s["key"]: s["status"] for s in r["stages"]}


def test_start_of_call_asks_for_address_first():
    r = CF.stages({}, t((C, "I need an ambulance")))
    assert r["status"] == "ok" and st(r)["address"] == "next" and st(r)["dispatch"] == "pending"


def test_only_one_stage_is_next():
    r = CF.stages(F, t((C, "my dad fell")))
    assert sum(1 for s in r["stages"] if s["status"] == "next") == 1


def test_readback_dispatch_scene_closure_detected():
    r = CF.stages(F, t((C, "x"), (D, "Can you repeat the address for verification?"), (D, "Help is on the way, stay on the line"),
                       (D, "Is anyone there to meet the crew? Put pets away, unlock the gate, gather medications, turn on the outside light"),
                       (D, "Call us back if he gets worse")))
    s = st(r)
    assert s["address"] == s["dispatch"] == s["scene_prep"] == s["closure"] == "done"


def test_pre_arrival_shows_only_protocol_card_text_never_invented():
    r = CF.stages(F, t((C, "x"), (D, "Help is on the way")))
    p = [x for x in r["stages"] if x["key"] == "pre_arrival"][0]
    assert p["suggest"] is None and "Follow agency fall protocol" in p["note"]


def test_never_raises_on_bad_input():
    assert CF.stages(None, None)["status"] in ("ok", "error")
