import json

import question_generator as QG
import question_planner as QP

T = lambda *a: [{"speaker": s, "text": t} for s, t in a]


class Fake:
    def __init__(self, out):
        self.out, self.calls = out, 0

    def generate_chat(self, messages, max_new_tokens=300):
        self.calls += 1
        return self.out if isinstance(self.out, str) else json.dumps(self.out)


FIRE = {"emergency_type": "fire", "hazard_status": {"fire_status": "confirmed"},
        "affected_people": [{"description": "the caller's father", "conditions": [{"condition": "collapsed"}]}]}
SAID = T(("caller", "There is a fire in the kitchen and my father collapsed"))


def Q(en, hi="x", why="because"):
    return {"en": en, "hinglish": hi, "why": why}


def plan_for(final=FIRE, turns=SAID):
    return QP.plan(final, turns)


def test_valid_question_is_accepted_and_tagged():
    v = QG.validate(Q("Is the fire still spreading to other rooms?"), [], [])
    assert v and v["origin"] == "model" and v["why"].startswith("Generated for this call")


def test_instructions_and_non_questions_are_rejected():
    for bad in ["Start CPR on your father?", "Please move him outside.", "Tell me what happened", "Is he breathing? Is he awake?",
                "Can you apply pressure to the wound?", "Pour water on the fire?", "Fire?"]:
        assert QG.validate(Q(bad), [], []) is None, bad


def test_repeating_an_asked_question_is_rejected():
    assert QG.validate(Q("What is your address?"), ["What is your address?"], []) is None


def test_closed_mode_requires_yes_no_form():
    assert QG.validate(Q("Where is he?"), [], [], closed_only=True) is None
    assert QG.validate(Q("Is he inside the house?"), [], [], closed_only=True)


def test_generated_questions_replace_generic_ones_but_location_stays_first():
    p = plan_for()
    m = Fake({"questions": [Q("Is the fire close to your father right now?"), Q("Can the fire crew reach the kitchen side door?")]})
    r = QG.augment(p, m, FIRE, SAID)
    assert r["generated"] and r["next"][0]["slot"] == "location"
    assert [q["origin"] for q in r["next"] if q.get("origin")] == ["model", "model"]
    assert len(r["next"]) <= 3


def test_garbage_or_failure_leaves_the_rule_plan_unchanged():
    p = plan_for()
    for out in ["not json", {"questions": "x"}, {"questions": [Q("Do CPR?")]}]:
        assert QG.augment(p, Fake(out), FIRE, SAID) == p
    class Boom:
        def generate_chat(self, *a, **k): raise RuntimeError("gpu")
    assert QG.augment(p, Boom(), FIRE, SAID) == p
    assert QG.augment(p, None, FIRE, SAID) == p


def test_no_scenario_means_no_model_call():
    p = QP.plan({"emergency_type": "unknown"}, T(("caller", "I want to order a pizza")))
    m = Fake({"questions": [Q("Is it hot?")]})
    assert QG.augment(p, m, {}, T(("caller", "I want to order a pizza"))) == p and m.calls == 0


def test_result_is_cached_per_call_state():
    p, cache = plan_for(), {}
    m = Fake({"questions": [Q("Is the fire close to your father right now?")]})
    QG.augment(p, m, FIRE, SAID, cache)
    QG.augment(p, m, FIRE, SAID, cache)
    assert m.calls == 1


def test_non_emergency_call_only_gets_the_safety_check_first():
    r = QP.plan({"emergency_type": "unknown"}, T(("caller", "मुझे एक pizza order करना था।")))
    assert [q["slot"] for q in r["next"]] == ["emergency_check", "free_to_talk", "what_happened"]
    assert "callback" not in [q["slot"] for q in r["next"]]


class _Pipe:
    _extractor = "base"


def test_resolve_model_defaults_to_the_extractor(monkeypatch):
    monkeypatch.delenv("AECI_QGEN_MODEL", raising=False)
    assert QG.resolve_model(_Pipe()) == "base"


def test_resolve_model_falls_back_when_the_separate_model_cannot_load(monkeypatch):
    monkeypatch.setenv("AECI_QGEN_MODEL", "no/such-model")
    p = _Pipe()
    assert QG.resolve_model(p) == "base"                    # loading fails in the test environment -> fallback, no exception
    assert QG.resolve_model(p) == "base" and getattr(p, "_qgen_error", None)   # failure remembered, not retried


def test_question_asking_the_caller_about_weapons_is_rejected_but_asking_about_the_intruder_is_kept():
    assert QG.validate(Q("Do you have any weapons?"), [], []) is None and QG.validate(Q("Are there any weapons in the house?"), [], []) is None
    assert QG.validate(Q("Can you see whether the intruder has a weapon?"), [], [])


def test_generated_questions_carry_no_model_written_hinglish():
    assert QG.validate({"en": "Where is the fire located?", "hinglish": "kuch galat", "why": "x"}, [], [])["hinglish"] is None
