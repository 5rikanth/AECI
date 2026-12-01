"""The language-model judgement of 'the caller cannot leave' is accepted only when quote-verified, and never trusted blindly."""
import json

import incident_facts as IF
import self_state_agent as SS


class Fake:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def generate_chat(self, messages, max_new_tokens=80):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply(messages) if callable(self.reply) else self.reply


def J(ans, quote=""):
    return json.dumps({"caller_cannot_leave": ans, "quote": quote}, ensure_ascii=False)


TEXT = "Aag lagi hai aur hamare liye neeche jaane ka koi raasta nahi mil raha"      # a wording the rules do not know


def test_rules_miss_this_wording_so_the_model_is_needed():
    assert IF.self_trapped_evidence(TEXT) is None


def test_yes_with_verbatim_quote_is_accepted():
    j = SS.judge_turn(Fake(J("yes", "hamare liye neeche jaane ka koi raasta nahi mil raha")), TEXT)
    assert j["answer"] == "yes" and j["quote"] == "hamare liye neeche jaane ka koi raasta nahi mil raha" and j["quote"] in TEXT


def test_quote_is_returned_with_the_turns_own_casing():
    j = SS.judge_turn(Fake(J("yes", "HAMARE LIYE NEECHE JAANE KA KOI RAASTA NAHI MIL RAHA")), TEXT)
    assert j["quote"] == "hamare liye neeche jaane ka koi raasta nahi mil raha"


def test_made_up_quote_is_rejected():
    j = SS.judge_turn(Fake(J("yes", "main andar phasa hoon")), TEXT)
    assert j["answer"] != "yes" and j["quote"] is None


def test_no_and_unclear_give_no_quote():
    assert SS.judge_turn(Fake(J("no")), TEXT)["quote"] is None
    assert SS.judge_turn(Fake(J("unclear")), TEXT)["quote"] is None


def test_negated_yes_is_rejected():
    t = "I am not stuck, I am standing outside"
    assert SS.judge_turn(Fake(J("yes", "I am not stuck")), t)["answer"] == "no"


def test_bad_json_and_exceptions_never_raise():
    assert SS.judge_turn(Fake("blah"), TEXT)["answer"] == "error"
    assert SS.judge_turn(Fake(RuntimeError("cuda oom")), TEXT)["answer"] == "error"


def test_attach_skips_turns_the_rules_already_settled_and_short_turns():
    m = Fake(J("yes", "x"))
    ex = {}
    calls = SS.attach(ex, m, [{"turn": 1, "text": "I can't get out"}, {"turn": 2, "text": "help me"}], {})
    assert calls == 0 and m.calls == 0 and ex["caller_self_trapped"] == []


def test_attach_caches_per_turn_text():
    m, cache, ex = Fake(J("yes", "hamare liye neeche jaane ka koi raasta nahi mil raha")), {}, {}
    SS.attach(ex, m, [{"turn": 1, "text": TEXT}], cache)
    SS.attach(ex, m, [{"turn": 1, "text": TEXT}], cache)
    assert m.calls == 1 and ex["caller_self_trapped"] == [{"turn": 1, "evidence": "hamare liye neeche jaane ka koi raasta nahi mil raha", "origin": "model_judgement"}]


def test_end_to_end_model_judgement_marks_the_caller_trapped():
    turns = [{"speaker": "caller", "text": TEXT}]
    ext = {"emergency_type": "fire", "affected_people": [], "required_services": []}
    SS.attach(ext, Fake(J("yes", "hamare liye neeche jaane ka koi raasta nahi mil raha")), [{"turn": 1, "text": TEXT}], {})
    o = IF.reconcile_incident(ext, turns)
    p = o["affected_people"][0]
    assert p["is_caller"] and p["possibly_trapped"]["origin"] == "model_judgement"
    assert p["possibly_trapped"]["evidence"] in TEXT


def test_end_to_end_without_judgement_nothing_changes():
    o = IF.reconcile_incident({"emergency_type": "fire", "affected_people": [], "required_services": []},
                              [{"speaker": "caller", "text": TEXT}])
    assert not any(p.get("is_caller") and p.get("possibly_trapped") for p in o.get("affected_people") or [])


def test_a_forged_judgement_for_text_the_caller_never_said_is_ignored():
    ext = {"emergency_type": "fire", "affected_people": [], "required_services": [],
           "caller_self_trapped": [{"turn": 1, "evidence": "main andar phasa hoon", "origin": "model_judgement"}]}
    o = IF.reconcile_incident(ext, [{"speaker": "caller", "text": "There is a fire at my house"}])
    assert not any(p.get("possibly_trapped") for p in o.get("affected_people") or [])


def test_gate_rejects_the_measured_false_alarms():
    for q in ["My father is stuck inside the house", "मेरे पापा अंदर फंसे हैं", "main bahar aa gaya hoon, ghar mein aag lagi hai",
              "Meri bahan andar phasi hai, main darwaza tod raha hoon", "Someone is following me", "She can't get out of the car",
              "मैं सड़क पर खड़ा हूँ और सामने गाड़ी जल रही है", "ghar mein dhuan hai par main bahar nikal gaya"]:
        assert not SS._quote_is_about_caller(q), q


def test_gate_keeps_real_caller_trapped_quotes():
    for q in ["I am stuck inside the bathroom", "main andar phasa hoon", "मैं अंदर फंसा हूँ", "I can't get out of the room"]:
        assert SS._quote_is_about_caller(q), q
