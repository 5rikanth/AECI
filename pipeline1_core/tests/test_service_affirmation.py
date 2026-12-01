"""A caller's yes to 'do you need the police / ambulance / fire brigade?' or a confirmed weapon is surfaced to the dispatcher as a
service to ASSESS. It is caller-stated evidence: it never sets an emergency type, severity or recommended service, and nothing is
dispatched. A 'no' is never an affirmation. When the caller may not be able to speak freely, the call-stage lines are yes/no only."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import implicit_help_agent as IHA          # noqa: E402
import call_flow                            # noqa: E402
from test_false_emergency import UNKNOWN, run   # noqa: E402

PIZZA = ("C: I'd like to order a small pizza.\nD: Can you talk freely right now? If someone is near you, a yes or a no is enough.\n"
         "C: no no no olives.\nD: Are you in danger or do you need help right now? A yes or a no is enough.\nC: Yes I want extra cheese.\n"
         "D: Do you need the police? A yes or a no is fine.\nC: Yes that would be nice. My address is house number 28, second main road "
         "third cross Silk Road.")


def D(t):
    return {"speaker": "dispatcher", "text": t}


def C(t):
    return {"speaker": "caller", "text": t}


def svc(turns):
    return IHA.analyze_conversation(turns, learned=False)["direct_service_affirmation"]


class TestDetection:
    @pytest.mark.parametrize("q,svc_name", [("Do you need the police?", "police"), ("Should I send police to you?", "police"),
                                            ("Do you need an ambulance?", "ambulance"), ("Do you want me to send the fire brigade?", "fire_brigade"),
                                            ("क्या आपको पुलिस चाहिए?", "police")])
    def test_yes_to_a_service_question(self, q, svc_name):
        r = svc([C("hello"), D(q), C("Yes")])
        assert r["present"] and r["evidence"][0]["service"] == svc_name and r["evidence"][0]["kind"] == "service_asked"

    @pytest.mark.parametrize("ans", ["No", "no thanks", "nahi", "I don't need that"])
    def test_a_no_is_never_an_affirmation(self, ans):
        assert not svc([C("hello"), D("Do you need the police? A yes or a no is fine."), C(ans)])["present"]

    def test_yes_with_an_unrelated_question_is_not_a_service_affirmation(self):
        assert not svc([C("hello"), D("Is it raining there?"), C("yes")])["present"]

    def test_confirmed_weapon_means_police_to_assess(self):
        r = svc([C("someone is outside"), D("Does the person have a weapon? A yes or a no is fine."), C("Yes")])
        assert r["evidence"][0]["service"] == "police" and r["evidence"][0]["kind"] == "weapon"

    def test_volunteered_weapon_means_police_to_assess(self):
        for said in ("He is armed and he is at my door", "he has a knife", "she is armed"):
            assert svc([C(said)])["present"], said

    def test_no_weapon_is_not_an_affirmation(self):
        assert not svc([C("fight outside"), D("Does he have a weapon?"), C("No")])["present"]

    def test_pizza_call_yes_to_police(self):
        r = IHA.analyze_conversation([C(l[3:]) if l.startswith("C:") else D(l[3:]) for l in PIZZA.splitlines()], learned=False)
        assert r["direct_service_affirmation"]["present"]
        assert r["direct_service_affirmation"]["evidence"][0]["service"] == "police"
        assert r["direct_help_affirmation"]["present"]      # the earlier 'do you need help?' yes is still kept separately


class TestSurfacedToDispatcher:
    def test_assessment_entry_is_a_suggestion_not_a_dispatch(self):
        ha = IHA.adjudicate(IHA.analyze_conversation([C("hello"), D("Do you need the police?"), C("yes")], learned=False), False)
        out = IHA.service_assessments(ha, "strong", [], [])
        assert len(out) == 1 and out[0]["service"] == "police" and out[0]["status"] == "to_assess"
        assert "not a recommendation" in out[0]["note"] and "nothing is dispatched" in out[0]["reason"]
        assert "covert-help flag" in out[0]["reason"]

    def test_not_repeated_when_already_listed_or_required(self):
        ha = IHA.adjudicate(IHA.analyze_conversation([C("hello"), D("Do you need the police?"), C("yes")], learned=False), False)
        assert IHA.service_assessments(ha, "none", [{"service": "police"}], []) == []
        assert IHA.service_assessments(ha, "none", [], [{"service": "police"}]) == []

    def test_full_session_shows_police_to_assess_and_sets_nothing_else(self):
        f = run(PIZZA, model=UNKNOWN, service="unknown")["final"]
        assert [t["service"] for t in f["services_to_assess"]] == ["police"]
        assert f["emergency_type"] == "unknown" and f["recommended_service"] == "unknown" and not f.get("recommended_services")
        assert f["help_assessment"]["direct_service_affirmation"]["present"]
        assert f["emergency_classification"]["severity"] == "unknown"
        assert any("POLICE" in l and "ASSESS" in l for l in f["dispatcher_support"])

    def test_full_session_a_no_to_police_adds_nothing(self):
        f = run(PIZZA.replace("Yes that would be nice.", "No thank you."), model=UNKNOWN, service="unknown")["final"]
        assert not any(t.get("origin") == "caller_service_affirmation" for t in f.get("services_to_assess") or [])

    def test_full_session_weapon(self):
        f = run("C: someone is outside my door\nD: Does the person have a weapon? A yes or a no is fine.\nC: Yes",
                model=UNKNOWN, service="unknown")["final"]
        assert any(t["service"] == "police" and t.get("origin") == "caller_service_affirmation" for t in f["services_to_assess"])
        assert not f.get("recommended_services")


class TestCallFlowStaysClosedWhenCallerMayNotSpeak:
    def test_pizza_call_stage_lines_are_yes_no(self):
        f = run(PIZZA, model=UNKNOWN, service="unknown")["final"]
        st = {s["key"]: s for s in f["call_flow"]["stages"]}
        assert "repeat that" not in (st["address"]["suggest"] or "")
        assert "yes or a no" in (st["address"]["suggest"] or "")
        assert "Tell me exactly" not in (st["what_happened"]["suggest"] or "")
        assert "yes or a no" in (st["what_happened"]["suggest"] or "")

    def test_ordinary_call_keeps_open_wording(self):
        s = call_flow.stages({"location": "12 MG Road", "next_questions": {}}, [{"speaker": "caller", "text": "my father fell"}])
        st = {x["key"]: x for x in s["stages"]}
        assert "repeat that" in st["address"]["suggest"] and st["what_happened"]["suggest"] == "Tell me exactly what happened."


class TestDispatchIsNotAnnouncedByAQuestion:
    def test_offering_to_stay_on_the_line_is_not_a_dispatch(self):
        t = [{"speaker": "dispatcher", "text": "Would you like me to stay on the line with you? A yes or a no is fine."},
             {"speaker": "caller", "text": "Yes yes please."}]
        st = {s["key"]: s for s in call_flow.stages({"location": "28 MG Road", "next_questions": {}}, t)["stages"]}
        assert st["dispatch"]["status"] != "done"

    def test_announcing_dispatch_still_counts(self):
        for said in ("Help is on the way. Stay on the line with me.", "We are sending a unit now.", "I am dispatching police."):
            t = [{"speaker": "caller", "text": "help"}, {"speaker": "dispatcher", "text": said}]
            st = {s["key"]: s for s in call_flow.stages({"location": "28 MG Road", "next_questions": {}}, t)["stages"]}
            assert st["dispatch"]["status"] == "done", said


class TestBengaluruStyleAddress:
    @staticmethod
    def _comps(text, typed=False):
        import incident_facts as IF
        turns = [{"speaker": "caller", "text": text, "turn": 1, "input_mode": "typed" if typed else "asr"}]
        d = IF.aggregate_location(turns)["details"]["incident_location"]
        return [(c["type"], c["value"]) for c in d["components"]], d["summary"]

    def test_house_main_cross_and_area_are_all_kept(self):
        comps, summary = self._comps("yes my address is house number 28 first main road second cross jayanagara")
        assert ("house_number", "28") in comps and ("main", "first") in comps and ("cross", "second") in comps
        assert ("named_place", "jayanagara") in comps and "unverified" in summary

    def test_digit_ordinals_and_capitalised_area(self):
        comps, _ = self._comps("house number 12, 3rd main, 5th cross, Koramangala")
        assert ("main", "3") in comps and ("cross", "5") in comps and ("named_place", "Koramangala") in comps

    def test_hindi_main_is_not_a_road(self):
        comps, _ = self._comps("main ghar par hoon, wahan highway par accident hua hai Gate 3 ke paas")
        assert all(t != "main" for t, _ in comps) and ("named_place", "ghar") not in comps

    def test_named_road_is_not_duplicated(self):
        comps, _ = self._comps("My address is house number 28, second main road third cross Silk Road.")
        assert [v for t, v in comps if t == "named_place"] == ["Silk Road"]


class TestOnePoliceLine:
    def test_suggestion_and_affirmation_are_merged_into_one_line(self):
        import fusion_agent as FU
        final = {"recommended_service": "unknown", "incident_established": False,
                 "service_suggestion": {"service": "police", "reason": "no incident is established"},
                 "services_to_assess": [{"service": "police", "reason": "the caller said yes", "origin": "caller_service_affirmation"}]}
        lines = FU.dispatcher_support(final, None, None, None)
        assert not any(l.startswith("Service SUGGESTION only (police)") for l in lines)
        police = [l for l in lines if "POLICE" in l]
        assert len(police) == 1 and "also leaned this way" in police[0]

    def test_unrelated_suggestion_is_still_shown(self):
        import fusion_agent as FU
        final = {"recommended_service": "unknown", "incident_established": False,
                 "service_suggestion": {"service": "ambulance", "reason": "model label only"},
                 "services_to_assess": [{"service": "police", "reason": "the caller said yes", "origin": "caller_service_affirmation"}]}
        lines = FU.dispatcher_support(final, None, None, None)
        assert any(l.startswith("Service SUGGESTION only (ambulance)") for l in lines)


class TestHindiAndHinglish:
    @pytest.mark.parametrize("q,a,svc_name", [
        ("kya aapko police chahiye?", "haan", "police"), ("kya main police bhej doon?", "haan ji", "police"),
        ("Kya aapko ambulance ki zaroorat hai?", "haan", "ambulance"), ("kya fire brigade bhejni hai?", "haan", "fire_brigade"),
        ("क्या आपको पुलिस चाहिए?", "हाँ", "police"), ("क्या आपको एम्बुलेंस चाहिए?", "हाँ जी", "ambulance"),
        ("kya uske paas koi hathiyar hai?", "haan", "police"), ("क्या उसके पास हथियार है?", "हाँ", "police")])
    def test_yes_in_hindi_or_hinglish(self, q, a, svc_name):
        r = svc([C("mujhe pizza chahiye"), D(q), C(a)])
        assert r["present"] and r["evidence"][0]["service"] == svc_name

    @pytest.mark.parametrize("a", ["nahi", "नहीं", "nahin chahiye"])
    def test_no_in_hindi_is_not_an_affirmation(self, a):
        assert not svc([C("mujhe pizza chahiye"), D("kya aapko police chahiye?"), C(a)])["present"]
