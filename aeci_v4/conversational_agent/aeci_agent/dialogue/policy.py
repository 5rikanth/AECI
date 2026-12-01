"""Dialogue policy: which information is critical for the current situation, and which single question to ask next.

Order of business:
  1. pending follow-ups (e.g. "Please tell me the address" after "yes, I can tell you")
  2. clarification while the situation is ambiguous (coded call, unexplained alarming sounds)
  3. critical missing information for the leading hypothesis, in priority order
  4. when nothing critical is missing -> the completion question
Each question is asked at most MAX_ASKS times; after that the slot is recorded as "unknown (caller could not
answer)", which counts as resolved but is listed as uncertainty and triggers human review. There is no turn limit.
"""
from __future__ import annotations

from ..acoustic.events import cue_wording
from .incident_state import IncidentState
from .question_bank import Q, Question

MAX_ASKS = 2
VIOLENT = ("gunfire", "violence", "break_in", "coded_distress")
HAZARD = ("fire", "explosion", "gas_leak")
CARE = ("accident", "medical")

REQUIRED = {
    "gunfire": ["immediate_danger", "location_slot", "threat_nearby", "injuries", "people_count"],
    "violence": ["immediate_danger", "location_slot", "threat_nearby", "injuries", "people_count"],
    "break_in": ["immediate_danger", "location_slot", "threat_nearby", "injuries", "people_count"],
    "coded_distress": ["immediate_danger", "location_slot", "threat_nearby", "injuries", "people_count"],
    "fire": ["immediate_danger", "everyone_out", "location_slot", "injuries", "people_count"],
    "explosion": ["immediate_danger", "location_slot", "injuries", "everyone_out", "people_count"],
    "gas_leak": ["immediate_danger", "everyone_out", "location_slot", "injuries", "people_count"],
    "accident": ["location_slot", "injuries", "victim_conscious", "immediate_danger", "people_count"],
    "medical": ["location_slot", "victim_conscious", "injuries", "immediate_danger", "people_count"],
    "unspecified_emergency": ["situation", "immediate_danger", "location_slot", "injuries", "people_count"],
}
SLOT_QUESTION = {
    "immediate_danger": "danger", "threat_nearby": "threat_nearby", "injuries": "injuries",
    "victim_conscious": "victim_conscious", "people_count": "people_others", "everyone_out": "everyone_out",
    "situation": "situation_open",
}
SLOT_LABEL = {
    "immediate_danger": "immediate danger status", "location_slot": "location", "threat_nearby":
    "whether the threat is still nearby", "injuries": "injuries", "victim_conscious":
    "whether the injured person is conscious and breathing", "people_count": "number of people",
    "everyone_out": "whether everyone is away from the danger", "situation": "what is happening",
    "needs_help": "whether emergency help is needed", "coded_clarified": "whether the caller is safe",
}


class DialoguePolicy:
    def __init__(self):
        self.followups: list[str] = []
        self.asked_acoustic: set[str] = set()    # acoustic clarifications already asked (by cue family)
        self.fire_checked = False
        self.q_asked: dict[str, int] = {}          # per-question ask counts (follow-ups have their own budget)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def yes_no_mode(st: IncidentState) -> bool:
        """Caller cannot speak freely, or has only been answering yes/no to open questions."""
        if st.can_speak_freely.value is False:
            return True
        recent = [t for t in st.transcript if t.speaker == "caller"][-3:]
        open_fail = sum(1 for t in recent if t.yesno in ("yes", "no") and t.kind == "open_answer_failed")
        return open_fail >= 1

    def required_slots(self, st: IncidentState) -> list[str]:
        h = st.emergency_type or "unspecified_emergency"
        req = list(REQUIRED.get(h, REQUIRED["unspecified_emergency"]))
        if "victim_conscious" in req and st.injuries.value is not True:
            req.remove("victim_conscious")
        if st.situation.value is not None or st.emergency_type not in (None, "unspecified_emergency"):
            if "situation" in req:
                req.remove("situation")
        return req

    def missing(self, st: IncidentState) -> list[str]:
        if not self.in_emergency_path(st):
            if st.needs_help.resolved or st.coded_clarified.value == "normal":
                return []
            return ["needs_help"]
        miss = [s for s in self.required_slots(st) if not self._slot_resolved(st, s)]
        return miss

    @staticmethod
    def _slot_resolved(st: IncidentState, s: str) -> bool:
        if s == "location_slot":
            return st.location_slot.resolved or st.location.completeness == "full"
        return st.slot(s).resolved

    @staticmethod
    def in_emergency_path(st: IncidentState) -> bool:
        if st.needs_help.value is False or st.coded_clarified.value == "normal":
            return st.immediate_danger.value is True or st.injuries.value is True
        return st.classification in ("likely_emergency", "possible_emergency")

    def ask_count_ok(self, st: IncidentState, q: Question) -> bool:
        return self.q_asked.get(q.id, 0) < MAX_ASKS

    # ---------------------------------------------------------------- selection
    def acoustic_clarification(self, st: IncidentState, reasoner) -> tuple[str, dict] | None:
        # Any detected critical cue justifies ONE cautious question ("I may be hearing ..."): a question is cheap,
        # a missed gunshot is not. Detection thresholds were already applied by the acoustic detector.
        evs = reasoner.strong_critical_events(0.2) + [e for e in reasoner.events if e.group in
                                                        ("smoke_fire_alarm", "fire", "explosion")
                                                        and e.confidence >= 0.3]
        groups = {e.group for e in evs}
        if not groups:
            return None
        danger_open = not st.immediate_danger.resolved and st.immediate_danger.asked < MAX_ASKS
        if "gunshot" in groups and danger_open:
            return "acoustic_gunshot", {"family": "gunshot"}
        if "explosion" in groups and danger_open:
            return "acoustic_explosion", {"family": "explosion"}
        viol = [g for g in ("shout", "scream", "glass_breaking", "aggression", "slap_hit", "repeated_impacts")
                if g in groups]
        if viol and danger_open:
            names = [cue_wording(g).replace("a sound like ", "").replace("sounds suggesting ", "") for g in viol
                     if g != "aggression"] or [cue_wording("aggression")]
            cues = " and ".join(dict.fromkeys(names[:2]))
            return "acoustic_violence", {"family": "violence", "cues": cues}
        fire = [g for g in ("smoke_fire_alarm", "fire") if g in groups]
        if fire and not self.fire_checked and "fire" not in reasoner.type_mentions:
            return "acoustic_fire", {"family": "fire", "cues": cue_wording(fire[0])}
        if ({"crying", "distressed_voice"} & groups) and danger_open:
            return "acoustic_distress", {"family": "distress"}
        return None

    def next_question(self, st: IncidentState, reasoner) -> tuple[Question, dict] | None:
        """Returns (question, format-args) or None when nothing critical is missing."""
        yn = self.yes_no_mode(st)
        while self.followups:
            q = Q[self.followups.pop(0)]
            if yn and q.kind == "open" and q.yesno_fallback:
                q = Q[q.yesno_fallback]
            if self.ask_count_ok(st, q) and not (q.slot and self._slot_resolved(st, q.slot)):
                return q, {}

        # unexplained alarming sounds take priority unless the call has an ordinary-request pretext
        ac = self.acoustic_clarification(st, reasoner)
        food_pretext = bool(reasoner.implicit.pretext)
        coded_open = (st.hypotheses.get("coded_distress", 0) >= 0.3 and not st.coded_clarified.resolved
                      and st.immediate_danger.value is None and st.coded_clarified.asked < MAX_ASKS)
        if coded_open and food_pretext:
            return (Q["coded_yesno"] if yn else Q["coded_check"]), {}
        if ac is None and coded_open and st.immediate_danger.asked < MAX_ASKS:
            return Q["coded_yesno"], {}

        # unexplained alarming sounds (also when the caller denied an emergency)
        if ac:
            qid, args = ac
            return Q[qid], args

        if not self.in_emergency_path(st):
            if st.needs_help.resolved or st.coded_clarified.value == "normal":
                return None
            pretext = bool(reasoner.implicit.pretext)
            if st.needs_help.asked >= MAX_ASKS:
                return None
            if pretext and not reasoner.strong_critical_events():
                return Q["non_emergency_check"], {}
            if st.situation.value is None and st.situation.asked == 0 and not yn and st.turn_index <= 1:
                return Q["situation_open"], {}
            return Q["needs_help"], {}

        for s in self.required_slots(st):
            if self._slot_resolved(st, s):
                continue
            if s == "location_slot":
                q = self._location_question(st, yn)
                if q is None:
                    continue
                return q, {}
            qid = SLOT_QUESTION[s]
            if s == "threat_nearby" and st.emergency_type == "gunfire":
                qid = "threat_nearby_gunfire"
            q = Q[qid]
            if yn and q.kind == "open" and q.yesno_fallback:
                q = Q[q.yesno_fallback]
            return q, {}
        return None

    def _location_question(self, st: IncidentState, yn: bool) -> Question | None:
        loc = st.location
        comp = loc.completeness
        if comp == "full":
            return None
        if comp == "partial" and loc.place_type and not (loc.street or loc.house_number or loc.city or loc.landmark):
            return Q["location_home_yesno"] if yn else Q["location_open"]
        if comp == "none":
            if st.location_slot.value == "will_tell":
                return Q["location_home_yesno"] if yn else Q["location_open"]
            return Q["location_home_yesno"] if (yn and st.location_slot.asked >= 1) else Q["location_can"]
        part = loc.missing_part()
        if yn:
            return Q["location_home_yesno"] if not loc.place_type else None
        return Q["location_city"] if part == "city" else Q["location_street"]

    def missing_labels(self, st: IncidentState) -> list[str]:
        return [SLOT_LABEL.get(s, s) for s in self.missing(st)]
