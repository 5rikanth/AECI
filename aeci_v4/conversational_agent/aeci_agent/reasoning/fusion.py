"""Evidence fusion: speech content + acoustic events + conversation history -> emergency hypotheses.

Each piece of evidence contributes a weight w in [0,1] to one or more hypotheses; a hypothesis score is the noisy-OR
1 - prod(1 - w). Every contribution is logged as human-readable evidence. Scores are heuristic evidence strengths,
not probabilities, and are never treated as proof. Caller answers can raise or lower hypotheses, but a caller's
denial never erases strong acoustic evidence - it creates a human-review flag instead (the caller may not be free
to speak).
"""
from __future__ import annotations

from collections import defaultdict

from ..acoustic.events import AcousticEvent, cue_wording
from ..dialogue.incident_state import IncidentState
from ..nlu.analyzer import SpeechAnalysis
from ..nlu.implicit_cues import ImplicitCues

HYPOTHESES = ("gunfire", "violence", "break_in", "coded_distress", "fire", "explosion", "accident", "medical",
              "gas_leak", "unspecified_emergency")

HYPOTHESIS_LABELS = {
    "gunfire": "possible gunfire incident", "violence": "possible violence / threat", "break_in": "possible break-in",
    "coded_distress": "possible coded / implicit request for help", "fire": "possible fire",
    "explosion": "possible explosion", "accident": "accident", "medical": "medical emergency",
    "gas_leak": "possible gas leak", "unspecified_emergency": "unspecified emergency",
}

ACOUSTIC_SUPPORT = {
    "gunshot": {"gunfire": 0.9, "violence": 0.3},
    "glass_breaking": {"break_in": 0.5, "violence": 0.5},
    "scream": {"violence": 0.55, "unspecified_emergency": 0.5},
    "shout": {"violence": 0.4},
    "aggression": {"violence": 0.8},
    "slap_hit": {"violence": 0.5},
    "repeated_impacts": {"violence": 0.4, "break_in": 0.4},
    "impact": {"violence": 0.15},
    "explosion": {"explosion": 0.85},
    "smoke_fire_alarm": {"fire": 0.7},
    "fire": {"fire": 0.5},
    "alarm": {"fire": 0.2, "break_in": 0.2},
    "siren": {"accident": 0.25, "unspecified_emergency": 0.25},
    "crying": {"unspecified_emergency": 0.35, "medical": 0.15},
    "distressed_voice": {"unspecified_emergency": 0.4},
    "vehicle_skid": {"accident": 0.3},
}
CRITICAL_ACOUSTIC = {"gunshot", "glass_breaking", "scream", "aggression", "explosion", "smoke_fire_alarm",
                     "slap_hit", "repeated_impacts", "shout", "distressed_voice", "crying"}


def noisy_or(ws: list[float]) -> float:
    p = 1.0
    for w in ws:
        p *= 1 - max(0.0, min(1.0, w))
    return 1 - p


class EmergencyReasoner:
    def __init__(self, emergency_threshold: float = 0.6, clarify_threshold: float = 0.3):
        self.t_emerg = emergency_threshold
        self.t_clarify = clarify_threshold
        self.implicit = ImplicitCues()
        self.type_mentions: dict[str, list[str]] = defaultdict(list)
        self.events: list[AcousticEvent] = []
        self.full_address_in_request = False

    # ------------------------------------------------------------------ inputs
    def add_speech(self, a: SpeechAnalysis):
        self.implicit.merge(a.implicit)
        for k, v in a.types.items():
            if v not in self.type_mentions[k]:
                self.type_mentions[k].append(v)
        if a.implicit.pretext and a.location.completeness == "full":
            self.full_address_in_request = True

    def add_events(self, events: list[AcousticEvent]):
        """Accumulate evidence over the whole conversation (never drop earlier events)."""
        import copy

        from ..acoustic.aggregator import merge_events
        self.events = merge_events(self.events + [copy.deepcopy(e) for e in events], gap=1.0)

    def strong_critical_events(self, min_conf: float = 0.35) -> list[AcousticEvent]:
        return [e for e in self.events if e.group in CRITICAL_ACOUSTIC and e.confidence >= min_conf]

    # ------------------------------------------------------------------ fusion
    def _coded_score(self, ev: list[str]) -> float:
        c = self.implicit
        ws = []
        crit = self.strong_critical_events()
        if c.pretext:
            ws.append(0.15); ev.append(f'ordinary request as pretext: "{", ".join(c.pretext[:3])}"')
            if not c.order_details:
                ws.append(0.15); ev.append("no order details (items, sizes, payment) given")
            if c.people_in_request:
                ws.append(0.25); ev.append(f'number of people stated in an ordinary request: "{c.people_in_request[0]}"')
            if self.full_address_in_request:
                ws.append(0.1); ev.append("precise address given with the request")
        if c.urgency and (c.pretext or c.minimisation):
            ws.append(0.2); ev.append(f'urgency: "{c.urgency[0]}"')
        if c.minimisation and (c.urgency or crit or c.help_seeking):
            ws.append(0.35); ev.append(f'says "{c.minimisation[0]}" but asks for someone to come / alarming sounds')
        if c.covert:
            ws.append(0.5); ev.append(f'covert phrasing: "{c.covert[0]}"')
        if crit and (c.pretext or c.minimisation):
            e = max(crit, key=lambda e: e.confidence)
            ws.append(0.4 * e.confidence); ev.append(f"background: {e.wording} ({e.confidence:.2f}) during an "
                                                     f"ordinary-sounding call")
        s = noisy_or(ws)
        if not c.pretext and not c.covert:
            # contradiction without an ordinary-request pretext ("everything is fine" + alarming sounds) is better
            # explained by the acoustic hypotheses (violence, break-in); keep coded distress as a weaker alternative
            s *= 0.6
        if c.order_details and not c.covert:
            s *= 0.4
            ev.append(f'genuine order details present: "{", ".join(c.order_details[:3])}" (lowers this hypothesis)')
        return s

    def update(self, st: IncidentState) -> IncidentState:
        contrib: dict[str, list[float]] = defaultdict(list)
        evid: dict[str, list[str]] = defaultdict(list)

        for e in self.events:
            for h, w in ACOUSTIC_SUPPORT.get(e.group, {}).items():
                contrib[h].append(w * e.confidence)
                evid[h].append(f"acoustic: {e.wording} ({e.strength}, {e.confidence:.2f}, "
                               f"{e.t_start:.1f}-{e.t_end:.1f}s)")
        for h, words in self.type_mentions.items():
            contrib[h].append(0.75)
            evid[h].append(f'caller said: "{", ".join(words[:3])}"')

        cev: list[str] = []
        coded = self._coded_score(cev)
        if coded > 0:
            contrib["coded_distress"].append(coded)
            evid["coded_distress"] += cev
        if self.implicit.confusion_fear:
            contrib["unspecified_emergency"].append(0.2)
            evid["unspecified_emergency"].append(f'caller sounds afraid/confused: "{self.implicit.confusion_fear[0]}"')
        if self.implicit.help_seeking:
            contrib["unspecified_emergency"].append(0.35)
            evid["unspecified_emergency"].append(f'asks for help: "{self.implicit.help_seeking[0]}"')

        # caller answers
        if st.coded_clarified.value == "unsafe":
            contrib["coded_distress"].append(0.85)
            evid["coded_distress"].append("caller indicated they are unsafe")
        if st.immediate_danger.value is True:
            specific = {h: noisy_or(v) for h, v in contrib.items() if h != "unspecified_emergency"}
            specific = {h: v for h, v in specific.items() if v >= 0.15}
            top_h = (max(specific, key=specific.get) if specific else
                     max(contrib, key=lambda h: noisy_or(contrib[h])) if contrib else "unspecified_emergency")
            contrib[top_h].append(0.6)
            evid[top_h].append("caller confirmed immediate danger")
        if st.injuries.value is True:
            h = "accident" if "accident" in contrib else "medical" if "medical" in contrib else None
            if h is None:
                h = max(contrib, key=lambda h: noisy_or(contrib[h])) if contrib else "medical"
            contrib[h].append(0.5)
            evid[h].append("caller reported injuries")

        scores = {h: noisy_or(contrib[h]) for h in HYPOTHESES if contrib.get(h)}

        # damping from caller answers (never removes acoustic evidence: flags review instead)
        crit = self.strong_critical_events(0.45)
        denied = st.needs_help.value is False or st.coded_clarified.value == "normal"
        if denied:
            for h in list(scores):
                scores[h] *= 0.25 if not crit else 0.6
            if crit:
                st.flag_review("caller says there is no emergency, but the audio contains "
                               + ", ".join(sorted({e.wording for e in crit})) + "; the caller may not be free to speak")
        if st.immediate_danger.value is False and st.injuries.value is not True and not crit:
            for h in list(scores):
                scores[h] *= 0.7

        st.hypotheses = scores
        st.hypothesis_evidence = {h: evid[h] for h in scores}
        top_h, top = (max(scores.items(), key=lambda x: x[1]) if scores else (None, 0.0))
        st.confidence = top
        confirmed = (st.immediate_danger.value is True or st.coded_clarified.value == "unsafe"
                     or st.needs_help.value is True or (st.injuries.value is True and top_h is not None))
        st.caller_confirmed_emergency = True if confirmed else (False if denied else None)
        if confirmed or top >= self.t_emerg:
            st.classification = "likely_emergency"
        elif top >= self.t_clarify:
            st.classification = "possible_emergency"
        else:
            st.classification = "no_emergency_indicated" if (st.turn_index > 0 or self.events) else "unknown"
        st.emergency_type = top_h if (top_h and (top >= self.t_clarify or confirmed)) else None

        # uncertainty notes
        for e in self.events:
            for u in e.uncertainty:
                st.add_uncertainty(f"{cue_wording(e.group)}: {u}")
        if st.classification == "possible_emergency":
            st.add_uncertainty("evidence is suggestive but not conclusive")
        runner = sorted(scores.values(), reverse=True)
        if len(runner) > 1 and runner[0] - runner[1] < 0.1 and runner[0] >= self.t_clarify:
            st.add_uncertainty("two or more incident types are similarly likely")

        # acoustic evidence for the state
        st.acoustic_events = [e.to_dict() for e in self.events]

        # escalation recommendation (human confirmation required, never automatic)
        st.escalation_recommended = st.classification == "likely_emergency" and (
            st.immediate_danger.value is True or st.injuries.value is True
            or any(scores.get(h, 0) >= self.t_emerg for h in ("gunfire", "explosion", "fire", "violence")))
        return st


def describe_hypothesis(h: str | None) -> str:
    return HYPOTHESIS_LABELS.get(h or "", "unknown")
