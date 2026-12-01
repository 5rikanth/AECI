"""Transparent rule-based service recommendation (clearly labelled "rule-based" everywhere it is shown).

Inputs: the IncidentState (type, injuries, danger, threat, people, location, caller answers) and the reasoner's
accumulated acoustic events and caller wording. Output: per-service cards with role, reason, evidence, confidence
(evidence strength, NOT a probability), priority, missing information and human-confirmation status.

Gating (no arbitrary recommendations):
  * no emergency indicated and no alarming sounds  -> no service recommendation
  * possible emergency not yet confirmed by the caller -> "clarification needed": candidate services are listed as
    PROVISIONAL only (e.g. glass breaking alone -> "investigate further", not "crime")
  * likely emergency -> definitive recommendations (still awaiting human confirmation)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

SERVICES = {
    "fire_rescue": "Fire and Rescue",
    "ambulance": "Ambulance and Emergency Medical Services",
    "police": "Police",
}
PRIORITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


@dataclass
class ServiceCard:
    service: str
    name: str
    role: str                       # primary | additional | conditional | provisional
    reason: str
    evidence: list[str] = field(default_factory=list)
    confidence: float = 0.0
    priority: str = "medium"
    condition: str | None = None    # for conditional cards ("if injuries are confirmed")
    missing: list[str] = field(default_factory=list)
    source: str = "rule-based"
    model_agreement: str | None = None   # agrees | disagrees | model unavailable | pending
    human_confirmation: str = "awaiting human confirmation"

    def to_dict(self):
        d = asdict(self)
        d["confidence"] = round(self.confidence, 2)
        return d


def _nor(ws):
    p = 1.0
    for w in ws:
        p *= 1 - max(0.0, min(1.0, w))
    return 1 - p


def _ev(reasoner, groups, min_conf=0.2):
    return [e for e in reasoner.events if e.group in groups and e.confidence >= min_conf]


def _said(reasoner, *types):
    return [w for t in types for w in reasoner.type_mentions.get(t, [])]


def coded_pending(st) -> bool:
    """A possible coded call whose clarification question has not been answered yet."""
    return (st.hypotheses.get("coded_distress", 0) >= 0.3 and not st.coded_clarified.resolved
            and st.immediate_danger.value is None)


def risk_level(st, reasoner) -> str:
    if st.classification == "no_emergency_indicated" and not reasoner.strong_critical_events(0.35):
        return "none"
    h = st.hypotheses
    if st.immediate_danger.value is True or st.victim_conscious.value is False or \
            h.get("gunfire", 0) >= 0.6 or h.get("explosion", 0) >= 0.6:
        return "critical"
    if st.classification == "likely_emergency" or st.injuries.value is True:
        return "high"
    if st.classification == "possible_emergency":
        return "medium"
    return "low"


def rule_recommend(st, reasoner) -> dict:
    """Returns {status, cards, primary, additional, missing, risk_level, explanation}."""
    risk = risk_level(st, reasoner)
    crit = reasoner.strong_critical_events(0.35)
    confirmed = st.caller_confirmed_emergency is True
    denied = st.caller_confirmed_emergency is False
    t = st.emergency_type
    h = st.hypotheses
    cards: list[ServiceCard] = []

    requested = list(getattr(st, "requested_services", []) or [])
    if st.classification in ("no_emergency_indicated", "unknown") and not crit and not requested:
        return {"status": "no_service_indicated", "cards": [], "primary": None, "additional": [], "missing": [],
                "risk_level": risk,
                "explanation": "No emergency is indicated by the conversation or the audio, so no emergency service "
                               "is recommended."}

    injured = st.injuries.value is True
    inj_ev = f'caller reported injuries ("{st.injuries.evidence}")' if injured and st.injuries.evidence else \
        ("caller reported injuries" if injured else None)
    danger_ev = "caller confirmed immediate danger" if st.immediate_danger.value is True else None

    # ---------------------------------------------------------------- Fire and Rescue
    fire_said = _said(reasoner, "fire", "explosion", "gas_leak")
    fire_ac = _ev(reasoner, {"smoke_fire_alarm", "fire", "explosion"}, 0.3)
    trapped = any("trapped" in e or "stuck" in e or "can't get out" in e for e in st.speech_evidence)
    if fire_said or fire_ac or trapped or t in ("fire", "explosion", "gas_leak"):
        ev, ws = [], []
        if fire_said:
            ev.append(f'caller said: "{", ".join(fire_said[:3])}"'); ws.append(0.75)
        for e in fire_ac:
            ev.append(f"acoustic: {e.wording} ({e.confidence:.2f})"); ws.append(0.5 * e.confidence)
        if trapped:
            ev.append("caller indicated someone is trapped"); ws.append(0.7)
        if st.everyone_out.value is False:
            ev.append("not everyone is out of danger"); ws.append(0.4)
        reason = ("Fire, smoke or explosion reported" if fire_said else
                  "Person trapped - rescue needed" if trapped else "Fire or smoke alarm heard")
        miss = [m for m, ok in (("whether everyone is out of the building", st.everyone_out.resolved),
                                ("exact location", st.location.completeness == "full")) if not ok]
        cards.append(ServiceCard("fire_rescue", SERVICES["fire_rescue"], "primary", reason, ev, _nor(ws),
                                 "critical" if (st.immediate_danger.value is True or trapped) else "high",
                                 missing=miss))

    # ---------------------------------------------------------------- Police
    pol_said = _said(reasoner, "gunfire", "violence", "break_in")
    gun_ac = _ev(reasoner, {"gunshot"})
    viol_ac = _ev(reasoner, {"aggression", "slap_hit", "scream", "shout"}, 0.35)
    glass_ac = _ev(reasoner, {"glass_breaking"}, 0.3)
    coded_unsafe = st.coded_clarified.value == "unsafe"
    threat = st.threat_nearby.value is True
    police_basis = pol_said or gun_ac or coded_unsafe or threat or t in ("gunfire", "violence", "break_in",
                                                                          "coded_distress")
    glass_only = glass_ac and not (pol_said or gun_ac or viol_ac or coded_unsafe or threat)
    if police_basis or viol_ac or glass_ac:
        ev, ws = [], []
        if pol_said:
            ev.append(f'caller said: "{", ".join(pol_said[:3])}"'); ws.append(0.75)
        for e in gun_ac + viol_ac + glass_ac:
            ev.append(f"acoustic: {e.wording} ({e.confidence:.2f})"); ws.append(0.6 * e.confidence)
        if coded_unsafe:
            ev.append("caller indicated they are unsafe during a coded call"); ws.append(0.8)
        if threat:
            ev.append(f'threat still nearby ("{st.threat_nearby.evidence}")'); ws.append(0.6)
        if danger_ev and (police_basis or viol_ac or glass_ac):
            ev.append(danger_ev); ws.append(0.5)
        if gun_ac or "gunfire" in reasoner.type_mentions:
            reason = "Possible gunfire" + (" with an armed threat nearby" if threat else "")
        elif coded_unsafe:
            reason = "Caller signalled they are unsafe (possible coded call for help)"
        elif "break_in" in reasoner.type_mentions:
            reason = "Possible break-in / intrusion"
        elif glass_only:
            reason = "Glass breaking heard - possible intrusion, not confirmed"
        else:
            reason = "Possible violence or threat to the caller"
        miss = [m for m, ok in (("whether the threat is still nearby", st.threat_nearby.resolved),
                                ("exact location", st.location.completeness == "full")) if not ok]
        role = "primary"
        # glass breaking alone is NOT treated as a crime until the caller confirms danger/intrusion
        if glass_only and st.immediate_danger.value is not True:
            role = "provisional"
            reason += "; investigate further before assuming a crime"
        cards.append(ServiceCard("police", SERVICES["police"], role, reason, ev, _nor(ws),
                                 "critical" if (gun_ac or threat or st.immediate_danger.value is True) else "high",
                                 missing=miss))

    # ---------------------------------------------------------------- Ambulance / EMS
    med_said = _said(reasoner, "medical", "accident")
    unconscious = st.victim_conscious.value is False
    shot_stab = any(w in " ".join(st.speech_evidence) for w in ("shot", "stabbed", "bleeding", "blood"))
    if injured or unconscious or med_said or t in ("medical", "accident"):
        ev, ws = [], []
        if inj_ev:
            ev.append(inj_ev); ws.append(0.8)
        if med_said:
            ev.append(f'caller said: "{", ".join(med_said[:3])}"'); ws.append(0.6)
        if unconscious:
            ev.append("injured person is not awake/breathing"); ws.append(0.9)
        elif st.victim_conscious.value is True:
            ev.append("injured person is awake and breathing")
        if shot_stab:
            ev.append("bleeding / penetrating injury mentioned"); ws.append(0.6)
        for e in _ev(reasoner, {"crying", "distressed_voice", "scream"}, 0.35):
            ev.append(f"acoustic: {e.wording} ({e.confidence:.2f})"); ws.append(0.2 * e.confidence)
        reason = ("Person not breathing/unconscious" if unconscious else
                  "Road accident with injuries" if "accident" in reasoner.type_mentions and injured else
                  "Road accident reported - injuries possible" if "accident" in reasoner.type_mentions else
                  "Medical emergency" if "medical" in reasoner.type_mentions else "Injured person reported")
        miss = [m for m, ok in (("number of injured people", st.people_count.resolved),
                                ("whether the injured person is conscious and breathing",
                                 st.victim_conscious.resolved or not injured),
                                ("exact location", st.location.completeness == "full")) if not ok]
        role = "primary" if not cards else "additional"
        cards.append(ServiceCard("ambulance", SERVICES["ambulance"], role, reason, ev, _nor(ws),
                                 "critical" if (unconscious or st.immediate_danger.value is True) else "high",
                                 missing=miss))
    elif any(c.service in ("police", "fire_rescue") and c.role == "primary" for c in cards) and \
            st.injuries.value is None:
        # gunfire / assault / fire with unknown injuries -> ambulance only on condition
        cards.append(ServiceCard("ambulance", SERVICES["ambulance"], "conditional",
                                 "Injuries are possible but not yet confirmed",
                                 ["injury status not yet known"], 0.25, "medium",
                                 condition="if injuries are confirmed", missing=["injuries"]))

    # ---------------------------------------------------------------- services the caller asked for
    # The caller's own request is strong evidence for that service; it is added (never removed) and shown as such.
    for svc in requested:
        card = next((c for c in cards if c.service == svc), None)
        if card:
            card.evidence.insert(0, "caller explicitly asked for this service")
            card.confidence = _nor([card.confidence, 0.7])
            if card.role == "conditional":
                card.role, card.condition = "additional", None
        else:
            cards.append(ServiceCard(svc, SERVICES[svc], "primary" if not cards else "additional",
                                     "Requested by the caller", ["caller explicitly asked for this service"], 0.7,
                                     "high", missing=[] if st.location.completeness == "full" else ["exact location"]))

    # ---------------------------------------------------------------- status and ordering
    if denied and not crit:
        return {"status": "no_service_indicated", "cards": [], "primary": None, "additional": [], "missing": [],
                "risk_level": risk, "explanation": "The caller said no emergency help is needed and no alarming "
                                                   "sounds were detected."}
    if not cards:
        status = "insufficient_information"
        expl = "An emergency is possible but the type is not yet known; no specific service can be recommended yet."
    elif not (confirmed or (st.classification == "likely_emergency" and reasoner.type_mentions
                            and not coded_pending(st))):
        # definitive only after the caller confirmed, or described the emergency themselves; acoustic evidence or
        # an unresolved coded call alone leads to clarification first
        status = "clarification_needed"
        for c in cards:
            if c.role in ("primary", "additional"):
                c.role = "provisional"
        expl = ("The situation is not yet confirmed by the caller. The services below are PROVISIONAL and the agent "
                "is asking clarification questions before a definitive recommendation.")
    else:
        status = "recommended"
        expl = "Recommendations below are based on the collected information and await human confirmation."
    if denied and crit:
        expl += " The caller denies an emergency, but alarming sounds were detected - human review required."

    cards.sort(key=lambda c: ({"primary": 0, "additional": 1, "conditional": 2, "provisional": 3}[c.role],
                              PRIORITY_ORDER[c.priority], -c.confidence))
    if status == "recommended":
        main = [c for c in cards if c.role in ("primary", "additional")]
        if main:
            main[0].role = "primary"
            for c in main[1:]:
                c.role = "additional"
    primary = next((c.service for c in cards if c.role == "primary"), None)
    additional = [c.service for c in cards if c.role == "additional"]
    missing = list(dict.fromkeys(st.missing_critical + [m for c in cards for m in c.missing]))
    return {"status": status, "cards": cards, "primary": primary, "additional": additional, "missing": missing,
            "risk_level": risk, "explanation": expl}
