"""One-call NLU for a caller utterance: slots + implicit cues + incident-type mentions."""
from __future__ import annotations

from dataclasses import dataclass, field

from .implicit_cues import ImplicitCues, extract_implicit
from .slots import (LocationInfo, extract_caller_constraint, extract_danger, extract_injuries, extract_location,
                    extract_people, extract_service_request, extract_types)


@dataclass
class SpeechAnalysis:
    text: str
    location: LocationInfo
    people_count: int | None
    people_qualifier: str
    people_evidence: str
    injuries: bool | None
    injury_evidence: list[str]
    immediate_danger: bool | None
    threat_nearby: bool | None
    danger_evidence: list[str]
    types: dict[str, str]
    can_speak_freely: bool | None
    constraint_evidence: str
    implicit: ImplicitCues
    evidence: list[str] = field(default_factory=list)
    requested_services: list[str] = field(default_factory=list)   # what the caller explicitly asked for

    def summary(self) -> dict:
        return {"location": self.location.text(), "people": self.people_count, "injuries": self.injuries,
                "danger": self.immediate_danger, "threat_nearby": self.threat_nearby, "types": self.types,
                "can_speak_freely": self.can_speak_freely}


def analyze_utterance(text: str) -> SpeechAnalysis:
    loc = extract_location(text)
    n, q, pev = extract_people(text)
    inj, iev = extract_injuries(text)
    dng, near, dev = extract_danger(text)
    types = extract_types(text)
    can, cev = extract_caller_constraint(text)
    imp = extract_implicit(text)
    req, req_ev = extract_service_request(text)
    ev = []
    if not loc.empty():
        ev.append(f'location: "{", ".join(loc.fragments)}"')
    if n:
        ev.append(f'people: "{pev}"')
    if inj is not None:
        ev.append(f'injuries: "{", ".join(iev)}"')
    if dev:
        ev.append(f'danger: "{", ".join(dev)}"')
    for k, v in types.items():
        ev.append(f'{k}: "{v}"')
    if cev:
        ev.append(f'cannot speak freely: "{cev}"')
    for svc, e in zip(req, req_ev):
        ev.append(f'caller asked for {svc}: "{e}"')
    return SpeechAnalysis(text=text, location=loc, people_count=n, people_qualifier=q, people_evidence=pev,
                          injuries=inj, injury_evidence=iev, immediate_danger=dng, threat_nearby=near,
                          danger_evidence=dev, types=types, can_speak_freely=can, constraint_evidence=cev,
                          implicit=imp, evidence=ev, requested_services=req)
