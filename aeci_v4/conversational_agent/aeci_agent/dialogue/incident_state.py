"""Structured incident state: the single source of truth shared by the reasoner, the dialogue policy and the dashboard."""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from ..nlu.slots import LocationInfo

UNKNOWN = None


@dataclass
class SlotValue:
    value: Any = None
    source: str = ""            # speech | answer | acoustic | inferred | caller_declined
    turn: int | None = None
    evidence: str = ""
    asked: int = 0              # how many times the agent asked for it
    resolved_unknown: bool = False   # asked, caller could not / would not answer -> treated as known-unknown

    @property
    def known(self) -> bool:
        return self.value is not None

    @property
    def resolved(self) -> bool:
        return self.known or self.resolved_unknown

    def set(self, value, source: str, turn: int, evidence: str = ""):
        self.value, self.source, self.turn, self.evidence = value, source, turn, evidence
        self.resolved_unknown = False


@dataclass
class Turn:
    speaker: str                # caller | agent | system
    text: str
    t: float
    kind: str = ""              # question id / statement kind
    asr_confidence: float | None = None
    yesno: str | None = None


@dataclass
class IncidentState:
    session_id: str = field(default_factory=lambda: time.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6])
    started_at: float = field(default_factory=time.time)
    status: str = "active"      # active | awaiting_completion | completed | needs_review | interrupted
    turn_index: int = 0

    # classification
    emergency_type: str | None = None          # top hypothesis label
    classification: str = "unknown"           # likely_emergency | possible_emergency | no_emergency_indicated | unknown
    hypotheses: dict[str, float] = field(default_factory=dict)
    hypothesis_evidence: dict[str, list[str]] = field(default_factory=dict)
    confidence: float = 0.0
    uncertainty: list[str] = field(default_factory=list)
    caller_confirmed_emergency: bool | None = None

    # slots
    location: LocationInfo = field(default_factory=LocationInfo)
    location_slot: SlotValue = field(default_factory=SlotValue)
    people_count: SlotValue = field(default_factory=SlotValue)
    immediate_danger: SlotValue = field(default_factory=SlotValue)
    injuries: SlotValue = field(default_factory=SlotValue)
    victim_conscious: SlotValue = field(default_factory=SlotValue)
    threat_nearby: SlotValue = field(default_factory=SlotValue)
    everyone_out: SlotValue = field(default_factory=SlotValue)
    situation: SlotValue = field(default_factory=SlotValue)      # what happened (free text)
    can_speak_freely: SlotValue = field(default_factory=SlotValue)
    needs_help: SlotValue = field(default_factory=SlotValue)       # caller says they need emergency help (y/n)
    coded_clarified: SlotValue = field(default_factory=SlotValue)  # answer to the coded-distress question
    requested_services: list[str] = field(default_factory=list)    # services the caller explicitly asked for

    # evidence
    acoustic_events: list[dict] = field(default_factory=list)
    speech_evidence: list[str] = field(default_factory=list)

    # review / escalation (never automatic)
    human_review_required: bool = False
    human_review_reasons: list[str] = field(default_factory=list)
    escalation_recommended: bool = False
    escalation_confirmed_by_human: bool = False

    # completion
    sufficient_information: bool = False
    missing_critical: list[str] = field(default_factory=list)
    completion_asked: bool = False
    completion_asked_count: int = 0
    completion_answer: str | None = None       # accepted | rejected | None
    ended_at: float | None = None
    end_reason: str | None = None

    # emergency service recommendation (rules + model opinion; never dispatched automatically)
    service_recommendation: dict = field(default_factory=dict)
    risk_level: str = "none"

    transcript: list[Turn] = field(default_factory=list)
    mic_status: str = "unknown"

    SLOT_NAMES = ("location_slot", "people_count", "immediate_danger", "injuries", "victim_conscious",
                  "threat_nearby", "everyone_out", "situation", "can_speak_freely", "needs_help", "coded_clarified")

    def slot(self, name: str) -> SlotValue:
        return getattr(self, name)

    def flag_review(self, reason: str):
        self.human_review_required = True
        if reason not in self.human_review_reasons:
            self.human_review_reasons.append(reason)

    def add_uncertainty(self, note: str):
        if note not in self.uncertainty:
            self.uncertainty.append(note)

    def add_turn(self, speaker: str, text: str, kind: str = "", **kw) -> Turn:
        t = Turn(speaker=speaker, text=text, t=time.time(), kind=kind, **kw)
        self.transcript.append(t)
        return t

    def last_agent_turn(self) -> Turn | None:
        for t in reversed(self.transcript):
            if t.speaker == "agent":
                return t
        return None

    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k not in ("location",)}
        d["location"] = {**asdict(self.location), "text": self.location.text(),
                         "completeness": self.location.completeness}
        return d

    def summary(self) -> dict:
        """Compact incident summary for saving and the dashboard."""
        def sv(s: SlotValue):
            if s.known:
                return s.value
            return "unknown (caller could not answer)" if s.resolved_unknown else "unknown"
        return {
            "session_id": self.session_id,
            "status": self.status,
            "classification": self.classification,
            "emergency_type": self.emergency_type,
            "confidence": round(self.confidence, 2),
            "hypotheses": {k: round(v, 2) for k, v in sorted(self.hypotheses.items(), key=lambda x: -x[1])},
            "location": self.location.text() or sv(self.location_slot),
            "location_completeness": self.location.completeness,
            "people_count": sv(self.people_count),
            "immediate_danger": sv(self.immediate_danger),
            "injuries": sv(self.injuries),
            "victim_conscious": sv(self.victim_conscious),
            "threat_nearby": sv(self.threat_nearby),
            "everyone_out": sv(self.everyone_out),
            "situation": sv(self.situation),
            "can_speak_freely": sv(self.can_speak_freely),
            "requested_services": list(self.requested_services),
            "acoustic_evidence": [f'{e["wording"]} ({e["strength"]}, {e["confidence"]:.2f}) at '
                                  f'{e["t_start"]:.1f}-{e["t_end"]:.1f}s' for e in self.acoustic_events],
            "speech_evidence": self.speech_evidence,
            "uncertainty": self.uncertainty,
            "missing_critical": self.missing_critical,
            "sufficient_information": self.sufficient_information,
            "completion_asked": self.completion_asked,
            "completion_answer": self.completion_answer,
            "human_review_required": self.human_review_required,
            "human_review_reasons": self.human_review_reasons,
            "escalation_recommended": self.escalation_recommended,
            "escalation_note": "Recommendation only - requires human confirmation. This prototype never contacts "
                               "emergency services.",
            "turns": self.turn_index,
            "end_reason": self.end_reason,
            "risk_level": self.risk_level,
            "service_recommendation": self.service_recommendation,
        }
