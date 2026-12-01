"""Acoustic event data model and the cue taxonomy (AudioSet labels -> emergency cue groups).

A cue group is what the rest of the system reasons about ("gunshot", "glass_breaking", ...). Each group lists the
AudioSet labels that support it, an onset threshold (start of an event) and an offset threshold (end of an event,
hysteresis), a severity weight used by the reasoner, and known confusers that are reported as uncertainty.

Thresholds are starting points calibrated in docs/MODEL_EVALUATION.md on real clips (ESC-50, Commons); they are not
validated on real emergency calls.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class CueSpec:
    group: str
    labels: tuple[str, ...]
    onset: float
    offset: float
    weight: float                 # contribution to emergency evidence (0..1)
    category: str                 # distress | violence | hazard | context
    min_windows: int = 1          # consecutive windows needed (continuous sounds such as sirens)
    confusers: tuple[str, ...] = ()   # AudioSet labels that, when strong, make the cue ambiguous
    wording: str = ""             # how the agent/dashboard should describe it (never "definitely")


CUE_SPECS: dict[str, CueSpec] = {s.group: s for s in [
    CueSpec("scream", ("Screaming",), 0.20, 0.12, 0.85, "distress",
            confusers=("Children playing", "Cheering", "Squeal", "Whistle"),
            wording="a sound like screaming"),
    # Shout/Yell fire on loud ordinary speech -> higher bar AND a vocal-effort check in the aggregator.
    CueSpec("shout", ("Shout", "Yell", "Bellow", "Battle cry", "Children shouting"), 0.30, 0.18, 0.55, "distress",
            confusers=("Speech", "Narration, monologue"),
            wording="shouting or raised voices"),
    CueSpec("crying", ("Crying, sobbing", "Baby cry, infant cry", "Whimper", "Wail, moan"), 0.25, 0.15, 0.55,
            "distress", wording="a sound like crying"),
    CueSpec("glass_breaking", ("Glass", "Shatter"), 0.20, 0.10, 0.75, "violence",
            confusers=("Chink, clink", "Dishes, pots, and pans", "Coin (dropping)"),
            wording="a sound like glass breaking"),
    # "Cap gun" is NOT used as gunfire evidence: on ESC-50 it fired up to 0.93 on can-opening and clapping clips.
    CueSpec("gunshot", ("Gunshot, gunfire", "Machine gun", "Fusillade", "Artillery fire"), 0.20, 0.10,
            0.95, "violence", confusers=("Cap gun", "Fireworks", "Firecracker", "Slam", "Door", "Burst, pop",
                                         "Clapping", "Scissors", "Clicking"),
            wording="a sound consistent with gunfire"),
    CueSpec("explosion", ("Explosion", "Boom"), 0.25, 0.15, 0.9, "hazard",
            confusers=("Fireworks", "Firecracker", "Thunder", "Thunderstorm"),
            wording="a sound like an explosion"),
    CueSpec("smoke_fire_alarm", ("Smoke detector, smoke alarm", "Fire alarm"), 0.20, 0.10, 0.75, "hazard",
            wording="a smoke or fire alarm"),
    CueSpec("alarm", ("Alarm", "Car alarm", "Buzzer"), 0.30, 0.18, 0.4, "hazard", min_windows=2,
            confusers=("Alarm clock", "Telephone bell ringing", "Ringtone"),
            wording="an alarm sounding"),
    CueSpec("siren", ("Siren", "Civil defense siren", "Police car (siren)", "Ambulance (siren)",
                      "Fire engine, fire truck (siren)", "Emergency vehicle"), 0.25, 0.15, 0.45, "hazard",
            min_windows=2, wording="a siren"),
    CueSpec("impact", ("Bang", "Slam", "Thump, thud", "Smash, crash", "Breaking", "Whack, thwack", "Knock"),
            0.25, 0.15, 0.35, "violence", wording="loud impact sounds"),
    CueSpec("slap_hit", ("Slap, smack",), 0.30, 0.18, 0.5, "violence", wording="a sound like hitting or slapping"),
    CueSpec("fire", ("Fire", "Crackle"), 0.30, 0.18, 0.5, "hazard", min_windows=2,
            confusers=("Rain", "Frying (food)"), wording="a sound like fire crackling"),
    # context only: reported, low weight, never an emergency on its own
    CueSpec("fireworks", ("Fireworks", "Firecracker"), 0.25, 0.15, 0.15, "context",
            wording="fireworks or firecrackers"),
    CueSpec("vehicle_skid", ("Skidding", "Tire squeal"), 0.25, 0.15, 0.3, "context", wording="tyres skidding"),
    CueSpec("thunder", ("Thunder", "Thunderstorm"), 0.30, 0.18, 0.05, "context", wording="thunder"),
    CueSpec("crowd", ("Crowd", "Hubbub, speech noise, speech babble"), 0.35, 0.2, 0.1, "context",
            wording="several voices or a crowd"),
    CueSpec("dog_bark", ("Bark",), 0.35, 0.2, 0.05, "context", wording="a dog barking"),
    CueSpec("vehicle_horn", ("Vehicle horn, car horn, honking", "Air horn, truck horn"), 0.35, 0.2, 0.05, "context",
            wording="vehicle horns"),
]}

# Composite cues are produced by the aggregator from other evidence (no AudioSet class exists for them).
COMPOSITE_CUES = {
    "repeated_impacts": dict(weight=0.55, category="violence", wording="repeated loud impacts"),
    "aggression": dict(weight=0.7, category="violence",
                       wording="sounds suggesting a violent confrontation (shouting with impacts or breaking)"),
    "distressed_voice": dict(weight=0.45, category="distress", wording="a voice that may be distressed"),
}

CRITICAL_GROUPS = {"scream", "shout", "crying", "glass_breaking", "gunshot", "explosion", "smoke_fire_alarm",
                   "siren", "repeated_impacts", "aggression", "distressed_voice", "alarm"}


def cue_weight(group: str) -> float:
    if group in CUE_SPECS:
        return CUE_SPECS[group].weight
    return COMPOSITE_CUES.get(group, {}).get("weight", 0.1)


def cue_category(group: str) -> str:
    if group in CUE_SPECS:
        return CUE_SPECS[group].category
    return COMPOSITE_CUES.get(group, {}).get("category", "context")


def cue_wording(group: str) -> str:
    if group in CUE_SPECS:
        return CUE_SPECS[group].wording
    return COMPOSITE_CUES.get(group, {}).get("wording", group.replace("_", " "))


@dataclass
class AcousticEvent:
    """One detected acoustic cue. Times are seconds from the session/file start."""
    group: str
    t_start: float
    t_end: float
    confidence: float                       # 0..1, calibrated-ish score, NOT a probability of truth
    detector: str                           # panns | dsp | composite | vocal_effort
    labels: list[tuple[str, float]] = field(default_factory=list)   # supporting model labels and peak scores
    evidence: list[str] = field(default_factory=list)                # human-readable evidence
    uncertainty: list[str] = field(default_factory=list)             # confusers / caveats
    wall_time: float | None = None          # epoch seconds (live mode)

    @property
    def category(self) -> str:
        return cue_category(self.group)

    @property
    def wording(self) -> str:
        return cue_wording(self.group)

    @property
    def strength(self) -> str:
        return "strong" if self.confidence >= 0.6 else "moderate" if self.confidence >= 0.35 else "weak"

    def overlaps(self, other: "AcousticEvent", gap: float = 0.0) -> bool:
        return self.t_start <= other.t_end + gap and other.t_start <= self.t_end + gap

    def to_dict(self) -> dict:
        d = asdict(self)
        d["category"] = self.category
        d["wording"] = self.wording
        d["strength"] = self.strength
        d["labels"] = [[l, round(s, 3)] for l, s in self.labels]
        d["confidence"] = round(self.confidence, 3)
        d["t_start"] = round(self.t_start, 2)
        d["t_end"] = round(self.t_end, 2)
        return d
