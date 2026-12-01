"""Live scoring.

Credibility = logistic regression FITTED by tools/fit_scores.py on labelled (synthetic) dialogues ->
              P(genuine emergency) with per-feature contributions (exp(weight) = factor the feature multiplies the odds by).
Urgency     = expert points (NOT fitted: the only severity-labelled data, all_emergencies_v2, has labels that cannot be
              learned from the text - identical sentences are labelled medium, high and critical; see the fit report).
Sound / voice-distress signals are not in any labelled dataset, so their weights are expert priors and are marked so.
"""
from __future__ import annotations

import json
import math
import os

from .features import credibility_features, urgency_features

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "fitted_weights.json")

PRIOR_CRED = {"alarming_sound": math.log(2.0), "voice_distress_indicated": math.log(2.0),
              "voice_distress_possible": math.log(1.3)}
ALARMING = {"gunshot", "explosion", "scream", "glass_breaking", "smoke_fire_alarm", "fire", "aggression", "slap_hit"}

# expert urgency points (one entry per group; the highest applicable entry of a group counts)
URGENCY_POINTS = [
    ("unconscious / not breathing", ("unconscious",), 4),
    ("threat or violence present", ("threat_or_violence",), 3),
    ("trapped", ("trapped",), 3),
    ("fire or smoke", ("fire", "smoke", "explosion_gas"), 3),
    ("weapon", ("weapon",), 2),
    ("injury or bleeding", ("injury", "bleeding"), 2),
    ("breathing problem / chest pain", ("breathing_chest",), 2),
    ("caller hiding, cannot talk freely, or worrying answer to a safety question", ("cant_talk", "probe_concerning_answer"), 2),
    ("possible coded call (ordinary request + safety warning signs)", ("coded_call",), 2),
    ("child or elderly person", ("child_or_elderly",), 1),
    ("alarming sound detected", ("alarming_sound",), 1),
    ("voice distress indicated", ("voice_distress_indicated",), 1),
]
URGENCY_BANDS = [(6, "immediate"), (3, "urgent"), (0, "routine")]


def _sig(x):
    return 1.0 / (1.0 + math.exp(-x))


class IncidentScorer:
    def __init__(self, path: str = WEIGHTS_PATH, prior: float = 0.5):
        """`prior`: the share of calls assumed genuine before any evidence. The fitted intercept reflects the training
        set's mix (~71% genuine); it is shifted to `prior` (standard prior correction) so the dataset's mix is not
        presented as a fact about real calls."""
        with open(path, encoding="utf-8") as f:
            self.w = json.load(f)
        c = self.w["credibility"]
        br = min(max(float(c.get("base_rate") or 0.5), 1e-3), 1 - 1e-3)
        pr = min(max(float(prior), 1e-3), 1 - 1e-3)
        self.prior = pr
        self.intercept = c["intercept"] - math.log(br / (1 - br)) + math.log(pr / (1 - pr))

    def score(self, turns: list[tuple[str, str]], sound_groups: set[str] | None = None,
              distress_level: str | None = None) -> dict:
        sounds = set(sound_groups or ())
        cf = credibility_features(turns)
        return {"credibility": self._cred(cf, sounds, distress_level),
                "urgency": self._urg(turns, cf, sounds, distress_level),
                "basis": self.w.get("basis")}

    def _cred(self, feats, sounds, distress):
        c = self.w["credibility"]
        logit = self.intercept
        contrib = []
        for k, v in feats.items():
            wk = c["coef"].get(k, 0.0)
            if v and abs(wk) >= 0.05:
                logit += wk
                contrib.append({"feature": k, "log_odds": round(wk, 2), "factor": round(math.exp(wk), 2), "fitted": True})
        priors = (["alarming_sound"] if sounds & ALARMING else []) + \
                 (["voice_distress_indicated"] if distress == "indicated" else
                  ["voice_distress_possible"] if distress == "possible" else [])
        for p in priors:
            logit += PRIOR_CRED[p]
            contrib.append({"feature": p, "log_odds": round(PRIOR_CRED[p], 2), "factor": round(math.exp(PRIOR_CRED[p]), 2),
                            "fitted": False})
        p = _sig(logit)
        contrib.sort(key=lambda x: -abs(x["log_odds"]))
        band = ("likely genuine" if p >= 0.8 else "possibly genuine" if p >= 0.5 else "unclear" if p >= 0.2
                else "likely not an emergency")
        return {"probability": round(p, 3), "percent": round(100 * p), "band": band, "contributions": contrib,
                "start": {"log_odds": round(self.intercept, 2), "percent": round(100 * _sig(self.intercept)),
                          "prior": self.prior},
                "metrics": c.get("metrics_headline"), "fitted": True}

    def _urg(self, turns, cf, sounds, distress):
        uf = urgency_features(turns)
        flags = dict(uf)
        flags["cant_talk"] = cf.get("cant_talk", 0)
        flags["probe_concerning_answer"] = cf.get("probe_concerning_answer", 0)
        flags["coded_call"] = int(bool(cf.get("ordinary_request") and not cf.get("incident") and (
            cf.get("probe_concerning_answer") or cf.get("cant_talk") or cf.get("reassert_after_correction")
            or cf.get("relative_pretext"))))
        flags["alarming_sound"] = int(bool(sounds & ALARMING))
        flags["voice_distress_indicated"] = int(distress == "indicated")
        hedged = bool(uf.get("hedged"))
        pts, items = 0, []
        for label, keys, p in URGENCY_POINTS:
            if any(flags.get(k) for k in keys):
                q = p - 1 if (hedged and keys[0] == "weapon") else p      # "might be armed" counts half
                pts += q
                items.append({"factor": label, "points": q, "hedged": hedged and q != p})
        level = next(name for lo, name in URGENCY_BANDS if pts >= lo)
        u = self.w.get("urgency") or {}
        return {"points": pts, "level": level, "items": items, "bands": "0-2 routine, 3-5 urgent, 6+ immediate",
                "fitted": bool(u.get("fitted")), "why_not_fitted": u.get("reason"), "fit_attempt": u.get("metrics_headline")}
