"""AECI v3 voice add-on (dashboard side): the decision rules only (pure Python). The models run in the bridge."""
from .scoring import fuse_with_ies, most_severe  # noqa: F401

INTEGRATION = {"integration": {"voice_discount": 0.6, "escalate_at": 50, "monitor_at": 25}}


def combined(assessment: dict | None, voice_call: dict | None) -> dict:
    """Call-level decision = most severe of (older IES decision, voice decision, fused-score decision)."""
    ies = ((assessment or {}).get("risk") or {}).get("score")
    vc = voice_call if isinstance(voice_call, dict) and voice_call.get("decision") else {}
    return fuse_with_ies(ies, vc.get("voice_score"), INTEGRATION, voice_decision=vc.get("decision"))
