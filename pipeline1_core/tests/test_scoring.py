"""Tests 14-15: confidence calculation and missing-model handling in the scorer."""

import copy

import pytest

import aeci_config as C
import risk_scoring as R
from aeci_status import ok, error, unavailable


def comp(score, status="ok", coverage=1.0):
    return R._comp(status, score, coverage if status == "ok" else 0.0, "test")


FULL = {"text": comp(76), "acoustic": comp(88), "conversation": comp(71), "implicit_help": comp(91),
        "asr": comp(84), "protocol": comp(75)}


# 14 -----------------------------------------------------------------------
def test_weights_valid_and_sum_to_one():
    w = R.validate_weights()
    assert sum(w.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        R.validate_weights(dict(C.RISK_WEIGHTS, text=0.5))
    with pytest.raises(ValueError):
        R.validate_weights({k: v for k, v in C.RISK_WEIGHTS.items() if k != "asr"})


def test_composite_matches_hand_calculation():
    """The worked example from the brief: 0.30*76 + 0.25*88 + 0.15*71 + 0.15*91 + 0.10*84 + 0.05*75."""
    expected = 0.30 * 76 + 0.25 * 88 + 0.15 * 71 + 0.15 * 91 + 0.10 * 84 + 0.05 * 75
    c = R.composite(FULL)
    assert c["score"] == pytest.approx(round(expected, 1))
    assert c["evidence_coverage"] == 100.0 and not c["renormalized"]
    assert sum(r["contribution"] for r in c["rows"]) == pytest.approx(c["score"], abs=0.1)
    row = {r["component"]: r for r in c["rows"]}
    assert row["text"]["contribution"] == pytest.approx(22.8)
    assert row["protocol"]["contribution"] == pytest.approx(3.75)


def test_custom_weights_change_score():
    w = dict(text=0.5, acoustic=0.5, conversation=0, implicit_help=0, asr=0, protocol=0)
    assert R.composite(FULL, w)["score"] == pytest.approx((76 + 88) / 2)


def test_score_bounds_and_bands():
    zero = {k: comp(0) for k in FULL}
    hundred = {k: comp(100) for k in FULL}
    assert R.composite(zero)["score"] == 0 and R.composite(zero)["band"] == "Little/no evidence"
    assert R.composite(hundred)["score"] == 100 and R.composite(hundred)["band"] == "Strong evidence"


def test_aggregate_max_plus_corroboration():
    s, how = R.aggregate([("a", 80), ("b", 50), ("c", 0), ("d", None)])
    assert s == pytest.approx(80 + 20 * 0.5)
    assert R.aggregate([("a", 90), ("b", 90), ("c", 90)])[0] == 100.0   # capped
    assert R.aggregate([("a", None)])[0] is None


def test_linmap():
    assert R.linmap(-35, -35, -50) == 0 and R.linmap(-50, -35, -50) == 100
    assert R.linmap(-42.5, -35, -50) == 50 and R.linmap(-80, -35, -50) == 100 and R.linmap(-10, -35, -50) == 0


def test_text_component_uses_text_only_severity():
    ex = ok({"emergency_type": "fire", "severity": "medium", "injuries": "burns on hand"})
    svc = ok({"severity_adjustment": "critical"})
    c = R.score_text("aag lagi hai", ex, svc)
    assert c["status"] == "ok"
    assert c["subscores"][0]["score"] == 100      # service correction raised severity to critical
    none = R.score_text("hello", ok({"emergency_type": "unknown", "severity": "unknown"}), None)
    assert none["status"] == "ok" and none["score"] == 0      # evidence absent -> 0, not missing


def test_asr_reliability_proxy_and_token_paths():
    sil = ok({"speech_duration_s": 6.0})
    good = R.score_asr(ok({"text": " ".join(f"w{i}" for i in range(15)), "token_confidence": unavailable("x")}), sil)
    assert good["score"] == 100 and "PROXY" in good["message"]
    fast = R.score_asr(ok({"text": " ".join(f"w{i}" for i in range(60)), "token_confidence": unavailable("x")}), sil)
    assert fast["score"] < 60                        # 10 words/s: implausible -> low reliability
    loop = R.score_asr(ok({"text": "help help help help me now please", "token_confidence": unavailable("x")}), sil)
    assert loop["score"] <= 50
    heard_nothing = R.score_asr(ok({"text": "", "token_confidence": unavailable("x")}), sil)
    assert heard_nothing["score"] == 0               # speech present, no transcript = unreliable
    silent = R.score_asr(ok({"text": "", "token_confidence": unavailable("x")}), ok({"speech_duration_s": 0.0}))
    assert silent["status"] == "not_applicable"
    tok = R.score_asr(ok({"text": "aag", "token_confidence": ok({"mean_prob": 0.83, "min_prob": 0.4, "n_tokens": 3,
                                                                  "low_conf_fraction": 0.33, "low_threshold": 0.5})}), sil)
    assert tok["score"] == pytest.approx(83.0) and "token probability" in tok["explanation"]


def test_protocol_component():
    p = ok({"matches": [{"protocol_id": "FIRE-01", "title": "t", "priority": "critical", "match_type": "category+keyword",
                         "match_strength": 1.0, "matched_keywords": ["fire"]},
                        {"protocol_id": "SIL-01", "title": "t", "priority": "high", "match_type": "signal",
                         "match_strength": 0.6, "matched_keywords": []}]})
    assert R.score_protocol(p)["score"] == 100
    assert R.score_protocol(ok({"matches": []}))["score"] == 0


# 15 -----------------------------------------------------------------------
def test_missing_component_is_renormalised_not_zeroed():
    comps = copy.deepcopy(FULL)
    comps["acoustic"] = R._comp("unavailable", message="PANNs failed")
    c = R.composite(comps)
    avail_w = 1.0 - C.RISK_WEIGHTS["acoustic"]
    expected = (0.30 * 76 + 0.15 * 71 + 0.15 * 91 + 0.10 * 84 + 0.05 * 75) / avail_w
    assert c["score"] == pytest.approx(round(expected, 1))
    assert c["evidence_coverage"] == pytest.approx(100 * avail_w)
    assert c["renormalized"]
    assert c["score_if_missing_counted_as_zero"] < c["score"]      # the wrong way is shown for transparency
    row = {r["component"]: r for r in c["rows"]}["acoustic"]
    assert row["score"] is None and row["contribution"] is None and row["status"] == "unavailable"


def test_partial_acoustic_reduces_coverage_only():
    """VAD + dBFS ran, PANNs unavailable: acoustic still scores, coverage drops."""
    acoustic = {
        "silence": ok({"num_speech_segments": 3, "longest_pause_s": 3.5, "speech_duration_s": 8}),
        "volume": ok({"active_speech_dbfs": -47.0, "method": "vad_speech_regions"}),
        "speech_change": ok({"max_jump_db": 4.0}),
        "events": unavailable("PANNs checkpoint not found"),
    }
    a = R.score_acoustic(acoustic)
    assert a["status"] == "ok"
    assert a["coverage"] == pytest.approx(0.4)             # 1 - (0.30 + 0.30)
    # whisper-level speech still counts, but a signal-level cue is capped
    assert a["score"] >= 50
    assert a["score"] <= C.ACOUSTIC_CUE_CAPS["whisper"] + C.CORROBORATION_BONUS
    names = {s["name"]: s for s in a["subscores"]}
    assert names["hazard_event"]["score"] is None and "UNAVAILABLE" in names["hazard_event"]["detail"]


def test_panns_ran_and_found_nothing_is_zero_not_missing():
    acoustic = {"silence": ok({"num_speech_segments": 3, "longest_pause_s": 0.5}),
                "volume": ok({"active_speech_dbfs": -20.0, "method": "vad_speech_regions"}),
                "speech_change": ok({"max_jump_db": 3.0}),
                "events": ok({"detected_events": []})}
    a = R.score_acoustic(acoustic)
    assert a["coverage"] == 1.0 and a["score"] == 0.0


def test_all_missing_gives_no_score():
    comps = {k: R._comp("unavailable", message="x") for k in FULL}
    c = R.composite(comps)
    assert c["score"] is None and c["evidence_coverage"] == 0 and c["low_coverage"]


def test_llm_failure_marks_conversation_coverage():
    conv = ok({"conversation_cues": [], "implicit_cues": [], "llm": error("LLM parse failure")})
    c = R.score_conversation(conv, "haan")
    assert c["status"] == "ok" and c["coverage"] == pytest.approx(C.COMPONENT_EVIDENCE_SHARES["conversation"]["deterministic"])
    assert "unavailable" in c["message"]


def test_errors_in_stages_become_unavailable_components():
    r = R.compute("aag lagi hai", error("OOM"), error("OOM"), None, unavailable("no llm"), error("asr crash"),
                  error("kb missing"))
    comps = r["components"]
    assert comps["text"]["status"] == "error" and comps["asr"]["status"] == "error"
    assert comps["acoustic"]["status"] == "unavailable"
    assert r["composite"]["score"] is None


def test_format_table_mentions_renormalisation():
    comps = copy.deepcopy(FULL)
    comps["asr"] = R._comp("error", message="x")
    txt = R.format_table({"composite": R.composite(comps)})
    assert "renormalised" in txt and "Not a probability" in txt
