"""Test 9 with the REAL PANNs checkpoint (skipped when it is not downloaded).

Checks that background events mixed UNDER real caller speech are found by the
windowed analysis, at the right time, and compares with the old clip-level
score. Mixtures come from tools/make_test_audio.py (ESC-50 clips + project
speech recordings); ground truth is tests/audio/manifest.json.

Run on the project machine:
    python -m pytest tests/test_panns_real.py -v -s
"""

import os

import pytest

import aeci_config as C
from acoustic_agent import AcousticAgent, checkpoint_status

pytestmark = pytest.mark.skipif(checkpoint_status(C.PANNS_TAGGING_CKPT)["status"] != "ok",
                                reason=f"PANNs checkpoint not present at {C.PANNS_TAGGING_CKPT}")

REAL_CASES = ["B", "C", "E1", "E2", "G"]      # real ESC-50 clips (E2 = synthetic beeps)


@pytest.fixture(scope="module")
def agent():
    return AcousticAgent(verbose=False, method="windowed")


def _analyse(agent, audio_dir, case, manifest):
    r = agent.analyze(os.path.join(audio_dir, manifest[case]["file"]))
    assert r["events"]["status"] == "ok", r["events"]
    return r["events"]["data"]


@pytest.mark.parametrize("case", REAL_CASES)
def test_expected_background_events_found(agent, audio_dir, manifest, case):
    d = _analyse(agent, audio_dir, case, manifest)
    groups = {g["group"]: g for g in d["event_groups"]}
    m = manifest[case]
    print(f"\n{case}: {m['description']}")
    for g in d["event_groups"]:
        print(f"   {g['group']:18s} {g['label']:32s} p={g['score']:.2f} {g['start_time']:.1f}-{g['end_time']:.1f}s")
    print("   clip-level (old):", d.get("clip_level_scores"))
    for exp in m["expected_groups"]:
        assert exp in groups, f"{exp} not detected in {case}; top windows: {d.get('top_window_scores')}"
        win = (m.get("event_windows") or {}).get(exp) or m.get("event_window")
        if win:
            g = groups[exp]
            overlap = min(g["end_time"], win[1] + 1.0) - max(g["start_time"], win[0] - 1.0)
            assert overlap > 0, f"{exp} detected at {g['start_time']}-{g['end_time']}s, inserted at {win}"


@pytest.mark.parametrize("case", ["A", "F"])
def test_no_strong_hazard_on_clean_speech_or_rain(agent, audio_dir, manifest, case):
    d = _analyse(agent, audio_dir, case, manifest)
    strong = [e for e in d["detected_events"] if e["category"] in ("hazard", "distress") and e["score"] >= 0.5]
    print(f"\n{case}: events", [(e["label"], e["score"]) for e in d["detected_events"]])
    assert not strong, f"false positives on {case}: {strong}"


def test_windowed_beats_clip_level_for_siren_under_speech(agent, audio_dir, manifest):
    d = _analyse(agent, audio_dir, "B", manifest)
    tops = {t["label"]: t["max_window_score"] for t in d["top_window_scores"]}
    clip = d["clip_level_scores"]
    sirens = [l for l in clip if "siren" in l.lower() or l == "Emergency vehicle"]
    assert sirens, d
    best = max(sirens, key=lambda l: tops.get(l, 0))
    print(f"\n{best}: clip-level {clip[best]:.3f} vs best window {tops[best]:.3f}")
    assert tops[best] >= clip[best]


def test_proxy_shout_reported_only(agent, audio_dir, manifest):
    """D is a processed-speech PROXY for shouting -- reported, never asserted."""
    d = _analyse(agent, audio_dir, "D", manifest)
    print("\nD (shout proxy):", [(g["label"], g["score"], g["start_time"], g["end_time"]) for g in d["event_groups"]])


# ---------------------------------------------------------------------------------------------
# Native-rate (32 kHz) variants of the glass cases.
# The 16 kHz fixtures (C, G above) are unchanged and still asserted. They band-limit the 44.1 kHz ESC-50 glass clip to
# 8 kHz, which leaves a ~50 dB hole in PANNs' 8.5-14 kHz mel bands (measured in tests/test_panns_events_logic.py);
# tonal events (siren, alarm) survive that, broadband glass may not. These variants keep speech, timing and levels
# identical but keep the high frequencies, i.e. they match the live 32 kHz capture path (C.CAPTURE_SR).
# SG32k = glass in digital silence (no speech at all): acoustic detection must work independently of ASR / speech.
# If C/G fail and C32k/G32k pass -> the miss is the 16 kHz input, not the detector. If both fail -> it is the model/scene.
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["C32k", "G32k", "SG32k"])
def test_glass_detected_on_native_rate_variants(agent, audio_dir, manifest, case):
    test_expected_background_events_found(agent, audio_dir, manifest, case)


@pytest.mark.parametrize("pair", [("C", "C32k"), ("G", "G32k")])
def test_glass_16k_vs_native_scores_reported(agent, audio_dir, manifest, pair):
    """Reported only (never asserted beyond 'ran'): the glass-group scores side by side, so the cause is visible."""
    print()
    for case in pair:
        d = _analyse(agent, audio_dir, case, manifest)
        tops = {t["label"]: t["max_window_score"] for t in d["top_window_scores"]}
        glass = {k: v for k, v in tops.items() if k in ("Glass", "Shatter", "Breaking", "Smash, crash")}
        print(f"{case:5s} glass-group max window scores: {glass} | groups found: {[g['group'] for g in d['event_groups']]}")
