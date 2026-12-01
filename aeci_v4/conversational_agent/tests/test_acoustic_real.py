"""Acoustic event detection on REAL audio (brief items 1-8).

Sources: ESC-50 clips (CC BY-NC 3.0), Wikimedia Commons clips (licences in data/test_clips/manifest.json), the original
project's speech+event fixtures, and speech+event mixtures from tools/make_mixtures.py. Where no verified real recording
exists for a cue (screaming, shouting), the detection test is SKIPPED with the reason instead of being faked.
"""
import glob
import os

import numpy as np
import pytest

from conftest import CLIPS, FIX, MIX, SPEECH_EN, clip_manifest, esc_files, need
from aeci_agent.acoustic.events import CRITICAL_GROUPS
from aeci_agent.audio.io import load_audio


def groups(report, min_conf=0.0):
    return {e.group for e in report.events if e.confidence >= min_conf}


def in_window(report, group, t0, t1, slack=2.5):
    return any(e.group == group and e.t_start <= t1 + slack and e.t_end >= t0 - slack for e in report.events)


def verified_clips(expected):
    return [os.path.join(CLIPS, v["file"]) for v in clip_manifest().values() if v.get("expected") == expected]


# 1 ---------------------------------------------------------------- shouting
def test_loud_ordinary_speech_is_not_shouting(analyzer):
    """Volume alone must not create a shout event: real speech amplified by +14 dB (no clipping)."""
    y = load_audio(need(SPEECH_EN), 32000)
    loud = y / np.abs(y).max() * 0.98
    r = analyzer.analyze(loud)
    assert "shout" not in groups(r) and "scream" not in groups(r)


def test_shout_proxy_fixture_not_overclaimed(analyze):
    """The original project's 'shout proxy' (processed speech, not real shouting) must not be reported as screaming."""
    r = analyze(os.path.join(FIX, "D_speech_shout_proxy.wav"))
    assert "scream" not in groups(r)


def test_real_shouting_detected(analyze):
    clips = verified_clips("shout")
    if not clips:
        pytest.skip("no verified real shouting recording available (needs Freesound key: "
                    "tools/fetch_test_audio.py --freesound)")
    hits = sum("shout" in groups(analyze(c)) or "scream" in groups(analyze(c)) for c in clips)
    assert hits >= len(clips) / 2


# 2 ---------------------------------------------------------------- screaming / crying
def test_real_screaming_detected(analyze):
    clips = verified_clips("scream")
    if not clips:
        pytest.skip("no verified real scream recording available: the Commons 'Scream-c/d/e' clips are musical "
                    "notes per PANNs and are excluded; supply clips or a Freesound key")
    hits = sum("scream" in groups(analyze(c)) for c in clips)
    assert hits >= len(clips) / 2


def test_crying_detected_esc50(analyze):
    files = esc_files("crying_baby", 10)
    hits = sum("crying" in groups(analyze(f)) for f in files)
    assert hits >= 7, f"crying detected in {hits}/10 ESC-50 clips"


def test_crying_under_speech(analyze):
    r = analyze(os.path.join(MIX, "speech_crying_snr-6.wav"))
    assert "crying" in groups(r)


# 3 ---------------------------------------------------------------- glass breaking
def test_glass_in_silence(analyze):
    r = analyze(os.path.join(FIX, "S_silence_glass_32k.wav"))
    assert "glass_breaking" in groups(r, 0.3)


def test_glass_under_speech_32k(analyze):
    r = analyze(os.path.join(FIX, "C_speech_glass_32k.wav"))
    assert in_window(r, "glass_breaking", 9.0, 10.0)


@pytest.mark.parametrize("snr", [0, -6, -12])
def test_glass_mixture(analyze, snr):
    r = analyze(os.path.join(MIX, f"speech_glass_snr{snr:+d}.wav"))
    assert in_window(r, "glass_breaking", 4.0, 6.0)


def test_glass_esc50_rate(analyze):
    files = esc_files("glass_breaking", 10)
    hits = sum("glass_breaking" in groups(analyze(f)) for f in files)
    assert hits >= 7, f"glass detected in {hits}/10"


# 4 ---------------------------------------------------------------- gunshot
def test_gunshot_real_clip(analyze):
    r = analyze(os.path.join(CLIPS, "gunshot_9mm_commons.wav"))
    ev = [e for e in r.events if e.group == "gunshot"]
    assert ev, "gunshot not detected"
    assert all("gunfire" in e.wording and "consistent with" in e.wording for e in ev)   # never "definitely"


@pytest.mark.parametrize("snr", [0, -6])
def test_gunshot_under_speech(analyze, snr):
    r = analyze(os.path.join(MIX, f"speech_gunshot_snr{snr:+d}.wav"))
    assert in_window(r, "gunshot", 4.0, 5.5)


def test_spoken_word_gunshot_is_not_gunfire(analyze):
    r = analyze(os.path.join(CLIPS, "spoken_word_gunshot_commons.wav"))
    assert not (groups(r) & CRITICAL_GROUPS)


# 5 ---------------------------------------------------------------- siren
def test_siren_under_speech_fixture(analyze):
    r = analyze(os.path.join(FIX, "B_speech_siren.wav"))
    assert in_window(r, "siren", 5.0, 10.0)


@pytest.mark.parametrize("name", ["siren", "siren2"])
@pytest.mark.parametrize("snr", [0, -12])
def test_siren_mixture(analyze, name, snr):
    r = analyze(os.path.join(MIX, f"speech_{name}_snr{snr:+d}.wav"))
    assert "siren" in groups(r)


# 6 ---------------------------------------------------------------- alarms
def test_clock_alarm_under_speech(analyze):
    r = analyze(os.path.join(FIX, "E1_speech_alarm_clock.wav"))
    assert groups(r) & {"alarm", "smoke_fire_alarm"}


def test_smoke_alarm_beeps(analyze):
    """Synthetic 3.1 kHz T3 beeps (the only smoke-alarm audio available) - both PANNs and the DSP detector."""
    r = analyze(os.path.join(FIX, "E2_speech_smoke_alarm_synth.wav"))
    ev = [e for e in r.events if e.group == "smoke_fire_alarm"]
    assert ev and any("dsp" in e.detector for e in ev) and any("panns" in e.detector for e in ev)


# 7 ---------------------------------------------------------------- multiple simultaneous events
def test_multiple_events_siren_glass_alarm(analyze):
    r = analyze(os.path.join(FIX, "G_speech_siren_glass_alarm_32k.wav"))
    g = groups(r)
    assert {"siren", "glass_breaking"} <= g and (g & {"alarm", "smoke_fire_alarm"}), g
    for e in r.events:     # every event carries timestamps, confidence and evidence
        assert e.t_end > e.t_start >= 0 and 0 < e.confidence <= 1 and e.evidence


# 8 ---------------------------------------------------------------- speech with background noise (no false alarms)
@pytest.mark.parametrize("path", [
    os.path.join(FIX, "A_speech_only.wav"), os.path.join(FIX, "F_speech_rain_noise.wav"),
    os.path.join(FIX, "N_pink_noise.wav"), os.path.join(FIX, "S_silence.wav"), os.path.join(FIX, "V_whisper.wav"),
    os.path.join(MIX, "speech_rain_snr+0.wav"), os.path.join(MIX, "speech_keyboard_snr+0.wav"),
    os.path.join(MIX, "speech_keyboard_snr-6.wav"),
])
def test_no_critical_false_alarm(analyze, path):
    r = analyze(path)
    assert not (groups(r) & CRITICAL_GROUPS), [(e.group, e.confidence) for e in r.events]


def test_events_have_required_fields(analyze):
    r = analyze(os.path.join(MIX, "speech_glass_snr+0.wav"))
    d = r.events[0].to_dict()
    for k in ("group", "t_start", "t_end", "confidence", "labels", "evidence", "uncertainty", "detector", "wording"):
        assert k in d


def test_dsp_runs_without_model(settings):
    """Model failure must not stop monitoring: DSP cues still run."""
    from aeci_agent.acoustic.aggregator import AcousticAnalyzer
    from aeci_agent.acoustic.panns_detector import PannsTagger
    bad = PannsTagger("missing_checkpoint.pth", settings.acoustic["labels_csv"])
    an = AcousticAnalyzer(settings.acoustic, tagger=bad)
    r = an.analyze(load_audio(need(os.path.join(FIX, "E2_speech_smoke_alarm_synth.wav")), 32000))
    assert not r.model_available and r.notes
    assert "smoke_fire_alarm" in groups(r)      # from the DSP beep detector alone


def test_streaming_matches_file(analyzer):
    """Live (streaming) detection finds the same cue as file analysis."""
    from aeci_agent.acoustic.streaming import StreamingAcousticDetector
    y = load_audio(need(os.path.join(MIX, "speech_glass_snr+0.wav")), 32000)
    sd = StreamingAcousticDetector(analyzer)
    for i in range(0, len(y), 3200):
        sd.push(y[i:i + 3200])
    assert any(e.group == "glass_breaking" for e in sd.snapshot())
