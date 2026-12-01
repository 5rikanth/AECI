"""PANNs event detection: signal-level checks of the fixtures + logic-level checks of grouping/hysteresis.

NOT real-model tests. Two kinds, both need no checkpoint and no GPU:
  * REAL SIGNALS: measurements on the actual WAV fixtures (why the 16 kHz glass cases are a weak test of the model);
  * MOCKED MODEL OUTPUT: synthetic (windows x 527) score matrices pushed through the REAL event code
    (hysteresis, grouping, speech annotation) to prove that glass is not suppressed by speech or other hazards.
Whether the real Cnn14 scores glass above threshold is answered only by tests/test_panns_real.py on your machine."""
import json, os, sys
import numpy as np
import pytest
import soundfile as sf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import aeci_config as C                                    # noqa: E402
import acoustic_agent as A                                 # noqa: E402
from aeci_status import ok                                 # noqa: E402
from audio_io import AudioStore                            # noqa: E402

AUDIO = os.path.join(HERE, "tests", "audio")


# ============================================================ real-signal checks on the fixtures
def _logmel_hole_db(x, sr, t0, t1):
    """mean(1-7 kHz mel energy) - mean(8.5-14 kHz mel energy), dB, over [t0, t1] s. Big = band-limited input."""
    from scipy.signal import welch
    seg = x[int(t0 * sr):int(t1 * sr)]
    f, p = welch(seg, fs=sr, nperseg=1024)
    lo = 10 * np.log10(p[(f >= 1000) & (f < 7000)].sum() + 1e-14)
    hi_mask = (f >= 8500) & (f <= 14000)
    hi = 10 * np.log10(p[hi_mask].sum() + 1e-14) if hi_mask.any() else -140.0
    return lo - hi


def _load(name):
    x, sr = sf.read(os.path.join(AUDIO, name), dtype="float32")
    return (x if x.ndim == 1 else x.mean(1)), sr


def test_16k_fixture_has_a_spectral_hole_where_glass_lives_and_the_native_variant_does_not():
    x16, sr16 = _load("C_speech_glass.wav")
    x32, sr32 = _load("C_speech_glass_32k.wav")
    assert (sr16, sr32) == (16000, 32000)
    hole16 = _logmel_hole_db(x16, sr16, 9.0, 10.0)
    hole32 = _logmel_hole_db(x32, sr32, 9.0, 10.0)
    assert hole16 > 40.0, f"16 kHz fixture should have no energy above 8 kHz (hole={hole16:.1f} dB)"
    assert hole32 < 15.0, f"native fixture must keep the broadband glass energy (hole={hole32:.1f} dB)"


def test_glass_is_inserted_at_9_to_10_s_at_the_documented_level_in_both_variants():
    base, sr = _load("A_speech_only.wav")
    for name in ("C_speech_glass.wav", "C_speech_glass_32k.wav"):
        x, s = _load(name)
        assert abs(len(x) / s - 17.32) < 0.05
        assert np.max(np.abs(x)) <= 0.9901                                  # normalised, not clipped
        if s == sr:                                                          # sample-exact check at the shared rate
            d = x - base[: len(x)]
            active = np.nonzero(np.abs(d) > 1e-3)[0]
            assert abs(active[0] / s - 9.0) < 0.02 and abs(active[-1] / s - 10.0) < 0.02
        e = lambda a, b: 20 * np.log10(np.sqrt(np.mean(x[int(a * s):int(b * s)] ** 2)) + 1e-12)   # noqa: E731
        assert e(9.0, 10.0) > e(3.0, 4.0) - 3.0                              # the glass is not buried under speech


def test_new_fixtures_are_registered_in_the_manifest_consistently_with_their_files():
    man = {e["case"]: e for e in json.load(open(os.path.join(AUDIO, "manifest.json")))}
    for case, base in (("C32k", "C"), ("G32k", "G")):
        e = man[case]
        assert e["variant_of"] == base and e["sample_rate"] == 32000
        assert e["expected_groups"] == man[base]["expected_groups"]
        assert (e.get("event_window") or e.get("event_windows")) == (man[base].get("event_window") or man[base].get("event_windows"))
        assert sf.info(os.path.join(AUDIO, e["file"])).samplerate == 32000
    for case in ("A", "B", "C", "F", "G"):                                   # the original cases are untouched
        assert sf.info(os.path.join(AUDIO, man[case]["file"])).samplerate == 16000


# ============================================================ logic with MOCKED score matrices
LABELS = A.read_labels()
IDX = {l: i for i, l in enumerate(LABELS)}


def make_matrix(duration_s=17.32, hop=0.5, win=2.0, baseline=0.002, speech=0.85):
    """Windows laid out like AcousticAgent._windowed (padded by win-hop at both ends)."""
    pad = win - hop
    starts = np.arange(-pad, duration_s + pad - win + 1e-9, hop)
    times = [(s, s + win) for s in starts]
    mat = np.full((len(times), len(LABELS)), baseline, dtype=np.float32)
    mat[:, IDX["Speech"]] = speech
    return mat, times


def put(mat, times, label_scores, t0, t1):
    """Raise labels in every window that overlaps [t0, t1] (a window 'sees' the event if they overlap)."""
    for i, (a, b) in enumerate(times):
        if min(b, t1) - max(a, t0) > 0.3:
            for lab, sc in label_scores.items():
                mat[i, IDX[lab]] = max(mat[i, IDX[lab]], sc)


def run(mat, times, speech_spans=None, duration=17.32):
    ev = A.events_from_score_matrix(mat, times, LABELS, C.EMERGENCY_LABELS, duration, resolution_s=0.5, speech_spans=speech_spans)
    return ev, {g["group"]: g for g in A.group_events(ev)}


def test_glass_under_continuous_speech_is_grouped_and_localised():
    mat, times = make_matrix()
    put(mat, times, {"Glass": 0.55, "Shatter": 0.50, "Breaking": 0.35}, 9.0, 10.0)
    ev, groups = run(mat, times, speech_spans=[(0.0, 17.0)])               # speech covers the whole call
    g = groups["glass/breaking"]
    assert g["category"] == "hazard" and g["score"] >= 0.5
    assert min(g["end_time"], 11.0) - max(g["start_time"], 8.0) > 0          # within +-1 s of the 9-10 s event
    assert all(e["overlaps_speech_fraction"] > 0.9 for e in ev if e["group"] == "glass/breaking")   # annotated, not suppressed


@pytest.mark.parametrize("co_events", [
    {"siren": ({"Siren": 0.8, "Emergency vehicle": 0.6}, 2.0, 7.0), "alarm": ({"Alarm": 0.6, "Fire alarm": 0.4}, 12.0, 16.0)},
    {"siren": ({"Siren": 0.8}, 8.0, 11.0)},                                  # siren overlapping the glass window itself
    {"gun": ({"Gunshot, gunfire": 0.7, "Explosion": 0.5}, 9.0, 10.0)},       # a different hazard in the SAME windows
])
def test_glass_is_not_suppressed_by_other_hazards(co_events):
    mat, times = make_matrix()
    put(mat, times, {"Glass": 0.55, "Shatter": 0.5}, 9.0, 10.0)
    for scores, a, b in co_events.values():
        put(mat, times, scores, a, b)
    _, groups = run(mat, times)
    assert "glass/breaking" in groups, f"glass lost next to {list(co_events)}: {sorted(groups)}"
    for name in co_events:                                                    # and the others are still there too
        want = {"siren": "siren", "alarm": "alarm", "gun": "gunshot/explosion"}[name]
        assert any(want in k or k in want for k in groups), (want, sorted(groups))


def test_the_observed_real_model_scores_never_reach_the_onset_so_the_miss_is_not_a_grouping_bug():
    """Case C on the real model peaked at Glass 0.029 / Shatter 0.022 / Breaking 0.013 (reported). With onset 0.20 no
    event forms. Grouping/hysteresis are working as designed; the model output itself is what is missing."""
    mat, times = make_matrix()
    put(mat, times, {"Glass": 0.029, "Shatter": 0.022, "Breaking": 0.013}, 9.0, 10.0)
    ev, groups = run(mat, times)
    assert "glass/breaking" not in groups
    assert C.EMERGENCY_LABELS["Glass"].get("onset", C.EVENT_ONSET_DEFAULT) >= 0.20 > 0.029


def test_clean_speech_or_rain_like_scores_produce_no_glass_event():
    mat, times = make_matrix(speech=0.92)
    mat[:, IDX["Rain"]] = 0.6
    for lab in ("Glass", "Shatter", "Breaking", "Smash, crash"):
        mat[:, IDX[lab]] = np.random.default_rng(1).uniform(0.001, 0.03, len(times))
    ev, groups = run(mat, times)
    assert "glass/breaking" not in groups and not [e for e in ev if e["category"] in ("hazard", "distress")]


def test_hysteresis_onset_and_offset_semantics_for_glass():
    onset = C.EVENT_ONSET_DEFAULT
    mat, times = make_matrix()
    mat[18, IDX["Glass"]] = onset - 0.01                                      # just below onset: nothing
    assert "glass/breaking" not in run(mat, times)[1]
    mat[18, IDX["Glass"]] = onset                                             # exactly at onset: one window is enough
    assert "glass/breaking" in run(mat, times)[1]
    mat[17, IDX["Glass"]] = C.EVENT_OFFSET_DEFAULT                            # build-up at/above offset extends the event
    ev = run(mat, times)[0]
    g = [e for e in ev if e["label"] == "Glass"][0]
    assert g["detected_span"][0] <= times[17][0] + 1e-6


# ============================================================ input bandwidth metadata (added with this fix)
@pytest.mark.parametrize("sr,limited", [(8000, True), (16000, True), (22050, True), (24000, True),
                                        (32000, False), (44100, False), (48000, False)])
def test_input_bandwidth_flag(sr, limited):
    b = A.input_bandwidth(sr)
    assert b["limited_for_hf_events"] is limited and b["nyquist_hz"] == sr / 2
    assert (b["note"] is not None) == limited
    if limited:
        assert "no detection does not mean" in b["note"]


def test_unknown_native_rate_is_reported_as_unknown_not_assumed_fine():
    b = A.input_bandwidth(None)
    assert b["limited_for_hf_events"] is None and "unknown" in b["note"]


@pytest.mark.parametrize("fixture,limited", [("C_speech_glass.wav", True), ("C_speech_glass_32k.wav", False)])
def test_analyze_reports_the_input_bandwidth_with_the_events(fixture, limited):
    agent = A.AcousticAgent.__new__(A.AcousticAgent)                          # no models: sub-stages are stubbed
    agent.log = lambda *a, **k: None
    agent.method = "windowed"
    agent.analyze_silence = lambda w, sr=C.MASTER_SR: {"speech_segments": [{"start_time": 0.0, "end_time": 1.0}]}
    agent.analyze_volume = lambda *a, **k: {"possible_whisper": False}
    agent.analyze_whisper_pitch = lambda *a, **k: {"pitch_based_whisper": False}
    agent.analyze_speech_change = lambda *a, **k: {}
    agent.analyze_events = lambda w, d, s: ok({"methods_run": ["windowed"], "detected_events": [], "event_groups": []})
    r = agent.analyze(os.path.join(AUDIO, fixture))
    assert r["events"]["status"] == "ok"
    bw = r["events"]["data"]["input_bandwidth"]
    assert bw["limited_for_hf_events"] is limited
