"""Tests 7-10: VAD, low-volume speech, PANNs background events, event timestamps.

The VAD and dBFS tests run the REAL Silero VAD on real speech recordings.
The PANNs tests here use (a) the real Cnn14 architecture with random weights
to exercise windowing/batching, and (b) an 'oracle' stand-in with known
ground truth to verify the temporal logic. Detection accuracy of the real
checkpoint is tested in test_panns_real.py (skipped without the checkpoint).
"""

import os

import numpy as np
import pytest

import aeci_config as C
from acoustic_agent import (AcousticAgent, events_from_score_matrix, group_events, hysteresis_segments,
                            make_windows, merge_time_segments)
from fakes import oracle_tagging_model


def P(audio_dir, name):
    return os.path.join(audio_dir, name)


# 7 VAD ----------------------------------------------------------------------
def test_vad_finds_speech(acoustic_real, audio_dir):
    r = acoustic_real.analyze(P(audio_dir, "A_speech_only.wav"))
    s = r["silence"]
    assert s["status"] == "ok", s
    d = s["data"]
    assert d["num_speech_segments"] >= 2
    assert 0.4 < d["speech_ratio"] < 0.95
    assert not d["no_speech_detected"]


def test_vad_long_pause_located(acoustic_real, audio_dir, manifest):
    r = acoustic_real.analyze(P(audio_dir, "P_long_pause.wav"))
    d = r["silence"]["data"]
    a, b = manifest["P"]["pause_window"]
    assert d["has_long_pause"]
    assert d["longest_pause_s"] >= 4.0
    lp = max(d["long_pauses"], key=lambda p: p["duration_s"])
    # the detected pause must contain the inserted 4 s of digital silence
    assert lp["start_time"] <= a + 0.3 and lp["end_time"] >= b - 0.3


def test_vad_silence_and_noise_have_no_speech(acoustic_real, audio_dir):
    for f in ("S_silence.wav", "N_pink_noise.wav"):
        d = acoustic_real.analyze(P(audio_dir, f))["silence"]["data"]
        assert d["no_speech_detected"], f
        assert d["speech_ratio"] < 0.05


# 8 low volume ---------------------------------------------------------------
def test_whisper_level_flagged(acoustic_real, audio_dir):
    v = acoustic_real.analyze(P(audio_dir, "V_whisper.wav"))["volume"]["data"]
    assert v["method"] == "vad_speech_regions"
    assert v["possible_whisper"] and v["is_low_volume"]
    assert v["active_speech_dbfs"] < C.WHISPER_DBFS


def test_normal_level_not_flagged_even_with_pauses(acoustic_real, audio_dir):
    """Whole-file mean would be dragged down by the pause; active level is not."""
    v = acoustic_real.analyze(P(audio_dir, "P_long_pause.wav"))["volume"]["data"]
    assert not v["possible_whisper"] and not v["is_low_volume"]
    assert v["active_speech_dbfs"] > v["whole_file_dbfs"]


def test_noise_only_gets_no_invented_speech_level(acoustic_real, audio_dir):
    v = acoustic_real.analyze(P(audio_dir, "N_pink_noise.wav"))["volume"]["data"]
    assert v["active_speech_dbfs"] is None and v["possible_whisper"] is None


def test_speech_level_jump(acoustic_real, audio_dir):
    c = acoustic_real.analyze(P(audio_dir, "J_speech_level_jump.wav"))["speech_change"]
    assert c["status"] == "ok"
    assert c["data"]["max_jump_db"] >= 10.0
    base = acoustic_real.analyze(P(audio_dir, "A_speech_only.wav"))["speech_change"]["data"]["max_jump_db"]
    assert c["data"]["max_jump_db"] > base


# 9 PANNs mechanics -----------------------------------------------------------
def test_windows_cover_whole_signal():
    starts, win = make_windows(int(17.3 * 32000), 32000, 2.0, 0.5)
    assert starts[0] == 0 and starts[-1] + win == int(17.3 * 32000)
    assert all(b - a <= 16000 for a, b in zip(starts, starts[1:]))
    s2, w2 = make_windows(20000, 32000, 2.0, 0.5)       # shorter than one window
    assert s2 == [0] and w2 == 64000


def test_real_cnn14_architecture_runs_windowed(labels, audio_dir):
    """Real panns_inference Cnn14 graph (random weights): shapes, batching, clip-level comparison."""
    import torch
    from panns_inference.models import Cnn14
    torch.manual_seed(0)
    m = Cnn14(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000,
              classes_num=len(labels)).eval()

    def run(b, starts_s=None):
        with torch.no_grad():
            return m(torch.from_numpy(b), None)["clipwise_output"].numpy()
    ag = AcousticAgent(verbose=False, tagging_model=run, labels=labels)
    ev = ag.analyze(P(audio_dir, "B_speech_siren.wav"))["events"]
    assert ev["status"] == "ok"
    d = ev["data"]
    # 17.3 s + 1.5 s edge padding each side, 2 s windows, 0.5 s hop
    assert d["n_windows"] == 38
    assert set(d["clip_level_scores"]) <= set(C.EMERGENCY_LABELS)
    assert all(0.0 <= e["score"] <= 1.0 for e in d["detected_events"])


def test_background_event_under_speech_detected_with_oracle(labels, audio_dir, manifest):
    """Case G: siren + glass + alarm while the caller talks. The oracle 'hears'
    exactly the manifest ground truth; the agent must report every event with
    its own time span, and mark that it overlapped speech."""
    truth = manifest["G"]["event_windows"]
    sched = [("Siren", *truth["siren"], 0.82), ("Glass", *truth["glass/breaking"], 0.76),
             ("Alarm", *truth["alarm"], 0.60)]
    ag = AcousticAgent(verbose=False, tagging_model=oracle_tagging_model(labels, sched), labels=labels)
    d = ag.analyze(P(audio_dir, "G_speech_siren_glass_alarm.wav"))["events"]["data"]
    groups = {g["group"]: g for g in d["event_groups"]}
    assert set(groups) == {"siren", "glass/breaking", "alarm"}
    assert groups["siren"]["score"] == pytest.approx(0.82, abs=1e-3)   # score passes through unchanged
    assert d["has_hazard_sound"] and not d["has_distress_sound"]
    sir = next(e for e in d["detected_events"] if e["label"] == "Siren")
    assert sir["overlaps_speech_fraction"] > 0.5


def test_no_events_when_model_hears_nothing(labels, audio_dir):
    ag = AcousticAgent(verbose=False, tagging_model=oracle_tagging_model(labels, []), labels=labels)
    d = ag.analyze(P(audio_dir, "A_speech_only.wav"))["events"]
    assert d["status"] == "ok"
    assert d["data"]["detected_events"] == [] and not d["data"]["has_hazard_sound"]


def test_threshold_respects_label_onsets(labels, audio_dir):
    """Shout needs 0.35 (co-fires on loud speech); Siren needs 0.20."""
    sched = [("Shout", 3, 6, 0.30), ("Siren", 8, 12, 0.25)]
    ag = AcousticAgent(verbose=False, tagging_model=oracle_tagging_model(labels, sched), labels=labels)
    d = ag.analyze(P(audio_dir, "A_speech_only.wav"))["events"]["data"]
    got = {e["label"] for e in d["detected_events"]}
    assert got == {"Siren"}


# 10 timestamps ----------------------------------------------------------------
@pytest.mark.parametrize("a,b", [(9.0, 9.6), (2.0, 7.0), (12.0, 16.0), (0.0, 0.3), (15.0, 17.3)])
def test_event_timestamps_within_one_hop(labels, audio_dir, a, b):
    ag = AcousticAgent(verbose=False, tagging_model=oracle_tagging_model(labels, [("Gunshot, gunfire", a, b, 0.9)]),
                       labels=labels, include_clip_level=False)
    evs = ag.analyze(P(audio_dir, "A_speech_only.wav"))["events"]["data"]["detected_events"]
    assert len(evs) == 1
    e = evs[0]
    hop = C.PANNS_HOP_S
    assert abs(e["start_time"] - a) <= hop + 1e-6, e
    assert abs(e["end_time"] - b) <= hop + 1e-6, e
    assert e["time_resolution_s"] == hop


def test_hysteresis_and_merge_units():
    s = [0.0, 0.12, 0.3, 0.15, 0.05, 0.0, 0.25, 0.11, 0.0]
    assert hysteresis_segments(s, 0.2, 0.1) == [(1, 3), (6, 7)]
    segs = [{"start_time": 1.0, "end_time": 2.0, "score": 0.5, "peak_time": 1.5, "mean_score": 0.4, "_n": 2},
            {"start_time": 2.3, "end_time": 3.0, "score": 0.7, "peak_time": 2.6, "mean_score": 0.6, "_n": 2},
            {"start_time": 6.0, "end_time": 7.0, "score": 0.3, "peak_time": 6.5, "mean_score": 0.3, "_n": 1}]
    m = merge_time_segments(segs, 0.5)
    assert len(m) == 2 and m[0]["end_time"] == 3.0 and m[0]["score"] == 0.7


def test_persistent_vs_episodic_and_grouping(labels):
    T = 60
    times = [(i * 0.5, i * 0.5 + 2.0) for i in range(T)]
    mat = np.full((T, len(labels)), 0.01, np.float32)
    idx = {l: i for i, l in enumerate(labels)}
    mat[:, idx["Siren"]] = 0.6                     # whole call -> persistent background
    mat[:, idx["Police car (siren)"]] = 0.3
    mat[20:24, idx["Gunshot, gunfire"]] = 0.8     # short -> episodic
    evs = events_from_score_matrix(mat, times, labels, C.EMERGENCY_LABELS, 31.5, 0.5)
    by = {e["label"]: e for e in evs}
    assert by["Siren"]["temporal_type"] == "persistent_background"
    assert by["Gunshot, gunfire"]["temporal_type"] == "episodic"
    groups = {g["group"]: g for g in group_events(evs)}
    assert len(groups["siren"]["labels"]) == 2      # co-firing siren labels collapsed into one row


# 15 (acoustic part) missing model ----------------------------------------------
def test_missing_checkpoint_is_unavailable_not_zero(tmp_path, monkeypatch, audio_dir):
    monkeypatch.setattr(C, "PANNS_TAGGING_CKPT", str(tmp_path / "nope.pth"))
    r = AcousticAgent(verbose=False).analyze(P(audio_dir, "B_speech_siren.wav"))
    assert r["events"]["status"] == "unavailable"
    assert "not found" in r["events"]["message"] and "wget" in r["events"]["message"]
    assert r["silence"]["status"] == "ok"            # other analyses still ran
    assert r["status"] == "partial"


def test_truncated_checkpoint_detected(tmp_path, monkeypatch, audio_dir):
    bad = tmp_path / "Cnn14_mAP=0.431.pth"
    bad.write_bytes(b"")                              # what a failed wget leaves behind
    monkeypatch.setattr(C, "PANNS_TAGGING_CKPT", str(bad))
    r = AcousticAgent(verbose=False).analyze(P(audio_dir, "A_speech_only.wav"))
    assert r["events"]["status"] == "unavailable"
    assert "interrupted" in r["events"]["message"]


def test_model_crash_is_error_not_silence(labels, audio_dir):
    def boom(b, starts_s=None):
        raise RuntimeError("CUDA out of memory (simulated)")
    r = AcousticAgent(verbose=False, tagging_model=boom, labels=labels).analyze(P(audio_dir, "A_speech_only.wav"))
    assert r["events"]["status"] == "error"
    assert "out of memory" in r["events"]["message"]


def test_empty_labels_csv_repaired(tmp_path, monkeypatch):
    """panns_inference's own wget leaves an EMPTY csv when offline; we replace it."""
    from acoustic_agent import ensure_panns_labels
    target = tmp_path / "class_labels_indices.csv"
    target.write_text("")
    monkeypatch.setattr(C, "PANNS_LABELS_CSV", str(target))
    st = ensure_panns_labels()
    assert st["status"] == "ok" and st["data"]["action"] == "copied bundled CSV"
    assert sum(1 for _ in open(target)) == 528


@pytest.mark.parametrize("method", ["sed", "both"])
def test_sed_method_mechanics_real_architecture(labels, audio_dir, method):
    """Frame-wise Cnn14_DecisionLevelMax graph (random weights): runs, reports 0.32 s resolution."""
    import torch
    from panns_inference.models import Cnn14, Cnn14_DecisionLevelMax
    torch.manual_seed(0)
    kw = dict(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000,
              classes_num=len(labels))
    sed, tag = Cnn14_DecisionLevelMax(**kw).eval(), Cnn14(**kw).eval()

    def run_sed(x):
        with torch.no_grad():
            return sed(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), None)["framewise_output"].numpy()

    def run_tag(b, starts_s=None):
        with torch.no_grad():
            return tag(torch.from_numpy(b), None)["clipwise_output"].numpy()
    ag = AcousticAgent(verbose=False, method=method, sed_model=run_sed, tagging_model=run_tag, labels=labels)
    d = ag.analyze(P(audio_dir, "C_speech_glass.wav"))["events"]
    assert d["status"] == "ok"
    assert "sed" in d["data"]["methods_run"]
    for e in d["data"]["detected_events"]:
        assert 0 <= e["start_time"] <= e["end_time"] <= 17.33
        if e["method"] == "sed":
            assert e["time_resolution_s"] == 0.32
