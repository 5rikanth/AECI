#!/usr/bin/env python3
"""
tools/diagnose_panns.py - why did PANNs (not) detect an event?  REAL MODEL: needs the Cnn14 checkpoint (GPU optional).

For a WAV it prints, for every analysis window near a time of interest:
  * the window span, the model's TOP classes in that window (the competing classes), the scores of the target labels,
    and whether each target crosses the configured onset / offset;
  * what the event code then does with them (detected events and groups);
  * the maximum score each target label reaches anywhere in the file, and the onset it would need to fire.
It can also compare several files, which is how a threshold is chosen without guessing:
  python tools/diagnose_panns.py tests/audio/C_speech_glass.wav tests/audio/C_speech_glass_32k.wav --at 9 --window 4
  python tools/diagnose_panns.py tests/audio/A_speech_only.wav tests/audio/F_speech_rain_noise.wav tests/audio/C_speech_glass_32k.wav --margin
--margin prints, for the glass labels, the highest score on the NEGATIVE files (give A/F first) vs the lowest event peak on
the POSITIVE files. A threshold is only defensible if it sits between them; if the ranges overlap, lowering the threshold
trades false alarms for hits and must not be done blindly.
--save out.npz stores the (windows x 527) score matrix for offline replay.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import aeci_config as C                       # noqa: E402
import acoustic_agent as A                    # noqa: E402
from audio_io import AudioStore               # noqa: E402

TARGETS = ["Glass", "Shatter", "Breaking", "Smash, crash", "Bang", "Thump, thud", "Explosion", "Gunshot, gunfire"]


def window_matrix(agent, path):
    store = AudioStore(path)
    wav32 = store.get(C.PANNS_SR)
    dur = len(wav32) / C.PANNS_SR
    spans = []
    try:                                   # speech spans only annotate events; a VAD failure must not stop the diagnosis
        s = agent.analyze_silence(store.get(C.MASTER_SR))
        spans = [(x["start_time"], x["end_time"]) for x in s.get("speech_segments", [])]
    except Exception as e:  # noqa: BLE001
        print("  (VAD unavailable, speech overlap not annotated:", type(e).__name__, ")")
    events, mat, times = agent._windowed(wav32, dur, spans)
    return store, dur, events, mat, times


def describe(path, agent, labels, at, span, top_k):
    store, dur, events, mat, times = window_matrix(agent, path)
    idx = {l: i for i, l in enumerate(labels)}
    print("=" * 100)
    print(f"{os.path.basename(path)}  native {store.native_sr} Hz (Nyquist {store.native_sr / 2:.0f} Hz)  "
          f"duration {dur:.2f}s  windows {len(times)} ({agent.window_s}s window / {agent.hop_s}s hop)  method=windowed")
    print("bandwidth:", A.input_bandwidth(store.native_sr))
    cfg = {t: C.EMERGENCY_LABELS.get(t, {}) for t in TARGETS if t in C.EMERGENCY_LABELS}
    print("onset/offset:", {t: (c.get("onset", C.EVENT_ONSET_DEFAULT), C.EVENT_OFFSET_DEFAULT) for t, c in cfg.items()})
    if at is not None:
        print(f"\nwindows overlapping {at - span / 2:.1f}-{at + span / 2:.1f} s:")
        for i, (a, b) in enumerate(times):
            if min(b, at + span / 2) - max(a, at - span / 2) <= 0:
                top = np.argsort(-mat[i])[:top_k]
                tg = "  ".join(f"{t.split(',')[0]}={mat[i, idx[t]]:.3f}" + ("*" if mat[i, idx[t]] >= cfg[t].get('onset', C.EVENT_ONSET_DEFAULT) else "")
                               for t in cfg if t in idx)
                print(f"  [{a:5.1f}-{b:5.1f}s] top: " + ", ".join(f"{labels[j]}={mat[i, j]:.2f}" for j in top))
                print(f"                  targets: {tg}   (* = at/above onset)")
    print("\nmax window score per target over the whole file (and onset needed to fire):")
    for t in cfg:
        if t in idx:
            m = float(mat[:, idx[t]].max())
            print(f"  {t:20s} max {m:.3f} at ~{np.mean(times[int(mat[:, idx[t]].argmax())]):5.1f}s   onset {cfg[t].get('onset', C.EVENT_ONSET_DEFAULT):.2f}   "
                  f"{'FIRES' if m >= cfg[t].get('onset', C.EVENT_ONSET_DEFAULT) else 'below onset'}")
    print("\nevent code output:")
    for g in A.group_events(events):
        print(f"  group {g['group']:18s} {g['label']:28s} p={g['score']:.2f}  {g['start_time']:.1f}-{g['end_time']:.1f}s")
    if not events:
        print("  (no events)")
    return mat, times, idx


def margin(results):
    print("=" * 100 + "\nSEPARATION (negatives first on the command line = files whose name starts with A_ or F_ or N_ or S_):")
    neg = [r for r in results if os.path.basename(r[0])[0] in "AFNS"]
    pos = [r for r in results if r not in neg]
    for t in ("Glass", "Shatter", "Breaking"):
        n = max((float(m[:, idx[t]].max()) for _, m, _, idx in neg), default=None)
        p = [float(m[:, idx[t]].max()) for _, m, _, idx in pos]
        print(f"  {t:10s} highest on negatives: {n if n is None else round(n, 3)} | peaks on glass files: {[round(x, 3) for x in p]}")
    print("  A threshold is justified only if the lowest positive peak is clearly above the highest negative peak.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--at", type=float, help="time of interest (s), e.g. 9")
    ap.add_argument("--window", type=float, default=4.0, help="width (s) of the region printed around --at")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--margin", action="store_true")
    ap.add_argument("--save", help="save the score matrix of the LAST file to .npz")
    a = ap.parse_args()
    agent = A.AcousticAgent(verbose=False, method="windowed")
    labels = agent._labels_list()
    results = []
    for p in a.wavs:
        mat, times, idx = describe(p, agent, labels, a.at, a.window, a.top)
        results.append((p, mat, times, idx))
    if a.margin:
        margin(results)
    if a.save:
        np.savez(a.save, mat=results[-1][1], times=np.array(results[-1][2]), labels=np.array(labels))
        print("saved", a.save)


if __name__ == "__main__":
    main()
