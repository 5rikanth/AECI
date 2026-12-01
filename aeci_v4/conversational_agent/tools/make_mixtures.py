"""Build speech + real-event mixtures for acoustic tests (speech with background events at several SNRs).

Speech: project team recordings copied from the original AECI fixtures (tests/audio/original_fixtures/sources).
Events: real ESC-50 clips (CC BY-NC 3.0) and Wikimedia Commons clips (see data/test_clips/manifest.json).
Writes data/mixtures/<name>.wav (32 kHz) and data/mixtures/manifest.json with the expected cue groups and event
time windows. The event's level is set relative to the speech's active level (SNR in dB, event re speech).

    .venv\\Scripts\\python.exe tools\\make_mixtures.py
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from aeci_agent.audio.io import load_audio, save_wav  # noqa: E402

SR = 32000
ESC = os.path.join(ROOT, "data", "esc50_extract", "ESC-50-master")
OUT = os.path.join(ROOT, "data", "mixtures")
SPEECH = os.path.join(ROOT, "tests", "audio", "original_fixtures", "sources", "speech_english.wav")

# (name, source, expected groups); source "esc:<category>:<n>" or "clip:<file in data/test_clips>"
EVENTS = [
    ("siren", "esc:siren:0", ["siren"]),
    ("siren2", "esc:siren:3", ["siren"]),
    ("glass", "esc:glass_breaking:0", ["glass_breaking"]),
    ("glass2", "esc:glass_breaking:5", ["glass_breaking"]),
    ("alarm", "esc:clock_alarm:0", ["alarm", "smoke_fire_alarm"]),
    ("crying", "esc:crying_baby:0", ["crying"]),
    ("knock", "esc:door_wood_knock:0", ["impact", "repeated_impacts"]),
    ("gunshot", "clip:gunshot_9mm_commons.wav", ["gunshot"]),
    ("rain", "esc:rain:0", []),            # negative: noise only
    ("keyboard", "esc:keyboard_typing:0", []),
]
SNRS = [0, -6, -12]          # event level re speech level (dB); -12 = event much quieter than the voice


def esc_clip(cat, n):
    rows = [r for r in csv.DictReader(open(os.path.join(ESC, "meta", "esc50.csv"))) if r["category"] == cat]
    return load_audio(os.path.join(ESC, "audio", rows[n]["filename"]), SR)


def active_rms(y, frame=640):
    n = len(y) // frame
    e = np.sqrt((y[:n * frame].reshape(n, frame) ** 2).mean(axis=1))
    act = e[e > 0.1 * e.max()] if e.max() > 0 else e
    return float(np.sqrt(np.mean(act ** 2))) + 1e-9


def trim_event(y, max_s=5.0):
    """Keep the loudest part of the clip (ESC-50 clips are padded with silence)."""
    frame = 320
    n = len(y) // frame
    e = (y[:n * frame].reshape(n, frame) ** 2).mean(axis=1)
    on = np.where(e > 0.01 * e.max())[0]
    a, b = on[0] * frame, min(len(y), (on[-1] + 1) * frame)
    return y[a:b][: int(max_s * SR)]


def main():
    os.makedirs(OUT, exist_ok=True)
    speech = load_audio(SPEECH, SR)
    s_rms = active_rms(speech)
    manifest = {}
    for name, src, groups in EVENTS:
        kind, *rest = src.split(":")
        ev = esc_clip(rest[0], int(rest[1])) if kind == "esc" else load_audio(
            os.path.join(ROOT, "data", "test_clips", rest[0]), SR)
        ev = trim_event(ev)
        for snr in SNRS:
            t0 = 4.0
            mix = speech.copy()
            if len(mix) < int((t0 + len(ev) / SR + 1) * SR):
                mix = np.pad(mix, (0, int((t0 + len(ev) / SR + 1) * SR) - len(mix)))
            gain = s_rms * 10 ** (snr / 20) / active_rms(ev)
            a = int(t0 * SR)
            mix[a:a + len(ev)] += ev * gain
            peak = np.abs(mix).max()
            if peak > 0.99:
                mix *= 0.99 / peak
            fn = f"speech_{name}_snr{snr:+d}.wav"
            save_wav(os.path.join(OUT, fn), mix, SR)
            manifest[fn] = {"expected": groups, "event_window": [t0, round(t0 + len(ev) / SR, 2)], "snr_db": snr,
                            "event_source": src, "speech_source": "speech_english.wav (team recording, 16 kHz)"}
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"{len(manifest)} mixtures in {OUT}")


if __name__ == "__main__":
    main()
