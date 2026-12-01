#!/usr/bin/env python3
"""
tools/make_test_audio.py

Builds the test-call corpus in tests/audio/ from
  * real caller speech  (tests/audio/sources/speech_*.wav -- the English,
    Hindi and Hinglish recordings from github.com/5rikanth/AECS/audio)
  * real environmental sounds from ESC-50 (K. J. Piczak, CC BY-NC 3.0)
    tests/audio/sources/esc50_*.wav
  * a few synthetic signals where no real clip was available (smoke-alarm
    beeps, digital silence, pink noise) -- marked "synthetic" in the manifest.

Every mixture records WHAT was inserted, WHERE, and at what level relative
to the speech, in tests/audio/manifest.json. The PANNs tests read that
manifest as ground truth; nothing in the scoring code reads it.

Run:  python tools/make_test_audio.py
"""

import glob
import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from audio_io import resample, to_mono, dbfs  # noqa: E402

SRC = os.path.join(ROOT, "tests", "audio", "sources")
OUT = os.path.join(ROOT, "tests", "audio")
SR = 16000
rng = np.random.default_rng(7)


def load(name):
    path = glob.glob(os.path.join(SRC, name))[0]
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return resample(to_mono(x), sr, SR)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)) + 1e-12)


def set_level(x, target_dbfs):
    return x * (10 ** (target_dbfs / 20) / rms(x))


def loudest(x, seconds):
    """Loudest `seconds` region of a clip (ESC-50 clips are padded with silence)."""
    n = int(seconds * SR)
    if len(x) <= n:
        return x
    e = np.convolve(x ** 2, np.ones(n), mode="valid")
    i = int(np.argmax(e))
    return x[i:i + n]


def pink(n):
    w = rng.standard_normal(n)
    f = np.fft.rfft(w)
    f /= np.sqrt(np.arange(1, len(f) + 1))
    return np.fft.irfft(f, n).astype(np.float32)


def beeps(seconds, freq=3100.0, on=0.25, off=0.25):
    t = np.arange(int(seconds * SR)) / SR
    tone = np.sin(2 * np.pi * freq * t)
    gate = ((t % (on + off)) < on).astype(np.float32)
    return (tone * gate).astype(np.float32)


def insert(base, clip, at_s):
    y = base.copy()
    i = int(at_s * SR)
    j = min(len(y), i + len(clip))
    y[i:j] += clip[: j - i]
    return y


def write(name, x, meta, manifest):
    peak = np.max(np.abs(x))
    if peak > 0.99:
        x = x * (0.99 / peak)
    sf.write(os.path.join(OUT, name), x, SR, subtype="PCM_16")
    meta = dict(meta, file=name, duration_s=round(len(x) / SR, 2))
    manifest.append(meta)
    print(f"  {name:38s} {meta['duration_s']:5.1f}s  {meta.get('description','')}")


def main():
    os.makedirs(OUT, exist_ok=True)
    en, hi, hing = load("speech_english.wav"), load("speech_hindi.wav"), load("speech_hinglish.wav")
    # one continuous ~17 s "call": English then Hinglish, caller at about -20 dBFS
    gap = np.zeros(int(0.4 * SR), np.float32)
    call = set_level(np.concatenate([en, gap, hing]), -20.0)
    speech_level = -20.0
    m = []

    write("A_speech_only.wav", call, {"case": "A", "description": "speech only (EN + Hinglish)",
                                      "expected_groups": [], "source": "real"}, m)

    siren = set_level(loudest(load("esc50_siren_1.wav"), 5.0), speech_level - 6)
    write("B_speech_siren.wav", insert(call, siren, 5.0),
          {"case": "B", "description": "speech + siren 6 dB under speech, 5-10 s",
           "expected_groups": ["siren"], "event_window": [5.0, 10.0], "source": "real (ESC-50 siren)"}, m)

    glass = set_level(loudest(load("esc50_glass_1.wav"), 1.0), speech_level - 3)
    write("C_speech_glass.wav", insert(call, glass, 9.0),
          {"case": "C", "description": "speech + glass breaking at 9 s",
           "expected_groups": ["glass/breaking"], "event_window": [9.0, 10.0], "source": "real (ESC-50 glass_breaking)"}, m)

    # Shouting proxy: a second, distant-then-raised voice (Hindi clip, +14 dB,
    # soft-saturated) laid under the caller. No real shouting clip in ESC-50,
    # so this is a PROXY and the test only reports it.
    shout = np.tanh(3.0 * set_level(loudest(hi, 3.0), -14.0)) * 0.6
    write("D_speech_shout_proxy.wav", insert(call, shout, 6.0),
          {"case": "D", "description": "speech + raised/saturated second voice (shouting PROXY)",
           "expected_groups": ["shout"], "event_window": [6.0, 9.0], "source": "proxy (processed real speech)",
           "proxy": True}, m)

    alarm = set_level(loudest(load("esc50_clock_alarm_1.wav"), 4.0), speech_level - 6)
    write("E1_speech_alarm_clock.wav", insert(call, alarm, 3.0),
          {"case": "E1", "description": "speech + alarm (ESC-50 clock_alarm) 3-7 s",
           "expected_groups": ["alarm"], "event_window": [3.0, 7.0], "source": "real (ESC-50 clock_alarm)"}, m)

    smoke = set_level(beeps(6.0), speech_level - 8)
    write("E2_speech_smoke_alarm_synth.wav", insert(call, smoke, 8.0),
          {"case": "E2", "description": "speech + synthetic 3.1 kHz smoke-alarm beeps 8-14 s",
           "expected_groups": ["alarm"], "event_window": [8.0, 14.0], "source": "synthetic"}, m)

    rain = load("esc50_rain_1.wav")
    rain = set_level(np.tile(rain, int(np.ceil(len(call) / len(rain))))[: len(call)], speech_level - 10)
    write("F_speech_rain_noise.wav", call + rain,
          {"case": "F", "description": "speech + continuous rain noise (10 dB SNR)",
           "expected_groups": [], "source": "real (ESC-50 rain)", "note": "no emergency event expected"}, m)

    # combination: the exact example from the brief
    combo = insert(insert(insert(call, siren, 2.0), glass, 9.0), alarm, 12.0)
    write("G_speech_siren_glass_alarm.wav", combo,
          {"case": "G", "description": "speech + siren (2-7 s) + glass (9 s) + alarm (12-16 s)",
           "expected_groups": ["siren", "glass/breaking", "alarm"], "source": "real (ESC-50)",
           "event_windows": {"siren": [2.0, 7.0], "glass/breaking": [9.0, 10.0], "alarm": [12.0, 16.0]}}, m)

    # acoustic-only cases (VAD / volume)
    write("V_whisper.wav", set_level(call, -50.0),
          {"case": "V", "description": "same speech at -50 dBFS (whisper-level)", "source": "real, attenuated"}, m)
    pause = np.zeros(int(4.0 * SR), np.float32)
    write("P_long_pause.wav", np.concatenate([set_level(en, -20), pause, set_level(hing, -20)]),
          {"case": "P", "description": "speech, 4 s silence, speech", "pause_window": [len(en) / SR, len(en) / SR + 4],
           "source": "real + digital silence"}, m)
    write("S_silence.wav", np.zeros(5 * SR, np.float32),
          {"case": "S", "description": "5 s digital silence (dead mic)", "source": "synthetic"}, m)
    write("N_pink_noise.wav", set_level(pink(5 * SR), -30.0),
          {"case": "N", "description": "5 s pink noise, no speech", "source": "synthetic"}, m)
    jump = np.concatenate([set_level(en, -32), set_level(hing, -12)])
    write("J_speech_level_jump.wav", jump,
          {"case": "J", "description": "speech at -32 dBFS then -12 dBFS (20 dB jump)", "source": "real, re-levelled",
           "jump_at_s": round(len(en) / SR, 2)}, m)

    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(m, f, indent=2)
    print(f"wrote {len(m)} files + manifest.json to {OUT}")


def main_native(sr=32000):
    """Native-rate (default 32 kHz = PANNs' rate) variants of the glass cases, written NEXT TO the 16 kHz fixtures.

    Why: the 16 kHz fixtures band-limit the 44.1 kHz ESC-50 clips to 8 kHz. Glass breaking is broadband (its energy runs
    to the top of PANNs' 14 kHz mel range), so the 16 kHz version has a ~50 dB hole there that no real recording has,
    while tonal events (sirens, alarms) are unaffected. These variants keep the same speech, timing and levels, but
    keep the high frequencies, so the model can be tested on material that matches the live 32 kHz capture path.
    Existing fixtures and manifest entries are NOT modified."""
    global SR
    SR = sr
    en, hi, hing = load("speech_english.wav"), load("speech_hindi.wav"), load("speech_hinglish.wav")
    gap = np.zeros(int(0.4 * SR), np.float32)
    call = set_level(np.concatenate([en, gap, hing]), -20.0)
    speech_level = -20.0
    siren = set_level(loudest(load("esc50_siren_1.wav"), 5.0), speech_level - 6)
    glass = set_level(loudest(load("esc50_glass_1.wav"), 1.0), speech_level - 3)
    alarm = set_level(loudest(load("esc50_clock_alarm_1.wav"), 4.0), speech_level - 6)
    m = []
    tag = f"{sr // 1000}k"
    write(f"C_speech_glass_{tag}.wav", insert(call, glass, 9.0),
          {"case": f"C{tag}", "description": f"speech + glass breaking at 9 s, native {sr} Hz",
           "expected_groups": ["glass/breaking"], "event_window": [9.0, 10.0], "source": "real (ESC-50 glass_breaking)",
           "sample_rate": sr, "variant_of": "C"}, m)
    write(f"G_speech_siren_glass_alarm_{tag}.wav", insert(insert(insert(call, siren, 2.0), glass, 9.0), alarm, 12.0),
          {"case": f"G{tag}", "description": f"speech + siren + glass + alarm, native {sr} Hz",
           "expected_groups": ["siren", "glass/breaking", "alarm"], "source": "real (ESC-50)", "sample_rate": sr,
           "variant_of": "G",
           "event_windows": {"siren": [2.0, 7.0], "glass/breaking": [9.0, 10.0], "alarm": [12.0, 16.0]}}, m)
    # digital silence with a glass-break in it: no speech anywhere. The ASR gate must not invent a transcript here,
    # and PANNs must still find the glass (acoustic analysis is independent of ASR).
    lead = np.zeros(int(2.0 * SR), np.float32)
    tail = np.zeros(int(3.0 * SR), np.float32)
    write(f"S_silence_glass_{tag}.wav", np.concatenate([lead, glass, tail]),
          {"case": f"SG{tag}", "description": f"6 s digital silence containing a glass break at 2-3 s, native {sr} Hz",
           "expected_groups": ["glass/breaking"], "event_window": [2.0, 3.0], "source": "real (ESC-50 glass_breaking) in digital silence",
           "sample_rate": sr, "speech": False}, m)
    path = os.path.join(OUT, "manifest.json")
    with open(path) as f:
        existing = [e for e in json.load(f) if e.get("case") not in {x["case"] for x in m}]
    with open(path, "w") as f:
        json.dump(existing + m, f, indent=2)
    print(f"added {len(m)} native-rate fixtures; manifest now has {len(existing) + len(m)} entries")


if __name__ == "__main__":
    if "--native-events" in sys.argv:
        main_native()
    else:
        main()
