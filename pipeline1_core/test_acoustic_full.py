#!/usr/bin/env python3
"""
test_acoustic_full.py

Records ONE clip (now captured at CAPTURE_SR=32000, not 16000 -- see
aeci_config.py's comment on why that was the PANNs bug) and runs the
FULL acoustic side -- VAD, volume/whisper (both dBFS and pitch-based),
speech-change, PANNs events, and SER -- together on it. This is the
"full pipeline" companion to acoustic_agent.py's own standalone test
(VAD+volume+whisper+events only) and ser_agent.py's own standalone test
(SER only) -- run those individually first if something here looks
wrong, to isolate which specific piece is misbehaving.

Usage:
    python test_acoustic_full.py                  # record 6s via mic
    python test_acoustic_full.py --duration 8
    python test_acoustic_full.py --file some.wav   # use an existing file instead of recording
    python test_acoustic_full.py --no-ser          # skip SER (slower, separate model download)
"""

import argparse
import json

import aeci_config as C
import audio_io
from acoustic_agent import AcousticAgent
from ser_agent import SERAgent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--duration", type=float, default=6.0)
    p.add_argument("--backend", default="sounddevice", choices=["sounddevice", "parec"])
    p.add_argument("--device", default=None)
    p.add_argument("--file", default=None, help="Use an existing audio file instead of recording")
    p.add_argument("--no-ser", action="store_true")
    p.add_argument("--panns-method", default=None, choices=["windowed", "sed", "both"])
    args = p.parse_args()

    if args.file:
        prep = audio_io.prepare_master_from_file(args.file)
    else:
        print(f"Recording {args.duration}s at {C.CAPTURE_SR}Hz (was 16000Hz before the fix -- "
              f"this is what makes glass/gunshot detectable at all)...")
        prep = audio_io.record_audio(device_index=args.device, duration=args.duration, backend=args.backend)

    if prep["status"] != "ok":
        print("RECORDING/LOAD FAILED:")
        print(json.dumps(prep, indent=2, default=str))
        return

    info = prep["data"]
    print(f"\noriginal: {info['original_path']} @ {info['original_samplerate']}Hz")
    print(f"master (16kHz, for ASR/VAD): {info['master_path']}")

    store = audio_io.AudioStore(info["original_path"])
    print(f"AudioStore native rate: {store.native_sr}Hz "
          f"({'OK — real high-frequency content available for PANNs' if store.native_sr >= C.PANNS_SR else 'WARNING — still below PANNs_SR, fix did not take effect'})")

    agent = AcousticAgent(method=args.panns_method)
    result = agent.analyze(store=store)
    print("\n" + "=" * 70)
    print("ACOUSTIC (VAD / volume / whisper / speech-change / PANNs)")
    print("=" * 70)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))

    if not args.no_ser:
        spans = []
        if result["silence"]["status"] == "ok":
            spans = [(s["start_time"], s["end_time"]) for s in result["silence"]["data"]["speech_segments"]]
        print("\n" + "=" * 70)
        print("SER (experimental -- see ser_agent.py's module docstring)")
        print("=" * 70)
        ser = SERAgent()
        ser_result = ser.analyze(store.get(C.MASTER_SR), sr=C.MASTER_SR, speech_spans=spans)
        print(json.dumps(ser_result, indent=2, ensure_ascii=False, default=str))

    # Quick human-readable summary, since the JSON above is long
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    v = result.get("volume", {}).get("data") or {}
    w = result.get("whisper_pitch", {}).get("data") or {}
    print(f"  Whisper (dBFS-based):  {v.get('possible_whisper')}")
    print(f"  Whisper (pitch-based): {w.get('pitch_based_whisper')} "
          f"(voiced_fraction={w.get('voiced_fraction')})")
    print(f"  Whisper (combined):    {result.get('possible_whisper_combined')}")
    events = result.get("events", {}).get("data") or {}
    detected = events.get("detected_events") or []
    print(f"  PANNs events detected: {len(detected)}")
    for e in detected[:8]:
        print(f"    - {e['label']} ({e['group']}, {e['category']}) score={e['score']} "
              f"at {e['start_time']}-{e['end_time']}s")
    print(f"  has_distress_sound: {events.get('has_distress_sound')}")
    print(f"  has_hazard_sound:   {events.get('has_hazard_sound')}")


if __name__ == "__main__":
    main()
