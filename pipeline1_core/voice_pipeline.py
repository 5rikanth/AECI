#!/usr/bin/env python3
"""
voice_pipeline.py -- terminal version of AECI (same pipeline as the GUI).

    python voice_pipeline.py --list-devices
    python voice_pipeline.py                         # default mic, R+ENTER to start/stop
    python voice_pipeline.py --device 3              # sounddevice input index 3
    python voice_pipeline.py --backend parec --device RDPSource    # WSLg PulseAudio source
    python voice_pipeline.py --file call.wav         # analyse a file and exit

Replaces the original hard-coded `parec --device=RDPSource` recorder with
audio_io (device enumeration, validation, 16 kHz master, original kept).
"""

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audio_io  # noqa: E402
import risk_scoring  # noqa: E402
from aeci_pipeline import AECIPipeline  # noqa: E402


def show(result):
    f = result["final"]
    print("\n" + "=" * 70 + "\nFINAL EMERGENCY RESULT\n" + "=" * 70)
    print(f"Transcript : {f.get('transcription')!r}")
    print(f"Type       : {f.get('emergency_type')}   severity: {f.get('severity')}   service: {f.get('recommended_service')}")
    for n in f.get("acoustic_notes", []):
        print(f"Acoustic   : {n}")
    for c in f.get("conversation_cues", []) + f.get("implicit_cues", []):
        print(f"Cue        : {c['cue']} ({c['strength']}) {c['evidence']}")
    print()
    print(risk_scoring.format_table(result["risk"]))
    print()
    for line in f.get("dispatcher_support", []):
        print(" >", line)
    if result.get("errors"):
        print("\nMissing / failed evidence:")
        for e in result["errors"]:
            print(f"  - {e['stage']} [{e['status']}] {(e.get('message') or '')[:200]}")
    if result.get("saved_to"):
        print(f"\nFull result JSON: {result['saved_to']}")


def main():
    ap = argparse.ArgumentParser(description="AECI terminal pipeline")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--backend", default="sounddevice", choices=["sounddevice", "parec"])
    ap.add_argument("--device", default=None, help="sounddevice index or PulseAudio source name")
    ap.add_argument("--file", default=None, help="analyse this audio file and exit")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--no-acoustic", action="store_true")
    ap.add_argument("--panns-method", default=None, choices=["windowed", "sed", "both"])
    ap.add_argument("--json", action="store_true", help="print the full result JSON too")
    a = ap.parse_args()

    if a.list_devices:
        os.execv(sys.executable, [sys.executable, os.path.join(os.path.dirname(__file__), "tools", "mic_check.py"), "--list"])

    pipe = AECIPipeline(enable_asr=not a.no_asr, enable_llm=not a.no_llm, enable_acoustic=not a.no_acoustic,
                        acoustic_method=a.panns_method)
    print("Loading models ...")
    for k, v in pipe.load_all().items():
        print(f"  {k:9s} {v['status']:12s} {v.get('message') or ''}")

    def run(prep):
        if prep["status"] != "ok":
            print(f"\nRECORDING/INPUT PROBLEM: {prep.get('message')}")
            if (prep.get("data") or {}).get("validation"):
                print(json.dumps(prep["data"]["validation"], indent=2))
            return
        res = pipe.run_audio(prep["data"]["master_path"], audio_info=prep["data"])
        show(res)
        if a.json:
            print(json.dumps({k: v for k, v in res.items() if k != "stages"}, indent=2, ensure_ascii=False, default=str))

    if a.file:
        run(audio_io.prepare_master_from_file(a.file))
        return

    device = a.device
    if a.backend == "sounddevice" and device is not None:
        device = int(device)
    print("\nR + ENTER: start recording · R + ENTER again: stop and analyse · Q + ENTER: quit")
    while True:
        try:
            cmd = input("\nCommand: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd == "q":
            break
        if cmd != "r":
            print("R + ENTER to record, Q + ENTER to quit.")
            continue
        rec = audio_io.make_recorder(a.backend, device)
        st = rec.start()
        if st["status"] != "ok":
            print(f"Could not open microphone: {st.get('message')}\n  hint: {st.get('hint', 'python tools/mic_check.py --list')}")
            continue
        print(f"RECORDING from {a.backend}:{device if device is not None else 'default'} -- speak Hindi / English / Hinglish."
              " Press R + ENTER to stop.")
        while input().strip().lower() != "r":
            pass
        res = rec.stop()
        if res["status"] != "ok":
            print(f"Recording failed: {res.get('message')}")
            continue
        d = res["data"]
        run(audio_io.prepare_master_from_array(d["audio"], d["samplerate"], source=f"{a.backend}:{device}",
                                               extra={"stream_warnings": d.get("stream_warnings")}))


if __name__ == "__main__":
    main()
