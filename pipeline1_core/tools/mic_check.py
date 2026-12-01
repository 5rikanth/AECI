#!/usr/bin/env python3
"""
tools/mic_check.py -- microphone diagnostics for AECI.

    python tools/mic_check.py --list                      # every capture device, both backends
    python tools/mic_check.py --test 3                    # open device 3, 1 s level check
    python tools/mic_check.py --test-all                  # level-check every sounddevice input
    python tools/mic_check.py --record 5 --device 3       # 5 s -> original + 16 kHz master WAV
    python tools/mic_check.py --record 5 --backend parec --device RDPSource
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import audio_io as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--test", type=int, metavar="INDEX")
    ap.add_argument("--test-all", action="store_true")
    ap.add_argument("--record", type=float, metavar="SECONDS")
    ap.add_argument("--device", default=None, help="sounddevice index, or PulseAudio source name for --backend parec")
    ap.add_argument("--backend", default="sounddevice", choices=["sounddevice", "parec"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.list or not (a.test is not None or a.test_all or a.record):
        res = A.list_audio_devices()["data"]
        sd = res["sounddevice"]
        print("== sounddevice / PortAudio ==")
        if sd["status"] != "ok":
            print(f"  [{sd['status']}] {sd.get('message')}")
        for d in (sd.get("data") or {}).get("devices", []):
            print(f"  [{d['index']:2d}] {d['name']:40s} {d['hostapi']:10s} in={d['max_input_channels']} "
                  f"{int(d['default_samplerate'])} Hz{'  <- default' if d['is_default'] else ''}")
        pa = res["pulse"]
        print("== PulseAudio sources (parec) ==")
        if pa["status"] != "ok":
            print(f"  [{pa['status']}] {pa.get('message')}")
        for s in (pa.get("data") or {}).get("sources", []):
            dflt = "  <- default" if s["name"] == pa["data"].get("default_source") else ""
            print(f"  {s['name']:45s} {s['spec']:25s} {s['state']}{' (monitor of an output)' if s['is_monitor'] else ''}{dflt}")
    if a.test is not None or a.test_all:
        idxs = [a.test] if a.test is not None else [d["index"] for d in
                                                    (A.list_audio_devices()["data"]["sounddevice"].get("data") or {}).get("devices", [])]
        for i in idxs:
            r = A.check_input_device(i, seconds=1.0)
            print(f"device {i}: " + (json.dumps(r["data"]) if r["status"] == "ok" else f"[{r['status']}] {r.get('message')} {r.get('hint', '')}"))
    if a.record:
        dev = a.device
        if a.backend == "sounddevice" and dev is not None:
            dev = int(dev)
        print(f"Recording {a.record}s from {a.backend}:{dev if dev is not None else 'default'} ... speak now")
        r = A.record_audio(device_index=dev, duration=a.record, backend=a.backend, out_dir=a.out)
        d = r.get("data") or {}
        print(f"[{r['status']}] {r.get('message', '')}")
        if d:
            print(json.dumps({k: d.get(k) for k in ("original_path", "master_path", "original_samplerate", "validation")},
                             indent=2))


if __name__ == "__main__":
    main()
