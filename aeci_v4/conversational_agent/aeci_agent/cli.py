"""Command-line entry points.

    python -m aeci_agent.cli devices                      list microphones
    python -m aeci_agent.cli analyze <audio file>         acoustic events only (no ASR)
    python -m aeci_agent.cli live [--no-tts] [--device N] live conversation with microphone + speakers
    python -m aeci_agent.cli file <audio file> [--realtime] [--tts]   run the full engine on a recording
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time


def _print_events(evs):
    for e in evs:
        print(f"  {e['t_start']:6.1f}-{e['t_end']:6.1f}s  {e['group']:18s} {e['confidence']:.2f} ({e['strength']}) "
              f"[{e['detector']}]  {'; '.join(e['evidence'][:2])}")
        for u in e["uncertainty"][:2]:
            print(f"{'':30s}uncertain: {u}")


def cmd_devices(_):
    from .audio.capture import list_input_devices
    for d in list_input_devices():
        print(f"{d['index']:3d}  {d['name']}  [{d['hostapi']}, {d['default_samplerate']:.0f} Hz]")


def cmd_analyze(a):
    from .acoustic.aggregator import AcousticAnalyzer
    from .config import load_settings
    r = AcousticAnalyzer(load_settings().acoustic).analyze_file(a.path)
    d = r.to_dict()
    print(f"{a.path}: {d['duration_s']}s, model available: {d['model_available']}")
    _print_events(d["events"])
    for x in d["rejected"]:
        print(f"  rejected {x['group']} at {x['t_start']}s: {x['reason']}")
    print("  top labels:", ", ".join(f"{l} {s:.2f}" for l, s in d["top_labels"][:6]))
    if a.json:
        print(json.dumps(d, indent=1))


def _run(eng, show_log=True):
    seen = 0
    try:
        while eng.status in ("running", "loading"):
            time.sleep(0.3)
            log = list(eng.log)
            if show_log:
                for item in log[seen:]:
                    tag = {"agent": "AGENT ", "caller": "CALLER", "acoustic": "SOUND ", "error": "ERROR ",
                           "info": "info  ", "asr": "asr   "}.get(item["kind"], item["kind"])
                    print(f"[{time.strftime('%H:%M:%S', time.localtime(item['t']))}] {tag}: {item['text']}")
            seen = len(log)
    except KeyboardInterrupt:
        print("\nstopping...")
    eng.stop(save=True)
    print("\nINCIDENT SUMMARY")
    print(json.dumps(eng.manager.summary(), indent=1, ensure_ascii=False, default=str))
    print(f"saved to {eng.saved_dir}")


def cmd_live(a):
    from .audio.capture import MicCapture
    from .config import load_settings
    from .engine.live_engine import LiveEngine
    s = load_settings({"asr": {"enabled": not a.no_asr}})
    src = MicCapture(s.audio["capture_sr"], a.device, s.audio["block_s"])
    eng = LiveEngine(s, source=src, speak=not a.no_tts)
    print("Loading models... (Ctrl+C to stop)")
    eng.start()
    _run(eng)


def cmd_file(a):
    from .config import load_settings
    from .engine.live_engine import file_engine
    s = load_settings({"asr": {"enabled": not a.no_asr}})
    eng = file_engine(a.path, s, speed=1.0 if a.realtime else 0.0, speak=a.tts)
    eng.start()
    _run(eng)


def main(argv=None):
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="aeci_agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices")
    p = sub.add_parser("analyze")
    p.add_argument("path")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("live")
    p.add_argument("--device", type=int, default=None)
    p.add_argument("--no-tts", action="store_true")
    p.add_argument("--no-asr", action="store_true")
    p = sub.add_parser("file")
    p.add_argument("path")
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--tts", action="store_true")
    p.add_argument("--no-asr", action="store_true")
    a = ap.parse_args(argv)
    {"devices": cmd_devices, "analyze": cmd_analyze, "live": cmd_live, "file": cmd_file}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
