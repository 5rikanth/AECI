#!/usr/bin/env python3
"""
Pipeline 2 live call (console). Voice-only distress detection + conversational location.

    python -m p2.live                 # live call with the microphone (press Enter to start / stop speaking)
    python -m p2.live --file x.wav    # analyse one recording (no conversation)
    python -m p2.live --list-devices

Flow of a live call:
    1. "Emergency services, what is happening?"  -> caller speaks -> voice models -> decision
    2. location question (ASR loaded only now, unloaded straight after); the answers are also voice-analysed
    3. call-level decision (the most severe turn) + location -> saved to work/sessions/<time>.json
"""
import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from p2 import fusion                                                      # noqa: E402
from p2.config import add_aeci_to_path, load_config                         # noqa: E402
from p2.location import LocationStep, make_asr_factory                     # noqa: E402
from p2.runlog import Tee, gpu_line                                         # noqa: E402
from p2.voice_analyser import VoiceAnalyser, default_session_dir, summary_card  # noqa: E402


def make_speaker(log, use_tts=True):
    engine = None
    if use_tts:
        try:
            import pyttsx3
            engine = pyttsx3.init()
        except Exception:  # noqa: BLE001  (TTS is optional; the text is always printed)
            engine = None

    def speak(text):
        log(f"AGENT: {text}")
        if engine is not None:
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:  # noqa: BLE001
                pass
    return speak


def make_listener(cfg, session_dir, log, device=None):
    add_aeci_to_path(cfg)
    import audio_io

    def listen(tag):
        input(f"  [{tag}] press Enter, then speak ...")
        rec = audio_io.make_recorder("sounddevice", device)
        st = rec.start()
        if st["status"] != "ok":
            log(f"  microphone error: {st.get('message')}")
            return None
        input("  ... recording. Press Enter when finished.")
        res = rec.stop()
        if res["status"] != "ok":
            log(f"  recording error: {res.get('message')}")
            return None
        d = res["data"]
        prep = audio_io.prepare_master_from_array(d["audio"], d["samplerate"], out_dir=session_dir, source=f"mic:{tag}")
        if prep["status"] != "ok":
            log(f"  recording not usable: {prep.get('message')}")
            return None
        return prep["data"]["original_path"]           # native-rate original: PANNs needs the full bandwidth
    return listen


def run_file(cfg, path, log):
    va = VoiceAnalyser(cfg, log=log).load()
    res = va.analyze_file(path)
    log(summary_card(res))
    va.unload()
    return res


def run_call(cfg, log, device=None, use_tts=True):
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    sdir = os.path.join(default_session_dir(cfg), stamp)
    os.makedirs(sdir, exist_ok=True)
    speak, listen = make_speaker(log, use_tts), make_listener(cfg, sdir, log, device)
    log(gpu_line())
    va = VoiceAnalyser(cfg, log=log).load()
    log(gpu_line())
    session = {"session": stamp, "pipeline": "AECI Pipeline 2 (voice-only)", "turns": []}

    speak("Emergency services. What is happening?")
    p = listen("caller")
    if p:
        r = va.analyze_file(p)
        log(summary_card(r))
        session["turns"].append({"step": "opening", "audio": p, "result": r["result"], "cues": r["cues"],
                                 "stress": r.get("stress"), "emotion": (r.get("emotion") or {}).get("data"),
                                 "timings": r["timings"]})

    loc = LocationStep(make_asr_factory(cfg), speak, listen,
                       max_attempts=cfg["location"].get("max_attempts", 2), log=log).run()
    log(f"  location: {loc['location']!r} confirmed={loc['confirmed']}  ASR unloaded={loc['asr'].get('unloaded')}"
        f"  VRAM used before/loaded/after: {loc['asr'].get('vram_used_gb_before')}/"
        f"{loc['asr'].get('vram_used_gb_loaded')}/{loc['asr'].get('vram_used_gb_after')} GB")
    session["location"] = loc
    for ap in loc["audio"]:
        r = va.analyze_file(ap)                         # the location answers are voice evidence too
        session["turns"].append({"step": "location_answer", "audio": ap, "result": r["result"], "cues": r["cues"]})

    final = fusion.aggregate_turns([t["result"] for t in session["turns"]])
    session["final"] = final
    log("=" * 70)
    if final:
        log(f"  CALL DECISION: {final['decision']}  (voice score {final['voice_score']}, turns {final['per_turn_scores']})")
        log(f"  {final['action']}")
        log("  Because: " + "; ".join(final["reasons"]))
    log(f"  Location: {loc['location'] or 'UNKNOWN'} ({'confirmed' if loc['confirmed'] else 'unconfirmed'})")
    if final and final["decision"] == fusion.ESCALATE:
        speak("Help is being sent to your location now. Stay on the line." if loc["confirmed"]
              else "We are escalating your call to a dispatcher now. Please tell them exactly where you are. Stay on the line.")
    else:
        speak("Thank you. Please stay on the line.")
    va.unload()
    out = os.path.join(sdir, "session.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(session, f, indent=2, ensure_ascii=False, default=str)
    log(f"  saved -> {out}")
    return session


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file")
    ap.add_argument("--device", type=int, default=None, help="microphone index (see --list-devices)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    from p2.config import resolve
    log = Tee(os.path.join(resolve(cfg["logs_dir"]), "live_latest.log"))
    if a.list_devices:
        add_aeci_to_path(cfg)
        import audio_io
        print(json.dumps(audio_io.list_audio_devices(), indent=2, default=str))
        return
    if a.file:
        run_file(cfg, a.file, log)
    else:
        run_call(cfg, log, a.device, not a.no_tts)


if __name__ == "__main__":
    main()
