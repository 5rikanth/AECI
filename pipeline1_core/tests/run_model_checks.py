#!/usr/bin/env python3
"""
tests/run_model_checks.py -- checks that need the REAL models.

These could not be run in the build sandbox (HuggingFace and Zenodo were
blocked there). Run them on the project machine and keep the report:

    python tests/run_model_checks.py              # everything available
    python tests/run_model_checks.py --only panns
    python tests/run_model_checks.py --only asr --asr-file my_call.wav
    python tests/run_model_checks.py --only llm
    python tests/run_model_checks.py --only e2e

Writes tests/model_check_report.json. Each section reports ok / unavailable /
error with the reason; nothing is skipped silently.
"""

import argparse
import json
import os
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
AUDIO = os.path.join(ROOT, "tests", "audio")

import aeci_config as C  # noqa: E402


def section(name):
    print("\n" + "=" * 72 + f"\n{name}\n" + "=" * 72, flush=True)


def check_panns():
    from acoustic_agent import AcousticAgent, checkpoint_status
    st = checkpoint_status(C.PANNS_TAGGING_CKPT)
    if st["status"] != "ok":
        print(st["message"])
        return st
    man = json.load(open(os.path.join(AUDIO, "manifest.json")))
    ag = AcousticAgent(verbose=False, method="windowed")
    rows = []
    for m in man:
        if not m["file"][0] in "ABCDEFG":
            continue
        t0 = time.time()
        r = ag.analyze(os.path.join(AUDIO, m["file"]))
        ev = r["events"]
        if ev["status"] != "ok":
            rows.append({"file": m["file"], "status": ev["status"], "message": ev.get("message")})
            continue
        d = ev["data"]
        found = sorted({g["group"] for g in d["event_groups"]})
        exp = m.get("expected_groups", [])
        rows.append({"file": m["file"], "expected": exp, "found": found,
                     "hit": all(e in found for e in exp),
                     "unexpected": [g for g in found if g not in exp],
                     "groups": [{k: g[k] for k in ("group", "label", "score", "start_time", "end_time")}
                                for g in d["event_groups"]],
                     "clip_level": d.get("clip_level_scores"), "best_window": d.get("top_window_scores"),
                     "seconds": round(time.time() - t0, 1)})
        print(f'{m["file"]:36s} expected={exp} found={found}  ({rows[-1]["seconds"]}s)')
        for g in d["event_groups"]:
            print(f'    {g["label"]:32s} p={g["score"]:.2f}  {g["start_time"]:.1f}-{g["end_time"]:.1f}s')
    hits = [r for r in rows if "hit" in r and r["expected"]]
    print(f"\nExpected events found in {sum(r['hit'] for r in hits)}/{len(hits)} mixtures.")
    return {"status": "ok", "data": rows}


def check_asr(files):
    from asr_agent import ASRAgent
    a = ASRAgent(token_confidence=True)
    st = a.load()
    if st["status"] != "ok":
        print(st.get("message"))
        return st
    out = []
    for f in files:
        r = a.transcribe(wav_path=f)
        d = r.get("data") or {}
        tc = d.get("token_confidence") or {}
        print(f"{os.path.basename(f)}: [{r['status']}] {d.get('text')!r}  lang={d.get('language')}  api={d.get('api')}")
        print(f"    token confidence: {tc.get('status')} {tc.get('data') or tc.get('message')}")
        out.append({"file": f, "result": r})

    # ---- speech-signal gate on the REAL ASR: silence must not become text; quiet audio must still be attempted ----
    from aeci_pipeline import AECIPipeline, classify_asr_stage
    from audio_io import AudioStore
    pipe = AECIPipeline(asr_agent=a, enable_llm=False, enable_acoustic=False, verbose=False, sequential_vram=False)
    probes = [("S_silence.wav", "no_speech_signal"),          # digital silence: must be gated, model never called
              ("V_whisper.wav", None),                         # speech at -50 dBFS RMS: must be attempted
              ("S_silence_glass_32k.wav", None)]               # glass in silence has signal: attempted, VAD cross-check applies
    gate_ok = True
    print("\n-- speech-signal gate (real ASR) --")
    for name, must_be in probes:
        path = os.path.join(AUDIO, name)
        stage = pipe._asr_stage(path, AudioStore(path))
        state = classify_asr_stage(stage)
        text = (stage.get("data") or {}).get("text")
        verdict = "n/a" if must_be is None else ("PASS" if state == must_be else "FAIL")
        if must_be is None and state == "no_speech_signal":
            verdict = "FAIL"                                    # quiet / non-silent audio must never be gated
        gate_ok &= verdict != "FAIL"
        print(f"{name}: gated outcome = {state}  text={text!r}  [{verdict}]")
        if state != "no_speech_signal":
            continue
        try:                                                    # what the bare model would say if it WERE called (reported only)
            raw = a.transcribe(wav_path=path)
            print(f"    for information, the bare ASR on this file returns: [{raw['status']}] {(raw.get('data') or {}).get('text')!r}")
        except Exception as e:  # noqa: BLE001
            print(f"    for information, the bare ASR on this file raises: {type(e).__name__}: {e}")
    if not gate_ok:
        return {"status": "error", "message": "speech-signal gate check failed (see output above)", "data": out}
    return {"status": "ok", "data": out}


def check_llm():
    from emergency_processor import EmergencyExtractor, TEST_TRANSCRIPTS
    from service_agent import ServiceAgent
    from conversation_agent import ConversationAgent
    ext = EmergencyExtractor(C.BASE_LLM)
    svc = ServiceAgent(ext)
    conv = ConversationAgent(ext)
    out = []
    probes = TEST_TRANSCRIPTS[:5] + [
        "Hello, haan, main ek large pizza order karna chahti hoon... nahi main baat nahi kar sakti, woh yahan hai",
        "D: 112, what is your emergency?\nC: haan\nD: Are you able to talk freely?\nC: nahi",
    ]
    for t in probes:
        t0 = time.time()
        e = ext.extract(t)
        s = svc.recommend(t, e)
        c = conv.analyze(t)
        print(f"\n{t}\n  extraction: {json.dumps(e, ensure_ascii=False)}\n  service: {s.get('recommended_service')} "
              f"(adapter_used={s.get('adapter_used')})\n  cues: "
              f"{[x['cue'] for x in c['data']['conversation_cues'] + c['data']['implicit_cues']]}  "
              f"llm={c['data']['llm']['status']}  ({time.time()-t0:.1f}s)")
        out.append({"transcript": t, "extraction": e, "service": s, "cues": c})
    return {"status": "ok", "data": out, "adapter_used": svc.adapter_used}


def check_e2e():
    import audio_io
    from aeci_pipeline import AECIPipeline
    import risk_scoring
    p = AECIPipeline()
    p.load_all()
    out = []
    for f in ("A_speech_only.wav", "G_speech_siren_glass_alarm.wav", "V_whisper.wav"):
        prep = audio_io.prepare_master_from_file(os.path.join(AUDIO, f))
        r = p.run_audio(prep["data"]["master_path"], audio_info=prep["data"])
        print(f"\n--- {f}  transcript: {r['final']['transcription']!r}")
        print(risk_scoring.format_table(r["risk"]))
        print("errors:", r["errors"])
        out.append({"file": f, "saved_to": r.get("saved_to"), "score": r["risk"]["composite"]["score"],
                    "coverage": r["risk"]["composite"]["evidence_coverage"], "errors": r["errors"]})
    return {"status": "ok", "data": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["panns", "asr", "llm", "e2e"])
    ap.add_argument("--asr-file", nargs="*")
    a = ap.parse_args()
    report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import torch
        report["torch"] = torch.__version__
        report["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            report["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        report["torch"] = None
    speech = a.asr_file or [os.path.join(AUDIO, "sources", f"speech_{x}.wav") for x in ("english", "hindi", "hinglish")]
    checks = {"panns": check_panns, "asr": lambda: check_asr(speech), "llm": check_llm, "e2e": check_e2e}
    for name, fn in checks.items():
        if a.only and a.only != name:
            continue
        section(name.upper())
        try:
            report[name] = fn()
        except Exception as e:  # noqa: BLE001 -- recorded in the report
            traceback.print_exc()
            report[name] = {"status": "error", "error_type": type(e).__name__, "message": str(e)}
    out = os.path.join(ROOT, "tests", "model_check_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nReport written to {out}")
    for k in checks:
        if k in report:
            print(f"  {k:6s} {report[k].get('status')}")


if __name__ == "__main__":
    main()
