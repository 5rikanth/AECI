#!/usr/bin/env python3
"""
REAL-MODEL end-to-end check of the caller -> dispatcher -> caller workflow.  NOT part of pytest.

    conda activate indicconformer
    python tests\\run_workflow_real_check.py --turn1 D:\\path\\caller_first.wav --turn2 D:\\path\\caller_answer.wav
    (optional) --question "क्या आप सुरक्षित हैं?"   (default: the first suggested wording, else a neutral custom question)
    (optional) --no-acoustic   --ser

Runs the REAL Qwen3 ASR, Qwen2.5 extractor, V2 service adapter and (unless --no-acoustic) PANNs through the same
IncidentSession that gui_app.py uses. Prints what each turn produced and PASS/FAIL for the workflow expectations.
The pytest suite cannot do this: it scripts every model answer. Exit code 1 if any expectation fails.
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turn1", required=True); ap.add_argument("--turn2", required=True)
    ap.add_argument("--question"); ap.add_argument("--no-acoustic", action="store_true"); ap.add_argument("--ser", action="store_true")
    a = ap.parse_args()
    import audio_io
    from aeci_pipeline import AECIPipeline
    from incident_session import IncidentSession

    checks = []
    def chk(desc, ok):
        checks.append(ok); print(("  PASS  " if ok else "  FAIL  ") + desc)

    pipe = AECIPipeline(enable_acoustic=not a.no_acoustic)
    pipe.load_all()
    print("component status:", {k: v.get("status") for k, v in pipe.load_status.items()})
    ser = None
    if a.ser:
        from ser_qnace_agent import QnAceSERAgent
        ser = QnAceSERAgent()
    sess = IncidentSession(pipe, ser_agent=ser, save=False)
    say = lambda m: print("   ...", m)

    def turn_audio(path):
        r = audio_io.prepare_master_from_file(path)
        assert r["status"] == "ok", r
        return r["data"]

    print("\n=== TURN 1: caller audio ===")
    out1 = sess.add_caller_audio(turn_audio(a.turn1), os.path.basename(a.turn1), progress=say)
    r1 = sess.result; f1 = r1["final"]
    print("ASR transcript :", r1["stages"]["asr"].get("data", {}).get("text"))
    print("emergency      :", f1["emergency_type"], f1["severity"], "| location:", f1.get("location"))
    print("people/injuries:", f1.get("people_involved"), "|", f1.get("injuries"))
    print("services       :", f1.get("recommended_services"), "| adapter label:", f1.get("adapter_label"))
    print("CRCS           :", r1["risk"]["composite"]["score"], "coverage", r1["risk"]["composite"]["evidence_coverage"])
    print("implicit/follow:", f1["implicit_help"].get("level"), "/", f1["followup"]["level"])
    chk("turn 1: ASR produced a transcript", bool(f1["transcription"].strip()))
    chk("turn 1: extraction ran", r1["stages"]["extraction"]["status"] == "ok")
    chk("turn 1: service recommendation ran", r1["stages"]["service"]["status"] == "ok")
    chk("turn 1: CRCS computed", r1["risk"]["composite"]["score"] is not None)
    chk("turn 1: V2 adapter loaded", bool(getattr(pipe._service, "adapter_used", False)))

    print("\n=== DISPATCHER marks a question as asked (nothing is spoken or sent) ===")
    opts = f1["followup"].get("options") or []
    q = a.question or (opts[0]["text"] if opts else "Is it all right to keep talking right now? A yes or a no is enough.")
    print("question:", q)
    calls = dict(sess.model_calls)
    sess.add_dispatcher_turn(q, "custom" if a.question else "suggested")
    chk("recording the question ran no model", sess.model_calls == calls)

    print("\n=== TURN 2: caller's response ===")
    out2 = sess.add_caller_audio(turn_audio(a.turn2), os.path.basename(a.turn2), progress=say)
    r2 = sess.result; f2 = r2["final"]
    print("transcript     :\n" + f2["transcription"])
    print("people/injuries:", f2.get("people_involved"), "|", f2.get("injuries"))
    print("services       :", f2.get("recommended_services"))
    print("CRCS           :", r2["risk"]["composite"]["score"], "| implicit:", f2["implicit_help"].get("level"), "| follow-up:", f2["followup"]["level"])
    print("carried over   :", f2.get("_merge_notes"))
    chk("same incident id", r2["call_id"] == r1["call_id"])
    chk("3 turns in order caller/dispatcher/caller", [t["speaker"] for t in sess.turns] == ["caller", "dispatcher", "caller"] or
        [t["speaker"] for t in sess.turns] == ["caller", "dispatcher"])   # 2nd form = ASR returned nothing for turn 2
    chk("turn 2: ASR transcribed the new response", bool(sess.meta[-1]["text"].strip()))
    chk("ASR ran once per clip (2), not re-run over old audio", sess.model_calls["asr"] == 2)
    chk("earlier location kept", (not f1.get("location")) or bool(f2.get("location")))
    chk("earlier services kept", set(f1.get("recommended_services") or []) <= set(f2.get("recommended_services") or []))
    chk("history of both turns kept in the result", len(r2["turns"]) == len(sess.meta))

    print("\n=== NEW CALL ===")
    sess2 = IncidentSession(pipe, save=False)
    chk("new call starts with no conversation state", sess2.turns == [] and sess2.id != sess.id and sess2.assessment is None)
    print(f"\n{'ALL CHECKS PASSED' if all(checks) else str(checks.count(False)) + ' CHECK(S) FAILED'} (real models, {len(checks)} checks)")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
