"""measure_turn_latency.py - Phase 0: how long does each caller turn take in the OLDER pipeline, and how much GPU does it use?

Run in the older project's environment (indicconformer), with the same settings you use for the GUI:

    set AECI_OLD_DIR=D:\\aeci_distress_vram\\aeci_fixed_merged
    set AECI_SERVICE_LORA=D:\\Final_year_project\\claude_finetune\\service_recommender_v2_lora
    set AECI_ASR_DEVICE=cpu
    set AECI_IH_CLF=models\\implicit_clf_v5
    python measure_turn_latency.py                 (add --no-qgen to see the cost of the model-written-question step)

It sends a scripted break-in call, turn by turn, through the same code the bridge uses, prints seconds per turn,
the number of model passes, and the GPU memory peak (nvidia-smi sampled every 0.5 s), and writes a JSON report.
It uses the real language model: nothing here is simulated. Use --fake only to check the script itself.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aeci_bridge as B  # noqa: E402

SCRIPT = [
    ("Emergency assistance. I am listening. Tell me what is happening.", "Someone is trying to break into my house. I need help!"),
    ("Are you in immediate danger?", "Yes, I am hiding in the bedroom. He is at the front door."),
    ("What is the address or a landmark nearby?", "House number 28, first main road, Mandirgatta."),
    ("Is anyone hurt?", "No, nobody is hurt, there is only me and my mother here."),
]


def gpu_used():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        used, total = [int(x) for x in out.split(",")]
        return used, total
    except Exception:
        return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-dir", default=os.environ.get("AECI_OLD_DIR"))
    ap.add_argument("--no-qgen", action="store_true")
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--fake", action="store_true", help="language model OFF: checks the script only, timings are meaningless")
    ap.add_argument("--out", default=os.path.join(HERE, "latency_report.json"))
    a = ap.parse_args()
    if not a.old_dir:
        raise SystemExit("set AECI_OLD_DIR or pass --old-dir")

    peak = {"used": 0, "total": None, "samples": []}
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            u, t = gpu_used()
            if u is not None:
                peak["used"] = max(peak["used"], u)
                peak["total"] = t
                peak["samples"].append(u)
            time.sleep(0.5)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    base_used, _ = gpu_used()
    t0 = time.time()
    core = B.build_core(a.old_dir, llm=not a.fake, lora=not a.no_lora and not a.fake, warmup=not a.fake, no_qgen=a.no_qgen)
    load_s = round(time.time() - t0, 1)
    rows = []
    for i, (agent, caller) in enumerate(SCRIPT, 1):
        t = time.time()
        r = core.add_turn("measure", i, caller, [agent])
        dt = round(time.time() - t, 1)
        x = r["assessment"]
        rows.append({"turn": i, "seconds": dt, "type": x.get("emergency_type"), "severity": x.get("severity"),
                     "services": x.get("recommended_services"), "IES": (x.get("risk") or {}).get("score"),
                     "model_calls": x.get("model_calls"), "errors": x.get("errors")})
        print(f"turn {i}: {dt:6.1f}s  {x.get('emergency_type')}/{x.get('severity')}  services={x.get('recommended_services')}  "
              f"IES={(x.get('risk') or {}).get('score')}  next={[q['text'] for q in (x.get('next_questions') or {}).get('next', [])][:1]}", flush=True)
    core.finish("measure")
    stop.set()
    th.join(timeout=2)
    rep = {"fake": a.fake, "no_qgen": a.no_qgen, "model_load_s": load_s, "gpu_before_load_mib": base_used,
           "gpu_peak_mib": peak["used"], "gpu_total_mib": peak["total"], "turns": rows,
           "mean_turn_s": round(sum(r["seconds"] for r in rows) / len(rows), 1), "max_turn_s": max(r["seconds"] for r in rows)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, default=str)
    print(f"\nmodel load {load_s}s | mean turn {rep['mean_turn_s']}s | slowest {rep['max_turn_s']}s | "
          f"GPU peak {peak['used']} / {peak['total']} MiB\nreport: {a.out}")


if __name__ == "__main__":
    main()
