"""Check the fine-tuned PANNs detector inside v4 on real clips (CPU, as live) and time it.

    check_hazard_ft.bat        -> logs\\hazard_ft_check.md
Scores D:\\AECI_Pipeline2\\test_clips and test_sweep with voice_addon.hazard_ft exactly as the bridge does.
"""
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.environ.get("AECI_OLD_DIR", r"D:\aeci_distress_vram\aeci_fixed_merged")
P2 = os.environ.get("AECI_P2_DIR", r"D:\AECI_Pipeline2")
sys.path.insert(0, HERE)
if os.path.isdir(OLD):
    sys.path.insert(0, OLD)

from voice_addon.hazard_ft import HazardFT, load_32k  # noqa: E402
from voice_addon.scorer import load_settings  # noqa: E402


def main():
    cfg = load_settings()
    h = cfg.get("hazard_ft") or {}
    print("model:", h.get("model"), "enabled:", h.get("enabled"))
    det = HazardFT(h.get("model"), device=h.get("device", "cpu"))
    t0 = time.time()
    det.load()
    print(f"loaded in {time.time() - t0:.1f}s; thresholds {det.thresholds}")
    rows = []
    for folder, manifest in (("test_clips", "test_clips.csv"), ("test_sweep", "test_sweep.csv")):
        mp = os.path.join(P2, folder, manifest)
        if not os.path.exists(mp):
            continue
        with open(mp, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                path = os.path.join(P2, r["path"]) if not os.path.isabs(r["path"]) else r["path"]
                wav = load_32k(path)
                t = time.time()
                res = det.predict(wav)
                dt = time.time() - t
                d = res.get("data") or {}
                rows.append((folder, os.path.basename(path), round(len(wav) / 32000, 1), round(dt, 2), d.get("scores", {}),
                             d.get("detected", []), res.get("status"), res.get("message", "")))
                print(f"{os.path.basename(path):45s} {len(wav) / 32000:5.1f}s audio  {dt:5.2f}s  detected {d.get('detected')}")
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    out = os.path.join(HERE, "logs", "hazard_ft_check.md")
    cls = det.classes
    with open(out, "w", encoding="utf-8") as f:
        f.write("# Fine-tuned PANNs check (v4 bridge code, CPU)\n\n")
        f.write(f"Thresholds: {det.thresholds}\n\n| Set | File | Audio s | Time s | " + " | ".join(cls) +
                " | Detected |\n|---|---|---|---|" + "---|" * len(cls) + "---|\n")
        for folder, name, dur, dt, sc, dd, st, msg in rows:
            f.write(f"| {folder} | {name} | {dur} | {dt} | " + " | ".join(f"{sc.get(c, 0):.2f}" for c in cls) +
                    f" | {', '.join(dd) or ('-' if st == 'ok' else st + ': ' + msg)} |\n")
        if rows:
            per_s = sum(r[3] for r in rows) / max(1e-9, sum(r[2] for r in rows))
            f.write(f"\nCPU time per second of audio: {per_s:.2f} s\n")
    print("written:", out)


if __name__ == "__main__":
    main()
