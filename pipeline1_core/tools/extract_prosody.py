#!/usr/bin/env python3
"""
tools/extract_prosody.py - measure speech prosody for every clip of a manifest (no PANNs, no GPU, no model).

    python tools\\extract_prosody.py --manifest eval_data\\manifest.csv --out eval_data\\prosody_ravdess.csv --source ravdess
    python tools\\extract_prosody.py --manifest eval_data\\manifest_cremad.csv --out eval_data\\prosody_cremad.csv

Only SPEECH clips are measured (ESC-50 environmental sounds are skipped unless --source esc50 is given).
Output columns: manifest columns + the prosody features + speech_s + status. Resumable: rows already in --out are kept.
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default=None, help="only clips of this source (e.g. ravdess, cremad, own)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    import aeci_config as C
    import prosody
    from acoustic_agent import AcousticAgent, AudioStore
    from evaluate_distress import read_csv, write_csv, MANIFEST_COLS

    rows = []
    for m in a.manifest:
        rows += read_csv(m)
    rows = [r for r in rows if (r["source"] == a.source if a.source else r["source"] != "esc50")]
    if a.limit:
        rows = rows[:a.limit]
    cols = MANIFEST_COLS + list(prosody.FEATURES) + ["speech_s", "status"]
    done = {}
    if os.path.isfile(a.out):
        done = {r["path"]: r for r in read_csv(a.out)}
    agent = AcousticAgent(device="cpu", verbose=False)
    out, t0 = [], time.time()
    for i, r in enumerate(rows, 1):
        if r["path"] in done:
            out.append(done[r["path"]])
            continue
        rec = dict(r)
        try:
            wav = AudioStore(r["path"]).get(C.MASTER_SR)
            sil = agent.analyze_silence(wav)
            spans = [(s["start_time"], s["end_time"]) for s in sil["data"]["speech_segments"]] if sil["status"] == "ok" else None
            feats = prosody.prosody_features(wav, spans)
            if feats is None:
                rec["status"] = "too_little_speech"
            else:
                rec.update(feats)
                rec["speech_s"] = round(sum(e - s for s, e in spans), 2) if spans else round(len(wav) / C.MASTER_SR, 2)
                rec["status"] = "ok"
        except Exception as e:  # noqa: BLE001
            rec["status"] = f"error: {e}"[:120]
        out.append(rec)
        if i % 25 == 0 or i == len(rows):
            write_csv(a.out, cols, out)
            print(f"  {i}/{len(rows)}  ({time.time() - t0:.0f}s)")
    write_csv(a.out, cols, out)
    ok = sum(r.get("status") == "ok" for r in out)
    print(f"wrote {a.out}: {len(out)} clips, {ok} measured, {len(out) - ok} skipped or failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
