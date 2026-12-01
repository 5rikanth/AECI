#!/usr/bin/env python3
"""
tools/fetch_cremad.py - a balanced sample of CREMA-D (acted emotional speech, 91 actors, English) as a SECOND dataset.

Why: thresholds tuned on RAVDESS must be confirmed on speakers and recording conditions the tuning never saw.

    python tools\\fetch_cremad.py --out eval_data --per-actor 2          # downloads about 550 small wav files
    python tools\\fetch_cremad.py --from-dir D:\\path\\to\\AudioWAV --out eval_data   # if you downloaded it by hand (e.g. from Kaggle)

Filename pattern: ActorID_Sentence_EMOTION_Level.wav   (ANG angry, FEA fear -> distress; NEU neutral -> none;
DIS, HAP, SAD are left out as ambiguous). Writes <out>/manifest_cremad.csv in the same format as evaluate_distress.py.
CREMA-D is acted speech, not emergency calls (the same limits as RAVDESS apply).
"""
import argparse
import json
import os
import random
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate_distress import MANIFEST_COLS, write_csv  # noqa: E402

REPO = "CheyneyComputerScience/CREMA-D"
TREE_URL = f"https://api.github.com/repos/{REPO}/git/trees/master?recursive=1"
RAW_URL = f"https://media.githubusercontent.com/media/{REPO}/master/AudioWAV/"
LABEL = {"ANG": ("distress", "angry"), "FEA": ("distress", "fearful"), "NEU": ("none", "neutral")}


def parse(name):
    parts = os.path.splitext(os.path.basename(name))[0].split("_")
    if len(parts) != 4 or parts[2] not in LABEL:
        return None
    return {"actor": parts[0], "sentence": parts[1], "emotion": parts[2], "level": parts[3]}


def sample(names, per_actor, seed=0):
    rnd = random.Random(seed)
    by = {}
    for n in names:
        p = parse(n)
        if p:
            by.setdefault((p["actor"], p["emotion"]), []).append(n)
    picked = []
    for key in sorted(by):
        items = sorted(by[key])
        rnd.shuffle(items)
        picked += items[:per_actor]
    return sorted(picked)


def build_rows(names, folder):
    rows = []
    for n in names:
        p = parse(n)
        label, emo = LABEL[p["emotion"]]
        rows.append({"path": os.path.join(folder, os.path.basename(n)), "label": label, "source": "cremad",
                     "group": "cremad_actor" + p["actor"], "detail": f"{emo}/{p['level']}"})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval_data")
    ap.add_argument("--per-actor", type=int, default=2, help="clips per actor per emotion (ANG, FEA, NEU)")
    ap.add_argument("--from-dir", default=None, help="folder that already holds the CREMA-D .wav files")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.from_dir:
        names = sample([f for f in os.listdir(a.from_dir) if f.lower().endswith(".wav")], a.per_actor, a.seed)
        folder = a.from_dir
    else:
        folder = os.path.join(a.out, "cremad")
        os.makedirs(folder, exist_ok=True)
        try:
            tree = json.load(urllib.request.urlopen(TREE_URL, timeout=60))["tree"]
        except Exception as e:  # noqa: BLE001
            print(f"Could not list the CREMA-D repository ({e}).\nDownload the AudioWAV folder by hand (GitHub or Kaggle) "
                  "and run again with --from-dir <folder>.")
            return 1
        names = sample([t["path"] for t in tree if t["path"].startswith("AudioWAV/") and t["path"].endswith(".wav")],
                       a.per_actor, a.seed)
        for i, n in enumerate(names, 1):
            dest = os.path.join(folder, os.path.basename(n))
            if not (os.path.isfile(dest) and os.path.getsize(dest) > 1000):
                try:
                    urllib.request.urlretrieve(RAW_URL + os.path.basename(n), dest)
                except Exception as e:  # noqa: BLE001
                    print("  failed:", n, e)
            if i % 50 == 0 or i == len(names):
                print(f"  downloaded {i}/{len(names)}")
        names = [n for n in names if os.path.isfile(os.path.join(folder, os.path.basename(n)))
                 and os.path.getsize(os.path.join(folder, os.path.basename(n))) > 1000]
    rows = build_rows(names, folder)
    if not rows:
        print("No usable CREMA-D clips found.")
        return 1
    out = os.path.join(a.out, "manifest_cremad.csv")
    write_csv(out, MANIFEST_COLS, rows)
    print(f"manifest: {out} ({len(rows)} clips, {sum(r['label'] == 'distress' for r in rows)} distress, "
          f"{sum(r['label'] == 'none' for r in rows)} none, {len({r['group'] for r in rows})} actors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
