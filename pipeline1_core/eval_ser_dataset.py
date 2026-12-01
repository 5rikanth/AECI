"""
eval_ser_dataset.py -- measure the QnAce SER against a labelled local dataset.

I could not open the Kaggle ASVP-ESD dataset, so this makes NO assumption about
its layout. You tell it where the label lives:

  --label-source folder     label = parent folder name        (data/angry/x.wav)
  --label-source filename   label = field N of the file stem  (--field-index 2 --sep -)
  --label-source csv        --csv labels.csv --file-col path --label-col emotion

Raw labels are mapped to QnAce's six classes only when unambiguous
(angry->anger, fearful->fear, surprised->surprise, ...). Anything else
(disgust, boredom, pain, breath, calm, excited ...) is EXCLUDED and counted, never
silently remapped. Map them yourself if you decide that is meaningful:
    --extra-map "calm=neutral,excited=happy"
Numeric codes need --code-map '{"05":"angry","06":"fearful"}' from the dataset's own docs.

Read results with care: ASVP-ESD includes NON-speech vocalisations (screams, cries,
laughs). QnAce was trained on speech corpora, so low scores there are a domain-shift
finding, not a bug. The authors' 77.29% is on their own split, not on this data.
Nothing here fine-tunes the model.

Usage:
  python eval_ser_dataset.py --data-dir D:\\data\\ASVP-ESD --label-source folder --limit 300
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

SIX = ["anger", "fear", "happy", "neutral", "sad", "surprise"]
SYN = {"angry": "anger", "anger": "anger", "fearful": "fear", "fear": "fear", "scared": "fear", "afraid": "fear",
       "happy": "happy", "happiness": "happy", "joy": "happy", "neutral": "neutral", "sad": "sad",
       "sadness": "sad", "surprise": "surprise", "surprised": "surprise"}
EXTS = (".wav", ".flac", ".ogg")


def map_label(raw, code_map, extra):
    r = str(raw).strip().lower()
    r = code_map.get(r, code_map.get(raw, r)).lower() if code_map else r
    r = extra.get(r, r)
    return SYN.get(r)


def collect(args, code_map):
    items = []
    if args.label_source == "csv":
        with open(args.csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = row[args.file_col]
                p = p if os.path.isabs(p) else os.path.join(args.data_dir, p)
                items.append((p, row[args.label_col]))
        return items
    for root, _, files in os.walk(args.data_dir):
        for fn in files:
            if not fn.lower().endswith(EXTS):
                continue
            p = os.path.join(root, fn)
            if args.label_source == "folder":
                raw = os.path.basename(root)
            else:
                parts = os.path.splitext(fn)[0].split(args.sep)
                raw = parts[args.field_index] if len(parts) > args.field_index else ""
            items.append((p, raw))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--label-source", choices=["folder", "filename", "csv"], default="folder")
    ap.add_argument("--field-index", type=int, default=2)
    ap.add_argument("--sep", default="-")
    ap.add_argument("--csv"); ap.add_argument("--file-col", default="path"); ap.add_argument("--label-col", default="emotion")
    ap.add_argument("--code-map", default=None, help="JSON dict or path to JSON file: raw code -> label name")
    ap.add_argument("--extra-map", default="", help='e.g. "calm=neutral,excited=happy"')
    ap.add_argument("--limit", type=int, default=0, help="max files per class (0 = all)")
    ap.add_argument("--out", default="ser_eval_report.json")
    args = ap.parse_args()

    code_map = {}
    if args.code_map:
        code_map = json.load(open(args.code_map)) if os.path.isfile(args.code_map) else json.loads(args.code_map)
    extra = dict(kv.split("=") for kv in args.extra_map.split(",") if "=" in kv)

    from ser_qnace_agent import QnAceSERAgent
    agent = QnAceSERAgent(model_dir=args.model_dir)
    av = agent.availability()
    if av["status"] != "ok":
        sys.exit(f"SER not available: {av['message']}")

    items = collect(args, code_map)
    excluded, per_class_n, todo = Counter(), Counter(), []
    for path, raw in items:
        lab = map_label(raw, code_map, extra)
        if lab is None:
            excluded[str(raw)] += 1
            continue
        if args.limit and per_class_n[lab] >= args.limit:
            continue
        per_class_n[lab] += 1
        todo.append((path, lab))
    if not todo:
        sys.exit(f"No usable files. Raw labels seen (excluded): {dict(excluded)}. Check --label-source / --code-map.")

    conf = defaultdict(Counter)
    skipped, correct = Counter(), 0
    for i, (path, truth) in enumerate(todo, 1):
        r = agent.analyze_file(path)
        if r["status"] != "ok":
            skipped[r["status"]] += 1
            continue
        pred = r["data"]["top_label"]
        conf[truth][pred] += 1
        correct += int(pred == truth)
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}")
    n = sum(sum(c.values()) for c in conf.values())
    per = {}
    for c in SIX:
        tp = conf[c][c]
        fn = sum(conf[c].values()) - tp
        fp = sum(conf[t][c] for t in SIX if t != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        r_ = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"support": tp + fn, "precision": round(p, 3), "recall": round(r_, 3),
                  "f1": round(2 * p * r_ / (p + r_), 3) if p + r_ else 0.0}
    report = {"n_scored": n, "accuracy": round(correct / n, 4) if n else None,
              "per_class": per, "confusion_rows_true_cols_pred": {t: {p: conf[t][p] for p in SIX} for t in SIX},
              "excluded_raw_labels": dict(excluded), "skipped": dict(skipped),
              "caveat": "Authors' 77.29% is on their own split. This is a different corpus; includes non-speech "
                        "vocalisations if ASVP-ESD. Not evidence about real emergency calls."}
    json.dump(report, open(args.out, "w"), indent=2)
    print(json.dumps({k: report[k] for k in ("n_scored", "accuracy", "per_class", "excluded_raw_labels", "skipped")}, indent=2))
    print("confusion (rows=true):")
    print("          " + " ".join(f"{p[:6]:>6}" for p in SIX))
    for t in SIX:
        print(f"{t:>9} " + " ".join(f"{conf[t][p]:>6}" for p in SIX))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
