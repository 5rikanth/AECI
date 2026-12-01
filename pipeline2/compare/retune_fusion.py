#!/usr/bin/env python3
"""
Tune the whisper cue's weight on a TUNING set (CREMA-D validation speakers), never on the test set.

    python compare/retune_fusion.py --tune cremad_val_150 [--apply]

Uses the cached Pipeline 2 cue strengths of the tuning run (compare_pipelines.py --preset cremad_val --skip-p1),
re-scores every clip for each candidate weight and picks the weight with the best balanced accuracy of the
MONITOR-or-ESCALATE flag (ties -> the larger weight, so the cue is kept when it does no harm).
--apply writes the chosen weight into config.yaml (the old value is kept in a comment) and saves a copy of the
current RAVDESS results as *_before_retune so the report can show before / after.
"""
import argparse
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "compare"))

import compare_pipelines as CP                                     # noqa: E402
from p2.config import load_config, resolve                          # noqa: E402

GRID = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]


def flag_bal_acc(rows):
    y = [r["label"] for r in rows if r["label"] is not None and r["p2_decision"]]
    f = [r["p2_decision"] in ("MONITOR", "ESCALATE") for r in rows if r["label"] is not None and r["p2_decision"]]
    pos = sum(y)
    neg = len(y) - pos
    rec = sum(1 for a, b in zip(y, f) if a == 1 and b) / pos if pos else 0.0
    spec = sum(1 for a, b in zip(y, f) if a == 0 and not b) / neg if neg else 0.0
    return (rec + spec) / 2, rec, spec


def evaluate_grid(cfg, clips, cache_dir):
    out = []
    for w in GRID:
        c2 = json.loads(json.dumps(cfg))
        c2["fusion"]["weights"]["whisper"] = w
        ba, rec, spec = flag_bal_acc(CP.collect(c2, clips, cache_dir))
        out.append({"whisper_weight": w, "balanced_accuracy": round(ba, 4), "recall": round(rec, 4),
                    "specificity": round(spec, 4)})
    best = max(out, key=lambda r: (r["balanced_accuracy"], r["whisper_weight"]))
    return out, best


def apply_weight(cfg_path, w):
    s = open(cfg_path, encoding="utf-8").read()
    new, n = re.subn(r"(\n\s*whisper:\s*)([0-9.]+)(\s*#[^\n]*)?",
                     lambda m: f"{m.group(1)}{w:.2f}             # tuned on CREMA-D validation (was {m.group(2)})", s, count=1)
    if n != 1:
        raise SystemExit("could not find 'whisper:' under fusion.weights in config.yaml")
    open(cfg_path, "w", encoding="utf-8").write(new)


CUES = ["vocal_stress", "emotion_distress", "scream_or_cry", "background_hazard", "whisper", "loudness_jump"]


def _cue_matrix(cfg, clips, cache_dir):
    X, y = [], []
    for c in clips:
        rec = CP._load_cache(os.path.join(cache_dir, CP.stable_id(c["path"]) + ".p2.json"))
        if not rec or rec.get("error") or c.get("label") is None:
            continue
        X.append([float(rec["cues"].get(k) or 0.0) for k in CUES])
        y.append(int(c["label"]))
    return X, y


def learned_fusion(cfg, tune_sets, test_name="ravdess_50", test_preset="ravdess", test_per_class=50):
    """Hand-set vs LEARNED fusion: logistic regression on the six cue strengths, fitted on the tuning sets only,
    evaluated once on the test set. Reported for comparison; the live system keeps the hand-set weights."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, roc_curve
    root = os.path.join(resolve(cfg["work_dir"]), "compare")
    X, y = [], []
    for name, preset, n in tune_sets:
        cl = CP.select_clips(cfg, preset, n)
        a, b = _cue_matrix(cfg, cl, os.path.join(root, name, "cache"))
        X += a; y += b
    X, y = np.array(X), np.array(y)
    clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(X, y)
    p_tr = clf.predict_proba(X)[:, 1]
    fpr, tpr, thr = roc_curve(y, p_tr)
    th = float(thr[int(np.argmax(tpr - fpr))])
    Xt, yt = _cue_matrix(cfg, CP.select_clips(cfg, test_preset, test_per_class), os.path.join(root, test_name, "cache"))
    Xt, yt = np.array(Xt), np.array(yt)
    pt = clf.predict_proba(Xt)[:, 1]
    flag = pt >= th
    rec = float((flag & (yt == 1)).sum() / max((yt == 1).sum(), 1))
    spec = float((~flag & (yt == 0)).sum() / max((yt == 0).sum(), 1))
    hand = CP.collect(cfg, CP.select_clips(cfg, test_preset, test_per_class), os.path.join(root, test_name, "cache"))
    hy = [r["label"] for r in hand if r["p2_score"] is not None]
    hs = [r["p2_score"] for r in hand if r["p2_score"] is not None]
    hb, hr, hsp = flag_bal_acc(hand)
    out = {"tuning_sets": [t[0] for t in tune_sets], "n_tuning": int(len(y)), "test_set": test_name, "n_test": int(len(yt)),
           "learned": {"coefficients": {k: round(float(c), 3) for k, c in zip(CUES, clf.coef_[0])},
                       "intercept": round(float(clf.intercept_[0]), 3), "threshold": round(th, 4),
                       "test_auc": round(float(roc_auc_score(yt, pt)), 4), "test_recall": round(rec, 3),
                       "test_specificity": round(spec, 3), "test_balanced_accuracy": round((rec + spec) / 2, 3)},
           "hand_set": {"weights": cfg["fusion"]["weights"], "test_auc": round(float(roc_auc_score(hy, hs)), 4),
                        "test_recall": round(hr, 3), "test_specificity": round(hsp, 3), "test_balanced_accuracy": round(hb, 3)},
           "note": "Learned weights come from acted/collected clips with almost no gunshots or alarms, so the hazard "
                   "coefficient is not meaningfully estimated; the live system keeps the hand-set weights."}
    with open(os.path.join(root, "learned_vs_handset_fusion.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    L, H = out["learned"], out["hand_set"]
    md = ["# Hand-set vs learned fusion (Pipeline 2)", "",
          f"Learned = logistic regression on the six cue strengths, fitted on {out['tuning_sets']} ({out['n_tuning']} clips), "
          f"tested once on {test_name} ({out['n_test']} clips).", "",
          "| Fusion | AUC | Recall (flagged) | Specificity | Balanced acc. |", "|---|---|---|---|---|",
          f"| Hand-set weights | {H['test_auc']} | {H['test_recall']} | {H['test_specificity']} | {H['test_balanced_accuracy']} |",
          f"| Learned weights | {L['test_auc']} | {L['test_recall']} | {L['test_specificity']} | {L['test_balanced_accuracy']} |",
          "", "Learned coefficients: " + ", ".join(f"{k} {v}" for k, v in L["coefficients"].items()), "", out["note"]]
    with open(os.path.join(root, "learned_vs_handset_fusion.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", default="cremad_val_150")
    ap.add_argument("--preset", default="cremad_val")
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--learned", action="store_true", help="also fit + test learned fusion (needs asvp_val_150 too)")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    cache_dir = os.path.join(resolve(cfg["work_dir"]), "compare", a.tune, "cache")
    clips = CP.select_clips(cfg, a.preset, a.per_class)
    table, best = evaluate_grid(cfg, clips, cache_dir)
    print("whisper weight  balanced acc  recall  specificity   (tuning set:", a.tune, ")")
    for r in table:
        mark = "  <- chosen" if r is best else ""
        print(f"   {r['whisper_weight']:.2f}          {r['balanced_accuracy']:.3f}      {r['recall']:.3f}    {r['specificity']:.3f}{mark}")
    out_dir = os.path.join(resolve(cfg["work_dir"]), "compare")
    with open(os.path.join(out_dir, "retune_whisper.json"), "w", encoding="utf-8") as f:
        json.dump({"tuning_set": a.tune, "grid": table, "chosen": best,
                   "rule": "max balanced accuracy of the MONITOR-or-ESCALATE flag; ties -> larger weight"}, f, indent=2)
    if a.apply:
        rav = os.path.join(out_dir, "ravdess_50")
        for name in ("metrics.json", "report.md", "results.csv", "roc.png", "decisions.png", "scores.png"):
            src = os.path.join(rav, name)
            dst = os.path.join(rav, name.replace(".", "_before_retune.", 1))
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
        apply_weight(cfg["_path"], best["whisper_weight"])
        print(f"config.yaml updated: fusion.weights.whisper = {best['whisper_weight']}")
    if a.learned:
        cfg = load_config(a.config)            # re-read: the hand-set side uses the updated whisper weight
        learned_fusion(cfg, [(a.tune, a.preset, a.per_class), ("asvp_val_150", "asvp_val", 150)])


if __name__ == "__main__":
    main()
