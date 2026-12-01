#!/usr/bin/env python3
"""
tools/analyse_prosody.py - which speech features separate distressed speech from calm speech, and do they HOLD UP on speakers
they were not tuned on?

    python tools\\analyse_prosody.py --dev eval_data\\prosody_ravdess.csv --test eval_data\\prosody_cremad.csv
    python tools\\analyse_prosody.py --dev eval_data\\prosody_ravdess.csv --test eval_data\\prosody_cremad.csv --own eval_data\\prosody_own.csv

Method (so the answer is not an artefact of tuning on the same clips):
  * DEV set  : direction and a threshold are chosen per feature (AUC; Youden threshold).
  * TEST set : a different dataset with different actors. The dev direction and threshold are applied unchanged.
  * 95% confidence intervals come from resampling whole ACTORS (clips of one actor are not independent).
  * A feature is "recommended" only if: dev AUC >= 0.65 or <= 0.35; the same direction on TEST with AUC >= 0.60 (or <= 0.40) and a
    95% CI that excludes 0.5; and a false-alarm rate on calm TEST clips <= 15% at the dev threshold.
Output is a behaviour check on ACTED speech. It says nothing about real emergency calls, Hindi, or phone audio.
"""
import argparse
import csv
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FEATURES = ("f0_median_hz", "f0_std_st", "f0_range_st", "f0_delta_st", "voiced_fraction",
            "db_std", "db_range", "speech_level_db", "hf_ratio_db", "centroid_hz", "flatness")
GAIN_DEPENDENT = {"speech_level_db"}              # reported, never recommended
SPEAKER_DEPENDENT = {"f0_median_hz"}              # absolute pitch differs between people; reported, never recommended
MIN_DEV_AUC, MIN_TEST_AUC, MAX_FALSE_ALARM = 0.65, 0.60, 0.15


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("status") != "ok" or r.get("label") not in ("distress", "none"):
                continue
            rec = {"y": 1 if r["label"] == "distress" else 0, "group": r["group"], "detail": r.get("detail", ""),
                   "source": r.get("source", "")}
            for f in FEATURES:
                try:
                    rec[f] = float(r[f])
                except (KeyError, TypeError, ValueError):
                    rec[f] = float("nan")
            rows.append(rec)
    return rows


def auc(x, y):
    """P(score of a distress clip > score of a calm clip), ties half. NaNs dropped. None if a class is missing."""
    x, y = np.asarray(x, float), np.asarray(y, int)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    pos, neg = x[y == 1], x[y == 0]
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):                       # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1
        i = j + 1
    r_pos = ranks[np.argsort(order)][:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def actor_bootstrap_ci(rows, feat, n=300, seed=0):
    groups = sorted({r["group"] for r in rows})
    by = {g: [r for r in rows if r["group"] == g] for g in groups}
    rnd, vals = random.Random(seed), []
    for _ in range(n):
        sample = [r for g in (rnd.choice(groups) for _ in groups) for r in by[g]]
        a = auc([r[feat] for r in sample], [r["y"] for r in sample])
        if a is not None:
            vals.append(a)
    if len(vals) < 20:
        return None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def youden_threshold(x, y, direction):
    """Threshold t maximising recall - false_alarm for the rule 'direction * x >= direction * t'."""
    x, y = np.asarray(x, float), np.asarray(y, int)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    best, best_t = -2.0, None
    for t in np.unique(np.percentile(x, np.linspace(2, 98, 49))):
        pred = (direction * x >= direction * t)
        rec = pred[y == 1].mean() if (y == 1).any() else 0
        fa = pred[y == 0].mean() if (y == 0).any() else 0
        if rec - fa > best:
            best, best_t = rec - fa, float(t)
    return best_t


def rule_rates(rows, feat, t, direction):
    xs = np.array([r[feat] for r in rows], float)
    ys = np.array([r["y"] for r in rows], int)
    ok = np.isfinite(xs)
    xs, ys = xs[ok], ys[ok]
    pred = direction * xs >= direction * t
    return (float(pred[ys == 1].mean()) if (ys == 1).any() else None,
            float(pred[ys == 0].mean()) if (ys == 0).any() else None)


def analyse(dev, test, own=None):
    res = {"n_dev": len(dev), "n_test": len(test), "features": {}, "recommended": []}
    for f in FEATURES:
        a_dev = auc([r[f] for r in dev], [r["y"] for r in dev])
        entry = {"auc_dev": a_dev, "ci_dev": actor_bootstrap_ci(dev, f) if a_dev is not None else None}
        if a_dev is None:
            res["features"][f] = entry
            continue
        direction = 1 if a_dev >= 0.5 else -1
        t = youden_threshold([r[f] for r in dev], [r["y"] for r in dev], direction)
        entry.update(direction="higher in distress" if direction == 1 else "lower in distress", threshold=t)
        entry["dev_recall"], entry["dev_false_alarm"] = rule_rates(dev, f, t, direction) if t is not None else (None, None)
        if test:
            a_t = auc([r[f] for r in test], [r["y"] for r in test])
            entry["auc_test"] = a_t
            entry["ci_test"] = actor_bootstrap_ci(test, f) if a_t is not None else None
            if t is not None:
                entry["test_recall"], entry["test_false_alarm"] = rule_rates(test, f, t, direction)
            for emo in sorted({r["detail"].split("/")[0] for r in test if r["y"] == 1}):
                sub = [r for r in test if r["y"] == 0 or r["detail"].split("/")[0] == emo]
                entry.setdefault("test_auc_by_emotion", {})[emo] = auc([r[f] for r in sub], [r["y"] for r in sub])
        if own:
            a_o = auc([r[f] for r in own], [r["y"] for r in own])
            entry["auc_own"] = a_o
            if t is not None:
                entry["own_recall"], entry["own_false_alarm"] = rule_rates(own, f, t, direction)
        res["features"][f] = entry
        res["recommended"] += [f] if recommended(f, entry, direction) else []
    res["correlations"] = correlations(dev + test, res["recommended"])
    return res


def recommended(f, e, direction):
    if f in GAIN_DEPENDENT or f in SPEAKER_DEPENDENT:
        return False
    a_dev, a_t, ci = e.get("auc_dev"), e.get("auc_test"), e.get("ci_test")
    if a_dev is None or a_t is None or ci is None:
        return False
    strong_dev = a_dev >= MIN_DEV_AUC if direction == 1 else a_dev <= 1 - MIN_DEV_AUC
    holds = (a_t >= MIN_TEST_AUC and ci[0] > 0.5) if direction == 1 else (a_t <= 1 - MIN_TEST_AUC and ci[1] < 0.5)
    fa = e.get("test_false_alarm")
    return bool(strong_dev and holds and fa is not None and fa <= MAX_FALSE_ALARM)


def correlations(rows, feats):
    out = {}
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            xa = np.array([r[a] for r in rows], float)
            xb = np.array([r[b] for r in rows], float)
            ok = np.isfinite(xa) & np.isfinite(xb)
            if ok.sum() > 10:
                ra = np.argsort(np.argsort(xa[ok]))
                rb = np.argsort(np.argsort(xb[ok]))
                out[f"{a} ~ {b}"] = float(np.corrcoef(ra, rb)[0, 1])
    return out


def pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def f3(x):
    return "n/a" if x is None else f"{x:.2f}"


def ci_s(ci):
    return "n/a" if not ci else f"{ci[0]:.2f}-{ci[1]:.2f}"


def render(res):
    L = ["# Speech prosody features: do they separate distress from calm speech?", "",
         f"Tuning set (dev): {res['n_dev']} clips.  Held-out set (test, different actors): {res['n_test']} clips.", "",
         "AUC 0.5 = no separation, 1.0 = perfect (either direction counts: 0.0 means perfectly reversed). "
         "CIs resample whole actors.", "",
         "| feature | direction (dev) | AUC dev [95% CI] | AUC test [95% CI] | threshold (dev) | test recall | test false alarm | recommended |",
         "|---|---|---|---|---|---|---|---|"]
    for f, e in res["features"].items():
        rec = "YES" if f in res["recommended"] else ("no (gain-dependent)" if f in GAIN_DEPENDENT else
                                                      "no (speaker-dependent)" if f in SPEAKER_DEPENDENT else "no")
        L.append(f"| {f} | {e.get('direction', 'n/a')} | {f3(e.get('auc_dev'))} [{ci_s(e.get('ci_dev'))}] | "
                 f"{f3(e.get('auc_test'))} [{ci_s(e.get('ci_test'))}] | "
                 f"{'n/a' if e.get('threshold') is None else round(e['threshold'], 3)} | {pct(e.get('test_recall'))} | "
                 f"{pct(e.get('test_false_alarm'))} | {rec} |")
    L += ["", "## Test AUC by emotion (each emotion vs calm)", ""]
    for f, e in res["features"].items():
        if e.get("test_auc_by_emotion"):
            L.append(f"- {f}: " + ", ".join(f"{k} {f3(v)}" for k, v in e["test_auc_by_emotion"].items()))
    L += ["", "## Recommended features", ""]
    if res["recommended"]:
        L += [f"- {f}: {res['features'][f]['direction']}, threshold {round(res['features'][f]['threshold'], 3)}" for f in res["recommended"]]
        if res["correlations"]:
            L += ["", "Rank correlation between recommended features (near +-1 means they say the same thing; count them once):"]
            L += [f"- {k}: {v:.2f}" for k, v in res["correlations"].items()]
    else:
        L.append("None. No speech feature separated distressed from calm speech on the held-out actors under the rule above. "
                 "Do not add a speech cue; state the limitation instead.")
    if any("auc_own" in e for e in res["features"].values()):
        L += ["", "## Your own recordings (dev threshold applied unchanged)", ""]
        for f, e in res["features"].items():
            if "auc_own" in e:
                L.append(f"- {f}: AUC {f3(e['auc_own'])}, recall {pct(e.get('own_recall'))}, false alarm {pct(e.get('own_false_alarm'))}")
    L += ["", "## Limits", "",
          "- Acted speech (RAVDESS, CREMA-D): English, studio-like, not emergency calls; no Hindi and no phone-line audio.",
          "- A single call has no speaker baseline: pitch is judged relative to the clip's own median only.",
          "- Passing this check is necessary, not sufficient: real fear differs from acted fear. Use as supporting evidence only."]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True, nargs="+")
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--own", nargs="*", default=[])
    ap.add_argument("--out", default="eval_data/prosody_report.md")
    a = ap.parse_args(argv)
    dev = [r for p in a.dev for r in load(p)]
    test = [r for p in a.test for r in load(p)]
    own = [r for p in a.own for r in load(p)]
    res = analyse(dev, test, own or None)
    text = render(res)
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(text)
    print("\nwritten:", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
