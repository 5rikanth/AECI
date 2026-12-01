#!/usr/bin/env python3
"""
tools/evaluate_distress.py - sanity-check and calibrate the voice DISTRESS indicators (distress_agent.py).

What it does
  fetch   download public acted-emotion speech (RAVDESS) and ESC-50 environmental sounds, write a manifest CSV
  folders build a manifest from your OWN recordings:  <root>/distress/*.wav  and  <root>/none/*.wav
  score   run the real acoustic stages (Silero VAD, loudness, PANNs ...) on every manifest clip, then
          distress_agent.assess() -> one row per clip (cues, points, level)           [needs the real models]
  report  metrics from the scored CSV: level-vs-label table, recall / false-alarm rate, a points sweep, per-cue firing
          rates, AUC, and a cross-validated Platt (logistic) calibration of points -> P(distress)   [numpy only]

Honest limits (these are printed in every report)
  * RAVDESS is ACTED North-American English with two fixed sentences, ESC-50 is 5 s environmental sound. Neither is a
    phone call to an emergency line, and there is no Hindi. A result here is a BEHAVIOUR CHECK, not proof that the
    weights work on real calls.
  * The class balance is chosen by whoever builds the manifest, so calibrated probabilities are conditional on that
    balance; they are not the probability that a real caller is in distress.
  * The rapid-speech cue needs a verified transcript and is NOT evaluated here (no ASR is run).
  * Folds are split by speaker/source group so the same actor never sits in both train and test.

Usage
  python tools/evaluate_distress.py fetch   --out eval_data
  python tools/evaluate_distress.py folders --root my_clips --out eval_data/manifest_own.csv
  python tools/evaluate_distress.py score   --manifest eval_data/manifest.csv --out eval_data/scores.csv
  python tools/evaluate_distress.py report  --scores eval_data/scores.csv
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RAVDESS_URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip"
# RAVDESS filename: modality-channel-EMOTION-intensity-statement-repetition-ACTOR.wav
RAVDESS_DISTRESS = {"05": "angry", "06": "fearful"}          # shouting / frightened speech
RAVDESS_NONE = {"01": "neutral", "02": "calm"}                # sad, happy, disgust, surprised are left out (ambiguous)
ESC_DISTRESS = {"crying_baby"}
ESC_NONE = {"keyboard_typing", "clock_tick", "rain", "door_wood_knock", "footsteps", "vacuum_cleaner", "water_drops",
            "mouse_click", "wind", "brushing_teeth", "can_opening", "clock_alarm", "washing_machine", "pouring_water"}
MANIFEST_COLS = ["path", "label", "source", "group", "detail"]
SCORE_COLS = ["path", "label", "source", "group", "detail", "status", "level", "points", "cues", "context_cues",
              "max_sound_score", "error"]
LEVELS = ["none_detected", "possible", "indicated"]


# ------------------------------------------------------------------------------------------------ manifests
def _download(url, dest):
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        print("  already downloaded:", dest)
        return
    print("  downloading", url)
    urllib.request.urlretrieve(url, dest)


def build_ravdess_manifest(root):
    rows = []
    for dp, _, files in os.walk(root):
        for f in sorted(files):
            if not f.lower().endswith(".wav"):
                continue
            parts = os.path.splitext(f)[0].split("-")
            if len(parts) != 7 or parts[0] != "03":          # 03 = audio-only
                continue
            emo, inten, actor = parts[2], parts[3], parts[6]
            if emo in RAVDESS_DISTRESS:
                label, name = "distress", RAVDESS_DISTRESS[emo]
            elif emo in RAVDESS_NONE:
                label, name = "none", RAVDESS_NONE[emo]
            else:
                continue
            rows.append({"path": os.path.join(dp, f), "label": label, "source": "ravdess", "group": "ravdess_actor" + actor,
                         "detail": f"{name}/{'strong' if inten == '02' else 'normal'}"})
    return rows


def build_esc50_manifest(root, per_class=8, seed=0):
    meta = None
    for dp, _, files in os.walk(root):
        if "esc50.csv" in files:
            meta = os.path.join(dp, "esc50.csv")
            break
    if not meta:
        return []
    audio_dir = os.path.join(os.path.dirname(os.path.dirname(meta)), "audio")
    rnd, by_cat = random.Random(seed), {}
    for r in csv.DictReader(open(meta, encoding="utf-8")):
        by_cat.setdefault(r["category"], []).append(r)
    rows = []
    for cat, items in sorted(by_cat.items()):
        if cat in ESC_DISTRESS:
            label = "distress"
        elif cat in ESC_NONE:
            label = "none"
        else:
            continue
        for r in rnd.sample(items, min(per_class if label == "none" else len(items), len(items))):
            rows.append({"path": os.path.join(audio_dir, r["filename"]), "label": label, "source": "esc50",
                         "group": "esc50_fold" + r["fold"], "detail": cat})
    return rows


def build_folder_manifest(root):
    rows = []
    for label in ("distress", "none"):
        d = os.path.join(root, label)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if os.path.splitext(f)[1].lower() in (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"):
                rows.append({"path": os.path.join(d, f), "label": label, "source": "own", "group": "own_" + os.path.splitext(f)[0],
                             "detail": os.path.basename(root)})
    return rows


def write_csv(path, cols, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cmd_fetch(a):
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, url, builder in (("ravdess", RAVDESS_URL, build_ravdess_manifest), ("esc50", ESC50_URL, build_esc50_manifest)):
        zp = os.path.join(a.out, name + ".zip")
        ex = os.path.join(a.out, name)
        try:
            _download(url, zp)
            if not os.path.isdir(ex):
                print("  extracting", zp)
                zipfile.ZipFile(zp).extractall(ex)
            part = builder(ex)
            print(f"  {name}: {len(part)} clips ({sum(r['label'] == 'distress' for r in part)} distress, "
                  f"{sum(r['label'] == 'none' for r in part)} none)")
            rows += part
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: FAILED ({e}). Download it by hand from {url} into {zp} and run this command again.")
    if not rows:
        return 1
    out = os.path.join(a.out, "manifest.csv")
    write_csv(out, MANIFEST_COLS, rows)
    print("manifest:", out, f"({len(rows)} clips)")
    return 0


def cmd_folders(a):
    rows = build_folder_manifest(a.root)
    if not rows:
        print("no clips found. Put files in", os.path.join(a.root, "distress"), "and", os.path.join(a.root, "none"))
        return 1
    write_csv(a.out, MANIFEST_COLS, rows)
    print(f"manifest: {a.out} ({len(rows)} clips, {sum(r['label'] == 'distress' for r in rows)} distress)")
    return 0


# ------------------------------------------------------------------------------------------------ scoring
def score_clip(agent, path, assess):
    ac = agent.analyze(path)
    try:
        import distress_agent
        pros = distress_agent.measure_prosody(path, ac)
    except Exception:  # noqa: BLE001
        pros = None
    r = assess(ac, "", pros)
    out = {"status": r["status"], "error": r.get("message", "") if r["status"] != "ok" else ""}
    if r["status"] == "ok":
        d = r["data"]
        out.update(level=d["level"], points=d["points"], cues="|".join(c["id"] for c in d["cues"]),
                   context_cues="|".join(c["id"] for c in d["context_cues"]),
                   max_sound_score=max([c["value"].get("max_score", 0) for c in d["cues"] if c["id"] == "distress_sound"] or [0]))
    return out


def score_manifest(rows, agent, assess, log=print):
    out = []
    for i, r in enumerate(rows, 1):
        try:
            res = score_clip(agent, r["path"], assess)
        except Exception as e:  # noqa: BLE001
            res = {"status": "error", "error": str(e)}
        out.append({**r, **res})
        if i % 20 == 0 or i == len(rows):
            log(f"  scored {i}/{len(rows)}")
    return out


def cmd_score(a):
    import distress_agent
    from acoustic_agent import AcousticAgent
    rows = []
    for m in a.manifest:
        rows += read_csv(m)
    if a.limit:
        random.Random(0).shuffle(rows)
        rows = rows[:a.limit]
    agent = AcousticAgent(device="cpu", verbose=False)
    out = score_manifest(rows, agent, distress_agent.assess)
    write_csv(a.out, SCORE_COLS, out)
    bad = sum(r["status"] != "ok" for r in out)
    print(f"wrote {a.out}: {len(out)} clips, {bad} not assessed")
    return 0


# ------------------------------------------------------------------------------------------------ metrics (numpy only)
def _f(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def auc(pos, neg):
    """Rank AUC with ties counted as half. pos/neg: lists of scores."""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def rates(rows, thr):
    tp = sum(r["y"] == 1 and r["points"] >= thr for r in rows)
    fn = sum(r["y"] == 1 and r["points"] < thr for r in rows)
    fp = sum(r["y"] == 0 and r["points"] >= thr for r in rows)
    tn = sum(r["y"] == 0 and r["points"] < thr for r in rows)
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": tp / (tp + fn) if tp + fn else None, "false_alarm": fp / (fp + tn) if fp + tn else None,
            "precision": tp / (tp + fp) if tp + fp else None}


def fit_logistic(x, y, l2=1e-3, iters=100):
    """1-D logistic regression P(y=1) = sigmoid(a*x + b), Newton's method, light L2 on a. Returns (a, b)."""
    a = b = 0.0
    for _ in range(iters):
        ga = gb = haa = hab = hbb = 0.0
        for xi, yi in zip(x, y):
            z = max(-30.0, min(30.0, a * xi + b))
            p = 1.0 / (1.0 + math.exp(-z))
            w = p * (1 - p) + 1e-9
            ga += (p - yi) * xi
            gb += p - yi
            haa += w * xi * xi
            hab += w * xi
            hbb += w
        ga += l2 * a
        haa += l2
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-8:
            break
    return a, b


def sigmoid_p(a, b, x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, a * x + b))))


def group_folds(rows, k=5, seed=0):
    groups = sorted({r["group"] for r in rows})
    random.Random(seed).shuffle(groups)
    fold_of = {g: i % k for i, g in enumerate(groups)}
    return [fold_of[r["group"]] for r in rows], min(k, len(groups))


def cv_calibration(rows, k=5):
    """Out-of-fold predicted probabilities (logistic on points), folds split by group."""
    folds, k = group_folds(rows, k)
    pred = [None] * len(rows)
    for f in range(k):
        tr = [(r["points"], r["y"]) for r, g in zip(rows, folds) if g != f]
        if len({y for _, y in tr}) < 2:
            continue
        a, b = fit_logistic([x for x, _ in tr], [y for _, y in tr])
        for i, (r, g) in enumerate(zip(rows, folds)):
            if g == f:
                pred[i] = sigmoid_p(a, b, r["points"])
    return pred


def brier(p, y):
    return sum((pi - yi) ** 2 for pi, yi in zip(p, y)) / len(y)


def ece(p, y, bins=5):
    n, tot = len(y), 0.0
    for k in range(bins):
        lo, hi = k / bins, (k + 1) / bins
        idx = [i for i, pi in enumerate(p) if (lo <= pi < hi) or (k == bins - 1 and pi == 1.0)]
        if idx:
            tot += len(idx) / n * abs(sum(p[i] for i in idx) / len(idx) - sum(y[i] for i in idx) / len(idx))
    return tot


def analyse(score_rows):
    rows = []
    for r in score_rows:
        if r.get("status") != "ok" or r.get("label") not in ("distress", "none"):
            continue
        rows.append({"y": 1 if r["label"] == "distress" else 0, "points": int(_f(r["points"])), "level": r["level"],
                     "group": r["group"], "source": r["source"], "detail": r.get("detail", ""),
                     "cues": [c for c in (r.get("cues") or "").split("|") if c],
                     "ctx": [c for c in (r.get("context_cues") or "").split("|") if c]})
    res = {"n_total": len(score_rows), "n_assessed": len(rows), "n_not_assessed": len(score_rows) - len(rows)}
    res["n_distress"] = sum(r["y"] for r in rows)
    res["n_none"] = len(rows) - res["n_distress"]
    res["level_table"] = {lv: {"distress": sum(r["y"] == 1 and r["level"] == lv for r in rows),
                               "none": sum(r["y"] == 0 and r["level"] == lv for r in rows)} for lv in LEVELS}
    res["possible_or_above"] = rates(rows, 2)
    res["indicated"] = rates(rows, 4)
    mx = max([r["points"] for r in rows] or [0])
    res["sweep"] = [dict(threshold=t, **rates(rows, t)) for t in range(0, mx + 2)]
    res["auc_points"] = auc([r["points"] for r in rows if r["y"]], [r["points"] for r in rows if not r["y"]])
    cue_ids = sorted({c for r in rows for c in r["cues"]})
    res["cue_firing"] = {c: {"distress": sum(c in r["cues"] for r in rows if r["y"]) / max(1, res["n_distress"]),
                             "none": sum(c in r["cues"] for r in rows if not r["y"]) / max(1, res["n_none"])} for c in cue_ids}
    res["context_firing"] = {c: {"distress": sum(c in r["ctx"] for r in rows if r["y"]) / max(1, res["n_distress"]),
                                 "none": sum(c in r["ctx"] for r in rows if not r["y"]) / max(1, res["n_none"])}
                             for c in sorted({c for r in rows for c in r["ctx"]})}
    res["by_source"] = {}
    for s in sorted({r["source"] for r in rows}):
        sub = [r for r in rows if r["source"] == s]
        res["by_source"][s] = {"n": len(sub), "possible_or_above": rates(sub, 2), "indicated": rates(sub, 4)}
    res["by_detail"] = {}
    for d in sorted({(r["source"], r["detail"]) for r in rows}):
        sub = [r for r in rows if (r["source"], r["detail"]) == d]
        res["by_detail"]["/".join(d)] = {"n": len(sub), "label": "distress" if sub[0]["y"] else "none",
                                         "flagged_possible_or_above": sum(r["points"] >= 2 for r in sub) / len(sub)}
    if res["n_distress"] >= 3 and res["n_none"] >= 3 and len({r["group"] for r in rows}) >= 3:
        p = cv_calibration(rows)
        ok = [i for i, pi in enumerate(p) if pi is not None]
        y = [rows[i]["y"] for i in ok]
        pp = [p[i] for i in ok]
        a, b = fit_logistic([r["points"] for r in rows], [r["y"] for r in rows])
        res["calibration"] = {"cv_folds_by_group": True, "n": len(ok), "brier_cv": brier(pp, y), "ece_cv": ece(pp, y),
                              "brier_baseline_prevalence": brier([sum(y) / len(y)] * len(y), y),
                              "points_to_probability": {str(t): round(sigmoid_p(a, b, t), 3) for t in range(0, mx + 1)},
                              "slope": a, "intercept": b}
    else:
        res["calibration"] = None
    return res


def fmt(x, pct=True):
    return "n/a" if x is None else (f"{100 * x:.0f}%" if pct else f"{x:.3f}")


def render(res):
    L = ["# Distress indicator evaluation", "",
         f"Clips: {res['n_total']} listed, {res['n_assessed']} assessed ({res['n_distress']} distress, {res['n_none']} none), "
         f"{res['n_not_assessed']} not assessed.", ""]
    L += ["## Level vs. label", "", "| level | distress clips | none clips |", "|---|---|---|"]
    for lv in LEVELS:
        t = res["level_table"][lv]
        L.append(f"| {lv} | {t['distress']} | {t['none']} |")
    for name, key in (("possible or above (>= 2 points)", "possible_or_above"), ("indicated (>= 4 points)", "indicated")):
        r = res[key]
        L += ["", f"**{name}:** recall {fmt(r['recall'])} (caught {r['tp']} of {r['tp'] + r['fn']}), "
              f"false-alarm rate {fmt(r['false_alarm'])} ({r['fp']} of {r['fp'] + r['tn']} non-distress clips flagged), "
              f"precision {fmt(r['precision'])} (depends on the class balance of this set)."]
    L += ["", f"Points AUC (separates distress from none, 0.5 = chance): {fmt(res['auc_points'], False)}", ""]
    L += ["## Points threshold sweep", "", "| flag when points >= | recall | false-alarm |", "|---|---|---|"]
    for s in res["sweep"]:
        L.append(f"| {s['threshold']} | {fmt(s['recall'])} | {fmt(s['false_alarm'])} |")
    L += ["", "## How often each cue fires", "", "| cue | in distress clips | in none clips |", "|---|---|---|"]
    for c, v in res["cue_firing"].items():
        L.append(f"| {c} | {fmt(v['distress'])} | {fmt(v['none'])} |")
    for c, v in res["context_firing"].items():
        L.append(f"| {c} (context only) | {fmt(v['distress'])} | {fmt(v['none'])} |")
    L += ["", "A cue that fires as often on none clips as on distress clips carries no information on this set.", "",
          "## Per source", ""]
    for s, v in res["by_source"].items():
        L.append(f"- {s} ({v['n']} clips): recall {fmt(v['possible_or_above']['recall'])}, false-alarm "
                 f"{fmt(v['possible_or_above']['false_alarm'])} at possible-or-above")
    L += ["", "## Per sub-class (share flagged possible-or-above)", ""]
    for d, v in res["by_detail"].items():
        L.append(f"- {d} [{v['label']}, n={v['n']}]: {fmt(v['flagged_possible_or_above'])}")
    c = res["calibration"]
    L += ["", "## Calibration of points -> P(distress)", ""]
    if c:
        L += [f"Logistic fit on points, 5-fold cross-validation split by speaker/source group, n={c['n']}.",
              f"Brier {fmt(c['brier_cv'], False)} (always predicting the prevalence: {fmt(c['brier_baseline_prevalence'], False)}; "
              f"lower is better), expected calibration error {fmt(c['ece_cv'], False)}.", "",
              "| points | P(distress) on this set |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in c["points_to_probability"].items()]
    else:
        L.append("Not enough clips or groups for a cross-validated calibration (needs >= 3 of each class and >= 3 groups).")
    L += ["", "## Limits", "",
          "- Acted speech (RAVDESS) and environmental sound (ESC-50) are not emergency calls; there is no Hindi and no phone-line audio.",
          "- The class balance was chosen when the manifest was built, so these probabilities hold for this set, not for real callers.",
          "- Rapid-speech is not evaluated (no ASR was run); loudness depends on the recording gain of each dataset.",
          "- Use the numbers as a behaviour check. Never quote them as accuracy on emergency calls.",
          "- Distress indicators remain evidence only; they never change CRCS, severity or the recommended service."]
    return "\n".join(L)


def cmd_report(a):
    rows = []
    for s in a.scores:
        rows += read_csv(s)
    res = analyse(rows)
    text = render(res)
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
        json.dump(res, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1, default=str)
        print("\nwritten:", a.out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--out", default="eval_data"); f.set_defaults(fn=cmd_fetch)
    d = sub.add_parser("folders"); d.add_argument("--root", required=True); d.add_argument("--out", required=True)
    d.set_defaults(fn=cmd_folders)
    s = sub.add_parser("score"); s.add_argument("--manifest", nargs="+", required=True)
    s.add_argument("--out", default="eval_data/scores.csv"); s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=cmd_score)
    r = sub.add_parser("report"); r.add_argument("--scores", nargs="+", required=True)
    r.add_argument("--out", default="eval_data/distress_report.md"); r.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
