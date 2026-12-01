#!/usr/bin/env python3
"""tools/compare_implicit_models.py - score several implicit-help model folders on the SAME hand-written test sets.

    python tools/compare_implicit_models.py models/implicit_clf_v4 models/implicit_clf_v5 [--out eval_data/compare_v4_v5.md]

Sets (all English, none used for training): implicit_help_eval.json (100 hand-written; "clean" = without the 3 conversations
whose caller lines the generator also contains), ih_challenge_v2.json, ih_challenge_v3.json, my_implicit_tests.txt (12, includes
the water-board false alarm).  Positive class = covert.  Two flags are reported per model:
  learned alone : P(covert) >= 0.60   (the model's own flag, the lowest level that adds evidence)
  rules+learned : final level >= moderate (what the dispatcher console would show as a flag)
plus per-class counts on my_implicit_tests, and calibration numbers (ECE, Brier, NLL) on every English conversation.
Calibration here is only a diagnostic: the sets are small and written by the author, so no calibration claim is made.
Nothing is promoted automatically; a human reads the table."""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
LEGACY = {"p19", "p26", "p32"}
LEVEL = {"none": 0, "weak": 1, "moderate": 2, "strong": 3}
CLS = {"none": 0, "direct": 0, "possible": 1, "covert": 2}


def load_sets():
    import try_implicit
    sets = {}
    for key, f in (("hand100", "implicit_help_eval.json"), ("challenge_v2", "ih_challenge_v2.json"), ("challenge_v3", "ih_challenge_v3.json")):
        rows = json.load(open(os.path.join(ROOT, "eval_data", f), encoding="utf-8"))
        sets[key] = [(s["id"], s["label"], s["turns"]) for s in rows if s.get("lang", "en") == "en"]
    sets["hand100_clean"] = [r for r in sets["hand100"] if r[0] not in LEGACY]
    blocks = try_implicit.parse_blocks(open(os.path.join(ROOT, "my_implicit_tests.txt"), encoding="utf-8").read())
    sets["my_tests"] = [(n.split()[0], e, t) for n, e, t in blocks]
    return sets


def prf(tp, fp, tn, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and (p + r) else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return p, r, f, fpr


def ece_brier_nll(items, bins=10):
    """items: [(probs[3], true_class)]"""
    if not items:
        return None
    conf = [(max(p), int(max(range(3), key=lambda i: p[i]) == y)) for p, y in items]
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(c, ok) for c, ok in conf if (lo < c <= hi) or (b == 0 and c == 0)]
        if sel:
            ece += len(sel) / len(items) * abs(sum(ok for _, ok in sel) / len(sel) - sum(c for c, _ in sel) / len(sel))
    brier = sum(sum((p[i] - (1 if i == y else 0)) ** 2 for i in range(3)) for p, y in items) / len(items)
    nll = -sum(math.log(max(p[y], 1e-9)) for p, y in items) / len(items)
    return ece, brier, nll


def run_model(path, sets):
    import implicit_help_agent as IHA
    import implicit_learned as IL
    off = path is None
    os.environ["AECI_IH_CLF"] = "off" if off else path
    IL._state.update(model=None, tok=None, error=None, tried=False)
    res = {"counts": {}, "perclass": {}, "calib": [], "cases": {}, "errors": {}}
    for sname, rows in sets.items():
        c_l = [0, 0, 0, 0]
        c_f = [0, 0, 0, 0]
        for cid, label, turns in rows:
            pos = label == "covert"
            ambiguous = label == "possible"          # not counted in the binary tables (shown per conversation instead)
            p = None
            if not off:
                p = IL.probs(turns)
            lflag = bool(p and p[2] >= 0.60)
            r = IHA.analyze_conversation(turns, learned=not off)
            fflag = LEVEL.get(r["level"], 0) >= 2
            for flag, c in ((lflag, c_l), (fflag, c_f)):
                if ambiguous: continue
                if pos and flag: c[0] += 1
                elif (not pos) and flag: c[1] += 1
                elif (not pos) and not flag: c[2] += 1
                else: c[3] += 1
            if not ambiguous and fflag != pos and sname != "hand100_clean":
                res["errors"].setdefault(sname, []).append((cid, "FALSE ALARM" if fflag else "MISSED", label, r["level"], None if p is None else [round(x, 2) for x in p]))
            if p is not None and sname != "hand100_clean":
                res["calib"].append((p, CLS.get(label, 0)))
            if sname == "my_tests":
                res["cases"][cid] = (label, None if p is None else [round(x, 2) for x in p], r["level"])
        res["counts"][sname] = {"learned": c_l, "final": c_f}
    # calibration on every English conversation once (hand100_clean is a subset of hand100)
    res["calibration"] = ece_brier_nll(res["calib"])
    return res


def fmt(c):
    p, r, f, fpr = prf(*c)
    n = lambda x: "-" if x != x else f"{x:.2f}"
    return f"TP {c[0]} FP {c[1]} TN {c[2]} FN {c[3]}; P {n(p)} R {n(r)} F1 {n(f)} FPR {n(fpr)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval_data", "compare_models.md"))
    a = ap.parse_args()
    sets = load_sets()
    out = ["# Implicit-help model comparison", "",
           "Positive = covert. Sets are author-written English conversations never used for training; read differences of one or two "
           "conversations as noise. `hand100_clean` drops p19, p26, p32 (their caller lines also appear in the generator).", ""]
    results = {}
    for m in [None] + a.models:
        name = "rules only" if m is None else os.path.basename(m.rstrip("/\\"))
        if m is not None and not os.path.isfile(os.path.join(m, "config.json")):
            out.append(f"**{name}: model folder not found, skipped**\n")
            continue
        print("scoring", name, flush=True)
        results[name] = run_model(m, sets)
    for kind, title in (("final", "rules + learned (final level >= moderate)"), ("learned", "learned model alone (P(covert) >= 0.60)")):
        out += [f"## {title}", "", "| model | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
        for name, r in results.items():
            if kind == "learned" and name == "rules only":
                continue
            out.append(f"| {name} | " + " | ".join(fmt(r["counts"][s][kind]) for s in sets) + " |")
        out.append("")
    out += ["## Calibration diagnostics (all English conversations, n small, NOT a calibration claim)", "", "| model | ECE | Brier | NLL |", "|---|---|---|---|"]
    for name, r in results.items():
        if r["calibration"]:
            e, b, n = r["calibration"]
            out.append(f"| {name} | {e:.3f} | {b:.3f} | {n:.3f} |")
    out += ["", "## my_implicit_tests.txt, one line per conversation: expected -> [P none, possible, covert] -> final level", ""]
    ids = list(next(iter(results.values()))["cases"]) if results else []
    out.append("| id | expected | " + " | ".join(n for n in results if n != "rules only") + " | rules only |")
    out.append("|---|---|" + "---|" * len(results))
    for i in ids:
        exp = next(iter(results.values()))["cases"][i][0]
        cells = [f"{r['cases'][i][1]} -> {r['cases'][i][2]}" for n, r in results.items() if n != "rules only"]
        ro = results["rules only"]["cases"][i][2] if "rules only" in results else "-"
        out.append(f"| {i} | {exp} | " + " | ".join(cells) + f" | {ro} |")
    out += ["", "## Errors of the final flag (rules + learned) - read these conversations; they are the hard-negative / hard-positive mining list", ""]
    for name, r in results.items():
        out.append(f"**{name}**")
        errs = [(sn, e) for sn, es in r["errors"].items() for e in es]
        out += [f"- {sn}/{e[0]}: {e[1]} (label {e[2]}, level {e[3]}, P {e[4]})" for sn, e in errs] or ["- none"]
        out.append("")
    text = "\n".join(out)
    open(a.out, "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
