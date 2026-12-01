#!/usr/bin/env python3
"""
tools/evaluate_crcs.py - evaluation of the Composite Risk Confidence Score (CRCS).

WHAT THE CRCS IS (verified against risk_scoring.py / aeci_config.py, re-checked on every run):
    CRCS = sum_i w_i*s_i / sum_i w_i  over components whose status is "ok" and that have a score.
    Components that are missing / failed / skipped / not applicable are LEFT OUT and the weights renormalised.
    A component that ran and found nothing returns "ok" with score 0 and STAYS in the denominator.
    It is a weighted evidence-strength score (0-100), NOT a probability of an emergency and not calibrated.

WHAT THIS TOOL DOES
    * reads saved AECI results (recordings/*_result.json, *_incident.json) - it never runs a model;
    * re-computes every CRCS with the CURRENT code from the stored component scores and flags mismatches;
    * records per-case component scores, weights, raw/effective contributions, status and outcome class;
    * runs descriptive sensitivity analyses of the zero / missing handling (what-ifs, NOT recommendations);
    * when - and only when - human labels are supplied (evaluation/LABEL_SCHEMA.md) it also reports
      emergency-detection metrics, evidence-strength validity, score-band analysis and (if a probability
      field exists) calibration. With no labels it says so and reports no label-based metric.

WHAT IT CANNOT ESTABLISH
    Without human labels it cannot say whether any score is "right". Labels are a reference standard, not truth.
    Observed emergency rates per score band describe THIS sample only; they are not probabilities for future calls.

Usage
    python tools/evaluate_crcs.py                                  # baseline on all saved results, no labels
    python tools/evaluate_crcs.py --labels evaluation/labels.csv   # + label-based analysis
    python tools/evaluate_crcs.py --labels L.csv --split test      # final confirmation on the held-out split only
    python tools/evaluate_crcs.py --make-template evaluation/labels_template.csv
Never tune weights on the `test` split. Tune on `dev`, confirm once on `test`.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aeci_config as C  # noqa: E402
import risk_scoring as R  # noqa: E402

COMPONENTS = list(R.COMPONENT_LABELS)                      # text, acoustic, conversation, implicit_help, asr, protocol
ANALYSIS_BANDS = [(0, 20), (21, 40), (41, 60), (61, 80), (81, 100)]   # provisional analysis bins, not thresholds
STRENGTH_ORD = {"weak": 1, "moderate": 2, "strong": 3}
NO_EMERGENCY_TYPES = (None, "", "unknown", "other", "unknown_other")
SPEARMAN_MIN_N, EXPLORATORY_N = 10, 30
AUC_MIN_PER_CLASS = 10
CALIB_MIN_N, CALIB_MIN_PER_CLASS = 100, 20
CONSISTENCY_TOL = 0.15                                      # CRCS is stored rounded to 0.1
# "low" / "high" CRCS for the validity counts come from the code's own wording bands (not tuned here)
MODERATE_CUT = dict((n, lo) for lo, n in C.SCORE_BANDS)["Moderate evidence"]
STRONG_CUT = dict((n, lo) for lo, n in C.SCORE_BANDS)["Strong evidence"]


# ----------------------------------------------------------------------------- loading
SYNTHETIC_MARKERS = ("FAKE", "SCRIPTED", "MOCK")


def is_synthetic(data):
    """True when a saved result was produced by a test double (fake / scripted ASR). Such files can leak into
    recordings/ from the test suite and must never be evaluated as real calls."""
    asr = ((data.get("stages") or {}).get("asr") or {}).get("data") or {}
    model = str(asr.get("model") or "").upper()
    return any(m in model for m in SYNTHETIC_MARKERS)


def load_results(paths):
    """-> (records, excluded). Reads saved results only. Unreadable / incomplete files are listed, not hidden."""
    out, excluded = [], []
    for p in sorted(paths):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d.get("risk"), dict) or "components" not in d["risk"] or "final" not in d:
                raise ValueError("no risk.components / final in file")
            if is_synthetic(d):
                raise ValueError("synthetic result (fake/scripted ASR model) - produced by a test double, not a real call")
            out.append({"file": os.path.basename(p), "path": p, "data": d})
        except Exception as e:  # noqa: BLE001
            excluded.append({"file": os.path.basename(p), "reason": f"{type(e).__name__}: {e}"})
    return out, excluded


def default_result_paths(root=ROOT):
    rec = os.path.join(root, "recordings")
    return glob.glob(os.path.join(rec, "*_result.json")) + glob.glob(os.path.join(rec, "*_incident.json"))


# ----------------------------------------------------------------------------- component handling
def component_outcome(comp):
    """What happened to this component: scored_positive | ran_no_cue | failed | unavailable | skipped | not_applicable."""
    st = (comp or {}).get("status", "unavailable")
    if st == "ok" and comp.get("score") is not None:
        return "scored_positive" if comp["score"] > 0 else "ran_no_cue"
    return {"error": "failed", "unavailable": "unavailable", "skipped": "skipped",
            "not_applicable": "not_applicable"}.get(st, "unavailable")


def _drop(components, names):
    c = {k: dict(v) for k, v in components.items()}
    for n in names:
        if n in c:
            c[n] = dict(c[n], status="not_applicable", score=None)
    return c


def score_variants(components):
    """What-if CRCS under different treatments of zero / missing evidence. DESCRIPTIVE sensitivity analysis only."""
    no_cue = [k for k, v in components.items() if k in ("conversation", "implicit_help") and component_outcome(v) == "ran_no_cue"]
    v = {"current": R.composite(components)["score"],
         "no_cue_cues_excluded": R.composite(_drop(components, no_cue))["score"],
         "asr_excluded": R.composite(_drop(components, ["asr"]))["score"]}
    v["no_cue_cues_and_asr_excluded"] = R.composite(_drop(components, no_cue + ["asr"]))["score"]
    v["missing_counted_as_zero"] = R.composite(components).get("score_if_missing_counted_as_zero")
    return v


def analysis_band(score):
    if score is None:
        return None
    for lo, hi in ANALYSIS_BANDS:
        if score <= hi:
            return f"{lo}-{hi}"
    return f"{ANALYSIS_BANDS[-1][0]}-{ANALYSIS_BANDS[-1][1]}"


def system_emergency_detected(final):
    """The EXISTING emergency-detection outcome: the extractor stated an emergency type. Not derived from CRCS."""
    return (final or {}).get("emergency_type") not in NO_EMERGENCY_TYPES


def case_record(item):
    d = item["data"]
    comps, final = d["risk"]["components"], d["final"]
    comp = R.composite(comps)                                       # re-computed with the CURRENT code
    stored = (d["risk"].get("legacy_composite") or d["risk"].get("composite") or {}).get("score")
    rows = {r["component"]: r for r in comp["rows"]}
    rec = {"case_key": item["file"], "transcript": (final.get("transcription") or "").replace("\n", " ")[:160],
           "system_emergency_type": final.get("emergency_type"), "system_severity": final.get("severity"),
           "system_services": ",".join(final.get("recommended_services") or [final.get("recommended_service") or ""]),
           "system_emergency_detected": system_emergency_detected(final),
           "crcs_stored": stored, "crcs": comp["score"], "evidence_coverage": comp["evidence_coverage"],
           "code_band": comp["band"], "analysis_band": analysis_band(comp["score"]),
           "stored_matches_recomputed": (stored is None and comp["score"] is None) or
                                        (stored is not None and comp["score"] is not None and abs(stored - comp["score"]) <= CONSISTENCY_TOL)}
    no_cue_mass = 0.0
    for k in COMPONENTS:
        c, r = comps.get(k) or {}, rows.get(k) or {}
        out = component_outcome(c)
        rec.update({f"{k}__score": c.get("score"), f"{k}__status": c.get("status"), f"{k}__outcome": out,
                    f"{k}__weight": r.get("weight"), f"{k}__effective_weight": r.get("effective_weight"),
                    f"{k}__raw_contribution": r.get("raw_contribution"), f"{k}__contribution": r.get("contribution"),
                    f"{k}__coverage": c.get("coverage")})
        if out == "ran_no_cue":
            no_cue_mass += r.get("effective_weight") or 0.0
    rec["no_cue_weight_mass"] = round(no_cue_mass, 4)
    rec.update({f"variant__{k}": v for k, v in score_variants(comps).items()})
    return rec


# ----------------------------------------------------------------------------- statistics (no scipy needed)
def rankdata(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks, i = [0.0] * len(xs), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    """-> rho or None when undefined (n<3 or a constant column)."""
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = rankdata(list(x)), rankdata(list(y))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


def fisher_ci(rho, n):
    if rho is None or n < 4 or abs(rho) >= 1:
        return None
    z, se = math.atanh(rho), 1 / math.sqrt(n - 3)
    return (round(math.tanh(z - 1.96 * se), 3), round(math.tanh(z + 1.96 * se), 3))


def auroc(scores, truth):
    """Threshold-free ranking ability (Mann-Whitney). truth: list of bool."""
    pos, neg = [s for s, t in zip(scores, truth) if t], [s for s, t in zip(scores, truth) if not t]
    if not pos or not neg:
        return None
    ranks = rankdata(list(scores))
    sum_pos = sum(r for r, t in zip(ranks, truth) if t)
    return (sum_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def _div(a, b):
    return None if not b else a / b


def confusion(pred, truth):
    tp = sum(p and t for p, t in zip(pred, truth)); fp = sum(p and not t for p, t in zip(pred, truth))
    tn = sum((not p) and (not t) for p, t in zip(pred, truth)); fn = sum((not p) and t for p, t in zip(pred, truth))
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "n": len(pred), "precision": prec, "recall_sensitivity": rec,
            "specificity": _div(tn, tn + fp), "false_negative_rate": _div(fn, fn + tp),
            "F1": None if prec is None or rec is None or (prec + rec) == 0 else 2 * prec * rec / (prec + rec)}


def brier(p, y):
    return sum((a - b) ** 2 for a, b in zip(p, y)) / len(p)


def log_loss(p, y, eps=1e-12):
    return -sum(b * math.log(min(max(a, eps), 1 - eps)) + (1 - b) * math.log(min(max(1 - a, eps), 1 - eps))
                for a, b in zip(p, y)) / len(p)


def reliability_bins(p, y, k=10):
    out = []
    for i in range(k):
        idx = [j for j, a in enumerate(p) if (a >= i / k and (a < (i + 1) / k or (i == k - 1 and a <= 1)))]
        out.append({"bin": f"{i/k:.1f}-{(i+1)/k:.1f}", "n": len(idx),
                    "mean_predicted": (sum(p[j] for j in idx) / len(idx)) if idx else None,
                    "observed_rate": (sum(y[j] for j in idx) / len(idx)) if idx else None})
    return out


def describe(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {"n": 0}
    q = lambda f: xs[min(len(xs) - 1, int(round(f * (len(xs) - 1))))]  # noqa: E731
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 2), "median": round(q(0.5), 2), "min": round(xs[0], 2),
            "q25": round(q(0.25), 2), "q75": round(q(0.75), 2), "max": round(xs[-1], 2)}


# ----------------------------------------------------------------------------- labels
LABEL_FIELDS = ["case_id", "source_path", "split", "language", "recording_quality", "emergency_present",
                "expected_emergency_type", "expected_severity", "expected_victims", "expected_conditions",
                "required_services", "applicable_protocol", "human_evidence_strength", "reviewer_id",
                "second_reviewer_strength", "disagreement_resolved", "reviewer_notes"]
ALLOWED = {"split": {"dev", "test", ""}, "emergency_present": {"yes", "no", "uncertain", ""},
           "expected_severity": {"low", "medium", "high", "critical", "unknown", ""},
           "human_evidence_strength": {"weak", "moderate", "strong", ""},
           "second_reviewer_strength": {"weak", "moderate", "strong", ""},
           "disagreement_resolved": {"yes", "no", "n/a", ""}}


def load_labels(path):
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
    else:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    return rows


def validate_label(row):
    """-> (clean_row, problems). A row with no human judgement at all is 'blank' (unlabelled), not invalid."""
    clean = {k: (str(row.get(k) or "").strip().lower() if k in ALLOWED else str(row.get(k) or "").strip())
             for k in LABEL_FIELDS}
    problems = [f"{k}='{clean[k]}' not in {sorted(v for v in ALLOWED[k] if v)}" for k in ALLOWED if clean[k] not in ALLOWED[k]]
    if not clean["case_id"] and not clean["source_path"]:
        problems.append("neither case_id nor source_path")
    blank = not (clean["emergency_present"] or clean["human_evidence_strength"])
    clean["_blank"] = blank
    return clean, problems


def match_labels(records, label_rows):
    """-> (matched[(record,label)], report). Labels are matched on source_path basename or case_id; nothing is guessed."""
    by_key = {r["case_key"]: r for r in records}
    matched, report = [], {"rows": len(label_rows), "invalid": [], "blank": 0, "unmatched": [], "duplicates": []}
    seen = set()
    for row in label_rows:
        clean, problems = validate_label(row)
        if problems:
            report["invalid"].append({"case_id": clean["case_id"] or clean["source_path"], "problems": problems})
            continue
        if clean["_blank"]:
            report["blank"] += 1
            continue
        key = os.path.basename(clean["source_path"]) if clean["source_path"] else clean["case_id"]
        rec = by_key.get(key) or by_key.get(clean["case_id"])
        if rec is None:
            report["unmatched"].append(key)
            continue
        if rec["case_key"] in seen:
            report["duplicates"].append(rec["case_key"])
            continue
        seen.add(rec["case_key"])
        matched.append((rec, clean))
    return matched, report


# ----------------------------------------------------------------------------- label-based analyses
def emergency_detection(matched):
    use = [(r, l) for r, l in matched if l["emergency_present"] in ("yes", "no")]
    excluded = len(matched) - len(use)
    if not use:
        return {"status": "not_computed", "reason": "no cases with a yes/no emergency label", "excluded_uncertain": excluded}
    m = confusion([r["system_emergency_detected"] for r, _ in use], [l["emergency_present"] == "yes" for _, l in use])
    m.update({"status": "computed", "excluded_uncertain": excluded,
              "definition": "system positive = extractor stated an emergency type (not derived from CRCS)"})
    pos = sum(l["emergency_present"] == "yes" for _, l in use)
    if len(use) - pos < 5 or pos < 5:
        m["warning"] = "fewer than 5 cases in a class: metrics are not stable"
    return m


def evidence_validity(matched):
    use, excluded = [], {"no_strength_label": 0, "unresolved_disagreement": 0, "no_crcs": 0}
    for r, l in matched:
        if not l["human_evidence_strength"]:
            excluded["no_strength_label"] += 1
        elif l["second_reviewer_strength"] and l["second_reviewer_strength"] != l["human_evidence_strength"] \
                and l["disagreement_resolved"] != "yes":
            excluded["unresolved_disagreement"] += 1
        elif r["crcs"] is None:
            excluded["no_crcs"] += 1
        else:
            use.append((r, l))
    out = {"n_evaluated": len(use), "excluded": excluded}
    by = {s: [r["crcs"] for r, l in use if l["human_evidence_strength"] == s] for s in STRENGTH_ORD}
    out["crcs_by_human_strength"] = {s: describe(v) for s, v in by.items()}
    if len(use) >= SPEARMAN_MIN_N:
        rho = spearman([r["crcs"] for r, _ in use], [STRENGTH_ORD[l["human_evidence_strength"]] for _, l in use])
        out["spearman_rho"] = None if rho is None else round(rho, 3)
        out["spearman_ci95_fisher"] = fisher_ci(rho, len(use))
        out["note"] = "exploratory (n<%d)" % EXPLORATORY_N if len(use) < EXPLORATORY_N else "n>=%d" % EXPLORATORY_N
    else:
        out["spearman_rho"] = None
        out["note"] = f"not computed: n={len(use)} < {SPEARMAN_MIN_N}"
    out["strong_human_but_crcs_below_%d" % MODERATE_CUT] = sum(1 for r, l in use if l["human_evidence_strength"] == "strong" and r["crcs"] < MODERATE_CUT)
    out["weak_human_but_crcs_at_or_above_%d" % MODERATE_CUT] = sum(1 for r, l in use if l["human_evidence_strength"] == "weak" and r["crcs"] >= MODERATE_CUT)
    out["weak_human_but_crcs_at_or_above_%d" % STRONG_CUT] = sum(1 for r, l in use if l["human_evidence_strength"] == "weak" and r["crcs"] >= STRONG_CUT)
    out["_cases"] = [(r["case_key"], l["human_evidence_strength"], r["crcs"]) for r, l in use]
    return out


def band_analysis(records, matched):
    lab = {r["case_key"]: l for r, l in matched}
    bands = {}
    for lo, hi in ANALYSIS_BANDS:
        name = f"{lo}-{hi}"
        rs = [r for r in records if r["analysis_band"] == name]
        ls = [lab[r["case_key"]] for r in rs if r["case_key"] in lab]
        yes = sum(1 for l in ls if l["emergency_present"] == "yes"); no = sum(1 for l in ls if l["emergency_present"] == "no")
        bands[name] = {"n_cases": len(rs), "n_labelled": len(ls),
                       "human_strength": {s: sum(1 for l in ls if l["human_evidence_strength"] == s) for s in STRENGTH_ORD},
                       "emergency_yes": yes, "emergency_no": no,
                       "observed_emergency_rate": None if yes + no == 0 else round(yes / (yes + no), 3)}
    return {"bands": bands, "caveat": "Analysis bins, not validated thresholds. Observed rates describe this sample only and "
                                      "are not probabilities for future calls."}


def calibration(records, prob_field_values, truth):
    n = len(truth)
    pos = sum(truth)
    if n < CALIB_MIN_N or pos < CALIB_MIN_PER_CLASS or n - pos < CALIB_MIN_PER_CLASS:
        return {"status": "not_computed", "reason": f"need n>={CALIB_MIN_N} with >={CALIB_MIN_PER_CLASS} per class; have n={n}, positives={pos}"}
    y = [1 if t else 0 for t in truth]
    return {"status": "computed", "n": n, "brier": round(brier(prob_field_values, y), 4),
            "log_loss": round(log_loss(prob_field_values, y), 4), "reliability": reliability_bins(prob_field_values, y)}


# ----------------------------------------------------------------------------- descriptive analyses (no labels needed)
def component_analysis(recs):
    out = {}
    for k in COMPONENTS:
        outcomes = {}
        for r in recs:
            outcomes[r[f"{k}__outcome"]] = outcomes.get(r[f"{k}__outcome"], 0) + 1
        used = [r for r in recs if r[f"{k}__contribution"] is not None]
        out[k] = {"weight": C.RISK_WEIGHTS[k], "outcomes": outcomes, "n_used_in_crcs": len(used),
                  "score_when_used": describe([r[f"{k}__score"] for r in used]),
                  "mean_contribution_points": round(sum(r[f"{k}__contribution"] for r in used) / len(used), 2) if used else None,
                  "mean_effective_weight": round(sum(r[f"{k}__effective_weight"] for r in used) / len(used), 3) if used else None}
    return out


def zero_handling_analysis(recs):
    if not recs:
        return {}
    names = ["current", "no_cue_cues_excluded", "asr_excluded", "no_cue_cues_and_asr_excluded", "missing_counted_as_zero"]
    var = {n: describe([r[f"variant__{n}"] for r in recs]) for n in names}
    changes = {n: sum(1 for r in recs if r[f"variant__{n}"] is not None and r["crcs"] is not None and
                      analysis_band(r[f"variant__{n}"]) != r["analysis_band"]) for n in names[1:]}
    strong_text = [r for r in recs if (r["text__score"] or 0) >= 75]
    no_text = [r for r in recs if r["text__score"] == 0 and r["text__status"] == "ok"]
    return {"variant_distributions": var, "cases_whose_analysis_band_changes_vs_current": changes,
            "mean_weight_mass_held_by_no_cue_components": round(sum(r["no_cue_weight_mass"] for r in recs) / len(recs), 3),
            "cases_with_strong_text_evidence(text>=75)": {
                "n": len(strong_text), "crcs": describe([r["crcs"] for r in strong_text]),
                "n_with_crcs_below_%d" % (MODERATE_CUT + 10): sum(1 for r in strong_text if r["crcs"] is not None and r["crcs"] < MODERATE_CUT + 10),
                "mean_weight_mass_held_by_no_cue_components": round(sum(r["no_cue_weight_mass"] for r in strong_text) / len(strong_text), 3) if strong_text else None},
            "cases_where_system_found_no_emergency_content(text==0)": {
                "n": len(no_text), "crcs": describe([r["crcs"] for r in no_text]),
                "mean_asr_contribution_points": round(sum(r["asr__contribution"] or 0 for r in no_text) / len(no_text), 2) if no_text else None},
            "note": "What-if analyses on stored component scores. They show the formula's behaviour; they do not show which "
                    "treatment is correct. Choosing one needs labelled dev data and confirmation on held-out test data."}


def review_candidates(recs, matched, limit=12):
    """Cases a human should look at. These are NOT ground truth failures unless a label says so."""
    lab = {r["case_key"]: l for r, l in matched}
    out = []
    for r in recs:
        why = []
        l = lab.get(r["case_key"])
        if l:
            if l["human_evidence_strength"] == "strong" and r["crcs"] is not None and r["crcs"] < MODERATE_CUT:
                why.append("LABELLED: strong human evidence but low CRCS")
            if l["human_evidence_strength"] == "weak" and r["crcs"] is not None and r["crcs"] >= MODERATE_CUT:
                why.append("LABELLED: weak human evidence but CRCS in moderate+ band")
            if l["emergency_present"] == "yes" and not r["system_emergency_detected"]:
                why.append("LABELLED: emergency present but system stated none (false negative)")
            if l["emergency_present"] == "no" and r["system_emergency_detected"]:
                why.append("LABELLED: no emergency but system stated one (false positive)")
        if (r["text__score"] or 0) >= 75 and r["crcs"] is not None and r["crcs"] < MODERATE_CUT + 10:
            why.append("UNLABELLED: strong text evidence but CRCS only %.0f (no-cue components hold %.0f%% of weight)" % (r["crcs"], 100 * r["no_cue_weight_mass"]))
        if any(r[f"{k}__outcome"] in ("failed", "unavailable") for k in COMPONENTS):
            why.append("UNLABELLED: component(s) failed/unavailable: " + ", ".join(k for k in COMPONENTS if r[f"{k}__outcome"] in ("failed", "unavailable")))
        if r["evidence_coverage"] < 100 * C.MIN_COVERAGE_WARN:
            why.append("UNLABELLED: low evidence coverage %.0f%%" % r["evidence_coverage"])
        if not r["stored_matches_recomputed"]:
            why.append("UNLABELLED: stored CRCS %s != recomputed %s (saved before a formula/weight change?)" % (r["crcs_stored"], r["crcs"]))
        if why:
            out.append({"case_key": r["case_key"], "crcs": r["crcs"], "system": f'{r["system_emergency_type"]}/{r["system_severity"]}',
                        "transcript": r["transcript"], "reasons": why})
    out.sort(key=lambda x: (0 if any(w.startswith("LABELLED") for w in x["reasons"]) else 1, -len(x["reasons"])))
    return out[:limit]


def formula_check():
    w = dict(C.RISK_WEIGHTS)
    return {"weights_in_code": w, "weights_sum": round(sum(w.values()), 6), "weights_sum_to_1": abs(sum(w.values()) - 1) < 1e-9,
            "components": COMPONENTS, "aggregation": C.SUBSCORE_AGGREGATION, "min_coverage_warn": C.MIN_COVERAGE_WARN,
            "code_score_bands": C.SCORE_BANDS,
            "formula": "CRCS = sum(w_i * s_i) / sum(w_i over components with status ok and a score); missing components renormalised, "
                       "ran-and-found-nothing components are scored 0 and stay in the denominator"}


# ----------------------------------------------------------------------------- orchestration
def evaluate(results_paths, label_rows=None, split="all", prob_field=None):
    items, excluded_files = load_results(results_paths)
    recs = [case_record(i) for i in items]
    summary = {"formula": formula_check(), "n_result_files": len(results_paths), "n_cases": len(recs),
               "excluded_result_files": excluded_files,
               "consistency": {"stored_equals_recomputed": sum(r["stored_matches_recomputed"] for r in recs),
                               "mismatch": [r["case_key"] for r in recs if not r["stored_matches_recomputed"]]},
               "crcs_distribution": describe([r["crcs"] for r in recs]),
               "components": component_analysis(recs), "zero_handling": zero_handling_analysis(recs)}
    matched, lrep = [], None
    if label_rows is not None:
        matched, lrep = match_labels(recs, label_rows)
        if split in ("dev", "test"):
            matched = [(r, l) for r, l in matched if l["split"] == split]
        lrep["split_used"] = split
        lrep["unassigned_split"] = sum(1 for _, l in matched if not l["split"])
        lrep["n_matched_labelled"] = len(matched)
    summary["labels"] = lrep or {"status": "no label file supplied"}
    if not matched:
        why = "no label file supplied" if label_rows is None else "no matched, non-blank, valid labelled cases"
        for k in ("emergency_detection", "evidence_validity", "score_bands_with_labels", "calibration"):
            summary[k] = {"status": "not_computed", "reason": why + ". Human labels are required (see evaluation/LABEL_SCHEMA.md); "
                                                                   "no metric is reported on unlabelled recordings."}
        summary["score_bands"] = band_analysis(recs, [])
    else:
        summary["emergency_detection"] = emergency_detection(matched)
        summary["evidence_validity"] = evidence_validity(matched)
        summary["score_bands"] = band_analysis(recs, matched)
        if prob_field:
            probs, truth = [], []
            for r, l in matched:
                if l["emergency_present"] in ("yes", "no"):
                    v = next((i["data"]["final"].get(prob_field) for i in items if i["file"] == r["case_key"]), None)
                    if isinstance(v, (int, float)) and 0 <= v <= 1:
                        probs.append(float(v)); truth.append(l["emergency_present"] == "yes")
            summary["calibration"] = calibration(recs, probs, truth)
        else:
            summary["calibration"] = {"status": "not_applicable",
                                      "reason": "no emergency-probability output exists in AECI; CRCS is an evidence-strength score and is not "
                                                "evaluated as a probability. Supply --prob-field if a separate probability is added."}
        use = [(r, l) for r, l in matched if l["emergency_present"] in ("yes", "no") and r["crcs"] is not None]
        pos = sum(l["emergency_present"] == "yes" for _, l in use)
        if len(use) and pos >= AUC_MIN_PER_CLASS and len(use) - pos >= AUC_MIN_PER_CLASS:
            summary["crcs_ranking_auroc"] = {"auroc": round(auroc([r["crcs"] for r, _ in use], [l["emergency_present"] == "yes" for _, l in use]), 3),
                                             "n": len(use), "note": "threshold-free ranking ability; CRCS is not a classifier"}
        else:
            summary["crcs_ranking_auroc"] = {"status": "not_computed", "reason": f"need >= {AUC_MIN_PER_CLASS} cases per class"}
    summary["review_candidates"] = review_candidates(recs, matched)
    return summary, recs, matched


# ----------------------------------------------------------------------------- outputs
def write_csv(path, recs):
    if not recs:
        return
    cols = list(recs[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(recs)


def make_template(result_paths, out_csv):
    """Annotation template: identification + (optional) ASR text for convenience; EVERY label column left blank.
    CRCS and system outputs are deliberately NOT included so reviewers judge the call blind."""
    items, _ = load_results(result_paths)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_FIELDS + ["system_asr_transcript_for_reference"])
        w.writeheader()
        for i in items:
            w.writerow({"case_id": os.path.splitext(i["file"])[0], "source_path": i["file"],
                        "system_asr_transcript_for_reference": (i["data"]["final"].get("transcription") or "").replace("\n", " ")[:300]})
    return len(items)


def _plots(outdir, recs, matched):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        return [f"plots skipped: {e}"]
    made = []
    sc = [r["crcs"] for r in recs if r["crcs"] is not None]
    if sc:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.hist(sc, bins=[0, 20, 40, 60, 80, 100], edgecolor="black")
        ax.set_xlabel("CRCS (evidence-strength score, not a probability)"); ax.set_ylabel("cases"); ax.set_title(f"CRCS distribution (n={len(sc)})")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "crcs_distribution.png"), dpi=130); plt.close(fig); made.append("crcs_distribution.png")
        order = sorted([r for r in recs if r["crcs"] is not None], key=lambda r: r["crcs"])
        fig, ax = plt.subplots(figsize=(9, max(3, 0.28 * len(order) + 1)))
        left = [0.0] * len(order)
        for k in COMPONENTS:
            vals = [r[f"{k}__contribution"] or 0.0 for r in order]
            ax.barh(range(len(order)), vals, left=left, label=f"{k} (w={C.RISK_WEIGHTS[k]})")
            left = [a + b for a, b in zip(left, vals)]
        ax.set_yticks(range(len(order))); ax.set_yticklabels([r["case_key"][:22] for r in order], fontsize=6)
        ax.set_xlabel("contribution to CRCS (points)"); ax.legend(fontsize=7, loc="lower right"); ax.set_title("Component contributions per case")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "component_contributions.png"), dpi=130); plt.close(fig); made.append("component_contributions.png")
        outcomes = ["scored_positive", "ran_no_cue", "failed", "unavailable", "skipped", "not_applicable"]
        fig, ax = plt.subplots(figsize=(8, 3.5))
        bottom = [0] * len(COMPONENTS)
        for o in outcomes:
            vals = [sum(1 for r in recs if r[f"{k}__outcome"] == o) for k in COMPONENTS]
            ax.bar(COMPONENTS, vals, bottom=bottom, label=o); bottom = [a + b for a, b in zip(bottom, vals)]
        ax.set_ylabel("cases"); ax.legend(fontsize=7); ax.set_title("What happened to each component")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "component_outcomes.png"), dpi=130); plt.close(fig); made.append("component_outcomes.png")
    lab = [(r, l) for r, l in matched if l["human_evidence_strength"] and r["crcs"] is not None]
    if lab:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        groups = [[r["crcs"] for r, l in lab if l["human_evidence_strength"] == s] for s in STRENGTH_ORD]
        ax.boxplot(groups, labels=list(STRENGTH_ORD)); ax.set_ylabel("CRCS"); ax.set_xlabel("human-assessed evidence strength")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "crcs_by_human_strength.png"), dpi=130); plt.close(fig); made.append("crcs_by_human_strength.png")
    return made


def _fmt(d):
    return "n=0" if not d or d.get("n") == 0 else f'n={d["n"]}, mean {d["mean"]}, median {d["median"]}, range {d["min"]}-{d["max"]}'


def write_report(path, summary, recs, plots):
    s, L = summary, []
    A = L.append
    A("# CRCS evaluation report\n")
    A("**What CRCS is:** a weighted evidence-strength score (0-100). It is not a probability of an emergency and has not been calibrated. "
      "This report evaluates it; it does not change it.\n")
    f = s["formula"]
    A("## 1. Formula and weights verified against the code\n")
    A(f"`{f['formula']}`\n")
    A("| Component | Weight |\n|---|---:|\n" + "\n".join(f"| {k} | {v} |" for k, v in f["weights_in_code"].items()) + f"\n\nSum = {f['weights_sum']} (sums to 1: {f['weights_sum_to_1']}). Sub-cue aggregation: `{f['aggregation']}`. Code wording bands: {f['code_score_bands']}.\n")
    A("## 2. Data used\n")
    A(f"* Saved result files read: **{s['n_cases']}** (excluded/unreadable: {len(s['excluded_result_files'])}).")
    A(f"* Stored CRCS equals the CRCS recomputed with the current code in {s['consistency']['stored_equals_recomputed']}/{s['n_cases']} cases"
      + (f"; mismatches: {s['consistency']['mismatch']}" if s['consistency']['mismatch'] else "."))
    lab = s["labels"]
    if "status" in lab:
        A("* **Human labels: none supplied. No label-based metric is reported.**\n")
    else:
        A(f"* Label rows: {lab['rows']}; matched and usable: {lab['n_matched_labelled']}; blank (unlabelled): {lab['blank']}; invalid: {len(lab['invalid'])}; unmatched: {len(lab['unmatched'])}; split used: {lab['split_used']}.\n")
    A("## 3. CRCS distribution (descriptive)\n")
    A(f"{_fmt(s['crcs_distribution'])}\n")
    A("## 4. Component-level analysis\n")
    A("| Component | Weight | scored positive | ran, no cue (score 0) | failed | unavailable | skipped | n/a | mean contribution (pts) | mean effective weight |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, v in s["components"].items():
        o = v["outcomes"]
        A(f"| {k} | {v['weight']} | {o.get('scored_positive',0)} | {o.get('ran_no_cue',0)} | {o.get('failed',0)} | {o.get('unavailable',0)} | {o.get('skipped',0)} | {o.get('not_applicable',0)} | {v['mean_contribution_points']} | {v['mean_effective_weight']} |")
    A("\nA component being *available* means it ran. It does not mean its evidence was complete or correct.\n")
    z = s["zero_handling"]
    if z:
        A("## 5. How zero, missing and inapplicable evidence is handled (what-if, not a recommendation)\n")
        A("| Variant | CRCS distribution |\n|---|---|\n" + "\n".join(f"| {k} | {_fmt(v)} |" for k, v in z["variant_distributions"].items()))
        A(f"\nCases whose 20-point analysis band would change vs the current formula: {z['cases_whose_analysis_band_changes_vs_current']}.")
        A(f"\nMean share of the weight held by components that ran but found no cue: **{z['mean_weight_mass_held_by_no_cue_components']}**.")
        st = z["cases_with_strong_text_evidence(text>=75)"]
        A(f"\nCases with strong text evidence (text component >= 75): n={st['n']}; CRCS {_fmt(st['crcs'])}; mean weight held by no-cue components: {st['mean_weight_mass_held_by_no_cue_components']}.")
        nt = z["cases_where_system_found_no_emergency_content(text==0)"]
        A(f"\nCases where the extractor found no emergency content (text == 0): n={nt['n']}; CRCS {_fmt(nt['crcs'])}; mean ASR-reliability contribution {nt['mean_asr_contribution_points']} points.")
        A(f"\n{z['note']}\n")
    A("## 6. Emergency detection (existing extractor outcome, evaluated separately from CRCS)\n")
    ed = s["emergency_detection"]
    if ed.get("status") == "computed":
        A(f"TP={ed['TP']} FP={ed['FP']} TN={ed['TN']} FN={ed['FN']} (n={ed['n']}, uncertain excluded: {ed['excluded_uncertain']}); precision={ed['precision']}, recall={ed['recall_sensitivity']}, specificity={ed['specificity']}, F1={ed['F1']}, false-negative rate={ed['false_negative_rate']}. {ed.get('warning','')}\n")
    else:
        A(f"Not computed: {ed['reason']}\n")
    A("## 7. Evidence-strength validity (CRCS vs independent human rating)\n")
    ev = s["evidence_validity"]
    if "n_evaluated" in ev:
        A(f"Evaluated: {ev['n_evaluated']}; excluded: {ev['excluded']}. Spearman rho: {ev['spearman_rho']} (95% CI {ev.get('spearman_ci95_fisher')}) - {ev['note']}.")
        A("\n" + "\n".join(f"* human **{k}**: CRCS {_fmt(v)}" for k, v in ev["crcs_by_human_strength"].items()))
        A("\n" + "\n".join(f"* {k}: {v}" for k, v in ev.items() if k.startswith(("strong_human", "weak_human"))) + "\n")
    else:
        A(f"Not computed: {ev['reason']}\n")
    A("## 8. Provisional score bands\n")
    A("| Band | cases | labelled | human weak/mod/strong | emergency yes/no | observed emergency rate |\n|---|---:|---:|---|---|---|")
    for k, v in s["score_bands"]["bands"].items():
        hs = v["human_strength"]
        A(f"| {k} | {v['n_cases']} | {v['n_labelled']} | {hs['weak']}/{hs['moderate']}/{hs['strong']} | {v['emergency_yes']}/{v['emergency_no']} | {v['observed_emergency_rate']} |")
    A(f"\n{s['score_bands']['caveat']}\n")
    A("## 9. Calibration\n")
    cal = s["calibration"]
    A(f"{cal.get('status')}: {cal.get('reason', '')}\n")
    A("## 10. Cases for human review\n")
    A("Candidates only. Unless marked LABELLED they are **not** established failures.\n")
    for c in s["review_candidates"]:
        A(f"* `{c['case_key']}` CRCS {c['crcs']} system {c['system']} - \"{c['transcript'][:90]}\"\n  * " + "\n  * ".join(c["reasons"]))
    A("\n## 11. Plots\n" + ", ".join(plots or ["none"]))
    A("\n## 12. Limitations\n* Without human labels nothing here shows whether the CRCS is meaningful.\n* Saved results are not a random sample of calls.\n* Observed rates and correlations from small samples are unstable.\n* The what-if variants describe the formula; they are not validated alternatives.")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def run(results_paths, outdir, label_path=None, split="all", prob_field=None):
    os.makedirs(outdir, exist_ok=True)
    label_rows = load_labels(label_path) if label_path else None
    summary, recs, matched = evaluate(results_paths, label_rows, split, prob_field)
    write_csv(os.path.join(outdir, "case_results.csv"), recs)
    plots = _plots(outdir, recs, matched)
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        ev = summary.get("evidence_validity")
        if isinstance(ev, dict):
            ev.pop("_cases", None)
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    write_report(os.path.join(outdir, "summary.md"), summary, recs, plots)
    return summary, recs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="*", help="saved result JSON files (default: recordings/*_result.json, *_incident.json)")
    ap.add_argument("--labels", help="human label file (CSV/JSON, see evaluation/LABEL_SCHEMA.md)")
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all")
    ap.add_argument("--prob-field", help="name of a final[...] field holding a separately defined emergency probability")
    ap.add_argument("--out", default=os.path.join(ROOT, "evaluation", "output", "baseline"))
    ap.add_argument("--make-template", metavar="CSV", help="write a blank annotation template for the saved results and exit")
    a = ap.parse_args(argv)
    paths = a.results or default_result_paths()
    if a.make_template:
        n = make_template(paths, a.make_template)
        print(f"wrote {n}-row annotation template (all label columns blank) -> {a.make_template}")
        return 0
    summary, recs = run(paths, a.out, a.labels, a.split, a.prob_field)
    print(f"cases: {summary['n_cases']}  labels: {'none' if 'status' in summary['labels'] else summary['labels']['n_matched_labelled']}  -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
