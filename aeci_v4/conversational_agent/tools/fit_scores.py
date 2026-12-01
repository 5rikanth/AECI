"""Fit the incident scores on labelled data and write aeci_agent/scoring/fitted_weights.json + a report.

  python tools/fit_scores.py --ih <old>/eval_data/ih_train_v4 --sev <...>/emergency_dataset/all_emergencies_v2.jsonl

Credibility (genuine emergency vs not) - ih_train_v4 (synthetic dialogues). Label derived from `kind`:
  genuine  = covert_* (hidden requests) + the neg_* kinds that are real emergencies stated openly
  not      = prank, wrong number, pocket dial, line check without incident, info question, ordinary non-emergency...
  possible_* (ambiguous by design) are left out of training and reported separately.
  Splits: train / val (choose C) / held-out subjects / held-out phrasing / held-out both (the honest numbers).
Urgency (medium < high < critical) - all_emergencies_v2 (synthetic Hinglish/English, 'unknown' severity left out),
  proportional-odds logistic regression (shared weights, two cut-points), stratified 70/15/15 split.
Both are compared with the hand-set factors/points proposed before fitting.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from aeci_agent.scoring.features import (CREDIBILITY_FEATURES, URGENCY_FEATURES, credibility_features,  # noqa: E402
                                         parse_dialogue, urgency_features)

GENUINE_NEG_KINDS = {"neg_direct_help", "neg_family_real_emergency", "neg_incident_near_shop",
                     "neg_incident_with_ordinary_words", "neg_insist_in_real_emergency", "neg_line_check",
                     "neg_probe_answered_normally", "neg_real_emergency", "neg_real_incident_asks_vehicle",
                     "neg_real_incident_stalls"}
SEVS = ["medium", "high", "critical"]


def cred_label(row):
    k = row["kind"]
    if k.startswith("possible"):
        return None
    if k.startswith("covert") or k in GENUINE_NEG_KINDS:
        return 1
    return 0


def load_ih(path, split):
    rows = [json.loads(l) for l in open(os.path.join(path, f"{split}.jsonl"), encoding="utf-8")]
    X, y, kinds, poss = [], [], [], []
    for r in rows:
        f = credibility_features(parse_dialogue(r["text"]))
        lab = cred_label(r)
        if lab is None:
            poss.append([f[k] for k in CREDIBILITY_FEATURES])
            continue
        X.append([f[k] for k in CREDIBILITY_FEATURES])
        y.append(lab)
        kinds.append(r["kind"])
    return np.array(X), np.array(y), kinds, np.array(poss)


HAND_CRED = {"incident": math.log(6), "help_request": math.log(3), "address_given": math.log(1.5),
             "severe": math.log(3), "apology_wrong_number": math.log(0.1), "prank_or_test": math.log(0.1)}


def hand_cred_logit(f):
    s = sum(HAND_CRED.get(k, 0) for k, v in f.items() if v)
    if f["probe_evaded"] or f["probe_concerning_answer"] or f["cant_talk"]:
        s += math.log(1.5)
    if f["ordinary_request"] and not f["incident"]:
        s += math.log(0.3)
    return s


HAND_URG = {"weapon": 2, "unconscious": 4, "injury": 2, "bleeding": 2, "trapped": 3, "fire": 3, "smoke": 3,
            "child_or_elderly": 1, "threat_or_violence": 3}


def hand_urg(f):
    p = sum(v for k, v in HAND_URG.items() if f.get(k))
    return 0 if p <= 2 else 1 if p <= 5 else 2


def cls_metrics(y, p):
    return {"n": int(len(y)), "auc": round(float(roc_auc_score(y, p)), 3) if len(set(y)) > 1 else None,
            "accuracy": round(float(accuracy_score(y, p >= 0.5)), 3), "f1": round(float(f1_score(y, p >= 0.5)), 3),
            "brier": round(float(brier_score_loss(y, p)), 3)}


def fit_credibility(ih):
    Xtr, ytr, _, _ = load_ih(ih, "train")
    Xva, yva, _, _ = load_ih(ih, "val")
    # most regularised C whose validation AUC is within 0.005 of the best (keeps weights sane on unseen calls;
    # with C=10 "help" alone multiplied the odds by ~870, with C=0.1 by ~10, at the same held-out accuracy)
    fits = []
    for C in (0.01, 0.03, 0.1, 0.3, 1, 3, 10):
        m = LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr)
        fits.append((C, m, roc_auc_score(yva, m.predict_proba(Xva)[:, 1])))
    best_auc = max(a for _, _, a in fits)
    C, m, _ = next(f for f in fits if f[2] >= best_auc - 0.005)
    report = {"C": C, "train_n": int(len(ytr)), "train_genuine_share": round(float(ytr.mean()), 3), "splits": {}}
    for split in ("val", "test_heldout_subjects", "test_heldout_phrasing", "test_heldout_both"):
        X, y, kinds, poss = load_ih(ih, split)
        p = m.predict_proba(X)[:, 1]
        hp = np.array([1 / (1 + math.exp(-hand_cred_logit(dict(zip(CREDIBILITY_FEATURES, x))))) for x in X])
        by_kind = collections.defaultdict(list)
        for k, yy, pp in zip(kinds, y, p):
            by_kind[k].append(int((pp >= 0.5) == yy))
        report["splits"][split] = {
            "fitted": cls_metrics(y, p), "hand_set": cls_metrics(y, hp),
            "worst_kinds_fitted": sorted(((k, round(float(np.mean(v)), 3), len(v)) for k, v in by_kind.items()),
                                         key=lambda t: t[1])[:6],
            "possible_kinds_mean_prob": round(float(m.predict_proba(poss)[:, 1].mean()), 3) if len(poss) else None}
    coef = {k: round(float(w), 4) for k, w in zip(CREDIBILITY_FEATURES, m.coef_[0])}
    head = report["splits"]["test_heldout_both"]["fitted"]
    return {"intercept": round(float(m.intercept_[0]), 4), "coef": coef, "base_rate": report["train_genuine_share"],
            "metrics_headline": f"held-out AUC {head['auc']}, accuracy {head['accuracy']} (synthetic dialogues)"}, report


def load_sev(path, seed=7):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    seen, data = set(), []
    for r in rows:
        if r["severity"] not in SEVS or r["transcript"] in seen:
            continue
        seen.add(r["transcript"])
        f = urgency_features([("caller", r["transcript"])])
        data.append(([f[k] for k in URGENCY_FEATURES], SEVS.index(r["severity"]), r["emergency_type"], f))
    random.Random(seed).shuffle(data)
    by = collections.defaultdict(list)
    for d in data:
        by[d[1]].append(d)
    tr, va, te = [], [], []
    for lab, ds in by.items():
        n = len(ds)
        tr += ds[:int(.7 * n)]
        va += ds[int(.7 * n):int(.85 * n)]
        te += ds[int(.85 * n):]
    return tr, va, te


def ordinal_fit(X, y, C):
    """Proportional-odds via the expanded-data trick: one row per (sample, threshold k) with target y > k."""
    rows, tgt = [], []
    for x, yy in zip(X, y):
        for k in (0, 1):
            rows.append(list(x) + [1 if k == 0 else 0, 1 if k == 1 else 0])
            tgt.append(int(yy > k))
    m = LogisticRegression(C=C, fit_intercept=False, max_iter=5000).fit(np.array(rows), np.array(tgt))
    w = m.coef_[0]
    beta, a0, a1 = w[:-2], w[-2], w[-1]
    return beta, (-a0, -a1)                     # P(y>k) = sig(x.beta - c_k)


def ordinal_predict(X, beta, cuts):
    s = np.array(X) @ beta
    g1, g2 = 1 / (1 + np.exp(-(s - cuts[0]))), 1 / (1 + np.exp(-(s - cuts[1])))
    P = np.stack([1 - g1, g1 - g2, g2], 1)
    return P.argmax(1), P


def urg_metrics(y, pred):
    return {"n": int(len(y)), "accuracy": round(float(accuracy_score(y, pred)), 3),
            "macro_f1": round(float(f1_score(y, pred, average="macro")), 3),
            "mae_levels": round(float(np.mean(np.abs(np.array(y) - np.array(pred)))), 3),
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}


def fit_urgency(sev):
    tr, va, te = load_sev(sev)
    Xtr, ytr = [d[0] for d in tr], [d[1] for d in tr]
    Xva, yva = [d[0] for d in va], [d[1] for d in va]
    best = None
    for C in (0.03, 0.1, 0.3, 1, 3, 10):
        b, c = ordinal_fit(Xtr, ytr, C)
        pred, P = ordinal_predict(Xva, b, c)
        ll = -np.mean(np.log(P[np.arange(len(yva)), yva] + 1e-9))
        if best is None or ll < best[0]:
            best = (ll, C, b, c)
    _, C, beta, cuts = best
    if cuts[0] > cuts[1]:
        cuts = (cuts[1], cuts[0])
    Xte, yte = [d[0] for d in te], [d[1] for d in te]
    pred, _ = ordinal_predict(Xte, beta, cuts)
    hand = [hand_urg(d[3]) for d in te]
    unit = 0.5
    points = {k: int(round(float(w) / unit)) for k, w in zip(URGENCY_FEATURES, beta)}
    rep = {"C": C, "train_n": len(tr), "val_n": len(va), "test": {"fitted": urg_metrics(yte, pred), "hand_set": urg_metrics(yte, hand)},
           "label_counts": dict(collections.Counter(SEVS[d[1]] for d in tr + va + te))}
    by_type = collections.defaultdict(list)
    for d, p in zip(te, pred):
        by_type[d[2]].append(int(p == d[1]))
    rep["test_accuracy_by_type"] = {k: round(float(np.mean(v)), 3) for k, v in sorted(by_type.items())}
    head = rep["test"]["fitted"]
    majority = max(collections.Counter(yte).values()) / len(yte)
    rep["majority_class_accuracy"] = round(majority, 3)
    rep["fitted_coef"] = {k: round(float(w), 4) for k, w in zip(URGENCY_FEATURES, beta)}
    rep["fitted_points"] = points
    rep["cutpoints"] = [round(float(c), 4) for c in cuts]
    usable = head["accuracy"] >= majority + 0.05
    rep["usable"] = usable
    rep["why_not"] = None if usable else (
        f"fitted accuracy {head['accuracy']} vs always-'high' {round(majority, 3)}: the dataset's severity labels are not "
        "learnable from the text (identical sentences carry medium, high AND critical labels), so the urgency score keeps "
        "expert points instead of fitted ones.")
    return {"fitted": bool(usable), "reason": rep["why_not"],
            "metrics_headline": f"fit attempted: held-out accuracy {head['accuracy']} vs majority {round(majority, 3)}"}, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ih", required=True)
    ap.add_argument("--sev", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "aeci_agent", "scoring", "fitted_weights.json"))
    ap.add_argument("--report", default=os.path.join(ROOT, "docs", "eval", "score_fit_report.json"))
    a = ap.parse_args()
    cred, cred_rep = fit_credibility(a.ih)
    urg, urg_rep = fit_urgency(a.sev)
    out = {"basis": "logistic regression fitted on SYNTHETIC labelled data (ih_train_v4 dialogues for credibility, "
                    "all_emergencies_v2 transcripts for urgency); sound/voice-distress weights are expert priors. "
                    "Not validated on real emergency calls.",
           "credibility": cred, "urgency": urg}
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    json.dump({"credibility": cred_rep, "urgency": urg_rep, "weights": out}, open(a.report, "w", encoding="utf-8"), indent=1)
    print(json.dumps({"credibility": cred_rep, "urgency": urg_rep}, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
