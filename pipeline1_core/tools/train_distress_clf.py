#!/usr/bin/env python3
"""
tools/train_distress_clf.py - a LEARNED voice-distress score (PANNs Cnn14 embedding -> PCA -> logistic regression),
evaluated on a corpus the model never saw.

    python tools\\train_distress_clf.py embed --manifest eval_data\\manifest.csv eval_data\\manifest_cremad.csv --out eval_data\\emb.npz
    python tools\\train_distress_clf.py eval  --emb eval_data\\emb.npz                   # leave-one-corpus-out report
    python tools\\train_distress_clf.py fit   --emb eval_data\\emb.npz --out models\\distress_clf.json
    python tools\\train_distress_clf.py embed --manifest eval_data\\manifest_own.csv --out eval_data\\emb_own.npz
    python tools\\train_distress_clf.py apply --model models\\distress_clf.json --emb eval_data\\emb_own.npz

Honest design notes
  * Features: the 2048-d embedding of the Cnn14 AudioSet model the project already uses, averaged over the clip. No new model.
  * Evaluation is LEAVE-ONE-CORPUS-OUT: train on some datasets, test on another (RAVDESS <-> CREMA-D). ESC-50 groups are split
    by hash. The decision threshold is picked on TRAINING negatives only (target false-alarm rate), then the realised
    recall / false-alarm rate on the unseen corpus is reported, so nothing is tuned on the test set.
  * All public data here is ACTED speech or environmental sound. A good number is a behaviour check, not proof for real calls.
  * The saved model is a plain JSON file used with numpy only (no scikit-learn needed at run time).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TARGET_FPR = (0.01, 0.03, 0.05)
PCA_DIM = 64


# ------------------------------------------------------------------------------------------------ embeddings
def embed_main(a):
    import torch
    import aeci_config as C
    from acoustic_agent import AudioStore, ensure_panns_labels, read_labels, _torch_load
    from evaluate_distress import read_csv
    from panns_inference.models import Cnn14
    ensure_panns_labels()
    rows = []
    for m in a.manifest:
        rows += read_csv(m)
    model = Cnn14(sample_rate=C.PANNS_SR, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    model.load_state_dict(_torch_load(C.PANNS_TAGGING_CKPT, "cpu")["model"])
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    print("device:", dev)
    model.to(dev).eval()
    paths, labels, sources, groups, X = [], [], [], [], []
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        try:
            wav = np.asarray(AudioStore(r["path"]).get(C.PANNS_SR), dtype=np.float32)
            if len(wav) < C.PANNS_SR:                                  # at least 1 s
                wav = np.pad(wav, (0, C.PANNS_SR - len(wav)))
            with torch.no_grad():
                e = model(torch.from_numpy(wav[None, :]).to(dev), None)["embedding"].cpu().numpy()[0]
            X.append(e)
            paths.append(r["path"]); labels.append(1 if r["label"] == "distress" else 0)
            sources.append(r["source"]); groups.append(r.get("group", ""))
        except Exception as ex:  # noqa: BLE001
            print("  skipped", r["path"], str(ex)[:80])
        if i % 50 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}  ({time.time() - t0:.0f}s)")
    np.savez(a.out, X=np.array(X, dtype=np.float32), y=np.array(labels), source=np.array(sources), group=np.array(groups),
             path=np.array(paths))
    print(f"wrote {a.out}: {len(X)} clips")
    return 0


# ------------------------------------------------------------------------------------------------ the model (numpy only)
def fit_model(X, y, pca_dim=PCA_DIM, l2=1.0, iters=600, lr=0.1, seed=0):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean, std = X.mean(0), X.std(0) + 1e-6
    Z = (X - mean) / std
    k = int(min(pca_dim, Z.shape[0] - 1, Z.shape[1]))
    _, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    comps = Vt[:k]
    P = Z @ comps.T
    ps = P.std(0) + 1e-6
    P = P / ps
    w, b = np.zeros(k), 0.0
    pos = max(y.sum(), 1.0)
    neg = max(len(y) - y.sum(), 1.0)
    sw = np.where(y == 1, 0.5 * len(y) / pos, 0.5 * len(y) / neg)       # balanced classes
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(P @ w + b)))
        g = (sw * (p - y))
        w -= lr * (P.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return {"mean": mean.tolist(), "std": std.tolist(), "comps": comps.tolist(), "ps": ps.tolist(), "w": w.tolist(), "b": float(b)}


def score(model, X):
    X = np.asarray(X, dtype=np.float64)
    P = ((X - np.array(model["mean"])) / np.array(model["std"])) @ np.array(model["comps"]).T / np.array(model["ps"])
    return 1.0 / (1.0 + np.exp(-(P @ np.array(model["w"]) + model["b"])))


def threshold_at_fpr(neg_scores, fpr):
    return float(np.quantile(neg_scores, 1.0 - fpr)) if len(neg_scores) else 0.5


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _esc_half(group):
    return int(hashlib.md5(str(group).encode()).hexdigest(), 16) % 2


def load(path):
    d = np.load(path, allow_pickle=True)
    return d["X"], d["y"], d["source"], d["group"], d["path"]


def eval_main(a):
    X, y, src, grp, _ = load(a.emb)
    speech = sorted(set(s for s in src if s != "esc50"))
    lines = ["# Learned distress score: leave-one-corpus-out", "",
             f"Features: PANNs Cnn14 embedding -> PCA({PCA_DIM}) -> logistic regression. Threshold chosen on TRAINING negatives only.", "",
             "| Test set | Clips (distress / none) | AUC | Target false alarm | Realised false alarm | Recall |", "|---|---|---|---|---|---|"]
    esc_half = np.array([_esc_half(g) if s == "esc50" else -1 for g, s in zip(grp, src)])
    for t in speech + ["esc50(half 1)"]:
        held_esc = (src == "esc50") & (esc_half == 1)
        if t == "esc50(half 1)":
            test = held_esc
        else:
            test = (src == t) | held_esc                      # unseen speech corpus + unseen sounds
        train = ~test
        if train.sum() < 20 or len(set(y[train])) < 2:
            continue
        m = fit_model(X[train], y[train])
        s_tr, s_te = score(m, X[train]), score(m, X[test])
        for fpr in TARGET_FPR:
            th = threshold_at_fpr(s_tr[y[train] == 0], fpr)
            yt = y[test]
            rec = float((s_te[yt == 1] >= th).mean()) if (yt == 1).any() else float("nan")
            fa = float((s_te[yt == 0] >= th).mean()) if (yt == 0).any() else float("nan")
            lines.append(f"| {t} | {int(yt.sum())} / {int((yt == 0).sum())} | {auc(yt, s_te):.3f} | {fpr:.0%} | {fa:.1%} | {rec:.1%} |")
    lines += ["", "Compare with distress_agent.py (rules) on the same corpora: `python tools\\evaluate_distress.py report`.",
              "Acted speech and environmental sound only; not emergency-call audio."]
    out = "\n".join(lines)
    print(out)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(out + "\n")
    return 0


def fit_main(a):
    X, y, src, grp, _ = load(a.emb)
    m = fit_model(X, y)
    s = score(m, X)
    m["thresholds"] = {f"fpr_{int(f * 100)}": threshold_at_fpr(s[y == 0], f) for f in TARGET_FPR}
    m["trained_on"] = {"clips": int(len(y)), "sources": sorted(set(src.tolist()))}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(m, f)
    print("wrote", a.out, m["thresholds"])
    return 0


def apply_main(a):
    with open(a.model, encoding="utf-8") as f:
        m = json.load(f)
    X, y, src, grp, paths = load(a.emb)
    s = score(m, X)
    th = m["thresholds"][a.level]
    for p, yy, ss in zip(paths, y, s):
        print(f"{ss:.3f} {'FLAG' if ss >= th else '    '} label={'distress' if yy else 'none'}  {os.path.basename(str(p))}")
    if (y == 1).any() and (y == 0).any():
        print(f"\nAt {a.level}: recall {float((s[y == 1] >= th).mean()):.1%}, false alarms {float((s[y == 0] >= th).mean()):.1%}, AUC {auc(y, s):.3f}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("embed"); e.add_argument("--manifest", nargs="+", required=True); e.add_argument("--out", required=True); e.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    v = sp.add_parser("eval"); v.add_argument("--emb", required=True); v.add_argument("--report", default="eval_data/distress_clf_report.md")
    f = sp.add_parser("fit"); f.add_argument("--emb", required=True); f.add_argument("--out", default="models/distress_clf.json")
    p = sp.add_parser("apply"); p.add_argument("--model", required=True); p.add_argument("--emb", required=True)
    p.add_argument("--level", default="fpr_3", choices=["fpr_1", "fpr_3", "fpr_5"])
    a = ap.parse_args(argv)
    return {"embed": embed_main, "eval": eval_main, "fit": fit_main, "apply": apply_main}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
