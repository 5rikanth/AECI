#!/usr/bin/env python3
"""
Train and evaluate the Pipeline 2 stress model.

    python train/train_stress.py all        # check -> manifest -> extract -> train -> evaluate
    python train/train_stress.py check      # datasets, GPU, paths
    python train/train_stress.py manifest
    python train/train_stress.py extract    # resumable: re-run after an interruption and it continues
    python train/train_stress.py train
    python train/train_stress.py evaluate

Data use (no test data is ever used for a choice):
    CREMA-D  speakers split 70/15/15 -> train / val / test
    ASVP-ESD actors   split 70/15/15 -> train / val / test (screams, panic, pain, crying; English speech)
    RAVDESS  never trained on        -> external test (unseen corpus, unseen actors)
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from p2 import datasets as D                                            # noqa: E402
from p2 import stress_model as SM                                       # noqa: E402
from p2.config import load_config, resolve, work_path                   # noqa: E402
from p2.features import extract_all, load_features                      # noqa: E402
from p2.runlog import Tee, gpu_line, keep_awake                         # noqa: E402

LABEL_NOTE = ("stressed = anger, fear, panic/scream, pain, crying; not stressed = neutral, calm, happy, excited, "
              "pleasure; ambiguous emotions excluded from training. Proxy labels from acted/collected emotion data.")


def paths(cfg):
    return {"manifest": work_path(cfg, "manifest.csv"), "report": work_path(cfg, "manifest_report.json"),
            "model_dir": resolve(cfg["stress_model"]["dir"]),
            "eval_dir": os.path.join(resolve(cfg["work_dir"]), "stress_eval")}


def feature_dir(cfg, slug):
    return work_path(cfg, "features", slug)


# ------------------------------------------------------------------ steps
def step_check(cfg, log):
    log("=== check ===")
    ok = True
    _rows, report = D.build_manifest(cfg["datasets"])
    for name, rep in report.items():
        log(f"  {name:8s} {json.dumps(rep)}")
        if name in ("cremad", "ravdess") and rep.get("status") != "ok":
            ok = False
    for key in ("aeci_root", "qnace_model_dir"):
        p = cfg.get(key)
        log(f"  {key}: {p} -> {'found' if p and os.path.isdir(p) else 'NOT FOUND'}")
    log("  " + gpu_line())
    if not ok:
        log("  !! CREMA-D and RAVDESS are required. Fix the paths in config.yaml.")
    return ok


def step_manifest(cfg, log):
    log("=== manifest ===")
    rows, report = D.build_manifest(cfg["datasets"])
    p = paths(cfg)
    D.write_manifest(rows, p["manifest"])
    with open(p["report"], "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    by = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = (r["dataset"], r["split"])
        by[k][0 if r["label"] == 1 else 1 if r["label"] == 0 else 2] += 1
    for (d, s), (pos, neg, unl) in sorted(by.items()):
        log(f"  {d:8s} {s:14s} stressed={pos:5d} not={neg:5d} unlabelled={unl:5d}")
    log(f"  manifest -> {p['manifest']}")
    return rows


def rows_to_extract(rows):
    """All labelled clips + unlabelled clips in the test sets (to report how ambiguous emotions are scored)."""
    return [r for r in rows if r["label"] is not None or r["split"] in ("test", "external_test")]


def step_extract(cfg, log, embedder=None):
    log("=== extract features ===")
    from p2.features import Embedder
    rows = D.read_manifest(paths(cfg)["manifest"])
    sm = cfg["stress_model"]
    emb = embedder or Embedder(sm["backbone"], sm.get("fallback_backbone"), sm.get("device", "auto"),
                               sm.get("max_seconds", 8.0), log=log)
    emb.load()
    log("  " + gpu_line())
    todo = rows_to_extract(rows)
    failed = extract_all(todo, emb, feature_dir(cfg, emb.slug), D.clip_id, log=log)
    with open(work_path(cfg, "backbone.txt"), "w") as f:
        f.write(emb.backbone)
    if failed:
        log(f"  {len(failed)} clips failed (first 5): {failed[:5]}")
    emb.unload()
    return emb.backbone


def _backbone(cfg):
    p = work_path(cfg, "backbone.txt")
    return open(p).read().strip() if os.path.exists(p) else cfg["stress_model"]["backbone"]


def _xy(rows, cfg, backbone):
    X, kept = load_features(rows, feature_dir(cfg, backbone.replace("/", "__")), D.clip_id)
    y = np.array([r["label"] for r in kept]) if kept else np.zeros(0)
    return X, y, kept


def step_train(cfg, log):
    log("=== train ===")
    backbone = _backbone(cfg)
    rows = [r for r in D.read_manifest(paths(cfg)["manifest"]) if r["label"] is not None]
    X_tr, y_tr, _ = _xy([r for r in rows if r["split"] == "train"], cfg, backbone)
    X_va, y_va, _ = _xy([r for r in rows if r["split"] == "val"], cfg, backbone)
    log(f"  train {len(y_tr)} clips ({int(y_tr.sum())} stressed)   val {len(y_va)} clips ({int(y_va.sum())} stressed)")
    if len(y_tr) < 50 or len(y_va) < 20:
        raise SystemExit("Not enough extracted features. Run the extract step first.")
    (v_auc, spec, C, clf), table = SM.select_and_fit(X_tr, y_tr, X_va, y_va, log=log)
    p_va = clf.predict_proba(SM.apply_spec(X_va, spec))[:, 1]
    thresholds = {"balanced": round(SM.youden_threshold(y_va, p_va), 4),
                  "high_precision": round(SM.threshold_at_fpr(y_va, p_va, 0.05), 4)}
    metrics = {"val": SM.binary_metrics(y_va, p_va, thresholds["balanced"])}
    path = SM.save_model(paths(cfg)["model_dir"], clf, spec, backbone, cfg["stress_model"]["max_seconds"],
                         thresholds, metrics, table, LABEL_NOTE)
    log(f"  chosen: {SM.spec_name(spec)}, C={C}, val AUC {v_auc:.4f}; thresholds {thresholds}")
    log(f"  model -> {path}")


def step_evaluate(cfg, log):
    log("=== evaluate ===")
    p = paths(cfg)
    bundle = SM.load_bundle(p["model_dir"])
    rows = D.read_manifest(p["manifest"])
    th = bundle["thresholds"]["balanced"]
    clf, spec = bundle["clf"], bundle["spec"]

    def score(sel):
        X, y, kept = _xy(sel, cfg, bundle["backbone"])
        if not kept:
            return None, None, []
        return clf.predict_proba(SM.apply_spec(X, spec))[:, 1], y, kept

    sets = {
        "CREMA-D test (unseen speakers)": lambda r: r["dataset"] == "cremad" and r["split"] == "test",
        "ASVP-ESD test (unseen actors)": lambda r: r["dataset"] == "asvp" and r["split"] == "test",
        "RAVDESS (unseen corpus)": lambda r: r["dataset"] == "ravdess",
        "ASVP-ESD screams only (test)": lambda r: r["dataset"] == "asvp" and r["split"] == "test" and (
            r["emotion"] == "fear" and r["kind"] == "nonverbal" or r["label"] == 0),
    }
    results, curves, per_emotion = {}, {}, {}
    for name, f in sets.items():
        sel = [r for r in rows if f(r)]
        probs, _y, kept = score(sel)
        if probs is None:
            log(f"  {name}: no features")
            continue
        lab = [(pp, r["label"]) for pp, r in zip(probs, kept) if r["label"] is not None]
        if lab:
            pl, yl = np.array([a for a, _ in lab]), np.array([b for _, b in lab])
            results[name] = SM.binary_metrics(yl, pl, th)
            curves[name] = (yl, pl)
            m = results[name]
            log(f"  {name:32s} n={m['n']:5d} AUC={m['auc']:.3f} bal.acc={m['balanced_accuracy']:.3f} "
                f"recall={m['recall']:.3f} specificity={m['specificity']:.3f} F1={m['f1']:.3f}")
        emo = defaultdict(list)
        for pp, r in zip(probs, kept):
            emo[f'{r["emotion"]}{" (nonverbal)" if r["kind"] == "nonverbal" else ""}'].append(float(pp))
        per_emotion[name] = {k: {"n": len(v), "mean_prob": round(float(np.mean(v)), 3),
                                 "flagged_rate": round(float(np.mean(np.array(v) >= th)), 3)} for k, v in sorted(emo.items())}

    out = {"model": {"backbone": bundle["backbone"], "features": SM.spec_name(spec), "thresholds": bundle["thresholds"],
                     "trained_at": bundle["trained_at"], "label_note": bundle["label_note"]},
           "validation": bundle["metrics"]["val"], "test": results, "per_emotion": per_emotion,
           "reference_previous_model": "Older AECI learned distress score (PANNs embedding + PCA + LR, leave-one-corpus-out): "
                                       "AUC 0.752 on CREMA-D, 0.846 on RAVDESS (different subsets; see eval_data/distress_clf_report.md)."}
    os.makedirs(p["eval_dir"], exist_ok=True)
    with open(os.path.join(p["eval_dir"], "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    _charts(curves, per_emotion, p["eval_dir"], log)
    _report(out, p["eval_dir"])
    log(f"  results -> {p['eval_dir']}")
    return out


def _charts(curves, per_emotion, out_dir, log):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
    except Exception as e:  # noqa: BLE001
        log(f"  charts skipped: {e}")
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {SM.auc(y, p):.2f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("Stress model ROC")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "roc.png"), dpi=150); plt.close(fig)
    name = "RAVDESS (unseen corpus)" if "RAVDESS (unseen corpus)" in per_emotion else next(iter(per_emotion), None)
    if name:
        items = per_emotion[name]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(list(items), [v["mean_prob"] for v in items.values()], color="#4a78a8")
        ax.set_ylabel("mean P(stressed)"); ax.set_ylim(0, 1); ax.set_title(f"Stress probability by emotion: {name}")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "by_emotion.png"), dpi=150); plt.close(fig)


def _report(out, out_dir):
    L = ["# Pipeline 2 stress model: evaluation", "",
         f"Backbone: `{out['model']['backbone']}` (frozen), features: {out['model']['features']}, "
         f"classifier: standardised logistic regression. Thresholds (chosen on validation speakers): "
         f"{out['model']['thresholds']}.", "", f"Labels: {out['model']['label_note']}", "",
         "| Test set | Clips | AUC | Balanced acc. | Recall | Specificity | F1 |", "|---|---|---|---|---|---|---|"]
    v = out["validation"]
    L.append(f"| Validation (model selection) | {v['n']} | {v['auc']} | {v['balanced_accuracy']} | {v['recall']} | "
             f"{v['specificity']} | {v['f1']} |")
    for k, m in out["test"].items():
        L.append(f"| {k} | {m['n']} | {m['auc']} | {m['balanced_accuracy']} | {m['recall']} | {m['specificity']} | {m['f1']} |")
    L += ["", "## Mean stress probability by emotion (includes emotions never trained on)", ""]
    for name, items in out["per_emotion"].items():
        L.append(f"**{name}**: " + ", ".join(f"{k} {v['mean_prob']} (n={v['n']})" for k, v in items.items()))
        L.append("")
    L += ["## Notes", "", f"- Reference: {out['reference_previous_model']}",
          "- RAVDESS is never used for training or for any choice: it measures generalisation to a new corpus.",
          "- Labels are a stress proxy from acted/collected emotion audio, not measured stress. Real-stress test: VerBIO "
          "(pending access).", "- Not calibrated: P(stressed) is a classifier score, not a probability of an emergency."]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["all", "check", "manifest", "extract", "train", "evaluate"])
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    log = Tee(os.path.join(resolve(cfg["logs_dir"]), "train_latest.log"))
    log(f"===== train_stress {a.step} =====")
    keep_awake(True)
    try:
        if a.step in ("all", "check"):
            if not step_check(cfg, log) and a.step == "all":
                raise SystemExit(1)
        if a.step in ("all", "manifest"):
            step_manifest(cfg, log)
        if a.step in ("all", "extract"):
            step_extract(cfg, log)
        if a.step in ("all", "train"):
            step_train(cfg, log)
        if a.step in ("all", "evaluate"):
            step_evaluate(cfg, log)
        log("===== done =====")
    except SystemExit:
        raise
    except Exception:
        import traceback
        log("!!!!! ERROR !!!!!\n" + traceback.format_exc())
        raise SystemExit(1)
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
