#!/usr/bin/env python3
"""
Comparative study: the SAME audio through Pipeline 1 (current AECI: ASR -> LLM -> IES) and Pipeline 2
(voice-only), plus the fused score (Pipeline 2 integrated into Pipeline 1's scoring).

    python compare/compare_pipelines.py --preset ravdess --per-class 50
    python compare/compare_pipelines.py --preset asvp_test --per-class 40
    python compare/compare_pipelines.py --manifest my_clips.csv          # columns: path[,label][,group]
    python compare/compare_pipelines.py --preset ravdess --skip-p1       # Pipeline 2 only (fast)

Runs Pipeline 2 over every clip first, frees its GPU memory, then runs Pipeline 1 (so the two never share the
6 GB GPU). Results are cached per clip: re-running continues where it stopped.
Outputs (work/compare/<name>/): results.csv, metrics.json, report.md, roc.png, scores.png, decisions.png
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from p2 import datasets as D                                           # noqa: E402
from p2.audio import load_16k, write_wav                               # noqa: E402
from p2.config import add_aeci_to_path, load_config, resolve, work_path  # noqa: E402
from p2.fusion import ESCALATE, MONITOR, NO_ACTION                     # noqa: E402
from p2.runlog import Tee, gpu_line, keep_awake                        # noqa: E402
from p2.scoring import fuse_with_ies                                   # noqa: E402

SYSTEMS = ["pipeline1", "pipeline2", "fused"]
NAMES = {"pipeline1": "Pipeline 1 (ASR + LLM, IES)", "pipeline2": "Pipeline 2 (voice only)",
         "fused": "Fused (P1 IES + P2 voice)"}


# ------------------------------------------------------------------ clip selection
def select_clips(cfg, preset, per_class, seed=7, manifest=None):
    if manifest:
        rows = []
        with open(manifest, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                lab = r.get("label")
                rows.append({"path": r["path"], "label": int(lab) if lab not in (None, "") else None,
                             "group": r.get("group") or "custom", "emotion": r.get("emotion", "")})
        return rows
    m = D.read_manifest(work_path(cfg, "manifest.csv"))
    if preset == "ravdess":
        pool = [r for r in m if r["dataset"] == "ravdess" and r["label"] is not None]
    elif preset == "asvp_test":
        pool = [r for r in m if r["dataset"] == "asvp" and r["split"] == "test" and r["label"] is not None]
    elif preset in ("cremad_test", "cremad_val", "asvp_val"):
        ds, sp = preset.split("_")
        pool = [r for r in m if r["dataset"] == ds and r["split"] == sp and r["label"] is not None]
    else:
        raise SystemExit(f"unknown preset {preset}")
    rng = random.Random(seed)
    out = []
    for lab in (1, 0):
        cls = [r for r in pool if r["label"] == lab]
        rng.shuffle(cls)
        out += cls[:per_class]
    return [{"path": r["path"], "label": r["label"], "group": r["dataset"],
             "emotion": r["emotion"] + (" (nonverbal)" if r.get("kind") == "nonverbal" else "")} for r in out]


def stable_id(path):
    import zlib
    return os.path.splitext(os.path.basename(path))[0] + "_" + format(zlib.crc32(os.path.abspath(path).encode()), "08x")


def _load_cache(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def _save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, default=str)
    os.replace(tmp, path)


# ------------------------------------------------------------------ runs
def run_p2(cfg, clips, cache_dir, log):
    from p2.voice_analyser import VoiceAnalyser
    todo = [c for c in clips if not os.path.exists(os.path.join(cache_dir, stable_id(c["path"]) + ".p2.json"))]
    log(f"[P2] {len(clips)} clips, {len(todo)} to run")
    if not todo:
        return
    va = VoiceAnalyser(cfg, log=log).load()
    log("  " + gpu_line())
    for i, c in enumerate(todo, 1):
        t = time.time()
        try:
            r = va.analyze_file(c["path"])
            rec = {"voice_score": r["result"]["voice_score"], "decision": r["result"]["decision"],
                   "reasons": r["result"]["reasons"], "triggers": r["result"]["triggers"],
                   "cues": {x["name"]: x["strength"] for x in r["cues"]},
                   "stress_prob": (r.get("stress") or {}).get("prob"),
                   "stress_thresholds": [(r.get("stress") or {}).get("threshold"), (r.get("stress") or {}).get("high_threshold")],
                   "latency_s": round(time.time() - t, 2)}
        except Exception as e:  # noqa: BLE001
            rec = {"error": f"{type(e).__name__}: {e}"}
        _save(os.path.join(cache_dir, stable_id(c["path"]) + ".p2.json"), rec)
        if i % 10 == 0 or i == len(todo):
            log(f"  [P2] {i}/{len(todo)}")
    va.unload()
    log("  P2 unloaded. " + gpu_line())


def run_p1(cfg, clips, cache_dir, log):
    todo = [c for c in clips if not os.path.exists(os.path.join(cache_dir, stable_id(c["path"]) + ".p1.json"))]
    log(f"[P1] {len(clips)} clips, {len(todo)} to run")
    if not todo:
        return
    os.environ.setdefault("AECI_ASR_DEVICE", "cpu")       # same policy as the live bridge: ASR on CPU, LLM on GPU
    add_aeci_to_path(cfg)
    from aeci_pipeline import AECIPipeline
    pipe = AECIPipeline(verbose=False)
    pipe.load_all()
    log("  " + gpu_line())
    masters = os.path.join(cache_dir, "_masters")
    os.makedirs(masters, exist_ok=True)
    for i, c in enumerate(todo, 1):
        t = time.time()
        try:
            mp = os.path.join(masters, stable_id(c["path"]) + ".wav")
            if not os.path.exists(mp):
                write_wav(mp, load_16k(c["path"]))
            res = pipe.run_audio(mp, audio_info={"master_path": mp, "original_path": c["path"]}, save=False)
            comp = (res.get("risk") or {}).get("composite") or {}
            asr = ((res.get("stages") or {}).get("asr") or {}).get("data") or {}
            final = res.get("final") or {}
            rec = {"ies": comp.get("score"), "band": comp.get("band"), "transcript": asr.get("text") or "",
                   "emergency_type": final.get("emergency_type") or final.get("type"),
                   "service": final.get("recommended_service") or final.get("service"),
                   "strongest": [e.get("fact") for e in comp.get("strongest_evidence") or []],
                   "errors": res.get("errors"), "latency_s": round(time.time() - t, 2)}
        except Exception as e:  # noqa: BLE001
            rec = {"error": f"{type(e).__name__}: {e}"}
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
        _save(os.path.join(cache_dir, stable_id(c["path"]) + ".p1.json"), rec)
        log(f"  [P1] {i}/{len(todo)}  IES={rec.get('ies')}  {rec.get('latency_s', '')}s  {rec.get('error', '')}")


# ------------------------------------------------------------------ analysis
def _stress_thresholds(cfg):
    try:
        from p2.stress_model import load_bundle
        t = load_bundle(resolve(cfg["stress_model"]["dir"]))["thresholds"]
        return t["balanced"], t["high_precision"]
    except Exception:  # noqa: BLE001
        return 0.5, 0.8


def rescore_p2(rec, cfg, thresholds=None):
    """Recompute Pipeline 2's score and decision from the cached cue strengths with the CURRENT config,
    so changed weights / thresholds apply without re-running any model."""
    from p2 import fusion as F
    if not rec or rec.get("error") or not isinstance(rec.get("cues"), dict):
        return rec
    W = cfg["fusion"]["weights"]
    cues = [{"name": n, "label": F.CUE_TEXT[n], "strength": rec["cues"].get(n), "weight": float(W.get(n, 0.0)),
             "detail": n, "available": rec["cues"].get(n) is not None} for n in F.CUE_TEXT]
    stress = None
    p = rec.get("stress_prob")
    if p is not None:
        th, hi = (rec.get("stress_thresholds") or [None, None])
        if th is None or hi is None:
            th, hi = thresholds or (0.5, 0.8)
        stress = {"status": "ok", "prob": p, "threshold": th, "strongly_stressed": p >= hi}
    d = F.decide(cues, cfg, stress)
    return dict(rec, voice_score=d["voice_score"], decision=d["decision"], triggers=d["triggers"],
                reasons=[r.split(" (")[0] for r in d["reasons"]])


def collect(cfg, clips, cache_dir):
    rows = []
    thresholds = _stress_thresholds(cfg)
    for c in clips:
        p1 = _load_cache(os.path.join(cache_dir, stable_id(c["path"]) + ".p1.json")) or {}
        p2 = rescore_p2(_load_cache(os.path.join(cache_dir, stable_id(c["path"]) + ".p2.json")) or {}, cfg, thresholds)
        fused = fuse_with_ies(p1.get("ies"), p2.get("voice_score"), cfg, voice_decision=p2.get("decision"))
        rows.append({"path": c["path"], "group": c.get("group"), "emotion": c.get("emotion", ""), "label": c.get("label"),
                     "p1_score": p1.get("ies"), "p1_decision": fused["pipeline1_decision"] if p1.get("ies") is not None else None,
                     "p2_score": p2.get("voice_score"), "p2_decision": p2.get("decision"),
                     "fused_score": fused["fused_score"] if p1.get("ies") is not None else None,
                     "fused_decision": fused["fused_decision"] if p1.get("ies") is not None else None,
                     "p1_latency_s": p1.get("latency_s"), "p2_latency_s": p2.get("latency_s"),
                     "stress_prob": p2.get("stress_prob"), "p2_reasons": " | ".join(p2.get("reasons") or []),
                     "p1_transcript": p1.get("transcript", ""), "p1_error": p1.get("error", ""), "p2_error": p2.get("error", "")})
    return rows


def metrics(rows):
    from sklearn.metrics import roc_auc_score
    out = {}
    for s, sc, dc in (("pipeline1", "p1_score", "p1_decision"), ("pipeline2", "p2_score", "p2_decision"),
                      ("fused", "fused_score", "fused_decision")):
        r = [x for x in rows if x[sc] is not None and x["label"] is not None]
        if not r:
            out[s] = {"n": 0}
            continue
        y = np.array([x["label"] for x in r])
        p = np.array([x[sc] for x in r], dtype=float)
        m = {"n": len(r), "positives": int(y.sum())}
        m["auc"] = round(float(roc_auc_score(y, p)), 4) if len(set(y.tolist())) == 2 else None
        for name, flag in (("flag_monitor_or_escalate", (MONITOR, ESCALATE)), ("escalate_only", (ESCALATE,))):
            pred = np.array([x[dc] in flag for x in r]).astype(int)
            tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
            fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            spec = tn / (tn + fp) if tn + fp else 0.0
            m[name] = {"recall": round(rec, 3), "specificity": round(spec, 3), "precision": round(prec, 3),
                       "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
                       "balanced_accuracy": round((rec + spec) / 2, 3), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
        m["decisions"] = {d: int(sum(1 for x in r if x[dc] == d)) for d in (ESCALATE, MONITOR, NO_ACTION)}
        m["mean_score_stressed"] = round(float(p[y == 1].mean()), 1) if (y == 1).any() else None
        m["mean_score_not_stressed"] = round(float(p[y == 0].mean()), 1) if (y == 0).any() else None
        out[s] = m
    for s, col in (("pipeline1", "p1_latency_s"), ("pipeline2", "p2_latency_s")):
        v = [x[col] for x in rows if x[col] is not None]
        if v and s in out:
            out[s]["median_latency_s"] = round(float(np.median(v)), 2)
    return out


def charts(rows, out_dir, log):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
    except Exception as e:  # noqa: BLE001
        log(f"charts skipped: {e}")
        return
    cols = {"pipeline1": "p1_score", "pipeline2": "p2_score", "fused": "fused_score"}
    fig, ax = plt.subplots(figsize=(6, 5))
    for s, c in cols.items():
        r = [x for x in rows if x[c] is not None and x["label"] is not None]
        y = [x["label"] for x in r]
        if len(set(y)) == 2:
            fpr, tpr, _ = roc_curve(y, [x[c] for x in r])
            from sklearn.metrics import roc_auc_score
            ax.plot(fpr, tpr, label=f"{NAMES[s]} (AUC {roc_auc_score(y, [x[c] for x in r]):.2f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("Same audio, three systems")
    ax.legend(fontsize=7, loc="lower right"); fig.tight_layout(); fig.savefig(os.path.join(out_dir, "roc.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    data, labels = [], []
    for s, c in cols.items():
        for lab, nm in ((1, "distress"), (0, "calm")):
            v = [x[c] for x in rows if x[c] is not None and x["label"] == lab]
            if v:
                data.append(v); labels.append(f"{s.replace('pipeline', 'P')}\n{nm}")
    if data:
        ax.boxplot(data)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("score (0-100)"); ax.set_title("Score distributions by true label")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "scores.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    dcols = {"pipeline1": "p1_decision", "pipeline2": "p2_decision", "fused": "fused_decision"}
    x = np.arange(len(dcols))
    bottom = np.zeros(len(dcols))
    for d, colr in ((ESCALATE, "#c0392b"), (MONITOR, "#e6a23c"), (NO_ACTION, "#7f8c8d")):
        h = np.array([sum(1 for r in rows if r[c] == d and r["label"] == 1) for c in dcols.values()])
        ax.bar(x, h, bottom=bottom, color=colr, label=d); bottom += h
    ax.set_xticks(x); ax.set_xticklabels([NAMES[s] for s in dcols], fontsize=8)
    ax.set_ylabel("distress clips"); ax.set_title("Decisions on the distress clips"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "decisions.png"), dpi=150); plt.close(fig)


def report(name, rows, m, out_dir, cfg):
    L = [f"# Comparative study: {name}", "",
         f"{len(rows)} clips, each sent unchanged to both pipelines. Label 1 = distress/stress (anger, fear, scream, "
         "pain, crying), 0 = calm (neutral, calm, happy).", "",
         "| System | Clips | AUC | Flagged: recall | Flagged: specificity | Escalate: recall | Escalate: specificity | Median latency |",
         "|---|---|---|---|---|---|---|---|"]
    for s in SYSTEMS:
        x = m.get(s, {})
        if not x.get("n"):
            L.append(f"| {NAMES[s]} | 0 | - | - | - | - | - | - |")
            continue
        f, e = x["flag_monitor_or_escalate"], x["escalate_only"]
        L.append(f"| {NAMES[s]} | {x['n']} | {x['auc']} | {f['recall']} | {f['specificity']} | {e['recall']} | "
                 f"{e['specificity']} | {x.get('median_latency_s', '-')} s |")
    L += ["", "Flagged = MONITOR or ESCALATE. Thresholds: Pipeline 2 voice score "
          f"{cfg['decision']}; Pipeline 1 and fused IES {cfg['integration']}.", "",
          "## How to read this", "",
          "- Pipeline 1 decides from WHAT is said (ASR -> LLM extraction -> Incident Evidence Strength) plus PANNs sound "
          "events. Acted sentences such as RAVDESS ('Kids are talking by the door') contain no emergency content, so "
          "Pipeline 1 is expected to score them low whatever the tone of voice: this is exactly the gap Pipeline 2 targets.",
          "- Pipeline 2 decides from HOW it is said (stress, emotion, screams, whispers, background sounds), without ASR.",
          "- Fused = Pipeline 2's voice score added to Pipeline 1's IES as one discounted noisy-OR channel "
          f"(discount {cfg['integration']['voice_discount']}); its decision is the most severe of Pipeline 1, Pipeline 2 "
          "and the fused score. It can only add evidence, never remove it.",
          f"- Fusion cue weights used: {cfg['fusion']['weights']}.",
          "- Acted/collected audio, not real emergency calls. Thresholds are hand-set, not tuned on these clips."]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=["ravdess", "asvp_test", "cremad_test", "cremad_val", "asvp_val"], default="ravdess")
    ap.add_argument("--manifest")
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--name")
    ap.add_argument("--skip-p1", action="store_true")
    ap.add_argument("--skip-p2", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    name = a.name or (os.path.splitext(os.path.basename(a.manifest))[0] if a.manifest else f"{a.preset}_{a.per_class}")
    out_dir = work_path(cfg, "compare", name, "cache")
    cache_dir, out_dir = out_dir, os.path.dirname(out_dir)
    log = Tee(os.path.join(resolve(cfg["logs_dir"]), "compare_latest.log"))
    log(f"===== compare {name} =====")
    keep_awake(True)
    try:
        clips = select_clips(cfg, a.preset, a.per_class, manifest=a.manifest)
        log(f"{len(clips)} clips ({sum(1 for c in clips if c['label'] == 1)} distress, "
            f"{sum(1 for c in clips if c['label'] == 0)} calm)")
        if not a.skip_p2:
            run_p2(cfg, clips, cache_dir, log)
        if not a.skip_p1:
            run_p1(cfg, clips, cache_dir, log)
        rows = collect(cfg, clips, cache_dir)
        with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        m = metrics(rows)
        with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2)
        charts(rows, out_dir, log)
        report(name, rows, m, out_dir, cfg)
        for s in SYSTEMS:
            x = m.get(s, {})
            if x.get("n"):
                log(f"  {NAMES[s]:32s} AUC={x['auc']}  flagged recall={x['flag_monitor_or_escalate']['recall']} "
                    f"specificity={x['flag_monitor_or_escalate']['specificity']}  decisions={x['decisions']}")
        log(f"results -> {out_dir}")
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
