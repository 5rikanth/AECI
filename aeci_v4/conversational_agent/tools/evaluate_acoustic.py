"""Measure the acoustic detector on real audio.

    .venv\\Scripts\\python.exe tools\\evaluate_acoustic.py esc50      # all 2000 ESC-50 clips (~10 min on CPU)
    .venv\\Scripts\\python.exe tools\\evaluate_acoustic.py clips      # data/test_clips (Commons)
    .venv\\Scripts\\python.exe tools\\evaluate_acoustic.py mixtures   # data/mixtures (speech + events)

Writes docs/eval/<mode>_results.json and prints a summary. For ESC-50, a detection of a CRITICAL cue group on a class
that is not expected to produce it counts as a false alarm.
"""
import csv
import json
import os
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from aeci_agent.acoustic.aggregator import AcousticAnalyzer  # noqa: E402
from aeci_agent.acoustic.events import CRITICAL_GROUPS  # noqa: E402
from aeci_agent.config import load_settings  # noqa: E402

ESC = os.path.join(ROOT, "data", "esc50_extract", "ESC-50-master")
OUT = os.path.join(ROOT, "docs", "eval")

# ESC-50 category -> cue groups that count as a correct detection ("hit"); categories absent = negatives.
ESC_EXPECTED = {
    "siren": {"siren"},
    "glass_breaking": {"glass_breaking"},
    "clock_alarm": {"alarm", "smoke_fire_alarm"},
    "crying_baby": {"crying"},
    "crackling_fire": {"fire"},
    "dog": {"dog_bark"},
    "thunderstorm": {"thunder"},
    "fireworks": {"fireworks"},
    "door_wood_knock": {"impact", "repeated_impacts"},
    "car_horn": {"vehicle_horn"},
}
# Critical cues that are acceptable (not false alarms) for some categories
ESC_TOLERATED = {
    "fireworks": {"gunshot", "explosion", "impact", "repeated_impacts"},   # genuinely confusable; reported as uncertain
    "door_wood_knock": {"impact", "repeated_impacts"},
    "thunderstorm": {"explosion"},
    "crying_baby": {"distressed_voice", "scream"},
    "glass_breaking": {"impact"},
    "can_opening": {"impact"},
    "clock_alarm": {"alarm", "smoke_fire_alarm"},
    "church_bells": {"alarm"},
    "siren": {"alarm"},
    "footsteps": {"impact", "repeated_impacts"},
    "mouse_click": {"impact"},
    "clapping": {"impact", "repeated_impacts"},
}


def run(analyzer, path):
    r = analyzer.analyze_file(path)
    return {"events": [{"group": e.group, "conf": round(e.confidence, 3), "detector": e.detector,
                        "t": [round(e.t_start, 2), round(e.t_end, 2)]} for e in r.events],
            "rejected": r.rejected, "top": [[l, round(s, 3)] for l, s in r.top_labels[:5]]}


def esc50(analyzer):
    rows = list(csv.DictReader(open(os.path.join(ESC, "meta", "esc50.csv"))))
    if os.environ.get("ESC_CATEGORIES"):
        keep = set(os.environ["ESC_CATEGORIES"].split(","))
        rows = [r for r in rows if r["category"] in keep]
    res = {}
    t = time.time()
    for i, r in enumerate(rows):
        res[r["filename"]] = {"category": r["category"], **run(analyzer, os.path.join(ESC, "audio", r["filename"]))}
        if i % 200 == 0:
            print(f"{i}/{len(rows)} {time.time() - t:.0f}s", flush=True)
    by_cat = defaultdict(list)
    for f, v in res.items():
        by_cat[v["category"]].append(v)
    summary = {"hit_rate": {}, "false_alarms": {}, "false_alarm_by_group": defaultdict(int), "n_negative_clips": 0}
    for cat, vs in sorted(by_cat.items()):
        groups = [{e["group"] for e in v["events"]} for v in vs]
        if cat in ESC_EXPECTED:
            summary["hit_rate"][cat] = round(sum(bool(g & ESC_EXPECTED[cat]) for g in groups) / len(vs), 3)
        allowed = ESC_EXPECTED.get(cat, set()) | ESC_TOLERATED.get(cat, set())
        fa = [g & CRITICAL_GROUPS - allowed for g in groups]
        n_fa = sum(bool(x) for x in fa)
        if n_fa:
            summary["false_alarms"][cat] = f"{n_fa}/{len(vs)}: " + ", ".join(
                sorted({gg for x in fa for gg in x}))
        for x in fa:
            for gg in x:
                summary["false_alarm_by_group"][gg] += 1
        summary["n_negative_clips"] += len(vs) if cat not in ESC_EXPECTED else 0
    # confusion for fireworks (gunshot look-alikes)
    fw = by_cat.get("fireworks", [])
    summary["fireworks_flagged_as_gunshot"] = f"{sum(any(e['group'] == 'gunshot' for e in v['events']) for v in fw)}/{len(fw)}"
    summary["total_clips_with_any_critical_false_alarm"] = sum(
        bool({e["group"] for e in v["events"]} & CRITICAL_GROUPS - ESC_EXPECTED.get(v["category"], set())
             - ESC_TOLERATED.get(v["category"], set())) for v in res.values())
    summary["false_alarm_by_group"] = dict(summary["false_alarm_by_group"])
    return res, summary


def manifest_mode(analyzer, folder, key):
    man = json.load(open(os.path.join(folder, "manifest.json"), encoding="utf-8"))
    res, ok = {}, 0
    for fn, meta in man.items():
        path = os.path.join(folder, meta.get("file", fn))
        out = run(analyzer, path)
        exp = meta.get(key)
        exp = exp if isinstance(exp, list) else [exp]
        found = {e["group"] for e in out["events"]}
        if exp and exp[0] == "unverified":
            res[fn] = {"expected": exp, "found": sorted(found), "pass": None, **out}
            print(f"SKIP {fn:45s} (ground truth unverified) found={sorted(found)}")
            continue
        if exp and str(exp[0]).startswith("negative"):
            passed = not (found & CRITICAL_GROUPS)
        elif exp in ([], [None]):
            passed = not (found & CRITICAL_GROUPS)
        else:
            alias = {"impact_or_gunshot": {"impact", "gunshot", "repeated_impacts"},
                     "crowd_shouting": {"crowd", "shout"}}
            want = set().union(*[alias.get(x, {x}) for x in exp])
            passed = bool(found & want)
        ok += passed
        res[fn] = {"expected": exp, "found": sorted(found), "pass": passed, **out}
        print(f"{'PASS' if passed else 'FAIL'} {fn:45s} exp={exp} found={sorted(found)}")
    n = sum(1 for v in res.values() if v["pass"] is not None)
    return res, {"passed": f"{ok}/{n}", "skipped_unverified": len(res) - n}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "clips"
    an = AcousticAnalyzer(load_settings().acoustic)
    if mode == "esc50":
        res, summary = esc50(an)
    elif mode == "clips":
        res, summary = manifest_mode(an, os.path.join(ROOT, "data", "test_clips"), "expected")
    elif mode == "mixtures":
        res, summary = manifest_mode(an, os.path.join(ROOT, "data", "mixtures"), "expected")
    else:
        raise SystemExit("mode: esc50 | clips | mixtures")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{mode}_results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": res}, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
