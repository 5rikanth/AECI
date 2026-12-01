#!/usr/bin/env python3
"""tools/check_implicit_data.py - data-quality checks for an implicit-help training directory (run before training).

    python tools/check_implicit_data.py eval_data/ih_train_v5

Checks: class balance, exact duplicates inside and across splits, banned phrases (the held-out failures that must never be
trained on), exact leakage of any hand-written evaluation conversation or caller line into train/val, probe-polarity spot checks.
Exit code 1 when a hard check fails (banned phrase, full-conversation leakage, duplicates across train and test)."""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BANNED = ["water board", "water supply", "waterboard"]
# Found by this checker on 8 Nov 2026, present since round 1: three conversations of the 100-conversation hand-written set reuse
# caller lines that the generator also contains (CANT_TALK, DISTRESS_FIRST, RETRACT, FAKE_FAMILY were written from them). They are
# reported as legacy leakage and excluded in the "clean" numbers of tools/compare_implicit_models.py; any NEW leak fails the check.
LEGACY_LEAK = {"implicit_help_eval.json:p19", "implicit_help_eval.json:p26", "implicit_help_eval.json:p32"}
EVAL_JSON = ["ih_challenge_v2.json", "ih_challenge_v3.json", "implicit_help_eval.json"]
SAFE_Q = re.compile(r"are you (?:safe|okay|all right)|is everything (?:okay|all right)|do you feel safe|somewhere safe|safe place", re.I)


def norm(t):
    return re.sub(r"[^a-z0-9 ]+", "", t.lower()).strip()


def load_dir(d):
    out = {}
    for k in ("train", "val", "test_heldout_subjects", "test_heldout_phrasing", "test_heldout_both"):
        p = os.path.join(d, k + ".jsonl")
        if os.path.exists(p):
            out[k] = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return out


def eval_conversations():
    convs = []
    for f in EVAL_JSON:
        p = os.path.join(ROOT, "eval_data", f)
        if os.path.exists(p):
            for s in json.load(open(p, encoding="utf-8")):
                convs.append((f + ":" + str(s.get("id")), s["turns"]))
    p = os.path.join(ROOT, "my_implicit_tests.txt")
    if os.path.exists(p):
        import try_implicit
        for name, _e, turns in try_implicit.parse_blocks(open(p, encoding="utf-8").read()):
            convs.append(("my_implicit_tests:" + name, turns))
    return convs


def caller_lines(text):
    return [norm(l.split(":", 1)[1]) for l in text.splitlines() if l.startswith("Caller:")]


def main(d):
    data = load_dir(d)
    hard = []
    print(f"data dir: {d}")
    for k, rows in data.items():
        c = {l: sum(1 for r in rows if r["label"] == l) for l in (0, 1, 2)}
        print(f"  {k:24} n={len(rows):6}  none={c[0]}  possible={c[1]}  covert={c[2]}")
    tv = data.get("train", []) + data.get("val", [])
    # duplicates
    texts = [r["text"].lower() for r in tv]
    dup = len(texts) - len(set(texts))
    print(f"  duplicates inside train+val: {dup}")
    heldout = {r["text"].lower() for k, rows in data.items() if k.startswith("test_") for r in rows}
    cross = len(set(texts) & heldout)
    print(f"  exact overlap train+val vs held-out synthetic sets: {cross}")
    if cross:
        hard.append("train/test overlap")
    # banned phrases
    for k, rows in data.items():
        bad = [r for r in rows if any(b in r["text"].lower() for b in BANNED)]
        print(f"  banned phrases {BANNED} in {k}: {len(bad)}")
        if bad:
            hard.append("banned phrase in " + k)
    # leakage of hand-written evaluation material
    trs = {r["text"].lower() for r in tv}
    train_caller = set()
    for r in tv:
        train_caller.update(caller_lines(r["text"]))
    leak_full, leak_lines, tot_lines = [], 0, 0
    for name, turns in eval_conversations():
        cl = [norm(t["text"]) for t in turns if not str(t["speaker"]).lower().startswith("disp")]
        tot_lines += len(cl)
        hits = [x for x in cl if x in train_caller]
        leak_lines += len(hits)
        if cl and len(hits) == len(cl):
            leak_full.append(name)
    new_leak = [x for x in leak_full if x not in LEGACY_LEAK]
    print(f"  hand-written eval conversations whose EVERY caller line appears verbatim in training: {len(leak_full)} "
          f"(known legacy: {len([x for x in leak_full if x in LEGACY_LEAK])}, NEW: {new_leak})")
    print(f"  hand-written eval caller lines found verbatim in training: {leak_lines}/{tot_lines}")
    if new_leak:
        hard.append("new full-conversation leakage: " + ", ".join(new_leak))
    # polarity spot check: reassuring answer to a safe-question must not be labelled covert unless something else is going on
    n = bad_pol = 0
    for r in tv:
        lines = r["text"].split("\n")
        for i in range(len(lines) - 1):
            if lines[i].startswith("Dispatcher:") and SAFE_Q.search(lines[i]) and lines[i + 1].startswith("Caller:"):
                ans = lines[i + 1][8:].lower()
                if re.match(r"\s*(yes|yeah|yep)[, .]*(i'?m (fine|safe)|completely safe|all good|everything is fine)", ans):
                    n += 1
                    bad_pol += (r["label"] == 2 and r["kind"] not in ("covert_long_chain",))
    print(f"  'Are you safe?' answered 'Yes, I'm fine' : {n} conversations, {bad_pol} labelled covert (expected ~0)")
    kinds = {}
    for r in tv:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print("  kinds (top 12):", sorted(kinds.items(), key=lambda x: -x[1])[:12])
    print("RESULT:", "FAIL - " + "; ".join(hard) if hard else "OK")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "eval_data", "ih_train_v5")))
