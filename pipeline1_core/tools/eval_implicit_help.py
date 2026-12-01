#!/usr/bin/env python3
"""tools/eval_implicit_help.py - precision/recall of the implicit-help (covert / coded help) detector on scripted conversations.
    python tools/eval_implicit_help.py [--split dev|test|all] [--threshold moderate|strong|weak] [-v]
Label covert = caller is probably asking for help indirectly; direct = ordinary explicit request; none = no covert help.
Flag = level >= threshold. Author-written scripts, not real calls."""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import implicit_help_agent as H
RANK = {"none": 0, "weak": 1, "moderate": 2, "strong": 3}

CONFIGS = {"default (weak .10 / mod .25 / strong .40)": None,
           "stronger (.20 / .40 / .65)": {"weak": .20, "moderate": .40, "strong": .65},
           "strongest (.30 / .55 / .80)": {"weak": .30, "moderate": .55, "strong": .80}}


def _judgements(S, model_name=None):
    """Run the real stage-2 judge once per conversation (needs the model on the GPU)."""
    import torch
    from aeci_config import BASE_LLM
    from emergency_processor import EmergencyExtractor
    print("loading", model_name or BASE_LLM, "...", flush=True)
    ex = EmergencyExtractor(model_name, use_4bit=True) if model_name else EmergencyExtractor(BASE_LLM)
    judge = H.QwenContextJudge(ex.model, ex.tokenizer, torch)
    out = {}
    for i, s in enumerate(S, 1):
        try:
            out[s["id"]] = judge(s["turns"])
        except Exception as e:  # noqa: BLE001
            out[s["id"]] = {"covert_help": "none", "reason": "judge failed: " + str(e)[:60]}
        if i % 20 == 0:
            print(f"  judged {i}/{len(S)}", flush=True)
    return out


def llm_main(a):
    S = [s for s in json.load(open(a.data, encoding="utf-8"))]
    tag = (a.model or "base").replace("/", "_")
    jpath = os.path.join(ROOT, "eval_data", f"ih_judgements_{tag}.json")
    if os.path.exists(jpath) and not a.rejudge:
        J = json.load(open(jpath, encoding="utf-8"))
    else:
        J = _judgements(S, a.model)
        json.dump(J, open(jpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    th = RANK[a.threshold]
    splits = sorted({s["split"] for s in S})
    lines = [f"# Stage-2 judge ({a.model or 'base Qwen2.5-1.5B'}) on the implicit/coded-help set (flag >= {a.threshold})", ""]
    for (name, w), on_zero in [(c, z) for z in (False, True) for c in CONFIGS.items()]:
        name = f"{name}; judge may act when rules found nothing: {on_zero}"
        lines += [f"## {name}", "", "| split | rules only: recall / false alarms | rules + judge: recall / false alarms |", "|---|---|---|"]
        for sp in splits + ["all"]:
            sub = [s for s in S if sp == "all" or s["split"] == sp]
            cell = []
            for use in (False, True):
                tp = fn = fp = tn = 0
                for s in sub:
                    r = H.analyze_conversation(s["turns"], llm=(lambda t, _id=s["id"]: J[_id]) if use else None, llm_weights=w, llm_on_zero=on_zero)
                    flag = RANK.get(r.get("level", "none"), 0) >= th
                    if s["label"] == "covert": tp += flag; fn += (not flag)
                    else: fp += flag; tn += (not flag)
                cell.append(f"{tp}/{tp+fn} ({tp/max(1,tp+fn):.0%}) / {fp}/{fp+tn}")
            lines.append(f"| {sp} (n={len(sub)}) | {cell[0]} | {cell[1]} |")
        lines.append("")
    lines += ["## Judge answers that were wrong (default weights ignored; raw judge vs label)", ""]
    for s in S:
        j = J[s["id"]]["covert_help"]; pos = s["label"] == "covert"
        if (pos and j == "none") or ((not pos) and j in ("moderate", "strong")):
            lines.append(f"- {s['id']} [{s['label']}] judge={j}: {J[s['id']].get('reason','')}")
    out = "\n".join(lines)
    print(out)
    open(os.path.join(ROOT, "eval_data", f"implicit_help_llm_report_{tag}.md"), "w", encoding="utf-8").write(out + "\n")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "eval_data", "implicit_help_eval.json"))
    ap.add_argument("--model", default=None, help="judge model name, e.g. Qwen/Qwen2.5-3B-Instruct (default: the project base model)")
    ap.add_argument("--rejudge", action="store_true", help="ignore cached judgements")
    ap.add_argument("--llm", action="store_true", help="also run the stage-2 language-model judge (GPU) and compare weights")
    ap.add_argument("--lang", default="all", help="all | en (English only) - the learned detector is English only")
    ap.add_argument("--split", default="all"); ap.add_argument("--threshold", default="moderate"); ap.add_argument("-v", action="store_true")
    a = ap.parse_args(argv)
    if a.llm:
        return llm_main(a)
    S = [s for s in json.load(open(a.data, encoding="utf-8")) if (a.split == "all" or s["split"] == a.split) and (a.lang == "all" or s.get("lang", "en") == a.lang)]
    th = RANK[a.threshold]; tp = fn = fp = tn = 0; miss, fa = [], []; bycat = {}
    for s in S:
        r = H.analyze_conversation(s["turns"])
        lvl = r.get("level", "none"); flag = RANK.get(lvl, 0) >= th
        pos = s["label"] == "covert"
        bycat.setdefault(s["category"], [0, 0]); bycat[s["category"]][0] += 1
        ok = flag == pos
        bycat[s["category"]][1] += ok
        if pos: tp += flag; fn += (not flag)
        else: fp += flag; tn += (not flag)
        if pos and not flag: miss.append((s["id"], s["category"], lvl, r.get("score"), s["turns"][-1]["text"]))
        if not pos and flag: fa.append((s["id"], s["category"], lvl, r.get("score"), list(r.get("signals", {}) if isinstance(r.get("signals"), dict) else r.get("signals", []))))
        if a.v: print(s["id"], s["label"], lvl, r.get("score"))
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    print(f"split={a.split} flag>={a.threshold}: n={len(S)} covert={tp+fn} other={fp+tn}")
    print(f"recall {tp}/{tp+fn} = {R:.0%}   false alarms {fp}/{fp+tn} = {fp/max(1,fp+tn):.0%}   precision {P:.0%}")
    print("per category (correct/total):", {k: f"{v[1]}/{v[0]}" for k, v in sorted(bycat.items())})
    print("MISSED:"); [print("  ", m) for m in miss]
    print("FALSE ALARMS:"); [print("  ", f) for f in fa]
    return 0
if __name__ == "__main__": sys.exit(main())
