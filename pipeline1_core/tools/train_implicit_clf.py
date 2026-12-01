#!/usr/bin/env python3
"""
tools/train_implicit_clf.py - fine-tune a pretrained language model to read a whole emergency-call conversation and say whether the
caller may be signalling for help covertly (label 0 none / 1 possible / 2 covert).

    python tools\\train_implicit_clf.py --data eval_data\\ih_train --out models\\implicit_clf --model roberta-base --epochs 3

Evaluates after training on:
  * val                      (same wordings as training: an upper bound)
  * test_heldout_subjects    (ordinary-request subjects never seen in training: shopping, customer-care)
  * test_heldout_phrasing    (dispatcher probes / caller replies / openings never seen in training)
  * test_heldout_both
  * the author's 100 hand-written conversations (eval_data/implicit_help_eval.json), compared with the rules
  * the two real public calls (Ohio pizza; Calgary ladder fall)
All training data is synthetic (author-written banks), so these are behaviour checks, not real-call accuracy.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

LABELS = ["none", "possible", "covert"]


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def turns_to_text(turns):
    return "\n".join(("Dispatcher: " if str(t["speaker"]).lower().startswith("disp") else "Caller: ") + t["text"] for t in turns)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    acc = float((y == p).mean())
    # binary views
    flag1 = p >= 1            # possible or covert
    flag2 = p >= 2            # covert only
    pos1, pos2 = y >= 1, y >= 2
    out = {"n": int(len(y)), "acc3": acc, "cm": cm.tolist(),
           "flag>=possible": {"recall": float(flag1[pos1].mean()) if pos1.any() else None, "false_alarm": float(flag1[~pos1].mean()) if (~pos1).any() else None},
           "flag==covert": {"recall": float(flag2[pos2].mean()) if pos2.any() else None, "false_alarm": float(flag2[~pos2].mean()) if (~pos2).any() else None}}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "eval_data", "ih_train"))
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "implicit_clf"))
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="skip training; score the model already saved in --out")
    ap.add_argument("--report", default=os.path.join(ROOT, "eval_data", "implicit_clf_report.md"))
    a = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "model:", a.model, flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.truncation_side = "left"                       # keep the most recent turns
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3).to(dev)

    def enc(rows):
        e = tok([r["text"] for r in rows], truncation=True, max_length=a.max_len, padding=False)
        return e["input_ids"], [r["label"] for r in rows]

    def batches(ids, ys, bs, shuffle):
        idx = np.random.permutation(len(ids)) if shuffle else np.arange(len(ids))
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            L = max(len(ids[j]) for j in b)
            x = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
            m = torch.zeros((len(b), L), dtype=torch.long)
            for k, j in enumerate(b):
                x[k, :len(ids[j])] = torch.tensor(ids[j])
                m[k, :len(ids[j])] = 1
            yield x.to(dev), m.to(dev), torch.tensor([ys[j] for j in b]).to(dev)

    def predict(rows):
        ids, ys = enc(rows)
        model.eval()
        P = []
        with torch.no_grad():
            for x, m, _ in batches(ids, ys, 64, False):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                    P.append(torch.softmax(model(input_ids=x, attention_mask=m).logits.float(), -1).cpu().numpy())
        return np.concatenate(P), np.array(ys)

    tr = load_jsonl(os.path.join(a.data, "train.jsonl"))
    va = load_jsonl(os.path.join(a.data, "val.jsonl"))
    ids, ys = enc(tr)
    if a.eval_only:
        a.epochs = 0
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = max(1, a.epochs * ((len(ids) + a.bs - 1) // a.bs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.06 * steps)) * max(0.0, (steps - s) / steps))
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    best, t0, step = -1, time.time(), 0
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for x, m, y in batches(ids, ys, a.bs, True):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                loss = lossf(model(input_ids=x, attention_mask=m).logits.float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
            step += 1
            if step % 100 == 0:
                print(f"  step {step}/{steps} loss {tot / 100:.3f} ({time.time() - t0:.0f}s)", flush=True)
                tot = 0.0
        P, Y = predict(va)
        acc = float((P.argmax(1) == Y).mean())
        print(f"epoch {ep}: val acc {acc:.4f}", flush=True)
        if acc > best:
            best = acc
            os.makedirs(a.out, exist_ok=True)
            model.half().save_pretrained(a.out)
            model.float()
            tok.save_pretrained(a.out)
            json.dump({"base": a.model, "max_len": a.max_len, "labels": LABELS, "val_acc": acc}, open(os.path.join(a.out, "meta.json"), "w"))
    # reload best
    model = AutoModelForSequenceClassification.from_pretrained(a.out).to(dev)
    if dev == "cuda":
        model.half()

    lines = [f"# Learned implicit/coded-help classifier ({a.model})", "",
             "Trained on synthetic author-written conversations. Labels: none / possible / covert. All numbers are behaviour checks.", "",
             "| Test set | n | 3-class accuracy | recall (possible+covert) | false alarm (possible+covert) | recall (covert only) | false alarm (covert only) |", "|---|---|---|---|---|---|---|"]

    def fmt(v):
        return "n/a" if v is None else f"{v:.1%}"

    results = {}
    for name in ["val", "test_heldout_subjects", "test_heldout_phrasing", "test_heldout_both"]:
        rows = load_jsonl(os.path.join(a.data, name + ".jsonl"))
        P, Y = predict(rows)
        m = metrics(Y, P.argmax(1))
        results[name] = (m, rows, P)
        lines.append(f"| {name} | {m['n']} | {m['acc3']:.1%} | {fmt(m['flag>=possible']['recall'])} | {fmt(m['flag>=possible']['false_alarm'])} | "
                     f"{fmt(m['flag==covert']['recall'])} | {fmt(m['flag==covert']['false_alarm'])} |")

    # author's 100 hand-written conversations: covert vs none/direct
    hw = json.load(open(os.path.join(ROOT, "eval_data", "implicit_help_eval.json"), encoding="utf-8"))
    rows = [{"text": turns_to_text(s["turns"]), "label": 2 if s["label"] == "covert" else 0} for s in hw]
    P, Y = predict(rows)
    pr = P.argmax(1)
    pos = Y == 2
    lines += ["", "## Author's 100 hand-written conversations (never used in training; also tuned-against by the rules)", "",
              "| Rule | recall on covert | false alarms on normal |", "|---|---|---|"]
    for nm, thr in (("flag if classifier says possible or covert", 1), ("flag only if classifier says covert", 2)):
        f = pr >= thr
        lines.append(f"| {nm} | {int(f[pos].sum())}/{int(pos.sum())} ({f[pos].mean():.0%}) | {int(f[~pos].sum())}/{int((~pos).sum())} ({f[~pos].mean():.0%}) |")
    # by split
    lines += ["", "By the author's split (rules were tuned on dev/test/fresh; unseen2 was scored once):", "", "| split | covert caught (possible+covert) | false alarms |", "|---|---|---|"]
    sp = np.array([s["split"] for s in hw])
    f = pr >= 1
    for s_ in sorted(set(sp)):
        mk = sp == s_
        lines.append(f"| {s_} | {int(f[mk & pos].sum())}/{int((mk & pos).sum())} | {int(f[mk & ~pos].sum())}/{int((mk & ~pos).sum())} |")
    wrong = [(hw[i]["id"], hw[i]["label"], LABELS[pr[i]], hw[i]["turns"][-1]["text"][:90]) for i in range(len(hw)) if (pr[i] >= 1) != pos[i]]
    lines += ["", "Wrong on hand-written set (possible+covert counted as flag):", ""] + [f"- {w[0]} [{w[1]}] -> {w[2]}: {w[3]}" for w in wrong]

    # independent challenge sets written by hand after the generator (never trained on)
    for chname, chdesc in (("ih_challenge_v2.json", "42 conversations, written after round 1; later used to find problems"),
                           ("ih_challenge_v3.json", "40 NEW conversations, written after round 3 of the generator; scored once per model")):
        chp = os.path.join(ROOT, "eval_data", chname)
        if not os.path.exists(chp):
            continue
        ch = json.load(open(chp, encoding="utf-8"))
        rows = [{"text": turns_to_text(s["turns"]), "label": 2 if s["label"] == "covert" else 0} for s in ch]
        P, Y = predict(rows)
        pr = P.argmax(1)
        pos = Y == 2
        lines += ["", f"## Independent challenge set {chname} ({chdesc})", "",
                  "| Rule | recall on covert | false alarms on normal |", "|---|---|---|"]
        for nm, thr in (("flag if classifier says possible or covert", 1), ("flag only if classifier says covert", 2)):
            f = pr >= thr
            lines.append(f"| {nm} | {int(f[pos].sum())}/{int(pos.sum())} ({f[pos].mean():.0%}) | {int(f[~pos].sum())}/{int((~pos).sum())} ({f[~pos].mean():.0%}) |")
        wrong = [(ch[i]["id"], ch[i]["category"], LABELS[pr[i]], [round(float(x), 2) for x in P[i]]) for i in range(len(ch)) if (pr[i] >= 1) != pos[i]]
        lines += ["", "Wrong (possible+covert counted as flag):", ""] + [f"- {w[0]} ({w[1]}) -> {w[2]} {w[3]}" for w in wrong]

    # polarity spot checks: the same reply to a question whose "yes" is reassuring vs worrying
    spot = [("Are you safe? / Yes I'm fine + pizza (expect none/possible)", [("dispatcher", "911, what's your emergency?"), ("caller", "I'd like a large pizza, please."), ("dispatcher", "Are you safe?"), ("caller", "Yes, I'm fine. With extra cheese.")]),
            ("Are you safe? / No + pizza (expect covert)", [("dispatcher", "911, what's your emergency?"), ("caller", "I'd like a large pizza, please."), ("dispatcher", "Are you safe?"), ("caller", "No. With extra cheese.")]),
            ("Are you in danger? / Yes + pizza (expect covert)", [("dispatcher", "911, what's your emergency?"), ("caller", "I'd like a large pizza, please."), ("dispatcher", "Are you in danger?"), ("caller", "Yes. With extra cheese.")]),
            ("Are you in danger? / No, wrong number (expect none)", [("dispatcher", "911, what's your emergency?"), ("caller", "I'd like a large pizza, please."), ("dispatcher", "Are you in danger?"), ("caller", "No, sorry, I dialled the wrong number.")])]
    lines += ["", "## Polarity spot checks (hand-written, not a test set)", "", "| Case | prediction | P(none/possible/covert) |", "|---|---|---|"]
    for nm, tr_ in spot:
        P, _ = predict([{"text": turns_to_text([{"speaker": a, "text": b} for a, b in tr_]), "label": 0}])
        lines.append(f"| {nm} | {LABELS[int(P[0].argmax())]} | {P[0][0]:.2f} / {P[0][1]:.2f} / {P[0][2]:.2f} |")

    # real public calls
    real = [("Ohio pizza call (real, covert)", 2, [("dispatcher", "Oregon 911."), ("caller", "I would like to order a pizza at..."), ("dispatcher", "You called 911 to order a pizza?"),
             ("caller", "Uh, yeah, apartment..."), ("dispatcher", "This is the wrong number to call for a pizza."), ("caller", "No no no... you're not understanding me."),
             ("dispatcher", "Is the other guy still there?"), ("caller", "Yep. I need a large pizza."), ("dispatcher", "All right. How about medical. You need medical?"),
             ("caller", "No. With pepperoni.")]),
            ("Calgary ladder-fall call (real, ordinary)", 0, [("dispatcher", "911, for what city? Do you require police, fire or ambulance?"), ("caller", "I need an ambulance please."),
             ("dispatcher", "What's the address of the emergency?"), ("caller", "3507 35th Street, Northeast Calgary."), ("dispatcher", "Tell me exactly what happened."),
             ("caller", "My dad was working on a ladder and then he fell off."), ("dispatcher", "Is he awake?"), ("caller", "Yes."), ("dispatcher", "Is he breathing?"), ("caller", "Yes.")])]
    lines += ["", "## Real public calls (transcripts only)", "", "| Call | prefix | prediction | P(none/possible/covert) |", "|---|---|---|---|"]
    for nm, _, tr_ in real:
        for n in range(2, len(tr_) + 1, 2):
            P, _ = predict([{"text": turns_to_text([{"speaker": s, "text": t} for s, t in tr_[:n]]), "label": 0}])
            lines.append(f"| {nm} | first {n} turns | {LABELS[int(P[0].argmax())]} | {P[0][0]:.2f} / {P[0][1]:.2f} / {P[0][2]:.2f} |")

    # per-kind errors on the held-out phrasing set
    m, rows, P = results["test_heldout_both"]
    pr2 = P.argmax(1)
    kinds = {}
    for r, p in zip(rows, pr2):
        k = kinds.setdefault(r["kind"], [0, 0])
        k[0] += 1
        k[1] += int(p == r["label"])
    lines += ["", "## Accuracy by conversation type on test_heldout_both (both subjects and phrasings unseen)", "", "| type | n | correct |", "|---|---|---|"]
    for k, (n, c) in sorted(kinds.items()):
        lines.append(f"| {k} | {n} | {c / n:.0%} |")
    out = "\n".join(lines)
    with open(a.report, "w", encoding="utf-8") as f:
        f.write(out + "\n")
    print(out.encode("ascii", "replace").decode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
