"""
try_implicit.py - try the learned implicit-help detector (and the rules next to it) on conversations you write.

  python try_implicit.py                      score every block in my_implicit_tests.txt and print a table
  python try_implicit.py yourfile.txt         same for another file
  python try_implicit.py --type               type a conversation live (lines starting D: or C:, blank line to score, 'q' to quit)

Each block in a file starts with "# name | expect: covert|possible|none" then D:/C: lines. The trained model is English only:
Hindi / Hinglish conversations are skipped by it and judged by the rules alone (shown as 'model: skipped').
Decision support only; the numbers are evidence scores, not probabilities of danger.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("AECI_IH_CLF", os.path.join(HERE, "models", "implicit_clf"))
import implicit_help_agent as IHA      # noqa: E402
import implicit_learned as IL          # noqa: E402


def parse_blocks(text):
    blocks, cur, name, expect = [], [], None, None
    for line in text.splitlines() + [""]:
        s = line.strip()
        m = re.match(r"^#\s*(.+?)\s*\|\s*expect:\s*(\w+)\s*$", s)
        if m:
            name, expect = m.group(1), m.group(2).lower()
            continue
        if s.startswith("#"):
            continue
        if not s:
            if cur:
                blocks.append((name or f"block {len(blocks) + 1}", expect, cur))
            cur, name, expect = [], None, None
            continue
        m = re.match(r"^([DC])\s*:\s*(.*)$", s, re.I)
        if m:
            cur.append({"speaker": "dispatcher" if m.group(1).upper() == "D" else "caller", "text": m.group(2).strip()})
    return blocks


def run(turns):
    L = IL.score(turns)                                   # None when skipped (non-English / no model / no dispatcher turn)
    full = IHA.analyze_conversation(turns)                # rules + model, as in the app
    rules = IHA.analyze_conversation(turns, learned=False)
    return L, full, rules


def fmt_probs(L):
    if not L:
        return "model: skipped"
    p = L["probs"]
    return f"none {p[0]:.2f} / possible {p[1]:.2f} / covert {p[2]:.2f}  -> {L['label']}"


def show(name, expect, turns):
    L, full, rules = run(turns)
    print(f"\n{name}" + (f"   [expected: {expect}]" if expect else ""))
    print(f"   model   : {fmt_probs(L)}")
    print(f"   rules   : {rules['level']} ({rules['implicit_help_score']})   rules+model: {full['level']} ({full['implicit_help_score']})"
          + ("   [model vetoed a weak rule-only flag]" if full.get("learned_veto") else ""))
    return L, full


def table(path):
    blocks = parse_blocks(open(path, encoding="utf-8").read())
    ok = n = 0
    for name, expect, turns in blocks:
        L, full = show(name, expect, turns)
        flagged = full["level"] in ("moderate", "strong")
        if expect:
            n += 1
            good = flagged if expect == "covert" else (full["level"] in ("none", "weak") if expect == "none" else full["level"] != "none")
            ok += bool(good)
            print("   result  : " + ("OK" if good else "MISMATCH - read the conversation and decide whether the model or my label is wrong"))
    if n:
        print(f"\n{ok}/{n} as expected. A few of these are meant to be hard; read the mismatches rather than counting them as failures.")
    if IL._state.get("error"):
        print("\nNOTE: the model did not load:", IL._state["error"])


def live():
    print("Type a conversation: lines starting with D: or C:. Blank line scores it. 'q' quits.")
    buf = []
    while True:
        try:
            line = input("> ")
        except EOFError:
            break
        if line.strip().lower() == "q":
            break
        if not line.strip():
            if buf:
                show("your conversation", None, buf)
                buf = []
            continue
        m = re.match(r"^([DC])\s*:\s*(.*)$", line.strip(), re.I)
        if m:
            buf.append({"speaker": "dispatcher" if m.group(1).upper() == "D" else "caller", "text": m.group(2).strip()})
        else:
            print("   (start each line with D: or C:)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--type" in sys.argv:
        live()
    else:
        table(args[0] if args else os.path.join(HERE, "my_implicit_tests.txt"))
