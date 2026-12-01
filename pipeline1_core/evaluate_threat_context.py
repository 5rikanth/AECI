"""Evaluate direct and structured threat classification on ThreatCore.

No fine-tuning or prompt-example selection is performed. Duplicate normalized
texts stay in one partition; contradictory duplicate labels are reported and
excluded from scoring. The training partition is never passed to prompts.

Examples:
  python evaluate_threat_context.py --csv path/to/ThreatCore_data.csv
  python evaluate_threat_context.py --download
  python evaluate_threat_context.py --csv ThreatCore_data.csv --limit 100 --output results.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from threat_context_agent import ThreatContextAgent

OFFICIAL_CSV_URL = "https://raw.githubusercontent.com/DavideBruni/ThreatCore/main/ThreatCore_data.csv"
CLASS_ORDER = ("explicit_threat", "implicit_threat", "non_threat")
CONFUSION_ORDER = (*CLASS_ORDER, "uncertain")


def normalize_label(value: str) -> str:
    key = re.sub(r"[_\s-]+", " ", (value or "").strip().casefold())
    labels = {
        "explicit": "explicit_threat", "explicit threat": "explicit_threat",
        "implicit": "implicit_threat", "implicit threat": "implicit_threat",
        "non threat": "non_threat", "nonthreat": "non_threat", "non threat(s)": "non_threat",
    }
    return labels.get(key, "")


def normalize_text(text: str) -> str:
    return " ".join((text or "").casefold().split())


def _csv_source(path: str | None, download: bool, cache: str) -> tuple[str, str]:
    if path:
        return Path(path).read_text(encoding="utf-8-sig"), str(Path(path))
    if not download:
        raise ValueError("Provide --csv PATH or explicitly pass --download to fetch the official CSV.")
    request = urllib.request.Request(OFFICIAL_CSV_URL, headers={"User-Agent": "AECI-threat-context-evaluation/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        content = response.read().decode("utf-8-sig")
    cache_path = Path(cache)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(content, encoding="utf-8")
    return content, str(cache_path)


def load_dataset(csv_text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(csv_text, newline=""))
    if not reader.fieldnames:
        raise ValueError("CSV has no header")
    fields = {re.sub(r"\s+", "", name or "").casefold(): name for name in reader.fieldnames}
    if not {"text", "class", "origin"}.issubset(fields):
        raise ValueError(f"Expected ThreatCore columns Text, Class, Origin; found {reader.fieldnames}")
    rows = []
    for row_num, row in enumerate(reader, 2):
        text = (row.get(fields["text"]) or "").strip()
        label_raw = row.get(fields["class"]) or ""
        label = normalize_label(label_raw)
        origin_raw = (row.get(fields["origin"]) or "").strip()
        if not text:
            continue
        if label not in CLASS_ORDER:
            raise ValueError(f"Unknown ThreatCore class {label_raw!r} on CSV row {row_num}")
        origin_key = origin_raw.casefold()
        origin = "generated" if "generated" in origin_key else "original"
        rows.append({"text": text, "label": label, "origin": origin, "origin_raw": origin_raw,
                     "row_number": row_num, "group": normalize_text(text)})
    if not rows:
        raise ValueError("No usable data rows found")
    return rows


def dataset_profile(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    duplicates = [items for items in groups.values() if len(items) > 1]
    conflicts = [items for items in duplicates if len({r["label"] for r in items}) > 1]
    return {
        "rows": len(rows),
        "class_distribution": dict(Counter(r["label"] for r in rows)),
        "origin_distribution": dict(Counter(r["origin"] for r in rows)),
        "duplicate_groups": len(duplicates),
        "rows_in_duplicate_groups": sum(map(len, duplicates)),
        "conflicting_duplicate_groups": len(conflicts),
        "conflicting_duplicate_rows": sum(map(len, conflicts)),
    }


def make_group_split(rows: list[dict], test_fraction: float, seed: int) -> tuple[list[dict], list[dict], int]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    conflicts = {key for key, items in grouped.items() if len({r["label"] for r in items}) > 1}
    clean_groups = {key: items for key, items in grouped.items() if key not in conflicts}
    by_label = defaultdict(list)
    for key, items in clean_groups.items():
        by_label[items[0]["label"]].append(key)

    rng = random.Random(seed)
    test_keys, train_keys = set(), set()
    for label in CLASS_ORDER:
        keys = list(by_label[label])
        rng.shuffle(keys)
        if len(keys) <= 1:
            n_test = len(keys)
        else:
            n_test = max(1, min(len(keys) - 1, round(len(keys) * test_fraction)))
        test_keys.update(keys[:n_test])
        train_keys.update(keys[n_test:])
    test = [r for key in sorted(test_keys) for r in clean_groups[key]]
    train = [r for key in sorted(train_keys) for r in clean_groups[key]]
    rng.shuffle(test)
    # Rows in label-conflicting duplicate groups are not scored because there
    # is no unambiguous gold label. They never enter either split.
    return train, test, sum(len(grouped[k]) for k in conflicts)


def metric_report(gold: list[str], predictions: list[str]) -> dict:
    matrix = {actual: {pred: 0 for pred in CONFUSION_ORDER} for actual in CLASS_ORDER}
    for actual, predicted in zip(gold, predictions):
        predicted = predicted if predicted in CONFUSION_ORDER else "uncertain"
        matrix[actual][predicted] += 1
    per_class = {}
    for label in CLASS_ORDER:
        tp = matrix[label][label]
        fp = sum(matrix[actual][label] for actual in CLASS_ORDER if actual != label)
        fn = sum(matrix[label][pred] for pred in CONFUSION_ORDER if pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": sum(matrix[label].values())}
    return {
        "n": len(gold),
        "per_class": per_class,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(CLASS_ORDER),
        "implicit_threat_recall": per_class["implicit_threat"]["recall"],
        "confusion_matrix": {k: dict(v) for k, v in matrix.items()},
        "confusion_columns": list(CONFUSION_ORDER),
    }


def _format_transcript(text: str) -> str:
    # ThreatCore contains isolated social-media/text instances, not call turns.
    return f"Speaker (identity and real-world intent unverified): {text}"


def evaluate(rows: list[dict], agent: ThreatContextAgent, limit: int | None = None) -> dict:
    result = {"direct": {"predictions": [], "errors": 0},
              "structured": {"predictions": [], "errors": 0}}
    selected = rows[:limit] if limit else rows
    for index, row in enumerate(selected, 1):
        transcript = _format_transcript(row["text"])
        for name, structured in (("direct", False), ("structured", True)):
            try:
                output = agent.analyze(transcript, structured=structured)
                prediction = output.get("classification", "uncertain")
                if prediction not in CONFUSION_ORDER:
                    prediction = "uncertain"
                result[name]["predictions"].append({
                    "row_number": row["row_number"], "gold": row["label"], "origin": row["origin"],
                    "prediction": prediction, "evidence_quote": output.get("evidence_quote"),
                    "error": output.get("error"),
                })
                if prediction == "uncertain" or output.get("error"):
                    result[name]["errors"] += int(bool(output.get("error")))
            except Exception as exc:  # one bad inference should not lose the full run
                result[name]["predictions"].append({"row_number": row["row_number"], "gold": row["label"],
                    "origin": row["origin"], "prediction": "uncertain", "evidence_quote": None,
                    "error": f"{type(exc).__name__}: {exc}"})
                result[name]["errors"] += 1
        print(f"Evaluated {index}/{len(selected)}", file=sys.stderr)

    scored = {}
    gold = [r["label"] for r in selected]
    for name in ("direct", "structured"):
        preds = result[name]["predictions"]
        report = metric_report(gold, [p["prediction"] for p in preds])
        report["inference_errors"] = result[name]["errors"]
        by_origin = {}
        for origin in ("original", "generated"):
            subset = [(r, p) for r, p in zip(selected, preds) if r["origin"] == origin]
            if subset:
                by_origin[origin] = metric_report([r["label"] for r, _ in subset],
                                                  [p["prediction"] for _, p in subset])
        report["by_origin"] = by_origin
        scored[name] = {"metrics": report, "predictions": preds}
    return {"evaluated_examples": len(selected), "approaches": scored}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="Path to the official ThreatCore CSV")
    source.add_argument("--download", action="store_true", help="Fetch official CSV from the ThreatCore GitHub repository")
    parser.add_argument("--csv-cache", default="evaluation/ThreatCore_data.csv", help="Where --download stores its CSV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N rows of the held-out test set")
    parser.add_argument("--model", help="Model ID; defaults to existing AECI BASE_LLM")
    parser.add_argument("--4bit", dest="use_4bit", action="store_true", help="Use existing EmergencyExtractor 4-bit loading path")
    parser.add_argument("--profile-only", action="store_true", help="Inspect labels, origins and exact duplicates without loading a model")
    parser.add_argument("--output", default="evaluation/threat_context_results.json")
    args = parser.parse_args(argv)
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    try:
        csv_text, source_name = _csv_source(args.csv, args.download, args.csv_cache)
        rows = load_dataset(csv_text)
        profile = dataset_profile(rows)
        train, test, conflict_rows = make_group_split(rows, args.test_fraction, args.seed)
    except (OSError, ValueError, urllib.error.URLError) as exc:
        parser.error(str(exc))
    if not test:
        parser.error("No unambiguous test rows available after duplicate grouping")

    print("ThreatCore profile:")
    print(json.dumps(profile, indent=2))
    print(f"Source: {source_name}; grouped train rows: {len(train)} (not used for training or prompting); "
          f"held-out test rows: {len(test)}; conflicting duplicate rows excluded: {conflict_rows}")
    print("Evaluation prompts contain no dataset examples. The test split is used only for scoring.")
    if args.profile_only:
        report = {"dataset": "ThreatCore", "official_repository": "https://github.com/DavideBruni/ThreatCore",
                  "annotation_guidelines": "https://github.com/DavideBruni/ThreatCore/blob/main/Annotators%20Guidelines.md",
                  "csv_source": source_name, "seed": args.seed, "test_fraction": args.test_fraction,
                  "dataset_profile": profile, "train_rows_not_used": len(train),
                  "test_rows_available": len(test), "conflicting_duplicate_rows_excluded": conflict_rows,
                  "model_evaluation": "not run (--profile-only)"}
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Profile saved to {out}")
        return 0
    from threat_context_agent import ThreatContextAgent as Agent
    agent = Agent(model_name=args.model, use_4bit=args.use_4bit)
    run = evaluate(test, agent, limit=args.limit)
    report = {"dataset": "ThreatCore", "official_repository": "https://github.com/DavideBruni/ThreatCore",
              "csv_source": source_name, "seed": args.seed, "test_fraction": args.test_fraction,
              "dataset_profile": profile, "train_rows_not_used": len(train),
              "test_rows_available": len(test), "conflicting_duplicate_rows_excluded": conflict_rows,
              "limit": args.limit, **run}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Results saved to {out}")
    print(json.dumps({k: v["metrics"] for k, v in run["approaches"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
