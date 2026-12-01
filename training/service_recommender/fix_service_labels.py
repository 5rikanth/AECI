import json
import re
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)


# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

FIELDS = [
    "emergency_type",
    "severity",
    "location",
    "injuries",
    "people_involved",
    "required_service"
]

CLASSIFICATION_FIELDS = [
    "emergency_type",
    "severity",
    "required_service"
]

TEXT_FIELDS = [
    "location",
    "injuries",
    "people_involved"
]


# ============================================================
# NORMALIZATION
# ============================================================

def normalize(text):
    if text is None:
        return "unknown"

    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)

    return text


# ============================================================
# LOAD JSONL
# ============================================================

def load_dataset(path):

    data = []

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            data.append(json.loads(line))

    return data


# ============================================================
# FIND TEXT FIELD
# ============================================================

def get_input_text(item):

    for key in [
        "text",
        "message",
        "emergency_message",
        "transcript",
        "input"
    ]:

        if key in item:
            return str(item[key])

    raise KeyError(
        "Could not find input text. "
        "Expected one of: text, message, "
        "emergency_message, transcript, input"
    )


# ============================================================
# GET GROUND TRUTH
# ============================================================

def get_ground_truth(item):

    # Case 1:
    # Labels directly in the JSON object

    if all(field in item for field in FIELDS):

        return {
            field: normalize(item[field])
            for field in FIELDS
        }

    # Case 2:
    # Labels inside an "output" object

    if isinstance(item.get("output"), dict):

        output = item["output"]

        return {
            field: normalize(output.get(field, "unknown"))
            for field in FIELDS
        }

    # Case 3:
    # Labels inside "label"

    if isinstance(item.get("label"), dict):

        label = item["label"]

        return {
            field: normalize(label.get(field, "unknown"))
            for field in FIELDS
        }

    raise KeyError(
        "Could not find ground-truth fields."
    )


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("=" * 70)
    print("LOADING QWEN2.5-1.5B-INSTRUCT")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    if torch.cuda.is_available():

        print(
            "Device:",
            torch.cuda.get_device_name(0)
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto"
        )

    else:

        print("Device: CPU")

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32
        )

        model.to("cpu")

    model.eval()

    return tokenizer, model


# ============================================================
# LLM EXTRACTION
# ============================================================

def extract_information(
    tokenizer,
    model,
    text
):

    prompt = f"""
Extract emergency information from the following message.

Return ONLY valid JSON.

Do not invent information.
If a field is not mentioned, return "unknown".
If the message explicitly says there are no injuries,
return "none mentioned".

Use exactly these fields:

{{
  "emergency_type": "",
  "severity": "",
  "location": "",
  "injuries": "",
  "people_involved": "",
  "required_service": ""
}}

Emergency message:

{text}
"""

    messages = [
        {
            "role": "system",
            "content": (
                "You are an emergency information "
                "extraction system. Return JSON only."
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        formatted,
        return_tensors="pt"
    )

    if torch.cuda.is_available():

        inputs = {
            k: v.to(model.device)
            for k, v in inputs.items()
        }

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False
        )

    generated = outputs[
        0
    ][
        inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()

    return parse_json(response)


# ============================================================
# PARSE JSON
# ============================================================

def parse_json(response):

    response = response.replace(
        "```json", ""
    ).replace(
        "```", ""
    ).strip()

    start = response.find("{")
    end = response.rfind("}")

    if start != -1 and end != -1:

        response = response[
            start:end + 1
        ]

    try:

        data = json.loads(response)

    except Exception:

        return {
            field: "unknown"
            for field in FIELDS
        }

    return {
        field: normalize(
            data.get(field, "unknown")
        )
        for field in FIELDS
    }


# ============================================================
# TOKEN F1 FOR TEXT FIELDS
# ============================================================

def token_metrics(references, predictions):

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for ref, pred in zip(
        references,
        predictions
    ):

        ref_tokens = ref.split()
        pred_tokens = pred.split()

        ref_counts = {}

        for token in ref_tokens:
            ref_counts[token] = (
                ref_counts.get(token, 0) + 1
            )

        pred_counts = {}

        for token in pred_tokens:
            pred_counts[token] = (
                pred_counts.get(token, 0) + 1
            )

        tp = 0

        for token in pred_counts:

            tp += min(
                pred_counts.get(token, 0),
                ref_counts.get(token, 0)
            )

        fp = len(pred_tokens) - tp
        fn = len(ref_tokens) - tp

        total_tp += tp
        total_fp += fp
        total_fn += fn

    precision = (
        total_tp /
        (total_tp + total_fp)
        if total_tp + total_fp
        else 0
    )

    recall = (
        total_tp /
        (total_tp + total_fn)
        if total_tp + total_fn
        else 0
    )

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if precision + recall
        else 0
    )

    return precision, recall, f1


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(
    references,
    predictions
):

    accuracy = accuracy_score(
        references,
        predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            references,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            references,
            predictions,
            average="weighted",
            zero_division=0
        )
    )

    return {
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        required=True,
        help="Test JSONL file"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    data = load_dataset(args.test)

    if args.limit:
        data = data[:args.limit]

    print()
    print(
        f"Test samples: {len(data)}"
    )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    tokenizer, model = load_model()

    # --------------------------------------------------------
    # STORAGE
    # --------------------------------------------------------

    references = {
        field: []
        for field in FIELDS
    }

    predictions = {
        field: []
        for field in FIELDS
    }

    results = []

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    for idx, item in enumerate(
        data,
        1
    ):

        text = get_input_text(item)

        reference = get_ground_truth(item)

        prediction = extract_information(
            tokenizer,
            model,
            text
        )

        for field in FIELDS:

            references[field].append(
                reference[field]
            )

            predictions[field].append(
                prediction[field]
            )

        # JSON exact match

        exact = all(
            reference[field] ==
            prediction[field]
            for field in FIELDS
        )

        results.append({
            "input": text,
            "reference": reference,
            "prediction": prediction,
            "json_exact_match": exact
        })

        if idx % 10 == 0 or idx == len(data):

            print(
                f"{idx}/{len(data)} evaluated"
            )

    # ========================================================
    # RESULTS
    # ========================================================

    print()
    print("=" * 90)
    print("EMERGENCY INFORMATION EXTRACTION RESULTS")
    print("=" * 90)

    all_field_correct = 0
    total_fields = 0

    # --------------------------------------------------------
    # CLASSIFICATION
    # --------------------------------------------------------

    for field in CLASSIFICATION_FIELDS:

        metrics = classification_metrics(
            references[field],
            predictions[field]
        )

        correct = sum(
            r == p
            for r, p in zip(
                references[field],
                predictions[field]
            )
        )

        all_field_correct += correct
        total_fields += len(
            references[field]
        )

        print()
        print("-" * 90)
        print(field.upper())

        print(
            f"Accuracy          : "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Macro Precision   : "
            f"{metrics['macro_precision'] * 100:.2f}%"
        )

        print(
            f"Macro Recall      : "
            f"{metrics['macro_recall'] * 100:.2f}%"
        )

        print(
            f"Macro F1          : "
            f"{metrics['macro_f1'] * 100:.2f}%"
        )

        print(
            f"Weighted Precision: "
            f"{metrics['weighted_precision'] * 100:.2f}%"
        )

        print(
            f"Weighted Recall   : "
            f"{metrics['weighted_recall'] * 100:.2f}%"
        )

        print(
            f"Weighted F1       : "
            f"{metrics['weighted_f1'] * 100:.2f}%"
        )

        # ----------------------------------------------------
        # CONFUSION MATRIX
        # ----------------------------------------------------

        labels = sorted(
            set(
                references[field] +
                predictions[field]
            )
        )

        cm = confusion_matrix(
            references[field],
            predictions[field],
            labels=labels
        )

        print()
        print("Labels:")

        print(
            ", ".join(labels)
        )

        print()
        print("Confusion Matrix:")

        print(cm)

    # --------------------------------------------------------
    # TEXT / EXTRACTION FIELDS
    # --------------------------------------------------------

    for field in TEXT_FIELDS:

        refs = references[field]
        preds = predictions[field]

        exact_matches = sum(
            r == p
            for r, p in zip(
                refs,
                preds
            )
        )

        exact_accuracy = (
            exact_matches /
            len(refs)
        )

        precision, recall, f1 = (
            token_metrics(
                refs,
                preds
            )
        )

        all_field_correct += exact_matches
        total_fields += len(refs)

        print()
        print("-" * 90)
        print(field.upper())

        print(
            f"Exact Match Accuracy: "
            f"{exact_accuracy * 100:.2f}%"
        )

        print(
            f"Token Precision     : "
            f"{precision * 100:.2f}%"
        )

        print(
            f"Token Recall        : "
            f"{recall * 100:.2f}%"
        )

        print(
            f"Token F1            : "
            f"{f1 * 100:.2f}%"
        )

    # ========================================================
    # OVERALL
    # ========================================================

    field_accuracy = (
        all_field_correct /
        total_fields
    )

    json_exact = sum(
        r["json_exact_match"]
        for r in results
    )

    json_exact_accuracy = (
        json_exact /
        len(results)
    )

    # Overall macro F1 across classification fields

    macro_f1_values = []

    for field in CLASSIFICATION_FIELDS:

        m = classification_metrics(
            references[field],
            predictions[field]
        )

        macro_f1_values.append(
            m["macro_f1"]
        )

    overall_macro_f1 = sum(
        macro_f1_values
    ) / len(macro_f1_values)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 90)
    print("OVERALL RESULTS")
    print("=" * 90)

    print(
        f"Test samples           : {len(data)}"
    )

    print(
        f"Fields per sample      : {len(FIELDS)}"
    )

    print(
        f"Total fields evaluated : {total_fields}"
    )

    print(
        f"Field-level accuracy   : "
        f"{field_accuracy * 100:.2f}%"
    )

    print(
        f"Classification Macro F1: "
        f"{overall_macro_f1 * 100:.2f}%"
    )

    print(
        f"JSON Exact Match       : "
        f"{json_exact_accuracy * 100:.2f}%"
    )

    print("=" * 90)

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    output = {
        "model": MODEL_NAME,
        "test_samples": len(data),

        "fields": FIELDS,

        "field_level_accuracy":
            field_accuracy,

        "classification_macro_f1":
            overall_macro_f1,

        "json_exact_match_accuracy":
            json_exact_accuracy,

        "results": results
    }

    output_path = (
        "emergency_extraction_evaluation.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False
        )

    print()
    print(
        f"Detailed results saved to: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()