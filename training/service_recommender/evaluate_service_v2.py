import json
import re
import os
import torch
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

# ============================================================
# PATHS
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

ADAPTER = "/mnt/d/Final_year_project/claude_finetune/service_recommender_v2_lora"

TEST_FILE = (
    "/mnt/d/Final_year_project/claude_finetune/"
    "service_recommendation_dataset_v2/test.jsonl"
)

CHALLENGE_FILE = (
    "/mnt/d/Final_year_project/claude_finetune/"
    "service_recommendation_dataset_v2/challenge.jsonl"
)

OUTPUT_FILE = (
    "/mnt/d/Final_year_project/claude_finetune/"
    "service_v2_evaluation.json"
)

SERVICES = [
    "ambulance",
    "police",
    "fire_brigade",
    "rescue",
    "multiple",
    "unknown",
]

# Set to None for complete evaluation.
# Set to e.g. 50 for a quick test.
LIMIT = None

MAX_NEW_TOKENS = 40


# ============================================================
# JSON / LABEL PARSING
# ============================================================

def extract_label(text):
    """
    Extract required_service / recommended_service from model output.
    """

    if not text:
        return None

    text = text.strip().lower()

    # Remove markdown fences
    text = re.sub(r"```json", "", text)
    text = re.sub(r"```", "", text).strip()

    # Try JSON first
    try:
        obj = json.loads(text)

        for key in [
            "required_service",
            "recommended_service",
            "service",
        ]:
            if key in obj:
                value = str(obj[key]).strip().lower()
                value = value.replace(" ", "_")

                if value in SERVICES:
                    return value

    except Exception:
        pass

    # Search for service names in raw output
    for service in SERVICES:
        if re.search(
            r"\b" + re.escape(service) + r"\b",
            text
        ):
            return service

    # Handle common formatting variations
    aliases = {
        "fire brigade": "fire_brigade",
        "firebrigade": "fire_brigade",
        "fire": "fire_brigade",
        "ambulance service": "ambulance",
        "police service": "police",
        "rescue service": "rescue",
        "all": "multiple",
        "both": "multiple",
    }

    for alias, service in aliases.items():
        if alias in text:
            return service

    return None


# ============================================================
# DATASET LOADING
# ============================================================

def get_label_from_example(example):
    """
    Get ground-truth label from assistant response.
    """

    for message in example.get("messages", []):
        if message.get("role") == "assistant":

            content = message.get("content", "")

            try:
                obj = json.loads(content)

                for key in [
                    "required_service",
                    "recommended_service",
                ]:
                    if key in obj:
                        label = str(obj[key]).strip().lower()
                        label = label.replace(" ", "_")

                        if label in SERVICES:
                            return label

            except Exception:
                pass

    # Fallback for challenge datasets with direct label fields
    for key in [
        "required_service",
        "recommended_service",
        "label",
        "service",
        "expected_service",
    ]:
        if key in example:
            value = str(example[key]).strip().lower()
            value = value.replace(" ", "_")

            if value in SERVICES:
                return value

    return None


def get_user_prompt(example):
    """
    Extract system + user messages.

    We deliberately remove the assistant answer.
    """

    messages = []

    for message in example.get("messages", []):
        role = message.get("role")

        if role in ["system", "user"]:
            messages.append({
                "role": role,
                "content": message.get("content", "")
            })

    return messages


def load_jsonl(path):
    data = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            data.append(json.loads(line))

    return data


# ============================================================
# MODEL
# ============================================================

def load_base_model():
    print("\nLoading BASE Qwen model...")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    model.eval()

    return tokenizer, model


def load_lora_model():
    print("\nLoading Qwen + V2 LoRA...")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER,
    )

    model.eval()

    return tokenizer, model


# ============================================================
# INFERENCE
# ============================================================

def predict(model, tokenizer, messages):

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )

    # Put inputs on same device as model
    device = next(model.parameters()).device

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output[0][inputs["input_ids"].shape[1]:]

    text = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
    ).strip()

    return text


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model_name, model, tokenizer, dataset):

    print("\n" + "=" * 70)
    print(model_name)
    print("=" * 70)

    if LIMIT is not None:
        dataset = dataset[:LIMIT]

    y_true = []
    y_pred = []

    invalid = 0
    records = []

    for i, example in enumerate(dataset):

        true_label = get_label_from_example(example)

        if true_label is None:
            print(
                f"WARNING: Could not determine label for sample {i}"
            )
            continue

        messages = get_user_prompt(example)

        try:
            raw = predict(
                model,
                tokenizer,
                messages,
            )

            prediction = extract_label(raw)

        except Exception as e:

            print(
                f"ERROR sample {i}: {e}"
            )

            raw = ""
            prediction = None

        if prediction is None:
            invalid += 1

        y_true.append(true_label)
        y_pred.append(
            prediction if prediction is not None else "INVALID"
        )

        records.append({
            "index": i,
            "true": true_label,
            "predicted": prediction,
            "raw_output": raw,
            "correct": prediction == true_label,
        })

        if (i + 1) % 50 == 0:
            correct = sum(
                r["correct"] for r in records
            )

            print(
                f"{i+1}/{len(dataset)} "
                f"| accuracy so far: "
                f"{correct/(i+1)*100:.2f}%"
            )

    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    # --------------------------------------------------------
    # CLASS METRICS
    # --------------------------------------------------------

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=SERVICES,
            zero_division=0,
        )
    )

    metrics = {}

    for i, service in enumerate(SERVICES):

        metrics[service] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    # --------------------------------------------------------
    # MULTIPLE
    # --------------------------------------------------------

    multiple_total = sum(
        1 for x in y_true
        if x == "multiple"
    )

    multiple_correct = sum(
        1
        for true, pred in zip(y_true, y_pred)
        if true == "multiple"
        and pred == "multiple"
    )

    multiple_accuracy = (
        multiple_correct / multiple_total
        if multiple_total > 0
        else 0
    )

    # --------------------------------------------------------
    # MACRO F1
    # --------------------------------------------------------

    macro_f1 = sum(
        f1
    ) / len(SERVICES)

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=SERVICES,
    )

    confusion = {}

    for i, true_service in enumerate(SERVICES):

        confusion[true_service] = {}

        for j, predicted_service in enumerate(SERVICES):

            confusion[true_service][predicted_service] = int(
                cm[i][j]
            )

    # --------------------------------------------------------
    # INVALID OUTPUT
    # --------------------------------------------------------

    invalid_rate = (
        invalid / len(y_true)
        if y_true
        else 0
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print(f"RESULTS: {model_name}")
    print("=" * 70)

    print(
        f"\nOverall accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"Macro-F1: "
        f"{macro_f1 * 100:.2f}%"
    )

    print(
        f"Multiple accuracy: "
        f"{multiple_accuracy * 100:.2f}% "
        f"({multiple_correct}/{multiple_total})"
    )

    print(
        f"Invalid-output rate: "
        f"{invalid_rate * 100:.2f}% "
        f"({invalid}/{len(y_true)})"
    )

    print("\nPER-CLASS METRICS")

    print(
        f"{'Service':15}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'Support':>10}"
    )

    for service in SERVICES:

        m = metrics[service]

        print(
            f"{service:15}"
            f"{m['precision']*100:11.2f}%"
            f"{m['recall']*100:11.2f}%"
            f"{m['f1']*100:11.2f}%"
            f"{m['support']:10}"
        )

    print("\nCONFUSION MATRIX")
    print(
        "Rows = TRUE | Columns = PREDICTED"
    )

    print(
        f"{'':15}"
        + "".join(
            f"{s[:12]:>14}"
            for s in SERVICES
        )
    )

    for i, service in enumerate(SERVICES):

        print(
            f"{service:15}"
            + "".join(
                f"{cm[i][j]:14}"
                for j in range(len(SERVICES))
            )
        )

    return {
        "model": model_name,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "multiple_accuracy": float(
            multiple_accuracy
        ),
        "multiple_correct": multiple_correct,
        "multiple_total": multiple_total,
        "invalid_output_rate": float(
            invalid_rate
        ),
        "invalid_outputs": invalid,
        "per_class": metrics,
        "confusion_matrix": confusion,
        "predictions": records,
    }


# ============================================================
# MAIN TEST EVALUATION
# ============================================================

print("=" * 70)
print("SERVICE RECOMMENDER V2 EVALUATION")
print("=" * 70)

print("\nTest file:")
print(TEST_FILE)

test_data = load_jsonl(TEST_FILE)

print(
    f"Loaded {len(test_data)} test examples."
)

# ------------------------------------------------------------
# BASE MODEL
# ------------------------------------------------------------

tokenizer_base, model_base = load_base_model()

base_results = evaluate_model(
    "BASE QWEN 2.5 1.5B",
    model_base,
    tokenizer_base,
    test_data,
)

# Free GPU memory
del model_base
del tokenizer_base
torch.cuda.empty_cache()

# ------------------------------------------------------------
# LORA MODEL
# ------------------------------------------------------------

tokenizer_lora, model_lora = load_lora_model()

lora_results = evaluate_model(
    "QWEN 2.5 1.5B + V2 LoRA",
    model_lora,
    tokenizer_lora,
    test_data,
)

# ------------------------------------------------------------
# COMPARISON
# ------------------------------------------------------------

print("\n\n")
print("=" * 70)
print("BASE vs V2 LoRA")
print("=" * 70)

print(
    f"{'Metric':30}"
    f"{'Base':>15}"
    f"{'V2 LoRA':>15}"
)

print("-" * 60)

print(
    f"{'Overall Accuracy':30}"
    f"{base_results['accuracy']*100:14.2f}%"
    f"{lora_results['accuracy']*100:14.2f}%"
)

print(
    f"{'Macro-F1':30}"
    f"{base_results['macro_f1']*100:14.2f}%"
    f"{lora_results['macro_f1']*100:14.2f}%"
)

print(
    f"{'Multiple Accuracy':30}"
    f"{base_results['multiple_accuracy']*100:14.2f}%"
    f"{lora_results['multiple_accuracy']*100:14.2f}%"
)

print(
    f"{'Invalid Output Rate':30}"
    f"{base_results['invalid_output_rate']*100:14.2f}%"
    f"{lora_results['invalid_output_rate']*100:14.2f}%"
)

# ------------------------------------------------------------
# SAVE TEST RESULTS
# ------------------------------------------------------------

all_results = {
    "base": base_results,
    "lora": lora_results,
}

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        all_results,
        f,
        indent=2,
        ensure_ascii=False,
    )

print("\nResults saved to:")
print(OUTPUT_FILE)


# ============================================================
# CHALLENGE SET
# ============================================================

print("\n")
print("=" * 70)
print("CHALLENGE SET")
print("=" * 70)

challenge_data = load_jsonl(
    CHALLENGE_FILE
)

print(
    f"Loaded {len(challenge_data)} challenge examples."
)

challenge_results = evaluate_model(
    "V2 LoRA - CHALLENGE SET",
    model_lora,
    tokenizer_lora,
    challenge_data,
)

all_results["challenge"] = challenge_results

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        all_results,
        f,
        indent=2,
        ensure_ascii=False,
    )

print("\nComplete results saved to:")
print(OUTPUT_FILE)
