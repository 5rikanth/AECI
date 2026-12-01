#!/usr/bin/env python3
import argparse, json, re, gc
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

LABELS = ["ambulance", "police", "fire_brigade", "rescue", "multiple", "unknown"]

SYSTEM = """You are an emergency service recommendation agent.

Determine which emergency response is required from the complete situation.

Choose exactly one:
ambulance
police
fire_brigade
rescue
multiple
unknown

Use multiple ONLY when two or more distinct services are genuinely required.
Use unknown when the information is insufficient to determine a service.

Return ONLY valid JSON:
{"required_service":"..."}"""

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def parse_label(text):
    # Prefer JSON.
    for m in re.finditer(r"\{.*?\}", text, re.S):
        try:
            obj = json.loads(m.group())
            label = obj.get("required_service")
            if label in LABELS:
                return label
        except Exception:
            pass

    # Conservative fallback for malformed outputs.
    low = text.lower()
    for label in LABELS:
        if re.search(r"\b" + re.escape(label) + r"\b", low):
            return label
    return None

def load_model(base, adapter=None):
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(
        base,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model

def evaluate(model, tokenizer, rows, name, output_file):
    y_true, y_pred = [], []
    invalid = 0
    predictions = []

    for i, row in enumerate(rows, 1):
        messages = [
            {"role":"system","content":SYSTEM},
            {"role":"user","content":row["text"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        # device_map="auto" places the model; first input device is sufficient.
        inputs = {k:v.to(model.device) for k,v in inputs.items()}

        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        pred = parse_label(generated)
        if pred is None:
            invalid += 1
            pred_for_metrics = "unknown"
        else:
            pred_for_metrics = pred

        y_true.append(row["required_service"])
        y_pred.append(pred_for_metrics)
        predictions.append({
            "id": row["id"],
            "text": row["text"],
            "true": row["required_service"],
            "true_services": row["required_services"],
            "pred": pred,
            "raw_output": generated
        })

        if i % 50 == 0:
            acc = sum(a == b for a,b in zip(y_true,y_pred))/i
            print(f"{i}/{len(rows)} | accuracy: {acc*100:.2f}% | invalid: {invalid}")

    acc = accuracy_score(y_true, y_pred)
    p,r,f1,support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    multi_idx = [i for i,x in enumerate(y_true) if x=="multiple"]
    multi_correct = sum(y_pred[i]=="multiple" for i in multi_idx)

    print("\n"+"="*70)
    print(name)
    print("="*70)
    print(f"Overall accuracy: {acc*100:.2f}%")
    print(f"Macro-F1:         {f1.mean()*100:.2f}%")
    print(f"Multiple accuracy: {multi_correct}/{len(multi_idx)} "
          f"({100*multi_correct/len(multi_idx):.2f}%)")
    print(f"Invalid-output rate: {invalid}/{len(rows)} "
          f"({100*invalid/len(rows):.2f}%)")

    print("\nPER-CLASS METRICS")
    print(f"{'Service':15} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>8}")
    for lab,pp,rr,ff,ss in zip(LABELS,p,r,f1,support):
        print(f"{lab:15} {pp*100:9.2f}% {rr*100:9.2f}% {ff*100:9.2f}% {ss:8d}")

    print("\nCONFUSION MATRIX")
    print("Rows=true | Columns=predicted")
    print(" " * 16 + " ".join(f"{x[:8]:>10}" for x in LABELS))
    for lab,rowcm in zip(LABELS,cm):
        print(f"{lab:15} " + " ".join(f"{v:10d}" for v in rowcm))

    Path(output_file).write_text(
        json.dumps({
            "name":name,
            "accuracy":float(acc),
            "macro_f1":float(f1.mean()),
            "multiple_accuracy":float(multi_correct/len(multi_idx)),
            "invalid_rate":float(invalid/len(rows)),
            "labels":LABELS,
            "confusion_matrix":cm.tolist(),
            "predictions":predictions
        }, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return acc, f1.mean()

def run_one(base, adapter, rows, name, output):
    tokenizer, model = load_model(base, adapter)
    result = evaluate(model, tokenizer, rows, name, output)
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--base-only", action="store_true")
    args=ap.parse_args()

    test=load_jsonl(args.test)
    challenge=load_jsonl(args.challenge)

    print(f"Independent test: {len(test)}")
    print(f"Independent challenge: {len(challenge)}")

    if args.base_only:
        run_one(
            args.base, None, test,
            "BASE QWEN - INDEPENDENT TEST",
            "independent_base_test_results.json"
        )
        run_one(
            args.base, None, challenge,
            "BASE QWEN - INDEPENDENT CHALLENGE",
            "independent_base_challenge_results.json"
        )
    else:
        run_one(
            args.base, args.adapter, test,
            "V2 LORA - INDEPENDENT TEST",
            "independent_v2_test_results.json"
        )
        run_one(
            args.base, args.adapter, challenge,
            "V2 LORA - INDEPENDENT CHALLENGE",
            "independent_v2_challenge_results.json"
        )

if __name__=="__main__":
    main()
