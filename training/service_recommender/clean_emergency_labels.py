import json
from pathlib import Path
from collections import Counter

INPUT = Path("emergency_dataset/emergency_dataset/all_emergencies.jsonl")
OUTPUT = Path("emergency_dataset/emergency_dataset/all_emergencies_v2.jsonl")

# Only these values are allowed.
VALID_SEVERITY = {"unknown", "medium", "high", "critical"}
VALID_SERVICE = {"unknown", "ambulance", "police", "fire_brigade", "rescue"}

# Explicit words/phrases that justify a service.
SERVICE_RULES = {
    "ambulance": [
        "ambulance",
        "medical help",
        "medical assistance",
    ],
    "police": [
        "police",
        "police ko",
        "police bhejo",
        "police ki help",
        "police ko bulao",
        "police ko inform",
    ],
    "fire_brigade": [
        "fire brigade",
        "fire brigade bhejo",
        "fire brigade bulao",
    ],
    "rescue": [
        "rescue",
        "rescue bhejo",
        "rescue team",
    ],
}


def normalize(text):
    return " ".join(text.lower().split())


def explicitly_requested_service(transcript):
    """
    Return a service ONLY when the transcript explicitly mentions it.
    Otherwise return unknown.
    """
    t = normalize(transcript)

    # Longer/more specific phrases first.
    for service, phrases in SERVICE_RULES.items():
        for phrase in phrases:
            if phrase in t:
                return service

    return "unknown"


def clean_severity(example):
    """
    Preserve severity when it is supported by the transcript's
    explicit wording. Otherwise unknown.

    We deliberately do NOT infer severity from emergency_type.
    """
    t = normalize(example["transcript"])
    old = example.get("severity")

    # Explicit severity words.
    if any(x in t for x in [
        "critical",
        "extremely serious",
        "life threatening",
        "life-threatening",
        "bahut serious",
        "jaan ka khatra",
        "jaan ko khatra",
    ]):
        return "critical"

    if any(x in t for x in [
        "severe",
        "very serious",
        "bahut zyada",
        "seriously injured",
        "serious injury",
        "serious condition",
    ]):
        return "high"

    if any(x in t for x in [
        "moderate",
        "medium",
        "thodi chot",
        "minor injury",
        "minor injuries",
        "slight injury",
        "thodi si chot",
    ]):
        return "medium"

    # If the transcript gives no explicit severity information,
    # keep unknown rather than inventing severity.
    if old not in VALID_SEVERITY:
        return "unknown"

    # Keep an existing label only when it isn't contradicted,
    # but don't manufacture severity from emergency type.
    return old


def clean_example(example):
    x = dict(example)

    # Required service:
    # Keep explicit service requests. Otherwise unknown.
    x["required_service"] = explicitly_requested_service(
        x["transcript"]
    )

    # Severity:
    x["severity"] = clean_severity(x)

    return x


with open(INPUT, encoding="utf-8") as f:
    data = [json.loads(line) for line in f]

print("Loaded:", len(data))

cleaned = [clean_example(x) for x in data]

with open(OUTPUT, "w", encoding="utf-8") as f:
    for x in cleaned:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

print("Saved:", OUTPUT)

print("\nSERVICE DISTRIBUTION")
old_service = Counter(x["required_service"] for x in data)
new_service = Counter(x["required_service"] for x in cleaned)

for service in sorted(VALID_SERVICE):
    print(
        f"{service:15} "
        f"{old_service[service]:4} -> {new_service[service]:4}"
    )

print("\nSEVERITY DISTRIBUTION")
old_severity = Counter(x["severity"] for x in data)
new_severity = Counter(x["severity"] for x in cleaned)

for severity in sorted(VALID_SEVERITY):
    print(
        f"{severity:10} "
        f"{old_severity[severity]:4} -> {new_severity[severity]:4}"
    )
