import json
import random
from pathlib import Path

random.seed(42)

BASE = Path("emergency_dataset/emergency_dataset")
TRAIN = BASE / "splits/train.jsonl"
VAL = BASE / "splits/validation.jsonl"
TEST = BASE / "splits/test.jsonl"

OUT = BASE / "splits_v3"
OUT.mkdir(parents=True, exist_ok=True)

# Number of NEW examples to add
TARGETS = {
    "ambulance": 500,
    "police": 500,
    "rescue": 400,
    "fire_brigade": 300,
}

TEMPLATES = {
    "ambulance": [
        ("accident", "high", "sir accident ho gaya hai {location} ambulance bhejo"),
        ("accident", "critical", "yahan accident hua hai {location} jaldi ambulance bhejiye"),
        ("medical_emergency", "high", "mere {person} ko problem ho rahi hai {location} ambulance chahiye"),
        ("medical_emergency", "critical", "mere {person} ki condition serious hai {location} ambulance bhejo"),
        ("medical_emergency", "medium", "mere {person} ko medical help chahiye {location} ambulance bulao"),
        ("fire", "critical", "fire mein ek person injured hai {location} ambulance bhejo"),
        ("domestic_emergency", "medium", "ghar mein violence hui hai aur {person} injured hai {location} ambulance chahiye"),
    ],

    "police": [
        ("personal_safety", "high", "koi mujhe follow kar raha hai {location} police ko bulao"),
        ("personal_safety", "high", "mujhe unsafe feel ho raha hai {location} police bhejo"),
        ("personal_safety", "medium", "koi mujhe threaten kar raha hai {location} police ki help chahiye"),
        ("police_security", "high", "yahan fight ho rahi hai {location} police bhejo"),
        ("police_security", "medium", "kuch log lad rahe hain {location} police ko inform karo"),
        ("missing_person", "high", "mera {person} missing hai {location} police ko inform karo"),
        ("missing_person", "medium", "mera {person} ghar nahi aaya {location} police ki help chahiye"),
        ("domestic_emergency", "high", "ghar mein violence ho rahi hai {location} police bulao"),
    ],

    "rescue": [
        ("natural_disaster", "high", "flooding ho gayi hai {location} rescue team bhejo"),
        ("natural_disaster", "critical", "paani bahut badh raha hai {location} rescue team chahiye"),
        ("natural_disaster", "high", "road flood ho gayi hai {location} rescue bhejiye"),
        ("trapped_person", "high", "hum yahan phans gaye hain {location} rescue team bhejo"),
        ("trapped_person", "critical", "main andar trapped hoon {location} rescue team chahiye"),
        ("trapped_person", "high", "darwaza nahi khul raha {location} rescue team bulao"),
        ("accident", "high", "accident ke baad log gaadi mein phanse hain {location} rescue bhejo"),
    ],

    "fire_brigade": [
        ("fire", "high", "ghar mein aag lag gayi hai {location} fire brigade bhejo"),
        ("fire", "critical", "building mein bahut badi fire hai {location} fire brigade chahiye"),
        ("fire", "high", "kitchen mein fire lag gayi hai {location} fire brigade bulao"),
        ("fire", "critical", "shop mein aag lag gayi hai {location} fire brigade bhejiye"),
        ("fire", "high", "office mein smoke aur fire hai {location} fire brigade bhejo"),
        ("fire", "critical", "building mein fire spread ho rahi hai {location} fire brigade chahiye"),
    ],
}

LOCATIONS = [
    "ghar mein",
    "ghar ke bahar",
    "apartment mein",
    "apartment building mein",
    "office mein",
    "market mein",
    "school ke paas",
    "college ke bahar",
    "railway station par",
    "bus stop ke paas",
    "highway par",
    "airport road par",
    "hospital ke paas",
    "basement mein",
    "parking lot mein",
    "road par",
    "society ke gate par",
    "Electronic City mein",
]

PEOPLE = [
    "bhai",
    "behen",
    "father",
    "mother",
    "friend",
    "husband",
    "wife",
    "child",
]

INJURIES = [
    "sar se khoon beh raha hai",
    "haath mein chot lagi hai",
    "pair mein chot lagi hai",
    "behosh ho gaya hai",
    "breathing problem ho rahi hai",
    "chest pain ho raha hai",
    "koi injured hai",
]

def make_example(service, template):
    emergency_type, severity, text = template

    location = random.choice(LOCATIONS)
    person = random.choice(PEOPLE)

    transcript = text.format(
        location=location,
        person=person
    )

    # Add an injury sometimes, but only when natural.
    injuries = None
    if service == "ambulance" and random.random() < 0.55:
        injury = random.choice(INJURIES)
        transcript += " " + injury
        injuries = injury

    people = None
    if "{person}" in text:
        people = person

    return {
        "transcript": transcript,
        "emergency_type": emergency_type,
        "severity": severity,
        "required_service": service,
        "location": location,
        "injuries": injuries,
        "people_involved": people,
        "additional_information": None,
    }


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


train = load_jsonl(TRAIN)
validation = load_jsonl(VAL)
test = load_jsonl(TEST)

print("Original train:", len(train))
print("Validation:", len(validation))
print("Test:", len(test))

# Avoid duplicates.
existing = {x["transcript"].lower().strip() for x in train}

added = []

for service, target in TARGETS.items():
    candidates = []

    # Generate many candidates, then deduplicate.
    for template in TEMPLATES[service]:
        for _ in range(target * 30):
            x = make_example(service, template)

            key = x["transcript"].lower().strip()

            if key not in existing:
                existing.add(key)
                candidates.append(x)

            if len(candidates) >= target:
                break

        if len(candidates) >= target:
            break

    if len(candidates) < target:
        raise RuntimeError(
            f"Could only generate {len(candidates)} "
            f"examples for {service}, wanted {target}"
        )

    added.extend(candidates)

    print(f"Added {service}: {len(candidates)}")

random.shuffle(added)

augmented_train = train + added
random.shuffle(augmented_train)

# Save v3.
def save(path, data):
    with open(path, "w", encoding="utf-8") as f:
        for x in data:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

save(OUT / "train.jsonl", augmented_train)
save(OUT / "validation.jsonl", validation)
save(OUT / "test.jsonl", test)

print("\n========================================")
print("V3 DATASET")
print("========================================")
print("Train:", len(augmented_train))
print("Validation:", len(validation))
print("Test:", len(test))
print("Added:", len(added))

from collections import Counter

print("\nTRAIN SERVICE DISTRIBUTION:")
c = Counter(x["required_service"] for x in augmented_train)

for service, count in c.most_common():
    print(f"{service:15} {count}")

print("\nSaved to:")
print(OUT)
