import os
import time
import numpy as np
import sounddevice as sd
import librosa

from panns_inference import AudioTagging
from panns_inference import labels


# ============================================================
# CONFIG
# ============================================================

PANN_DATA = r"C:\Users\Srikanth\panns_data"

CHECKPOINT = os.path.join(
    PANN_DATA,
    "Cnn14_mAP=0.431.pth"
)

SAMPLE_RATE = 32000
CHANNELS = 1
DURATION = 8

THRESHOLD = 0.05


# ============================================================
# EMERGENCY LABELS
# ============================================================

TARGET_PATTERNS = {
    "GUNSHOT": [
        "gunshot",
        "gunfire",
        "firearm",
        "machine gun",
        "artillery fire",
        "shot",
    ],

    "GLASS BREAKING": [
        "glass",
        "breaking glass",
        "shatter",
        "smash",
    ],

    "SCREAMING": [
        "scream",
        "screaming",
        "shout",
        "shouting",
        "yell",
        "yelling",
    ],

    "CRYING": [
        "crying",
        "sobbing",
        "baby cry",
        "infant cry",
        "child cry",
    ],

    "EXPLOSION": [
        "explosion",
        "blast",
        "boom",
    ],

    "ALARM / SIREN": [
        "alarm",
        "siren",
        "smoke detector",
        "fire alarm",
    ],

    "VEHICLE": [
        "vehicle",
        "car",
        "motor vehicle",
        "engine",
        "motorcycle",
        "truck",
        "bus",
    ],

    "DOOR / IMPACT": [
        "door",
        "knock",
        "slam",
        "thud",
        "impact",
    ],

    "SPEECH": [
        "speech",
        "conversation",
        "talking",
        "narration",
    ],
}


# ============================================================
# HELPERS
# ============================================================

def classify_label(label):
    label = str(label).lower()

    for category, patterns in TARGET_PATTERNS.items():
        for pattern in patterns:
            if pattern.lower() in label:
                return category

    return None


def print_header(title):
    print()
    print("=" * 75)
    print(title)
    print("=" * 75)


# ============================================================
# CHECKPOINT
# ============================================================

if not os.path.isfile(CHECKPOINT):
    raise FileNotFoundError(
        f"\nPANNs checkpoint not found:\n{CHECKPOINT}\n"
    )


# ============================================================
# LOAD PANNs
# ============================================================

print_header("AECI LIVE PANNs EMERGENCY SOUND TEST")

print("Checkpoint:")
print(CHECKPOINT)

print()
print("Loading PANNs Cnn14 on CPU...")
print("This may take a few seconds.")

model = AudioTagging(
    checkpoint_path=CHECKPOINT,
    device="cpu",
)

print("PANNs loaded successfully.")


# ============================================================
# SHOW MICROPHONES
# ============================================================

print_header("AVAILABLE MICROPHONES")

devices = sd.query_devices()

for i, device in enumerate(devices):
    if device["max_input_channels"] > 0:
        print(
            f"[{i}] {device['name']} "
            f"(inputs={device['max_input_channels']})"
        )


# ============================================================
# SELECT DEFAULT INPUT
# ============================================================

default_device = sd.default.device[0]

print()
print(f"Default input device: {default_device}")

try:
    device_info = sd.query_devices(default_device)

    print(
        f"Using microphone: {device_info['name']}"
    )

except Exception:
    print("Could not determine default microphone name.")


# ============================================================
# RECORD
# ============================================================

print_header("LIVE RECORDING")

print(f"Recording for {DURATION} seconds...")
print()
print("Try one of these sounds:")
print("  - scream")
print("  - cry")
print("  - clap")
print("  - knock")
print("  - alarm/siren")
print("  - glass-breaking sound effect")
print("  - gunshot sound effect")
print()
print("Starting in 3...")
time.sleep(1)

print("2...")
time.sleep(1)

print("1...")
time.sleep(1)

print()
print("🔴 RECORDING NOW")

try:
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
    )

    sd.wait()

except Exception as exc:
    print()
    print("MICROPHONE ERROR")
    print("----------------")
    print(exc)
    raise SystemExit(1)

print("⏹ Recording finished.")


# ============================================================
# CLEAN AUDIO
# ============================================================

waveform = audio[:, 0]

waveform = np.asarray(
    waveform,
    dtype=np.float32
)

print()
print(f"Samples: {len(waveform)}")
print(f"Sample rate: {SAMPLE_RATE} Hz")

peak = float(np.max(np.abs(waveform)))

print(f"Peak amplitude: {peak:.4f}")


# ============================================================
# PANNs INFERENCE
# ============================================================

print_header("RUNNING PANNs")

batch = waveform[None, :]

try:
    clipwise_output, embedding = model.inference(batch)

except Exception as exc:
    print()
    print("PANNs inference failed:")
    print(exc)
    raise SystemExit(1)


scores = clipwise_output[0]

print(
    f"Embedding shape: {embedding.shape}"
)


# ============================================================
# TOP GENERAL SOUNDS
# ============================================================

print_header("TOP 20 PANNs SOUNDS")

indices = np.argsort(scores)[::-1][:20]

for rank, idx in enumerate(indices, start=1):

    label = labels[idx]
    score = float(scores[idx])

    category = classify_label(label)

    marker = ""

    if category:
        marker = f"  <<< {category}"

    print(
        f"{rank:02d}. "
        f"{label:45s} "
        f"{score:.4f} "
        f"({score * 100:6.2f}%)"
        f"{marker}"
    )


# ============================================================
# EMERGENCY-RELEVANT RESULTS
# ============================================================

print_header("EMERGENCY-RELEVANT RESULTS")

found = []

for idx, score in enumerate(scores):

    label = labels[idx]

    category = classify_label(label)

    if category is not None:

        found.append(
            (
                category,
                label,
                float(score),
            )
        )

found.sort(
    key=lambda x: x[2],
    reverse=True
)


anything_found = False

for category, label, score in found:

    if score >= THRESHOLD:

        anything_found = True

        print(
            f"{category:20s} | "
            f"{label:35s} | "
            f"{score:.4f} "
            f"({score * 100:6.2f}%)"
        )


if not anything_found:

    print(
        f"No emergency sound exceeded "
        f"the threshold of {THRESHOLD:.2f}"
    )


# ============================================================
# FINAL
# ============================================================

print_header("TEST COMPLETE")

print()
print("PANNs is working if you received ranked sound classes above.")
print()
print(
    "Remember: PANNs scores represent acoustic evidence, "
    "not proof that an emergency occurred."
)