"""
Dataset manifests and the stress label mapping.

Stress labels are a PROXY built from acted / collected emotion labels (no free English dataset has real
stress labels): high-arousal negative states (anger, fear, panic, screams, pain, crying) = 1 "stressed",
calm states (neutral, calm, happy, pleasure, excited) = 0 "not stressed". Ambiguous states (sad speech,
disgust, surprise, boredom, breathing, disappointment) are kept in the manifest with label None: they are
never trained on, but the evaluation reports how the model scores them.
"""
import csv
import glob
import os
import zlib

FIELDS = ["path", "dataset", "speaker", "emotion", "intensity", "kind", "label", "split", "variant"]

# ---------------------------------------------------------------- CREMA-D  (1001_DFA_ANG_XX.wav)
CREMAD_EMO = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
CREMAD_LABEL = {"anger": 1, "fear": 1, "neutral": 0, "happy": 0}

# ---------------------------------------------------------------- RAVDESS (03-01-05-02-01-01-12.wav)
RAVDESS_EMO = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "anger", "06": "fear",
               "07": "disgust", "08": "surprise"}
RAVDESS_LABEL = {"anger": 1, "fear": 1, "neutral": 0, "calm": 0, "happy": 0}

# ---------------------------------------------------------------- ASVP-ESD (03-02-06-01-01-110-02-02-02-16.wav)
# Codes from the dataset's Zenodo page: field 2 vocal channel (01 speech, 02 non-speech), field 3 emotion,
# field 4 intensity, field 6 actor, field 7 age (04 = baby), field 9 language (02 = English), field 10 variant
# (fear: 16 scream, 36 panic; sad: 14 cry ...).
ASVP_EMO = {"01": "boredom", "02": "neutral", "03": "happy", "04": "sad", "05": "anger", "06": "fear",
            "07": "disgust", "08": "surprise", "09": "excited", "10": "pleasure", "11": "pain",
            "12": "disappointment", "13": "breath"}
ASVP_LABEL_ANY = {"anger": 1, "fear": 1, "pain": 1, "neutral": 0, "happy": 0, "excited": 0, "pleasure": 0}


def stable_split(dataset, speaker, val=15, test=15):
    """Speaker-independent, deterministic split (same speaker -> same split on every machine)."""
    h = zlib.crc32(f"{dataset}:{speaker}".encode()) % 100
    return "test" if h < test else ("val" if h < test + val else "train")


def parse_cremad(name):
    parts = os.path.splitext(os.path.basename(name))[0].split("_")
    if len(parts) != 4 or parts[2] not in CREMAD_EMO:
        return None
    emo = CREMAD_EMO[parts[2]]
    return {"speaker": parts[0], "emotion": emo, "intensity": parts[3], "kind": "speech",
            "label": CREMAD_LABEL.get(emo), "variant": parts[1]}


def parse_ravdess(name):
    parts = os.path.splitext(os.path.basename(name))[0].split("-")
    if len(parts) != 7 or parts[2] not in RAVDESS_EMO or parts[1] != "01":  # speech channel only
        return None
    emo = RAVDESS_EMO[parts[2]]
    return {"speaker": parts[6], "emotion": emo, "intensity": {"01": "normal", "02": "strong"}.get(parts[3], parts[3]),
            "kind": "speech", "label": RAVDESS_LABEL.get(emo), "variant": parts[4]}


def parse_asvp(name):
    parts = os.path.splitext(os.path.basename(name))[0].split("-")
    if len(parts) < 9 or parts[2] not in ASVP_EMO:
        return None
    channel, emo, age, lang = parts[1], ASVP_EMO[parts[2]], parts[6], parts[8]
    if age == "04":
        return None                                   # babies: not relevant to callers
    kind = "nonverbal" if channel == "02" else "speech"
    if kind == "speech" and lang != "02":
        return None                                   # speech must be English; non-speech is language-free
    label = ASVP_LABEL_ANY.get(emo)
    if emo == "sad" and kind == "nonverbal":
        label = 1                                     # crying
    return {"speaker": parts[5], "emotion": emo, "intensity": {"01": "normal", "02": "high"}.get(parts[3], parts[3]),
            "kind": kind, "label": label, "variant": parts[9] if len(parts) > 9 else ""}


def _rows(dataset, files, parser, split_fn):
    rows, skipped = [], 0
    for f in sorted(files):
        meta = parser(f)
        if meta is None:
            skipped += 1
            continue
        rows.append(dict(meta, path=f, dataset=dataset, split=split_fn(dataset, meta["speaker"])))
    return rows, skipped


def ravdess_files(root):
    """Top-level Actor_XX folders only (the Kaggle zip also contains a duplicate copy in a subfolder)."""
    files = glob.glob(os.path.join(root, "Actor_*", "*.wav"))
    if not files:
        files = glob.glob(os.path.join(root, "**", "Actor_*", "*.wav"), recursive=True)
    seen, out = set(), []
    for f in files:
        b = os.path.basename(f)
        if b not in seen:
            seen.add(b)
            out.append(f)
    return out


def build_manifest(datasets_cfg):
    """-> (rows, report). report = per-dataset counts and problems, for the 'check' step."""
    all_rows, report = [], {}
    spec = {
        "cremad": (lambda r: glob.glob(os.path.join(r, "*.wav")), parse_cremad, stable_split, 7442),
        "ravdess": (ravdess_files, parse_ravdess, lambda d, s: "external_test", 1440),
        "asvp": (lambda r: glob.glob(os.path.join(r, "**", "*.wav"), recursive=True), parse_asvp, stable_split, None),
    }
    for name, (lister, parser, split_fn, expected) in spec.items():
        root = (datasets_cfg or {}).get(name)
        if not root:
            report[name] = {"status": "not configured"}
            continue
        if not os.path.isdir(root):
            report[name] = {"status": "missing", "path": root}
            continue
        files = lister(root)
        rows, skipped = _rows(name, files, parser, split_fn)
        lab = [r for r in rows if r["label"] is not None]
        report[name] = {"status": "ok", "path": root, "files": len(files), "usable": len(rows), "skipped": skipped,
                        "stressed": sum(r["label"] == 1 for r in lab), "not_stressed": sum(r["label"] == 0 for r in lab),
                        "unlabelled_kept_for_analysis": len(rows) - len(lab)}
        if expected and len(files) != expected:
            report[name]["warning"] = f"expected {expected} files, found {len(files)}"
        all_rows += rows
    return all_rows, report


def clip_id(row):
    """Stable cache key for a clip."""
    return f'{row["dataset"]}__{os.path.splitext(os.path.basename(row["path"]))[0]}'


def write_manifest(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"]) if r.get("label") not in (None, "") else None
    return rows
