"""
aeci_config.py

Single place for every tunable setting in AECI: model names/paths, audio
format, acoustic thresholds, and the Composite Risk Confidence weights.

Everything here is a plain Python constant so it can be read, diffed and
cited in the project report. Paths can be overridden with environment
variables so the same code runs on the WSL dev machine and elsewhere
without editing source.

NOTHING in this file is a learned or calibrated value. Every threshold is
an engineering starting point and is labelled as such. See README.md,
"Scoring formula", for how they are used.
"""

import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
BASE_LLM = os.environ.get("AECI_BASE_LLM", "Qwen/Qwen2.5-1.5B-Instruct")
ASR_MODEL_NAME = os.environ.get("AECI_ASR_MODEL", "moorlee/qwen3-asr-0.6b-hinglish")

# --- GPU memory policy (6 GB cards: the ASR model must not share the GPU with the LLM) -----------------------------
# AECI_ASR_DEVICE: "auto" (default) | "cpu" | "cuda".  auto = CUDA only when the card has >= ASR_AUTO_MIN_VRAM_GB of
# total VRAM, otherwise CPU.  The weights and decoding settings are identical on both devices; float32 on CPU is
# slightly MORE precise than bfloat16 on CUDA, so accuracy is unchanged and only speed differs.
ASR_DEVICE = os.environ.get("AECI_ASR_DEVICE", "auto").strip().lower()
ASR_AUTO_MIN_VRAM_GB = 10.0
# AECI_LLM_4BIT=1 loads the Qwen2.5 extractor in 4-bit (needs bitsandbytes; falls back to fp16 if missing).
LLM_4BIT = os.environ.get("AECI_LLM_4BIT", "0").strip().lower() in ("1", "true", "yes", "on")


def resolve_asr_device(setting=None):
    """-> "cpu" or "cuda:0". Re-reads the environment each call. Never raises."""
    setting = (setting if setting is not None else os.environ.get("AECI_ASR_DEVICE", ASR_DEVICE)).strip().lower()
    if setting.startswith("cuda"):
        return "cuda:0"
    if setting == "cpu":
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            if total_gb >= ASR_AUTO_MIN_VRAM_GB:
                return "cuda:0"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"

# Trained service-recommender LoRA. The folder is looked up in this order (first one that holds an
# adapter_config.json wins):
#   1. AECI_SERVICE_LORA   2. AECI_V2_ADAPTER (the name used by gui_app_fixed.py / the real-model check)
#   3. <this project>/service_recommender_v2_lora
#   4. <parent of this project>/service_recommender_v2_lora         (claude_finetune\\service_recommender_v2_lora)
#   5. <parent>/files/service_recommender_v2_lora                   (the older working folder)
#   6. the WSL default below
# If none exists the service agent falls back to the prompt-only path (GitHub version) and says so, with the
# list of folders it searched -- it never silently pretends the adapter was used.
_PARENT = os.path.dirname(PROJECT_DIR)
WSL_DEFAULT_SERVICE_LORA = "/mnt/d/Final_year_project/claude_finetune/service_recommender_v2_lora"


def service_lora_candidates():
    """Re-read the environment on every call (so a changed AECI_SERVICE_LORA / AECI_V2_ADAPTER is honoured)."""
    return [p for p in (
        os.environ.get("AECI_SERVICE_LORA"),
        os.environ.get("AECI_V2_ADAPTER"),
        os.path.join(PROJECT_DIR, "service_recommender_v2_lora"),
        os.path.join(_PARENT, "service_recommender_v2_lora"),
        os.path.join(_PARENT, "files", "service_recommender_v2_lora"),
        WSL_DEFAULT_SERVICE_LORA,
    ) if p]


SERVICE_LORA_CANDIDATES = service_lora_candidates()


def resolve_service_lora():
    """-> (path, found).
    An explicitly configured folder is AUTHORITATIVE: if AECI_SERVICE_LORA (or, failing that, AECI_V2_ADAPTER) is set,
    that folder is the answer whether or not it exists, so a typo is reported instead of silently using another copy.
    With neither variable set, the default candidates are searched in order and the first folder holding an
    adapter_config.json wins; if none does, (first candidate, False) is returned."""
    for var in ("AECI_SERVICE_LORA", "AECI_V2_ADAPTER"):
        v = os.environ.get(var)
        if v:
            return v, os.path.isfile(os.path.join(v, "adapter_config.json"))
    cands = service_lora_candidates()
    for cand in cands:
        if os.path.isfile(os.path.join(cand, "adapter_config.json")):
            return cand, True
    return cands[0], False


def service_lora_is_configured():
    """True when the adapter location was chosen explicitly (environment variable), not discovered."""
    return bool(os.environ.get("AECI_SERVICE_LORA") or os.environ.get("AECI_V2_ADAPTER"))


SERVICE_LORA_PATH, SERVICE_LORA_FOUND = resolve_service_lora()

KB_DIR = os.environ.get("AECI_KB_DIR", os.path.join(PROJECT_DIR, "knowledge_base"))
PROTOCOL_DIR = os.path.join(KB_DIR, "protocols")

# ---------------------------------------------------------------------------
# Audio format
# ---------------------------------------------------------------------------
MASTER_SR = 16000        # ASR, Silero VAD and RMS/dBFS all run on this
PANNS_SR = 32000         # PANNs Cnn14 checkpoints were trained at 32 kHz

# CAPTURE_SR: the microphone is recorded at this rate, not at MASTER_SR.
# Root cause of PANNs missing high-frequency events (glass breaking, gunshots):
# audio was previously captured directly at 16 kHz, so AudioStore.get(32000)
# for PANNs was upsampling from 16 kHz -- Nyquist caps real content at 8 kHz,
# well below where glass-break/gunshot transients live. Capturing natively at
# PANNS_SR means PANNs gets the real, unmodified recording (zero resampling),
# and MASTER_SR for ASR/VAD is a clean scipy polyphase DOWNsample from this --
# strictly as good as or better than capturing at 16 kHz directly.
CAPTURE_SR = PANNS_SR
RECORDINGS_DIR = os.environ.get("AECI_RECORDINGS_DIR", os.path.join(PROJECT_DIR, "recordings"))

# A recording is rejected as unusable if it is shorter than this or if
# (almost) every sample is digital silence.
MIN_RECORDING_S = 0.5
SILENT_PEAK_DBFS = -60.0   # peak below this = effectively no signal from mic
CLIPPING_FRACTION_WARN = 0.01

# ---------------------------------------------------------------------------
# Acoustic agent
# ---------------------------------------------------------------------------
PANNS_DATA_DIR = os.environ.get("AECI_PANNS_DIR", os.path.join(os.path.expanduser("~"), "panns_data"))
PANNS_TAGGING_CKPT = os.path.join(PANNS_DATA_DIR, "Cnn14_mAP=0.431.pth")
# panns_inference saves the SED checkpoint under this (shorter) name
PANNS_SED_CKPT = os.path.join(PANNS_DATA_DIR, "Cnn14_DecisionLevelMax.pth")
PANNS_LABELS_CSV = os.path.join(PANNS_DATA_DIR, "class_labels_indices.csv")
PANNS_LABELS_BUNDLED = os.path.join(PROJECT_DIR, "assets", "class_labels_indices.csv")

# "windowed" = Cnn14 AudioTagging run on overlapping windows (default,
#              uses the checkpoint you already have)
# "sed"      = Cnn14_DecisionLevelMax frame-wise output (needs 2nd checkpoint)
# "both"     = run both and merge evidence
PANNS_METHOD = os.environ.get("AECI_PANNS_METHOD", "windowed")
PANNS_WINDOW_S = 2.0
PANNS_HOP_S = 0.5
PANNS_BATCH = 8
# Cnn14's mel filterbank spans 50 Hz - 14 kHz. Broadband events such as glass breaking and gunshots carry much of
# their energy above 8 kHz; audio whose Nyquist is below this has a spectral "hole" the model never saw in training.
PANNS_FMAX_HZ = 14000
# ASR speech-signal gate (defence in depth behind audio_io.validate_audio, which already refuses recordings below
# SILENT_PEAK_DBFS at ingestion): audio whose LOUDEST sample is below this carries no usable speech (speech peaks ~20 dB
# above its RMS, so this is speech at about -80 dBFS RMS - 30 dB below the tests' whisper-level fixture). It is the SAME
# number as the ingestion limit on purpose, so the two checks can never disagree. Anything louder, however quiet, is still
# sent to ASR. Acoustic analysis is never gated.
ASR_MIN_PEAK_DBFS = SILENT_PEAK_DBFS

# Hysteresis for turning per-window scores into timed events: a segment
# starts when a window reaches ONSET and continues while windows stay
# above OFFSET. Starting values -- tune on your own recordings.
EVENT_ONSET_DEFAULT = 0.20
EVENT_OFFSET_DEFAULT = 0.10
MERGE_GAP_S = 0.5            # join segments of the same label closer than this
PERSISTENT_MIN_S = 4.0       # a segment this long, or...
PERSISTENT_MIN_FRACTION = 0.5  # ...covering this share of the call, is "persistent background"

# Curated subset of the 527 AudioSet labels. category drives which
# acoustic sub-score an event feeds; onset overrides the default for
# labels that PANNs is known to over-fire on when speech is present.
EMERGENCY_LABELS = {
    # distress (human non-verbal)
    "Screaming": {"category": "distress"},
    "Crying, sobbing": {"category": "distress"},
    "Baby cry, infant cry": {"category": "distress"},
    "Whimper": {"category": "distress"},
    "Wail, moan": {"category": "distress"},
    "Groan": {"category": "distress"},
    # Shout/Yell co-fire on loud normal speech, so they need a higher bar
    "Shout": {"category": "distress", "onset": 0.35},
    "Yell": {"category": "distress", "onset": 0.35},
    "Children shouting": {"category": "distress", "onset": 0.35},
    "Battle cry": {"category": "distress", "onset": 0.35},
    # hazard
    "Gunshot, gunfire": {"category": "hazard"},
    "Machine gun": {"category": "hazard"},
    "Explosion": {"category": "hazard"},
    "Boom": {"category": "hazard"},
    "Glass": {"category": "hazard"},
    "Shatter": {"category": "hazard"},
    "Breaking": {"category": "hazard"},
    "Smash, crash": {"category": "hazard"},
    "Fire": {"category": "hazard"},
    "Crackle": {"category": "hazard", "onset": 0.30},
    "Fire alarm": {"category": "hazard"},
    "Smoke detector, smoke alarm": {"category": "hazard"},
    "Alarm": {"category": "hazard"},
    "Car alarm": {"category": "hazard"},
    "Siren": {"category": "hazard"},
    "Civil defense siren": {"category": "hazard"},
    "Police car (siren)": {"category": "hazard"},
    "Ambulance (siren)": {"category": "hazard"},
    "Fire engine, fire truck (siren)": {"category": "hazard"},
    "Emergency vehicle": {"category": "hazard"},
    "Bang": {"category": "hazard", "onset": 0.30},
    "Slam": {"category": "hazard", "onset": 0.30},
    "Thump, thud": {"category": "hazard", "onset": 0.30},
    "Slap, smack": {"category": "hazard", "onset": 0.30},
    # context (reported, low-weight, never raises severity on its own)
    "Vehicle horn, car horn, honking": {"category": "context"},
    "Air horn, truck horn": {"category": "context"},
    "Crowd": {"category": "context"},
    "Hubbub, speech noise, speech babble": {"category": "context", "onset": 0.30},
    "Bark": {"category": "context"},
}

# Volume / whisper heuristics, applied to ACTIVE SPEECH LEVEL (dBFS over
# VAD speech regions only), not the whole-file mean -- a whole-file mean
# is dragged down by silence and falsely reports "whisper" on any call
# with pauses.
LOW_VOLUME_DBFS = -35.0
WHISPER_DBFS = -45.0
# Fraction of VAD speech frames with a detectable pitch (librosa.pyin),
# below which speech is flagged as possibly whispered on PITCH grounds --
# independent of recording gain/AGC, unlike WHISPER_DBFS above. A true
# whisper has no vocal-fold vibration (no f0) regardless of how loud the
# mic/AGC made it. Starting-point threshold, not yet validated.
WHISPER_VOICED_FRACTION = 0.35
LONG_PAUSE_S = 2.0
SPEECH_CHANGE_WINDOW_S = 1.0

# ---------------------------------------------------------------------------
# Composite Risk Confidence Score
# ---------------------------------------------------------------------------
# Top-level weights. MUST sum to 1.0 (checked at import by risk_scoring).
# Rationale for the defaults:
#   text           0.30  most direct evidence -- what the caller said
#   acoustic       0.25  independent channel; carries non-verbal events
#   conversation   0.15  behavioural cues, weaker per Burns & Moffitt (2014)
#   implicit_help  0.15  PPT Obj. 2 / Stokoe & Richardson (2023)
#   asr            0.10  reliability of the text channel (TRIDENT idea)
#   protocol       0.05  whether a verified protocol matches; mostly
#                        redundant with text so kept small
RISK_WEIGHTS = {
    "text": 0.30,
    "acoustic": 0.25,
    "conversation": 0.15,
    "implicit_help": 0.15,
    "asr": 0.10,
    "protocol": 0.05,
}

# How sub-cues inside one component are combined:
#   "max_plus_corroboration": strongest cue + bonus for each other cue
#        (a single gunshot is not diluted by four absent cues)
#   "weighted_mean": plain weighted average with the sub-weights below
SUBSCORE_AGGREGATION = "max_plus_corroboration"
CORROBORATION_BONUS = 20.0   # points added per 100 points of other cues

ACOUSTIC_SUBWEIGHTS = {       # only used when SUBSCORE_AGGREGATION == weighted_mean
    "distress_event": 0.30,
    "hazard_event": 0.30,
    "whisper": 0.15,
    "long_pause": 0.15,
    "speech_change": 0.10,
}

# If less than this share of the total weight has evidence available,
# the UI labels the score as LOW COVERAGE.
MIN_COVERAGE_WARN = 0.60

# Score bands used only for wording in the UI -- NOT decision thresholds.
SCORE_BANDS = [(70, "Strong evidence"), (40, "Moderate evidence"), (15, "Weak evidence"), (0, "Little/no evidence")]

# Inside a component, how much of its evidence each layer provides. Used
# ONLY for Evidence Coverage (if the LLM layer did not run, the component
# still scores from its deterministic cues, but coverage drops).
COMPONENT_EVIDENCE_SHARES = {
    "conversation": {"deterministic": 0.6, "llm": 0.4},
    "implicit_help": {"deterministic": 0.5, "llm": 0.5},
}

# Severity (from the text channel ONLY -- extractor + service-agent
# correction; the acoustic bump used for the displayed severity is NOT fed
# back here, to avoid counting acoustic evidence twice).
SEVERITY_POINTS = {"critical": 100, "high": 75, "medium": 50, "low": 20}
TYPE_ONLY_POINTS = 40      # emergency type stated but severity unclear
INJURY_CUE_POINTS = 60

# Linear maps from measurement to 0-100 cue strength: (value_at_0, value_at_100)
WHISPER_MAP_DBFS = (-35.0, -50.0)     # active speech level
PAUSE_MAP_S = (1.0, 6.0)              # longest pause between speech
SPEECH_CHANGE_MAP_DB = (6.0, 20.0)    # largest 1 s level jump

# ASR reliability proxy (used only if token confidence is unavailable)
ASR_MIN_SPEECH_S = 2.0                # speech needed for full duration factor
ASR_PLAUSIBLE_WPS = (1.0, 4.0)        # words per second of VAD speech
ASR_IMPLAUSIBLE_WPS = (0.4, 6.5)      # factor bottoms out at 0.4 beyond these

# Ceiling on how much a single signal-level acoustic cue can contribute.
# PANNs events can reach 100 (the model's own probability x 100); pause,
# volume and level-change cues are "supporting evidence only" (PPT slide 18,
# Demareva 2026), so on their own they cannot max out the acoustic component.
ACOUSTIC_CUE_CAPS = {"whisper": 70.0, "long_pause": 60.0, "speech_change": 50.0}


# ---------------------------------------------------------------------------
# CRCS v2 -- three separate measurements (see risk_scoring.py and CHANGES_final_crcs_redesign.md)
#
# Every number below is a HEURISTIC PRIOR chosen by the project authors. None has been fitted to labelled outcomes,
# so the resulting scores are ordinal evidence-strength indicators, NOT probabilities and NOT calibrated.
# ---------------------------------------------------------------------------
# Strength s in (0,1) of ONE independent, grounded, caller-stated fact. Incident Evidence Strength is
#     IES = 100 * (1 - prod_i (1 - s_i))        over the DE-DUPLICATED ledger (noisy-OR)
# so an extra independent fact can only raise it, a duplicate adds nothing, and an absent optional channel adds nothing
# AND removes nothing.
EVIDENCE_STRENGTH = {
    "incident_report": 0.40,      # caller describes an accident / fire / crime at all (a bare report is already "Weak")
    "unconscious": 0.60, "breathing_difficulty": 0.60, "inhalation": 0.50, "burn": 0.50, "fracture": 0.45,
    "bleeding": 0.45, "injured": 0.35, "pain": 0.30,
    "chest_pain": 0.30,           # a reported symptom, scored at the SAME prior as generic pain (a heuristic prior, not a risk model)
    "trapped": 0.50,              # a person who cannot get out
    "fire_confirmed": 0.70,       # fire / flame / explosion stated as present
    "smoke_unconfirmed": 0.30,    # smoke, fire not confirmed: a hazard to assess, not a confirmed fire
    "service_need": 0.35, "crime_or_threat": 0.45,
}
# Conversation cues that record only that the caller did not know / did not answer. "I don't know" is ordinary caller uncertainty
# (it is what a witness says about a stranger's medical state), so these are SHOWN but never counted as emergency evidence.
NON_EVIDENCE_CUES = {"non_answer": "caller said they do not know; ordinary uncertainty, not evidence of an emergency",
                     "qa_non_answer": "dispatcher question answered with 'I do not know'; ordinary uncertainty, not evidence of an emergency"}
HEDGED_FACTOR = 0.5               # a hedged statement ("shayad", "maybe") counts at half strength
CHANNEL_DISCOUNT = {              # optional corroborating channels are weaker than an explicit statement
    "acoustic_event": 1.0,        # PANNs class probability used as is
    "acoustic_context": 0.5,      # whisper / pause / level jump: behaviour cues, not events
    "conversation": 0.5, "implicit_help": 0.5,
}
EVIDENCE_BANDS = [(75, "Strong"), (50, "Moderate"), (25, "Weak"), (0, "Insufficient")]
EVIDENCE_BAND_BASIS = (
    "Because IES = 1 - prod(1 - s): a bare incident report alone = 40 (Weak); a report plus one clearly stated injury "
    "(~0.35-0.45) = 61-67 (Moderate); a report plus an injury plus entrapment or a confirmed hazard >= 75 (Strong); "
    "below 25 there is no grounded emergency fact. Cut-offs 75/50/25 are quartile-style wording bands, not decision "
    "thresholds and not calibrated.")
# Extraction Confidence = weighted mean of the APPLICABLE components below (weights renormalised over those).
EXTRACTION_WEIGHTS = {"fact_confidence": 0.40, "claim_agreement": 0.20, "identity_stability": 0.15,
                      "location_confidence": 0.15, "consistency": 0.10}
EXTRACTION_BANDS = [(80, "High"), (55, "Moderate"), (0, "Low")]
HEDGED_GROUNDING = 0.6            # fact-level grounding factor for an attribution the caller hedged
CONFLICT_PENALTY = 0.2            # per disclosed contradiction in the consistency component


# ---- ASR hallucination guard (asr_guard.py) ----
ASR_PRE_VAD = True             # run VAD before ASR; ASR hears only the padded speech regions
ASR_SKIP_IF_NO_SPEECH = True   # if VAD (after a whisper-sensitive retry on normalised audio) finds no speech, ASR is not run
