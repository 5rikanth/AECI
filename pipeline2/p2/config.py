"""Configuration loading and path helpers."""
import copy
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    "aeci_root": "", "qnace_model_dir": "", "datasets": {}, "work_dir": "work", "logs_dir": "logs",
    "stress_model": {"backbone": "microsoft/wavlm-base-plus", "fallback_backbone": "facebook/wav2vec2-base",
                     "max_seconds": 8.0, "device": "auto", "dir": "models/stress"},
    "fusion": {"weights": {"vocal_stress": 0.85, "emotion_distress": 0.6, "scream_or_cry": 1.0,
                           "background_hazard": 1.0, "whisper": 0.4, "loudness_jump": 0.3},
               "emotion_ramp": [0.4, 1.0], "loudness_jump_db": [6.0, 20.0]},
    "decision": {"escalate_at": 60, "monitor_at": 30, "hard_trigger": 0.5},
    "integration": {"voice_discount": 0.6, "escalate_at": 50, "monitor_at": 25},
    "location": {"asr_device": "cuda", "max_attempts": 2, "record_seconds_hint": 8},
}


def _merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def resolve(path):
    """Relative paths are taken relative to the Pipeline 2 folder."""
    if not path:
        return path
    return path if os.path.isabs(path) or (len(path) > 1 and path[1] == ":") else os.path.join(ROOT, path)


def load_config(path=None):
    path = path or os.environ.get("P2_CONFIG") or os.path.join(ROOT, "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, raw)
    cfg["_path"] = path
    return cfg


def work_path(cfg, *parts):
    p = os.path.join(resolve(cfg["work_dir"]), *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def add_aeci_to_path(cfg):
    """Make the frozen older project importable (acoustic_agent, audio_io, asr_agent, risk_scoring...)."""
    root = cfg.get("aeci_root")
    if not root or not os.path.isdir(root):
        raise FileNotFoundError(f"aeci_root not found: {root!r} (set it in config.yaml)")
    if root not in sys.path:
        sys.path.insert(0, root)
    if cfg.get("qnace_model_dir") and not os.environ.get("QNACE_MODEL_DIR"):
        os.environ["QNACE_MODEL_DIR"] = cfg["qnace_model_dir"]
    return root
