"""VoiceScorer: one caller clip (+ the AcousticAgent result the bridge already computed for it) -> voice result.

Reuses the bridge's acoustic analysis (PANNs scream/hazard events, whisper, loudness jump), so PANNs is NOT run twice.
Adds the two models Pipeline 2 brought: the WavLM stress classifier and the QnAce emotion model, both on the CPU.
Never raises: a model that cannot load is reported as an unavailable cue and the others still decide.
"""
import os
import threading
import time

import yaml

from . import fusion
from .audio import load_16k

HERE = os.path.dirname(os.path.abspath(__file__))


def load_settings(path=None):
    path = path or os.environ.get("AECI_VOICE_CONFIG") or os.path.join(HERE, "voice_config.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    md = cfg.get("stress_model_dir") or "models"
    cfg["stress_model_dir"] = md if os.path.isabs(md) or (len(md) > 1 and md[1] == ":") else os.path.join(HERE, md)
    h = cfg.get("hazard_ft") or {}
    hm = h.get("model")
    if hm and not (os.path.isabs(hm) or (len(hm) > 1 and hm[1] == ":")):
        h["model"] = os.path.join(HERE, hm)
    return cfg


class VoiceScorer:
    def __init__(self, cfg=None, log=print, stress_model=None, emotion_agent=None, hazard=None):
        self.cfg = cfg or load_settings()
        self.log = log
        self.stress, self.emotion = stress_model, emotion_agent
        self.hazard = hazard
        self.errors = {}
        self._loaded = stress_model is not None and emotion_agent is not None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._loaded:
                return self
            t0 = time.time()
            dev = self.cfg.get("device", "cpu")
            if self.stress is None:
                try:
                    from .stress_model import StressModel
                    self.stress = StressModel(self.cfg["stress_model_dir"], device=dev, log=self.log).load()
                except Exception as e:  # noqa: BLE001
                    self.errors["stress"] = f"{type(e).__name__}: {e}"
            if self.emotion is None:
                try:
                    from ser_qnace_agent import QnAceSERAgent          # the older project's wrapper (on sys.path)
                    qdir = os.environ.get("QNACE_MODEL_DIR") or self.cfg.get("qnace_model_dir")
                    agent = QnAceSERAgent(model_dir=qdir, device=dev)
                    av = agent.availability()
                    if av.get("status") != "ok":
                        raise RuntimeError(av.get("message"))
                    self.emotion = agent
                except Exception as e:  # noqa: BLE001
                    self.errors["emotion"] = f"{type(e).__name__}: {e}"
            hcfg = self.cfg.get("hazard_ft") or {}
            if self.hazard is None and hcfg.get("enabled", False):
                try:
                    from .hazard_ft import HazardFT
                    self.hazard = HazardFT(hcfg.get("model"), device=hcfg.get("device", dev), log=self.log).load()
                except Exception as e:  # noqa: BLE001
                    self.hazard = None
                    self.errors["hazard_ft"] = f"{type(e).__name__}: {e}"
            self._loaded = True
            self.log(f"[voice] stress={'ok' if self.stress else 'OFF'} emotion={'ok' if self.emotion else 'OFF'} "
                     f"fine-tuned PANNs={'ok' if self.hazard else 'OFF'} "
                     f"on {dev} in {time.time() - t0:.1f}s" + (f"  problems: {self.errors}" if self.errors else ""))
            return self

    def status(self):
        return {"loaded": self._loaded, "stress": self.stress is not None, "emotion": self.emotion is not None,
                "hazard_ft": self.hazard is not None, "errors": dict(self.errors)}

    def score(self, wav_path, acoustic=None):
        t0 = time.time()
        try:
            self.load()
            wav = load_16k(wav_path)
            usable, level, why = speech_gate(wav, acoustic, self.cfg)
            if not usable:
                stress = {"status": "unavailable", "message": why}
                emotion = {"status": "unavailable", "message": why}
            elif self.stress is not None:
                try:
                    stress = self.stress.predict(wav)
                except Exception as e:  # noqa: BLE001
                    stress = {"status": "error", "message": f"{type(e).__name__}: {e}"}
            else:
                stress = {"status": "unavailable", "message": self.errors.get("stress", "not loaded")}
            if not usable:
                pass
            elif self.emotion is not None:
                emotion = self.emotion.analyze_array(wav, 16000)
            else:
                emotion = {"status": "unavailable", "message": self.errors.get("emotion", "not loaded")}
            hazard = None
            if self.hazard is not None:
                try:
                    from .hazard_ft import load_32k
                    hazard = self.hazard.predict(load_32k(wav_path))
                except Exception as e:  # noqa: BLE001
                    hazard = {"status": "error", "message": f"{type(e).__name__}: {e}"}
            cues = fusion.extract_cues(stress, emotion, acoustic or {}, self.cfg, hazard_ft=hazard)
            d = fusion.decide(cues, self.cfg, stress)
            em = (emotion or {}).get("data") or {}
            return {"status": "ok", "voice_score": d["voice_score"], "decision": d["decision"], "action": d["action"],
                    "reasons": d["reasons"], "triggers": d["triggers"], "unavailable": d["unavailable"],
                    "cues": [{k: c[k] for k in ("name", "label", "strength", "weight", "detail", "available")} for c in cues],
                    "stress_prob": (stress or {}).get("prob"), "emotion_top": em.get("top_label"),
                    "hazard_ft": (hazard or {}).get("data"),
                    "speech_gate": {"usable": usable, "loudest_dbfs": None if level == float("-inf") else round(level, 1),
                                    "reason": why},
                    "duration_s": round(len(wav) / 16000, 2), "elapsed_s": round(time.time() - t0, 2)}
        except Exception as e:  # noqa: BLE001  - voice evidence must never break the distress endpoint
            return {"status": "error", "message": f"{type(e).__name__}: {e}", "elapsed_s": round(time.time() - t0, 2)}


def loudest_dbfs(wav, sr=16000, win_s=0.5):
    """Level of the loudest half-second of the clip, in dBFS (-inf for digital silence)."""
    import numpy as np
    x = np.asarray(wav, dtype=np.float64)
    n = max(1, int(win_s * sr))
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    m = len(x) // n
    r = np.sqrt(np.mean(np.square(x[:m * n].reshape(m, n)), axis=1))
    return float(20.0 * np.log10(max(float(r.max()), 1e-12)))


def speech_gate(wav, acoustic, cfg):
    """15 Nov 2026: the stress and emotion models were trained on clearly audible speech. On a near-silent clip (a
    microphone set far too low) the stress model returned P(stressed) ~ 1.0 and the voice score escalated with nobody
    speaking. So they only run when the clip holds usable speech: NOT (speech detector found no speech AND the clip is
    quiet), and never below the silence level. Scream / hazard detection (PANNs) is not affected: those are not speech."""
    g = (cfg or {}).get("speech_gate") or {}
    min_speech = float(g.get("min_speech_s", 0.3))
    quiet, silent = float(g.get("quiet_dbfs", -35.0)), float(g.get("silent_dbfs", -55.0))
    level = loudest_dbfs(wav)
    sil = (acoustic or {}).get("silence") or {}
    sd = (sil.get("data") or {}).get("speech_duration_s") if sil.get("status") == "ok" else None
    if level < silent:
        return False, level, f"clip is near-silent (loudest {level:.0f} dBFS): check the microphone level"
    if sd is not None and sd < min_speech and level < quiet:
        return False, level, (f"no speech detected and the clip is quiet (loudest {level:.0f} dBFS): "
                              f"check the microphone level")
    return True, level, None


def call_level(per_turn_results):
    """Most severe turn wins (same rule as Pipeline 2's live call)."""
    return fusion.aggregate_turns([r for r in per_turn_results if (r or {}).get("status") == "ok"])
