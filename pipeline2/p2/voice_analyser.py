"""
VoiceAnalyser: one audio clip -> every voice model's output -> cues -> voice score -> decision.

Models (no ASR here):
    stress    new WavLM + logistic-regression stress model           GPU if available (~0.4 GB)
    emotion   QnAce wav2vec2 emotion model (older project, unchanged) GPU if available (~0.4 GB)
    acoustic  older AcousticAgent: Silero VAD, whisper / level, PANNs scream + hazard events    CPU
Each model is optional: if one cannot load, its cues are reported as unavailable and the rest still decide.
"""
import os
import time

from . import fusion
from .audio import load_16k
from .config import add_aeci_to_path, resolve


def _unavail(msg):
    return {"status": "unavailable", "message": msg}


class VoiceAnalyser:
    def __init__(self, cfg, log=print, use_stress=True, use_emotion=True, use_acoustic=True):
        self.cfg, self.log = cfg, log
        self.use = {"stress": use_stress, "emotion": use_emotion, "acoustic": use_acoustic}
        self.stress = self.emotion = self.acoustic = None
        self.load_errors = {}
        self._aeci_ok = False

    # ------------------------------------------------------------ loading
    def _aeci(self):
        if not self._aeci_ok:
            add_aeci_to_path(self.cfg)
            self._aeci_ok = True

    def load(self):
        t0 = time.time()
        if self.use["stress"] and self.stress is None and "stress" not in self.load_errors:
            try:
                from .stress_model import StressModel
                sm = self.cfg["stress_model"]
                self.stress = StressModel(resolve(sm["dir"]), device=sm.get("device", "auto"), log=self.log).load()
            except Exception as e:  # noqa: BLE001
                self.load_errors["stress"] = f"{type(e).__name__}: {e}"
        if self.use["emotion"] and self.emotion is None and "emotion" not in self.load_errors:
            try:
                self._aeci()
                from ser_qnace_agent import QnAceSERAgent
                agent = QnAceSERAgent(model_dir=self.cfg.get("qnace_model_dir") or None)
                av = agent.availability()
                if av.get("status") != "ok":
                    raise RuntimeError(av.get("message"))
                self.emotion = agent
            except Exception as e:  # noqa: BLE001
                self.load_errors["emotion"] = f"{type(e).__name__}: {e}"
        if self.use["acoustic"] and self.acoustic is None and "acoustic" not in self.load_errors:
            try:
                self._aeci()
                from acoustic_agent import AcousticAgent
                self.acoustic = AcousticAgent(device="cpu", verbose=False)
            except Exception as e:  # noqa: BLE001
                self.load_errors["acoustic"] = f"{type(e).__name__}: {e}"
        for k, v in self.load_errors.items():
            self.log(f"[voice] {k} unavailable: {v}")
        self.log(f"[voice] models ready in {time.time() - t0:.1f}s "
                 f"(stress={'ok' if self.stress else 'off'}, emotion={'ok' if self.emotion else 'off'}, "
                 f"acoustic={'ok' if self.acoustic else 'off'})")
        return self

    def unload(self):
        """Free GPU memory (used before Pipeline 1 runs in the comparison, and at the end of a call)."""
        if self.stress is not None:
            self.stress.unload()
        if self.emotion is not None:
            self.emotion.model = None
        self.stress = self.emotion = self.acoustic = None
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ------------------------------------------------------------ analysis
    def analyze_file(self, path):
        t0 = time.time()
        self.load()
        out = {"path": path, "timings": {}}
        wav = load_16k(path)
        out["duration_s"] = round(len(wav) / 16000, 2)

        t = time.time()
        if self.stress is not None:
            try:
                out["stress"] = self.stress.predict(wav)
            except Exception as e:  # noqa: BLE001
                out["stress"] = {"status": "error", "message": f"{type(e).__name__}: {e}"}
        else:
            out["stress"] = _unavail(self.load_errors.get("stress", "disabled"))
        out["timings"]["stress_s"] = round(time.time() - t, 2)

        t = time.time()
        out["emotion"] = self.emotion.analyze_array(wav, 16000) if self.emotion is not None else \
            _unavail(self.load_errors.get("emotion", "disabled"))
        out["timings"]["emotion_s"] = round(time.time() - t, 2)

        t = time.time()
        if self.acoustic is not None:
            try:
                from audio_io import AudioStore
                out["acoustic"] = self.acoustic.analyze(store=AudioStore(path))
            except Exception as e:  # noqa: BLE001
                out["acoustic"] = {"status": "error", "events": {"status": "error", "message": str(e)}}
        else:
            out["acoustic"] = {"events": _unavail(self.load_errors.get("acoustic", "disabled"))}
        out["timings"]["acoustic_s"] = round(time.time() - t, 2)

        cues = fusion.extract_cues(out["stress"], out["emotion"], out["acoustic"], self.cfg)
        out["cues"] = cues
        out["result"] = fusion.decide(cues, self.cfg, out["stress"])
        out["timings"]["total_s"] = round(time.time() - t0, 2)
        return out


def summary_card(res):
    """Short human-readable result for the console."""
    r = res["result"]
    lines = [f"  DECISION: {r['decision']}   voice score {r['voice_score']}/100",
             f"  Action:   {r['action']}"]
    if r["triggers"]:
        lines.append("  Triggers: " + "; ".join(r["triggers"]))
    lines.append("  Because:  " + "; ".join(r["reasons"]))
    for c in res["cues"]:
        s = "n/a" if not c["available"] else f"{c['strength']:.2f}"
        lines.append(f"    - {c['label']:38s} {s:>5s}  w={c['weight']:.2f}  {c['detail']}")
    if r["unavailable"]:
        lines.append("  Unavailable: " + ", ".join(r["unavailable"]))
    lines.append(f"  ({res['duration_s']} s of audio analysed in {res['timings']['total_s']} s)")
    return "\n".join(lines)


def default_session_dir(cfg):
    p = os.path.join(resolve(cfg["work_dir"]), "sessions")
    os.makedirs(p, exist_ok=True)
    return p
