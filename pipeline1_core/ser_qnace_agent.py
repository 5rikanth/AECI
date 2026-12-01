"""
ser_qnace_agent.py

Speech-emotion EVIDENCE from the QnAce checkpoint (anger / fear / happy /
neutral / sad / surprise). Uses the supplied `qnace_emotion_model.py`
(EmotionModel) and `pytorch_model.bin` UNCHANGED. This module only wraps them.

What was added around the supplied loader, and why:
  * pickle preflight + torch.load(weights_only=True): the .bin is a third-party
    pickle; the supplied loader uses weights_only=False (arbitrary code on load).
  * offline-first construction: EmotionModel.__init__ calls
    Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base") (~360 MB download)
    only to have its weights overwritten. We build the identical architecture
    from Wav2Vec2Config() instead (strict load verifies it matches); if that
    ever fails we fall back to the supplied loader's network path.
  * weight-norm key remap (weight_g/weight_v <-> parametrizations.*), since the
    key naming depends on the torch/transformers version.
  * windowing: the supplied preprocess truncates to the first 8 s, so the rest of
    a long call would be silently ignored. We score 8 s windows and average.
  * pre-processing otherwise matches the supplied preprocess_audio (16 kHz mono,
    zero-pad/truncate to 8 s, no amplitude normalisation), applied to in-memory
    arrays instead of file paths. Resampling uses scipy polyphase rather than
    librosa's, a negligible difference.

HONEST LIMITS (also shown in every result):
  * Scores are softmax outputs of an emotion classifier trained with label
    smoothing on acted/elicited corpora (RAVDESS, IESC, Hindi, KAI, Urdu sets).
    Reported validation accuracy is 77.29% on ITS OWN held-out split -- not on
    real emergency calls, not on this project's audio.
  * Not calibrated. "fear" or "sad" is NOT a distress or emergency probability.
  * It is evidence only: it never changes the emergency type, severity or service.
"""

import contextlib
import importlib.util
import os
import time

import numpy as np

EMOTIONS_DEFAULT = ["anger", "fear", "happy", "neutral", "sad", "surprise"]
TARGET_SR = 16000
WINDOW_S = 8.0
EVIDENCE_NOTE = (
    "Model evidence only. QnAce emotion scores (label-smoothed softmax) from a classifier trained on acted "
    "emotion corpora; validated by its authors on their own split (77.29%), not on real emergency calls. "
    "Not calibrated; not a distress or emergency probability."
)
_DANGEROUS = {"os", "posix", "nt", "subprocess", "builtins", "eval", "exec", "system", "popen", "sys",
              "importlib", "socket", "shutil", "pty", "runpy", "__import__", "commands", "webbrowser"}


def _ok(data):
    return {"status": "ok", "data": data}


def _unavailable(msg):
    return {"status": "unavailable", "message": msg, "data": None}


def _error(e):
    return {"status": "error", "error_type": type(e).__name__, "message": str(e)[:300], "data": None}


def _na(msg):
    return {"status": "not_applicable", "message": msg, "data": None}


# ------------------------------------------------------------ pure logic (testable)
def scan_checkpoint_pickle(path):
    """Torch-free preflight of a torch .bin/.pth (zip + data.pkl). Flags code-execution
    style globals. Not a guarantee of safety -- weights_only=True remains the real guard."""
    import pickletools
    import zipfile
    if not zipfile.is_zipfile(path):
        return {"ok": False, "reason": "not a torch zip checkpoint (legacy pickle format): refusing to preflight"}
    with zipfile.ZipFile(path) as z:
        pk = [n for n in z.namelist() if n.endswith("data.pkl")]
        if not pk:
            return {"ok": False, "reason": "no data.pkl inside checkpoint"}
        data = z.read(pk[0])
    allowed_mod = {"collections", "torch", "torch._utils", "torch.storage", "_codecs", "numpy", "numpy.core.multiarray"}
    globals_seen, flagged, keys = [], [], []
    for op, arg, _ in pickletools.genops(data):
        if op.name == "GLOBAL":
            mod = str(arg).split(" ")[0]
            globals_seen.append(str(arg))
            if mod not in allowed_mod:
                flagged.append(str(arg))
        elif op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE") and isinstance(arg, str):
            if arg in _DANGEROUS:
                flagged.append(arg)
            if arg.startswith(("wav2vec2.", "classifier.", "attention_pool.")):
                keys.append(arg)
    return {"ok": not flagged, "flagged": flagged, "globals": globals_seen, "n_tensor_keys": len(keys),
            "reason": "" if not flagged else "unexpected globals/strings in pickle"}


def resolve_device(requested, cuda_available):
    """"auto"/None -> cuda when available else cpu; "cuda" without CUDA -> cpu (reported by the caller); anything else as given."""
    r = (requested or "auto").lower()
    if r == "auto":
        return "cuda" if cuda_available else "cpu"
    if r.startswith("cuda") and not cuda_available:
        return "cpu"
    return r


def plan_windows(n_samples, sr=TARGET_SR, window_s=WINDOW_S, max_windows=6):
    """Start/end sample indices. One (padded-later) window if the clip fits in window_s;
    otherwise 50%-overlap windows, evenly respaced if that would exceed max_windows."""
    w = int(window_s * sr)
    if n_samples <= w:
        return [(0, n_samples)]
    hop = w // 2
    starts = list(range(0, n_samples - w + 1, hop))
    if starts[-1] + w < n_samples:
        starts.append(n_samples - w)
    if len(starts) > max_windows:
        starts = [int(round(x)) for x in np.linspace(0, n_samples - w, max_windows)]
    return [(s, s + w) for s in starts]


def rms_dbfs(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-10)) if len(x) else -200.0


def aggregate_scores(prob_rows, emotions):
    mean = np.mean(np.asarray(prob_rows, dtype=np.float64), axis=0)
    return {e: round(float(p), 4) for e, p in zip(emotions, mean)}


def top_of(scores):
    k = max(scores, key=scores.get)
    return k, scores[k]


def remap_weight_norm_keys(state, model_keys):
    """weight_g/weight_v (old) <-> parametrizations.weight.original0/1 (new), plus 'module.' prefix."""
    mk = set(model_keys)
    out = {}
    for k, v in state.items():
        k = k[7:] if k.startswith("module.") else k
        nk = k
        if k not in mk:
            cand = None
            if k.endswith(".weight_g"):
                cand = k[:-9] + ".parametrizations.weight.original0"
            elif k.endswith(".weight_v"):
                cand = k[:-9] + ".parametrizations.weight.original1"
            elif k.endswith(".parametrizations.weight.original0"):
                cand = k[:-len(".parametrizations.weight.original0")] + ".weight_g"
            elif k.endswith(".parametrizations.weight.original1"):
                cand = k[:-len(".parametrizations.weight.original1")] + ".weight_v"
            if cand in mk:
                nk = cand
        out[nk] = v
    return out


def load_audio_16k(path):
    import soundfile as sf
    from fractions import Fraction
    from scipy.signal import resample_poly
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        fr = Fraction(TARGET_SR, int(sr)).limit_denominator(1000)
        data = resample_poly(data.astype(np.float64), fr.numerator, fr.denominator).astype(np.float32)
    return data, TARGET_SR


# ------------------------------------------------------------------------ agent
class QnAceSERAgent:
    def __init__(self, model_dir=None, device=None, max_windows=6, min_rms_dbfs=-55.0,
                 allow_unsafe_pickle=False):
        here = os.path.dirname(os.path.abspath(__file__))
        self.model_dir = model_dir or os.environ.get("QNACE_MODEL_DIR") or os.path.join(here, "qnace_model")
        # device: "auto" (default; env QNACE_DEVICE) | "cpu" | "cuda".  Resolved when the model loads, reported in load_info.
        self.device_requested = device if device is not None else os.environ.get("QNACE_DEVICE", "auto")
        self.device, self.max_windows, self.min_rms_dbfs = "cpu", max_windows, min_rms_dbfs
        self.allow_unsafe_pickle = allow_unsafe_pickle
        self.model, self.emotions, self._torch = None, list(EMOTIONS_DEFAULT), None
        self._load_error = None
        self.load_info = {}

    # -- loading -----------------------------------------------------------------
    def _find(self, *names):
        for n in names:
            p = os.path.join(self.model_dir, n)
            if os.path.isfile(p):
                return p
        return None

    def _load(self):
        if self.model is not None or self._load_error is not None:
            return
        try:
            weights = self._find("pytorch_model.bin", "QnAce_Voice-Model.pth", "ep14.pth")
            code = self._find("qnace_emotion_model.py") or os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "qnace_emotion_model.py")
            if not weights:
                raise FileNotFoundError(f"QnAce weights (pytorch_model.bin) not found in {self.model_dir}. "
                                        "Set QNACE_MODEL_DIR or place config.json, pytorch_model.bin and "
                                        "qnace_emotion_model.py in a 'qnace_model' folder next to this file.")
            if not os.path.isfile(code):
                raise FileNotFoundError(f"qnace_emotion_model.py not found (looked in {self.model_dir}).")

            scan = scan_checkpoint_pickle(weights)
            self.load_info["pickle_preflight"] = scan
            if not scan.get("ok") and not self.allow_unsafe_pickle:
                raise RuntimeError(f"Checkpoint preflight failed: {scan.get('reason')} {scan.get('flagged', '')}")

            import torch
            self._torch = torch
            self.device = resolve_device(self.device_requested, torch.cuda.is_available())
            self.load_info["device_requested"], self.load_info["device"] = self.device_requested, self.device
            if self.device.startswith("cuda"):
                self.load_info["gpu"] = torch.cuda.get_device_name(0)
            elif str(self.device_requested).lower().startswith("cuda"):
                self.load_info["device_note"] = "CUDA requested but not available: running on CPU"
            spec = importlib.util.spec_from_file_location("qnace_emotion_model", code)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            try:
                ckpt = torch.load(weights, map_location="cpu", weights_only=True)
            except Exception as e:  # noqa: BLE001
                if not self.allow_unsafe_pickle:
                    raise RuntimeError(f"weights_only load failed ({type(e).__name__}); refusing unsafe unpickle "
                                       "(pass allow_unsafe_pickle=True only if you trust this file).") from e
                ckpt = torch.load(weights, map_location="cpu", weights_only=False)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            if isinstance(ckpt, dict) and ckpt.get("emotions"):
                self.emotions = list(ckpt["emotions"])
            dropout = float((ckpt.get("config") or {}).get("dropout", 0.3)) if isinstance(ckpt, dict) else 0.3

            model, how = None, "offline_from_config"
            try:
                with _offline_wav2vec2():
                    model = mod.EmotionModel(num_classes=len(self.emotions), dropout=dropout)
                state2 = remap_weight_norm_keys(state, model.state_dict().keys())
                model.load_state_dict(state2, strict=True)
            except Exception as e_off:  # noqa: BLE001
                self.load_info["offline_error"] = str(e_off)[:200]
                how = "network_from_pretrained"
                model = mod.EmotionModel(num_classes=len(self.emotions), dropout=dropout)
                state2 = remap_weight_norm_keys(state, model.state_dict().keys())
                model.load_state_dict(state2, strict=True)
            model.eval().to(self.device)
            self.model = model
            self.load_info.update({"weights": weights, "construction": how, "emotions": self.emotions})
        except Exception as e:  # noqa: BLE001
            self._load_error = f"{type(e).__name__}: {e}"

    def availability(self):
        self._load()
        if self._load_error:
            return _unavailable(f"QnAce SER unavailable: {self._load_error}")
        return _ok({"model_dir": self.model_dir, **self.load_info})

    # -- inference ---------------------------------------------------------------
    def _predict(self, chunk):
        """chunk: float32 mono 16 kHz. Pads/truncates to 8 s like the supplied preprocess_audio."""
        torch = self._torch
        n = int(WINDOW_S * TARGET_SR)
        x = chunk[:n] if len(chunk) > n else np.pad(chunk, (0, n - len(chunk)))
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
        try:
            with torch.no_grad():
                probs = torch.softmax(self.model(t.to(self.device)), dim=-1)[0].cpu().numpy()
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or self.device == "cpu":
                raise
            # a 6 GB GPU is shared with ASR / the LLM: on CUDA OOM move SER to the CPU (reported) instead of failing the call
            torch.cuda.empty_cache()
            self.model.to("cpu")
            self.device = "cpu"
            self.load_info["device"], self.load_info["device_note"] = "cpu", "CUDA out of memory: SER moved to CPU"
            with torch.no_grad():
                probs = torch.softmax(self.model(t), dim=-1)[0].cpu().numpy()
        return probs.tolist()

    def analyze_array(self, wav, sr=TARGET_SR):
        t0 = time.time()
        if self.model is None and self._load_error is None:
            self._load()
        if self._load_error:
            return _unavailable(f"QnAce SER unavailable: {self._load_error}")
        try:
            wav = np.asarray(wav, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != TARGET_SR:
                from fractions import Fraction
                from scipy.signal import resample_poly
                fr = Fraction(TARGET_SR, int(sr)).limit_denominator(1000)
                wav = resample_poly(wav.astype(np.float64), fr.numerator, fr.denominator).astype(np.float32)
            if len(wav) < int(0.5 * TARGET_SR):
                return _na("Clip shorter than 0.5 s.")
            windows = []
            for s, e in plan_windows(len(wav), TARGET_SR, WINDOW_S, self.max_windows):
                chunk = wav[s:e]
                if rms_dbfs(chunk) < self.min_rms_dbfs:
                    continue  # silent window
                windows.append({"start_s": round(s / TARGET_SR, 2), "end_s": round(e / TARGET_SR, 2),
                                "probs": self._predict(chunk)})
            if not windows:
                return _na("No audible audio above the silence floor.")
            scores = aggregate_scores([w["probs"] for w in windows], self.emotions)
            label, score = top_of(scores)
            change = self._behaviour_change(wav, windows)
            return _ok({
                "model": "QnAce (wav2vec2-base + attention pooling)",
                "emotions": self.emotions, "scores": scores, "top_label": label, "top_score": score,
                "windows": [{"start_s": w["start_s"], "end_s": w["end_s"],
                             "top": self.emotions[int(np.argmax(w["probs"]))]} for w in windows],
                "behaviour_change": change,
                "duration_s": round(len(wav) / TARGET_SR, 2), "elapsed_s": round(time.time() - t0, 2),
                "note": EVIDENCE_NOTE,
            })
        except Exception as e:  # noqa: BLE001
            return _error(e)

    def _behaviour_change(self, wav, windows):
        """First vs last part of the call. Reports whether the model's TOP label differs;
        it does not claim a change in stress."""
        if len(windows) >= 2:
            a, b = windows[0]["probs"], windows[-1]["probs"]
        elif len(wav) >= 4 * TARGET_SR:
            mid = len(wav) // 2
            if rms_dbfs(wav[:mid]) < self.min_rms_dbfs or rms_dbfs(wav[mid:]) < self.min_rms_dbfs:
                return None
            a, b = self._predict(wav[:mid]), self._predict(wav[mid:])
        else:
            return None
        ta, tb = self.emotions[int(np.argmax(a))], self.emotions[int(np.argmax(b))]
        return {"first_part_top": ta, "last_part_top": tb, "changed": ta != tb}

    def analyze_file(self, wav_path):
        try:
            wav, sr = load_audio_16k(wav_path)
        except Exception as e:  # noqa: BLE001
            return _error(e)
        return self.analyze_array(wav, sr)


@contextlib.contextmanager
def _offline_wav2vec2():
    """Make EmotionModel.__init__'s Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base')
    build the same architecture from Wav2Vec2Config() with no download. Restored on exit."""
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    orig = Wav2Vec2Model.from_pretrained

    def fake(name, *a, **k):
        if str(name) == "facebook/wav2vec2-base":
            return Wav2Vec2Model(Wav2Vec2Config())
        return orig(name, *a, **k)

    Wav2Vec2Model.from_pretrained = staticmethod(fake)
    try:
        yield
    finally:
        del Wav2Vec2Model.from_pretrained


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Standalone QnAce SER test")
    ap.add_argument("wav_path")
    ap.add_argument("--model-dir", default=None)
    a = ap.parse_args()
    agent = QnAceSERAgent(model_dir=a.model_dir)
    print(json.dumps(agent.availability(), indent=2, default=str))
    print(json.dumps(agent.analyze_file(a.wav_path), indent=2, ensure_ascii=False, default=str))
