"""Fine-tuned PANNs detector for emergency sounds (fire, glass, siren, alarm, scream/cry).

Trained by D:\\AECI_Pipeline2\\finetune_panns.bat (train/finetune_panns.py): the AudioSet CNN14 adapted to "sound under a
talking caller". This module only scores; it never decides. Its score is ADDED to the original PANNs evidence in
fusion.extract_cues (the larger of the two is used), so it can raise a cue but never remove a detection.

Scoring is identical to the evaluation in train/finetune_panns.py: 2 s windows at 32 kHz, hop 0.5 s, sigmoid per class,
max over windows, per-class thresholds chosen on validation data (stored in the model file).
Never raises: any problem returns {"status": "unavailable" | "error", "message": ...}.
"""
import os
import threading
import time

import numpy as np

from .audio import resample, to_mono

SR = 32000
WIN_S, HOP_S = 2.0, 0.5


def load_32k(path):
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:  # noqa: BLE001
        import librosa
        data, sr = librosa.load(path, sr=None, mono=True)
    return resample(to_mono(data), sr, SR)


def base_checkpoint():
    try:
        import aeci_config as C                       # the older project (on sys.path inside the bridge)
        return C.PANNS_TAGGING_CKPT
    except Exception:  # noqa: BLE001
        return os.path.join(os.path.expanduser("~"), "panns_data", "Cnn14_mAP=0.431.pth")


def _windows(x, win, hop):
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    starts = list(range(0, len(x) - win + 1, hop))
    if starts[-1] != len(x) - win:
        starts.append(len(x) - win)
    return starts, np.stack([x[s:s + win] for s in starts])


class HazardFT:
    def __init__(self, model_path, device="cpu", log=print, base_ckpt=None):
        self.model_path = model_path
        self.device = device
        self.log = log
        self.base_ckpt = base_ckpt or base_checkpoint()
        self.base = self.head = None
        self.classes, self.thresholds, self.info = [], {}, {}
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self.base is not None:
                return self
            if not self.model_path or not os.path.exists(self.model_path):
                raise FileNotFoundError(f"fine-tuned PANNs model not found: {self.model_path} "
                                        f"(train it with D:\\AECI_Pipeline2\\finetune_panns.bat)")
            if not os.path.exists(self.base_ckpt):
                raise FileNotFoundError(f"PANNs base checkpoint not found: {self.base_ckpt}")
            import torch
            try:
                import acoustic_agent                      # older project: puts the AudioSet labels file in place
                acoustic_agent.ensure_panns_labels()
            except Exception:  # noqa: BLE001
                pass
            from panns_inference.models import Cnn14
            t0 = time.time()

            def tload(p):
                try:
                    return torch.load(p, map_location="cpu", weights_only=False)
                except TypeError:
                    return torch.load(p, map_location="cpu")
            ft = tload(self.model_path)
            base = Cnn14(sample_rate=SR, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000,
                         classes_num=527)
            ck = tload(self.base_ckpt)
            base.load_state_dict(ck["model"] if "model" in ck else ck)
            if "conv_block6" in ft:
                base.conv_block6.load_state_dict({k: v.float() if v.is_floating_point() else v
                                                  for k, v in ft["conv_block6"].items()})
                base.fc1.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ft["fc1"].items()})
            head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(2048, len(ft["classes"])))
            head.load_state_dict(ft["head"])
            self.base, self.head = base.to(self.device).eval(), head.to(self.device).eval()
            self.classes, self.thresholds = list(ft["classes"]), dict(ft["thresholds"])
            self.info = {"variant": ft.get("variant"), "val_mAP": ft.get("val_mAP")}
            self.log(f"[voice] fine-tuned PANNs ({self.info['variant']}) loaded on {self.device} in {time.time() - t0:.1f}s")
            return self

    def predict(self, wav32, batch=16):
        """wav32: float32 mono at 32 kHz -> {"status": "ok", "data": {"scores", "thresholds", "detected", "times"}}."""
        t0 = time.time()
        try:
            self.load()
            import torch
            win, hop = int(WIN_S * SR), int(HOP_S * SR)
            starts, W = _windows(np.asarray(wav32, np.float32), win, hop)
            P = []
            with torch.no_grad():
                for i in range(0, len(W), batch):
                    x = torch.from_numpy(W[i:i + batch]).to(self.device)
                    emb = self.base(x)["embedding"]
                    P.append(torch.sigmoid(self.head(emb.float())).cpu().numpy())
            P = np.concatenate(P)
            best = P.argmax(axis=0)
            scores = {c: round(float(P[best[j], j]), 4) for j, c in enumerate(self.classes)}
            times = {c: [round(starts[best[j]] / SR, 2), round((starts[best[j]] + win) / SR, 2)]
                     for j, c in enumerate(self.classes)}
            detected = [c for c in self.classes if scores[c] >= self.thresholds.get(c, 1.0)]
            return {"status": "ok", "data": {"scores": scores, "thresholds": self.thresholds, "detected": detected,
                                             "times": times, "n_windows": len(W), "variant": self.info.get("variant")},
                    "elapsed_s": round(time.time() - t0, 2)}
        except FileNotFoundError as e:
            return {"status": "unavailable", "message": str(e)}
        except Exception as e:  # noqa: BLE001
            return {"status": "error", "message": f"{type(e).__name__}: {e}"}
