"""
Speech embeddings for the stress model.

A frozen general-purpose self-supervised speech model (WavLM base+, fallback wav2vec2-base) turns a clip into
one vector per transformer layer (time-averaged hidden states). The stress classifier is trained on these
vectors. Nothing is fine-tuned, so extraction runs once and training afterwards takes minutes.
"""
import gc
import os
import time

import numpy as np

from .audio import SR, load_16k, windows

MIN_SAMPLES = int(0.5 * SR)


def resolve_device(requested="auto"):
    import torch
    req = (requested or "auto").lower()
    if req.startswith("cuda") or req == "auto":
        if torch.cuda.is_available():
            return "cuda"
    return "cpu"


def remap_state_dict(sd, model_keys):
    """Match checkpoint keys to the model: strip 'wavlm.' / 'wav2vec2.' prefixes and translate the weight-norm
    naming (weight_g/weight_v <-> parametrizations.weight.original0/1), which depends on the torch version."""
    model_keys = set(model_keys)
    out = {}
    for k, v in sd.items():
        cands = [k]
        for pre in ("wavlm.", "wav2vec2.", "model."):
            if k.startswith(pre):
                cands.append(k[len(pre):])
        more = []
        for c in cands:
            more += [c.replace(".weight_g", ".parametrizations.weight.original0").replace(".weight_v", ".parametrizations.weight.original1"),
                     c.replace(".parametrizations.weight.original0", ".weight_g").replace(".parametrizations.weight.original1", ".weight_v")]
        for c in cands + more:
            if c in model_keys:
                out[c] = v
                break
    return out


def load_backbone(name, log=print):
    """-> (processor, model, how). Normal from_pretrained first; if transformers refuses (e.g. it requires torch >= 2.6
    to read .bin files), build the model from its config and load the weights ourselves with
    torch.load(weights_only=True), which is the safe loader that torch 2.5 already has."""
    import torch
    from transformers import AutoConfig, AutoFeatureExtractor, AutoModel
    processor = AutoFeatureExtractor.from_pretrained(name)
    try:
        return processor, AutoModel.from_pretrained(name), "from_pretrained"
    except Exception as e:  # noqa: BLE001
        log(f"[embedder] from_pretrained failed ({type(e).__name__}: {str(e)[:200]}); loading weights manually")
    from huggingface_hub import hf_hub_download
    model = AutoModel.from_config(AutoConfig.from_pretrained(name))
    sd, src = None, None
    try:
        from safetensors.torch import load_file
        src = hf_hub_download(name, "model.safetensors")
        sd = load_file(src)
    except Exception:  # noqa: BLE001  (many older repos only ship pytorch_model.bin)
        src = hf_hub_download(name, "pytorch_model.bin")
        sd = torch.load(src, map_location="cpu", weights_only=True)
    mk = model.state_dict().keys()
    mapped = remap_state_dict(sd, mk)
    missing = [k for k in mk if k not in mapped]
    serious = [k for k in missing if "masked_spec_embed" not in k]
    if len(serious) > 0.02 * len(mk):
        raise RuntimeError(f"{len(serious)} of {len(mk)} weights missing after loading {os.path.basename(src)} "
                           f"(e.g. {serious[:3]})")
    model.load_state_dict(mapped, strict=False)
    if serious:
        log(f"[embedder] note: {len(serious)} minor weights not in checkpoint: {serious[:3]}")
    return processor, model, f"manual load of {os.path.basename(src)}"


class Embedder:
    def __init__(self, backbone="microsoft/wavlm-base-plus", fallback=None, device="auto", max_seconds=8.0, log=print):
        self.requested = backbone
        self.fallback = fallback
        self.device_requested = device
        self.max_seconds = float(max_seconds)
        self.log = log
        self.model = self.processor = None
        self.backbone = None
        self.device = None

    def load(self):
        if self.model is not None:
            return self
        import torch
        errors = []
        for name in [self.requested] + ([self.fallback] if self.fallback else []):
            for attempt in range(3):
                try:
                    self.processor, self.model, how = load_backbone(name, log=self.log)
                    self.backbone = name
                    self.log(f"[embedder] loaded {name} ({how})")
                    break
                except Exception as e:  # noqa: BLE001  (network hiccups on first download)
                    errors.append(f"{name} try {attempt + 1}: {type(e).__name__}: {str(e)[:300]}")
                    self.log(f"[embedder] {errors[-1]}")
                    time.sleep(5 * (attempt + 1))
            if self.model is not None:
                break
        if self.model is None:
            raise RuntimeError("Could not load any speech backbone:\n  " + "\n  ".join(errors))
        self.device = resolve_device(self.device_requested)
        self.model.eval().to(self.device)
        self._torch = torch
        self.log(f"[embedder] {self.backbone} on {self.device}")
        return self

    def unload(self):
        self.model = self.processor = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @property
    def slug(self):
        return (self.backbone or self.requested).replace("/", "__")

    def _embed_chunk(self, chunk):
        torch = self._torch
        if len(chunk) < MIN_SAMPLES:
            chunk = np.pad(chunk, (0, MIN_SAMPLES - len(chunk)))
        inputs = self.processor(chunk, sampling_rate=SR, return_tensors="pt")
        x = inputs["input_values"].to(self.device)
        try:
            with torch.no_grad():
                out = self.model(x, output_hidden_states=True)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or self.device == "cpu":
                raise
            torch.cuda.empty_cache()                    # shared 6 GB GPU: fall back to CPU instead of crashing
            self.model.to("cpu")
            self.device = "cpu"
            self.log("[embedder] CUDA out of memory -> continuing on CPU")
            with torch.no_grad():
                out = self.model(x.to("cpu"), output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)[:, 0]          # (layers, time, hidden)
        return hs.mean(dim=1).float().cpu().numpy()               # (layers, hidden)

    def embed(self, wav16):
        """float32 mono 16 kHz -> (layers, hidden) float32; long audio = mean over 8 s windows."""
        self.load()
        wav16 = np.asarray(wav16, dtype=np.float32)
        embs = [self._embed_chunk(wav16[s:e]) for s, e in windows(len(wav16), SR, self.max_seconds)]
        return np.mean(embs, axis=0)

    def embed_file(self, path):
        return self.embed(load_16k(path))


def cache_path(cache_dir, cid):
    return os.path.join(cache_dir, cid + ".npy")


def extract_all(rows, embedder, cache_dir, id_fn, log=print, every=200):
    """Resumable: clips whose .npy already exists are skipped, so an interrupted run continues where it stopped."""
    os.makedirs(cache_dir, exist_ok=True)
    todo = [r for r in rows if not os.path.exists(cache_path(cache_dir, id_fn(r)))]
    log(f"[extract] {len(rows)} clips, {len(rows) - len(todo)} already cached, {len(todo)} to do")
    t0, failed = time.time(), []
    for i, r in enumerate(todo, 1):
        out = cache_path(cache_dir, id_fn(r))
        try:
            emb = embedder.embed_file(r["path"]).astype(np.float16)
            tmp = out + ".tmp.npy"
            np.save(tmp, emb)
            os.replace(tmp, out)
        except Exception as e:  # noqa: BLE001
            failed.append((r["path"], f"{type(e).__name__}: {e}"))
        if i % every == 0 or i == len(todo):
            rate = i / max(time.time() - t0, 1e-6)
            log(f"[extract] {i}/{len(todo)}  {rate:.1f} clips/s  ~{(len(todo) - i) / max(rate, 1e-6) / 60:.1f} min left"
                f"  failed={len(failed)}")
    return failed


def load_features(rows, cache_dir, id_fn):
    """-> (X float32 (n, layers, hidden), kept_rows). Clips without a cached vector are dropped."""
    X, kept = [], []
    for r in rows:
        p = cache_path(cache_dir, id_fn(r))
        if os.path.exists(p):
            X.append(np.load(p))
            kept.append(r)
    if not X:
        return np.zeros((0, 0, 0), np.float32), []
    return np.stack(X).astype(np.float32), kept
