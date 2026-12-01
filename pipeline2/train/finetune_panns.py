#!/usr/bin/env python3
"""
train/finetune_panns.py - fine-tune PANNs CNN14 (AudioSet) for the emergency sounds AECI cares about.

    python train/finetune_panns.py all          (prep -> train -> eval -> sweep; resumable)
    python train/finetune_panns.py eval         (re-score the saved model only)

Why: the off-the-shelf AudioSet model never detected fire crackling under a voice (work/compare/test_sweep), and its
glass / siren / scream scores sit near the decision line. Calls have a voice ON TOP of the sound, which AudioSet clips
mostly do not. So the model is adapted to "sound under a talking caller".

Classes (multi-label, sigmoid): fire, glass, siren, alarm, scream_cry.

Data (all public, all already on this laptop)
  * ESC-50 (2,000 clips, 50 classes, 5 official folds):  fire = crackling_fire, glass = glass_breaking, siren = siren,
    alarm = clock_alarm, scream_cry = crying_baby; the other classes are negatives; fireworks is dropped (bang-like,
    too close to gunshots to call it "safe").
    Fold 1 = TEST, fold 2 = VALIDATION, folds 3-5 = TRAIN. Fold 1 holds the sweep's fire and siren clips; every clip that
    could be the sweep's glass clip is kept out of training.
  * ASVP-ESD non-verbal sounds, speaker-disjoint split from work/manifest.csv:
    scream_cry = fear (screams, panic), pain (groans), sad (cries); negatives = laughs, pleasure, boredom, neutral, excited.
  * CREMA-D speech (same speaker split): calm voices to mix UNDER/OVER the sounds, plus speech-only negatives.

Training
  * 2 s windows at 32 kHz (what the live AcousticAgent scores), positives cropped around their loudest part.
  * 75% of examples get a calm voice from a TRAIN speaker mixed in at -20 ... +10 dB (sound vs voice).
  * Variant A "probe": CNN14 frozen, new 2048 -> 5 head.   Variant B "finetune": conv_block6 + fc1 + head trained
    (lr 1e-4 / 1e-3), everything earlier frozen, BatchNorm statistics frozen.  The variant with the better validation
    mAP is kept.
  * Per-class thresholds chosen on VALIDATION only (false-positive rate <= 2% on clips without that sound).

Evaluation (TEST split only, scored once, same windows for both models)
  * Clip score = max over 2 s windows (hop 0.5 s), as live.
  * Conditions: clean, and mixed with an unseen CREMA-D test speaker at -15, -10, -5, 0, +5 dB.
  * Before = original AudioSet model, label groups as in acoustic_agent.LABEL_GROUPS (live rule: onset 0.20).
    After  = fine-tuned head with its validation thresholds.
  * The 19 sweep files (test_sweep/) before vs after.
Outputs: models/panns_ft/panns_ft.pt (+ config.json), work/panns_ft/report.md, metrics.json, sweep_before_after.png
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 32000
WIN_S, HOP_S = 2.0, 0.5
WIN = int(WIN_S * SR)
CLASSES = ["fire", "glass", "siren", "alarm", "scream_cry"]
ESC_MAP = {"crackling_fire": "fire", "glass_breaking": "glass", "siren": "siren", "clock_alarm": "alarm",
           "crying_baby": "scream_cry"}
ESC_DROP = {"fireworks"}
SWEEP_GLASS_CANDIDATES = {"3-203377-A-39.wav", "5-260433-A-39.wav", "1-84705-A-39.wav"}
ASVP_POS = {"fear", "pain", "sad"}
ASVP_NEG = {"happy", "pleasure", "boredom", "neutral", "excited"}
CALM = {"neutral", "happy"}
# the live system's AudioSet label groups (aeci_fixed_merged/acoustic_agent.py LABEL_GROUPS)
AUDIOSET_GROUPS = {
    "fire": ["Fire", "Crackle"],
    "glass": ["Glass", "Shatter", "Breaking", "Smash, crash"],
    "siren": ["Siren", "Civil defense siren", "Police car (siren)", "Ambulance (siren)",
              "Fire engine, fire truck (siren)", "Emergency vehicle"],
    "alarm": ["Alarm", "Fire alarm", "Smoke detector, smoke alarm", "Car alarm"],
    "scream_cry": ["Screaming", "Crying, sobbing", "Baby cry, infant cry", "Whimper", "Wail, moan", "Groan"],
}
LIVE_ONSET = 0.20
MIX_LEVELS = [-15, -10, -5, 0, 5]
DEFAULT_ESC = r"D:\aeci_distress_vram\aeci_fixed_merged\eval_data\esc50\ESC-50-master"
DEFAULT_OLD = r"D:\aeci_distress_vram\aeci_fixed_merged"

LOG_FH = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG_FH:
        LOG_FH.write(s + "\n")
        LOG_FH.flush()


def keep_awake():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        except Exception:  # noqa: BLE001
            pass


def h32(s):
    return zlib.crc32(str(s).encode("utf-8")) & 0xFFFFFFFF


# ------------------------------------------------------------------------------------------------ audio
def load_audio(path):
    import soundfile as sf
    from fractions import Fraction
    from scipy.signal import resample_poly
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        fr = Fraction(SR, sr).limit_denominator(1000)
        x = resample_poly(x.astype(np.float64), fr.numerator, fr.denominator).astype(np.float32)
    return x


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def mix(sound, voice, level_db):
    """sound + voice with the SOUND at level_db relative to the voice (RMS over the clip), peak-safe."""
    n = len(sound)
    if len(voice) < n:
        voice = np.tile(voice, int(math.ceil(n / max(1, len(voice)))))
    voice = voice[:n]
    g = rms(voice) / rms(sound) * (10 ** (level_db / 20.0))
    y = sound * g + voice
    peak = float(np.max(np.abs(y)) + 1e-9)
    return (y / peak * 0.8).astype(np.float32) if peak > 0.99 else y.astype(np.float32)


def loudest_crop(x, rng, jitter=0.6):
    if len(x) <= WIN:
        out = np.zeros(WIN, np.float32)
        st = rng.randint(0, WIN - len(x))
        out[st:st + len(x)] = x
        return out
    hop = SR // 50
    m = len(x) // hop
    e = np.sqrt(np.mean(np.square(x[:m * hop].reshape(m, hop)), axis=1))
    top = np.argsort(e)[-max(1, m // 10):]
    c = int(top[rng.randint(0, len(top) - 1)]) * hop + int(rng.uniform(-jitter, jitter) * SR)
    st = int(np.clip(c - WIN // 2, 0, len(x) - WIN))
    return x[st:st + WIN].copy()


def random_crop(x, rng):
    if len(x) <= WIN:
        out = np.zeros(WIN, np.float32)
        st = rng.randint(0, WIN - len(x))
        out[st:st + len(x)] = x
        return out
    st = rng.randint(0, len(x) - WIN)
    return x[st:st + WIN].copy()


def windows(x):
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    hop = int(HOP_S * SR)
    starts = list(range(0, len(x) - WIN + 1, hop))
    if starts[-1] != len(x) - WIN:
        starts.append(len(x) - WIN)
    return np.stack([x[s:s + WIN] for s in starts])


# ------------------------------------------------------------------------------------------------ data lists
def build_items(a):
    """-> {"train"/"val"/"test": [item]}, voices {"train"/"val"/"test": [path]}. item = dict(path, y, group, kind)."""
    items = {"train": [], "val": [], "test": []}
    excluded = []
    with open(os.path.join(a.esc, "meta", "esc50.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cat = r["category"]
            if cat in ESC_DROP:
                continue
            fold = int(r["fold"])
            split = "test" if fold == 1 else "val" if fold == 2 else "train"
            if split == "train" and r["filename"] in SWEEP_GLASS_CANDIDATES:
                excluded.append(r["filename"])
                continue
            y = [0.0] * len(CLASSES)
            if cat in ESC_MAP:
                y[CLASSES.index(ESC_MAP[cat])] = 1.0
            items[split].append(dict(path=os.path.join(a.esc, "audio", r["filename"]), y=y, group=f"esc:{cat}",
                                     kind="sound"))
    voices = {"train": [], "val": [], "test": []}
    speech_neg = {"train": [], "val": [], "test": []}
    with open(a.manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        sp = r.get("split", "")
        if sp not in items:
            continue
        if r["dataset"] == "asvp" and r["kind"] != "speech":
            em = r["emotion"]
            if em in ASVP_POS or em in ASVP_NEG:
                y = [0.0] * len(CLASSES)
                if em in ASVP_POS:
                    y[CLASSES.index("scream_cry")] = 1.0
                items[sp].append(dict(path=r["path"], y=y, group=f"asvp:{em}", kind="sound"))
        elif r["dataset"] == "cremad":
            (voices if r["emotion"] in CALM else speech_neg)[sp].append(r["path"])
    cap_v = {"train": a.voices_train, "val": 250, "test": 250}
    cap_s = {"train": 600, "val": 150, "test": 150}
    for sp in voices:                                     # deterministic subsets (hash order)
        voices[sp] = sorted(voices[sp], key=h32)[:cap_v[sp]]
        for p in sorted(speech_neg[sp], key=h32)[:cap_s[sp]]:
            items[sp].append(dict(path=p, y=[0.0] * len(CLASSES), group="speech:crema", kind="speech"))
    return items, voices, excluded


def synth_items(a):
    """--dry-run: tiny synthetic data set (tones / noise) so the whole pipeline can be checked without the corpora."""
    rng = np.random.RandomState(0)
    d = os.path.join(a.work, "dry_audio")
    os.makedirs(d, exist_ok=True)
    import soundfile as sf
    items, voices = {"train": [], "val": [], "test": []}, {"train": [], "val": [], "test": []}
    t = np.arange(int(3 * 16000)) / 16000
    for sp, n in (("train", 12), ("val", 5), ("test", 5)):
        for k in range(n):
            for ci, c in enumerate(CLASSES + ["neg"]):
                x = 0.05 * rng.randn(len(t))
                if c != "neg":
                    x[16000:24000] += 0.5 * np.sin(2 * np.pi * (300 + 500 * ci) * t[16000:24000])
                p = os.path.join(d, f"{sp}_{c}_{k}.wav")
                sf.write(p, x.astype(np.float32), 16000)
                y = [0.0] * len(CLASSES)
                if c != "neg":
                    y[ci] = 1.0
                items[sp].append(dict(path=p, y=y, group=f"dry:{c}", kind="sound"))
            v = 0.2 * np.sin(2 * np.pi * 150 * t) * (1 + np.sin(2 * np.pi * 3 * t))
            p = os.path.join(d, f"{sp}_voice_{k}.wav")
            sf.write(p, v.astype(np.float32), 16000)
            voices[sp].append(p)
    return items, voices, []


class Store:
    """Audio at 32 kHz kept in RAM (float16), cached to disk per split so a re-run starts in seconds."""

    def __init__(self, work, name, paths):
        self.paths = list(dict.fromkeys(paths))
        cache = os.path.join(work, f"cache_{name}.npz")
        key = str(h32("|".join(self.paths)))
        self.data = None
        if os.path.exists(cache):
            try:
                z = np.load(cache, allow_pickle=False)
                if str(z["key"]) == key:
                    flat, off = z["flat"], z["off"]
                    self.data = {p: flat[off[i]:off[i + 1]] for i, p in enumerate(self.paths)}
                    log(f"[prep] {name}: {len(self.paths)} clips from cache")
            except Exception as e:  # noqa: BLE001
                log(f"[prep] {name}: cache unreadable ({e}); reloading")
        if self.data is None:
            arrs, bad, t0 = [], [], time.time()
            for i, p in enumerate(self.paths):
                try:
                    arrs.append(load_audio(p).astype(np.float16))
                except Exception as e:  # noqa: BLE001
                    bad.append((p, str(e)))
                    arrs.append(np.zeros(SR // 2, np.float16))
                if (i + 1) % 500 == 0:
                    log(f"[prep] {name}: {i + 1}/{len(self.paths)} loaded ({time.time() - t0:.0f}s)")
            off = np.cumsum([0] + [len(x) for x in arrs])
            flat = np.concatenate(arrs) if arrs else np.zeros(0, np.float16)
            np.savez(cache, flat=flat, off=off, key=np.array(key))
            self.data = {p: flat[off[i]:off[i + 1]] for i, p in enumerate(self.paths)}
            log(f"[prep] {name}: {len(self.paths)} clips loaded, {len(bad)} unreadable")
            for p, e in bad[:5]:
                log(f"        unreadable: {p}: {e}")

    def get(self, p):
        return self.data[p].astype(np.float32)


# ------------------------------------------------------------------------------------------------ model
def labels_csv(a):
    for p in (os.path.join(os.path.expanduser("~"), "panns_data", "class_labels_indices.csv"),
              os.path.join(a.old, "assets", "class_labels_indices.csv")):
        if os.path.exists(p):
            return p
    return None


def load_base(a, device):
    import torch
    p = labels_csv(a)
    if p is None and not a.dry_run:
        raise SystemExit("AudioSet labels file (class_labels_indices.csv) not found in ~/panns_data or the old project.")
    from panns_inference.models import Cnn14
    model = Cnn14(sample_rate=SR, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    if not a.dry_run:
        if not os.path.exists(a.ckpt):
            raise SystemExit(f"PANNs checkpoint not found: {a.ckpt}")
        try:
            ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            ck = torch.load(a.ckpt, map_location="cpu")
        model.load_state_dict(ck["model"] if "model" in ck else ck)
    model.to(device).eval()
    names = []
    if p:
        with open(p, encoding="utf-8") as f:
            names = [r["display_name"] for r in csv.DictReader(f)]
    return model, names


class Head:
    """head on the 2048-d CNN14 embedding (after fc1 + ReLU)."""

    @staticmethod
    def make():
        import torch.nn as nn
        return nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, len(CLASSES)))


def base_forward(model, x):
    """x: (B, samples) tensor -> (embedding 2048, clipwise 527). Same maths as Cnn14.forward in eval mode (dropout off,
    BatchNorm frozen), but the spectrogram + log-mel + bn0 stage always runs in float32: in float16 the STFT power of a
    loud window overflows (> 65504) and the log turns it into NaN. The conv blocks may run in float16 (autocast)."""
    import torch
    import torch.nn.functional as F
    with torch.autocast(device_type="cuda", enabled=False):
        s = model.spectrogram_extractor(x.float())
        s = model.logmel_extractor(s)
        s = model.bn0(s.transpose(1, 3)).transpose(1, 3)
    h = model.conv_block1(s, pool_size=(2, 2), pool_type="avg")
    h = model.conv_block2(h, pool_size=(2, 2), pool_type="avg")
    h = model.conv_block3(h, pool_size=(2, 2), pool_type="avg")
    h = model.conv_block4(h, pool_size=(2, 2), pool_type="avg")
    h = model.conv_block5(h, pool_size=(2, 2), pool_type="avg")
    h = model.conv_block6(h, pool_size=(1, 1), pool_type="avg")
    h = torch.mean(h, dim=3)
    h = torch.max(h, dim=2)[0] + torch.mean(h, dim=2)
    emb = F.relu(model.fc1(h))
    return emb, torch.sigmoid(model.fc_audioset(emb))


def group_scores(clipwise, names):
    idx = {n: i for i, n in enumerate(names)}
    cols = []
    for c in CLASSES:
        ii = [idx[l] for l in AUDIOSET_GROUPS[c] if l in idx]
        cols.append(clipwise[:, ii].max(axis=1) if ii else np.zeros(len(clipwise)))
    return np.stack(cols, axis=1)


# ------------------------------------------------------------------------------------------------ metrics
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, np.asarray(s)))


def ap(y, s):
    from sklearn.metrics import average_precision_score
    y = np.asarray(y)
    if y.sum() == 0:
        return None
    return float(average_precision_score(y, np.asarray(s)))


def rate_at(y, s, th):
    y, s = np.asarray(y), np.asarray(s)
    f = s >= th
    rec = float(f[y == 1].mean()) if (y == 1).any() else None
    fpr = float(f[y == 0].mean()) if (y == 0).any() else None
    return rec, fpr


def threshold_for_fpr(y, s, max_fpr, floor=0.2):
    neg = np.sort(np.asarray(s)[np.asarray(y) == 0])
    if len(neg) == 0:
        return floor
    k = int(math.floor(max_fpr * len(neg)))
    th = neg[-k - 1] + 1e-6 if k < len(neg) else 0.0
    return float(max(floor, min(0.99, th)))


# ------------------------------------------------------------------------------------------------ scoring clips
def score_clips(clips, models, device, bs, amp):
    """clips: list of float32 arrays. models: dict name -> fn(batch tensor) -> np (B, 5). -> {name: (n_clips, 5)} max over windows."""
    import torch
    out = {k: [] for k in models}
    buf, owner = [], []

    def flush():
        if not buf:
            return
        x = torch.from_numpy(np.stack(buf).astype(np.float32)).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            res = {k: f(x) for k, f in models.items()}
        for k, v in res.items():
            v = np.nan_to_num(np.asarray(v, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
            for i, o in enumerate(owner):
                out[k].append((o, v[i]))
        buf.clear()
        owner.clear()

    for ci, c in enumerate(clips):
        for w in windows(c):
            buf.append(w)
            owner.append(ci)
            if len(buf) >= bs:
                flush()
    flush()
    final = {}
    for k, lst in out.items():
        m = np.zeros((len(clips), len(CLASSES)))
        for o, v in lst:
            m[o] = np.maximum(m[o], v)
        final[k] = m
    return final


def conditions(items, store, vstore, voices, levels, seed):
    """yields (cond, [clip arrays, float16]) for 'clean' and each mix level, one condition at a time (memory).
    The voice is chosen per clip deterministically; speech-only negatives stay as they are."""
    yield "clean", [store.data[it["path"]] for it in items]
    for L in levels:
        clips = []
        for it in items:
            x = store.get(it["path"])
            if it["kind"] == "speech":
                clips.append(store.data[it["path"]])
                continue
            v = vstore.get(voices[(h32(it["path"]) + seed) % len(voices)])
            clips.append(mix(x, v, L).astype(np.float16))
        yield f"{L:+d} dB", clips


# ------------------------------------------------------------------------------------------------ training
def make_batch(rng, pos_by_cls, negs, store, vstore, vtrain, bs, p_pos=0.55, p_voice=0.75):
    X, Y = [], []
    for _ in range(bs):
        if rng.random() < p_pos:
            c = rng.randint(0, len(CLASSES) - 1)
            it = pos_by_cls[c][rng.randint(0, len(pos_by_cls[c]) - 1)]
            x = loudest_crop(store.get(it["path"]), rng)
        else:
            it = negs[rng.randint(0, len(negs) - 1)]
            x = random_crop(store.get(it["path"]), rng)
        pv = p_voice if it["kind"] == "sound" else 0.3
        if rng.random() < pv:
            v = random_crop(vstore.get(vtrain[rng.randint(0, len(vtrain) - 1)]), rng)
            if rms(v) > 1e-4 and rms(x) > 1e-5:
                x = mix(x, v, rng.uniform(-20, 10))
        peak = float(np.max(np.abs(x)) + 1e-9)
        x = x / peak * rng.uniform(0.1, 0.9)
        X.append(x.astype(np.float32))
        Y.append(it["y"])
    return np.stack(X), np.asarray(Y, np.float32)


def train_variant(name, a, base, items, store, vstore, voices, device, val_clips, val_y):
    import torch
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    head = Head.make().to(device)
    tune = []
    if name == "finetune":
        for m in (base.conv_block6, base.fc1):
            for p in m.parameters():
                p.requires_grad = True
                tune.append(p)
    groups = [{"params": head.parameters(), "lr": a.lr_head}]
    if tune:
        groups.append({"params": tune, "lr": a.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    epochs = a.epochs_probe if name == "probe" else a.epochs_ft
    total = epochs * a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, 0.05 * total)) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp)
    lossf = torch.nn.BCEWithLogitsLoss()
    tr = items["train"]
    pos_by_cls = [[it for it in tr if it["y"][c] == 1.0] for c in range(len(CLASSES))]
    negs = [it for it in tr if sum(it["y"]) == 0]
    log(f"[train:{name}] {epochs} epochs x {a.steps} steps, batch {a.bs}; positives per class "
        f"{[len(p) for p in pos_by_cls]}, negatives {len(negs)}; trainable backbone params "
        f"{sum(p.numel() for p in tune):,}")
    best, best_state, hist, t0, step = -1.0, None, [], time.time(), 0
    nan_steps = 0
    for ep in range(1, epochs + 1):
        head.train()
        tot = 0.0
        for _ in range(a.steps):
            X, Y = make_batch(rng, pos_by_cls, negs, store, vstore, voices["train"], a.bs)
            x, y = torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=a.amp):
                if tune:
                    emb, _ = base_forward(base, x)
                else:
                    with torch.no_grad():
                        emb, _ = base_forward(base, x)
                logits = head(emb.float())
                loss = lossf(logits.float(), y)
            if not torch.isfinite(loss):
                nan_steps += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(head.parameters()) + tune, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            step += 1
        head.eval()
        S = score_clips(val_clips, {"m": lambda xb: torch.sigmoid(head(base_forward(base, xb)[0].float())).float()
                                    .cpu().numpy()}, device, a.eval_bs, a.amp)["m"]
        bad = int((~np.isfinite(S)).any(axis=1).sum())
        if bad:
            log(f"[train:{name}] WARNING: {bad} validation clips gave non-finite scores (counted as 0)")
            S = np.nan_to_num(S, nan=0.0, posinf=1.0, neginf=0.0)
        aps = [ap(val_y[:, c], S[:, c]) for c in range(len(CLASSES))]
        mAP = float(np.mean([v for v in aps if v is not None]))
        hist.append({"epoch": ep, "loss": tot / a.steps, "val_mAP": mAP})
        log(f"[train:{name}] epoch {ep}/{epochs} loss {tot / a.steps:.4f} val mAP {mAP:.4f} "
            f"(per class {[round(v, 3) if v is not None else None for v in aps]}) {time.time() - t0:.0f}s"
            + (f"; skipped {nan_steps} non-finite steps" if nan_steps else ""))
        if mAP > best:
            best = mAP
            best_state = {"head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
            if tune:
                best_state["conv_block6"] = {k: v.detach().cpu().clone() for k, v in base.conv_block6.state_dict().items()}
                best_state["fc1"] = {k: v.detach().cpu().clone() for k, v in base.fc1.state_dict().items()}
    for p in tune:
        p.requires_grad = False
    return best, best_state, hist


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    global LOG_FH
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("stage", nargs="?", default="all", choices=["all", "prep", "train", "eval"])
    ap_.add_argument("--esc", default=os.environ.get("AECI_ESC50", DEFAULT_ESC))
    ap_.add_argument("--old", default=os.environ.get("AECI_OLD_DIR", DEFAULT_OLD))
    ap_.add_argument("--manifest", default=os.path.join(ROOT, "work", "manifest.csv"))
    ap_.add_argument("--ckpt", default=os.path.join(os.path.expanduser("~"), "panns_data", "Cnn14_mAP=0.431.pth"))
    ap_.add_argument("--work", default=os.path.join(ROOT, "work", "panns_ft"))
    ap_.add_argument("--out", default=os.path.join(ROOT, "models", "panns_ft"))
    ap_.add_argument("--sweep", default=os.path.join(ROOT, "test_sweep", "test_sweep.csv"))
    ap_.add_argument("--variants", default="probe,finetune")
    ap_.add_argument("--epochs-probe", dest="epochs_probe", type=int, default=8)
    ap_.add_argument("--epochs-ft", dest="epochs_ft", type=int, default=10)
    ap_.add_argument("--steps", type=int, default=150)
    ap_.add_argument("--bs", type=int, default=24)
    ap_.add_argument("--eval-bs", dest="eval_bs", type=int, default=48)
    ap_.add_argument("--lr-head", dest="lr_head", type=float, default=1e-3)
    ap_.add_argument("--lr-backbone", dest="lr_backbone", type=float, default=1e-4)
    ap_.add_argument("--voices-train", dest="voices_train", type=int, default=1200)
    ap_.add_argument("--max-fpr", dest="max_fpr", type=float, default=0.02)
    ap_.add_argument("--seed", type=int, default=0)
    ap_.add_argument("--cpu", action="store_true")
    ap_.add_argument("--dry-run", dest="dry_run", action="store_true", help="synthetic data + untrained CNN14: checks the code only")
    a = ap_.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    LOG_FH = open(os.path.join(ROOT, "logs", "panns_ft_latest.log"), "a", encoding="utf-8")
    log(f"\n===== finetune_panns.py {a.stage} {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    keep_awake()
    import torch
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    a.amp = device == "cuda"
    log(f"device {device}, torch {torch.__version__}")
    random.seed(a.seed)
    np.random.seed(a.seed)

    # ---- data
    items, voices, excluded = synth_items(a) if a.dry_run else build_items(a)
    for sp in ("train", "val", "test"):
        cnt = {c: int(sum(it["y"][i] for it in items[sp])) for i, c in enumerate(CLASSES)}
        log(f"[data] {sp}: {len(items[sp])} clips, positives {cnt}, negatives "
            f"{sum(1 for it in items[sp] if sum(it['y']) == 0)}, voices {len(voices[sp])}")
    if excluded:
        log(f"[data] kept out of training (possible sweep glass sources): {excluded}")
    stores = {sp: Store(a.work, sp, [it["path"] for it in items[sp]]) for sp in ("train", "val", "test")}
    vstores = {sp: Store(a.work, f"voices_{sp}", voices[sp]) for sp in ("train", "val", "test")}
    if a.stage == "prep":
        return 0

    base, names = load_base(a, device)
    model_path = os.path.join(a.out, "panns_ft.pt")
    val_y = np.asarray([it["y"] for it in items["val"]])
    val_conds = dict(conditions(items["val"], stores["val"], vstores["val"], voices["val"], [0], seed=1))
    val_clips = val_conds["clean"] + val_conds["+0 dB"]
    val_yy = np.concatenate([val_y, val_y])

    # ---- train
    if a.stage in ("all", "train") and not (a.stage == "all" and os.path.exists(model_path)):
        results = {}
        pristine = {"conv_block6": {k: v.clone() for k, v in base.conv_block6.state_dict().items()},
                    "fc1": {k: v.clone() for k, v in base.fc1.state_dict().items()}}
        for v in [s.strip() for s in a.variants.split(",") if s.strip()]:
            base.conv_block6.load_state_dict(pristine["conv_block6"])
            base.fc1.load_state_dict(pristine["fc1"])
            best, state, hist = train_variant(v, a, base, items, stores["train"], vstores["train"], voices, device,
                                              val_clips, val_yy)
            results[v] = (best, state, hist)
            log(f"[train] {v}: best validation mAP {best:.4f}")
        chosen = max(results, key=lambda k: results[k][0])
        best, state, hist = results[chosen]
        base.conv_block6.load_state_dict(state.get("conv_block6", pristine["conv_block6"]))
        base.fc1.load_state_dict(state.get("fc1", pristine["fc1"]))
        head = Head.make().to(device)
        head.load_state_dict(state["head"])
        head.eval()
        # thresholds on validation only (clean + all mix levels pooled)
        Sv, ncond = [], 0
        for cond, clips in conditions(items["val"], stores["val"], vstores["val"], voices["val"], MIX_LEVELS, seed=1):
            ncond += 1
            Sv.append(score_clips(clips, {"m": lambda xb: torch.sigmoid(head(base_forward(base, xb)[0].float()))
                                          .float().cpu().numpy()}, device, a.eval_bs, a.amp)["m"])
        Sv = np.concatenate(Sv)
        Yv = np.concatenate([val_y] * ncond)
        th = {c: threshold_for_fpr(Yv[:, i], Sv[:, i], a.max_fpr) for i, c in enumerate(CLASSES)}
        log(f"[train] chosen variant: {chosen} (validation mAP {best:.4f}); thresholds (val FPR <= {a.max_fpr:.0%}): {th}")
        save = {"version": 1, "classes": CLASSES, "variant": chosen, "thresholds": th, "sr": SR, "win_s": WIN_S,
                "hop_s": HOP_S, "base_checkpoint": os.path.basename(a.ckpt), "head": state["head"],
                "val_mAP": best, "history": {k: r[2] for k, r in results.items()},
                "val_mAP_by_variant": {k: r[0] for k, r in results.items()}}
        if "conv_block6" in state:
            save["conv_block6"] = {k: v.half() if v.is_floating_point() else v for k, v in state["conv_block6"].items()}
            save["fc1"] = {k: v.half() if v.is_floating_point() else v for k, v in state["fc1"].items()}
        torch.save(save, model_path)
        with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in save.items() if k not in ("head", "conv_block6", "fc1")}, f, indent=1)
        log(f"[train] saved {model_path}")
        if a.stage == "train":
            return 0

    # ---- evaluation (test split, scored once) + sweep
    if not os.path.exists(model_path):
        raise SystemExit(f"no trained model at {model_path}: run the train stage first")
    try:
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(model_path, map_location="cpu")
    orig_b6 = {k: v.clone() for k, v in base.conv_block6.state_dict().items()}
    orig_fc1 = {k: v.clone() for k, v in base.fc1.state_dict().items()}
    ft_base = base
    if "conv_block6" in ck:                        # a second copy keeps the ORIGINAL model for "before"
        import copy
        ft_base = copy.deepcopy(base)
        ft_base.conv_block6.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["conv_block6"].items()})
        ft_base.fc1.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["fc1"].items()})
        ft_base.eval()
    base.conv_block6.load_state_dict(orig_b6)
    base.fc1.load_state_dict(orig_fc1)
    head = Head.make().to(device)
    head.load_state_dict(ck["head"])
    head.eval()
    th = ck["thresholds"]
    fns = {"before": lambda xb: group_scores(base_forward(base, xb)[1].float().cpu().numpy(), names),
           "after": lambda xb: torch.sigmoid(head(base_forward(ft_base, xb)[0].float())).float().cpu().numpy()}
    test_y = np.asarray([it["y"] for it in items["test"]])
    metrics = {"variant": ck["variant"], "thresholds": th, "live_onset_before": LIVE_ONSET, "conditions": {},
               "n_test": len(items["test"]), "val_mAP_by_variant": ck.get("val_mAP_by_variant")}
    pooled = {"before": [], "after": []}
    S_clean, ncond = None, 0
    for cond, clips in conditions(items["test"], stores["test"], vstores["test"], voices["test"], MIX_LEVELS, seed=7):
        ncond += 1
        S = score_clips(clips, fns, device, a.eval_bs, a.amp)
        if cond == "clean":
            S_clean = S
        res = {}
        for k in ("before", "after"):
            pooled[k].append(S[k])
            per = {}
            for i, c in enumerate(CLASSES):
                t = LIVE_ONSET if k == "before" else th[c]
                rec, fpr = rate_at(test_y[:, i], S[k][:, i], t)
                per[c] = {"auc": auc(test_y[:, i], S[k][:, i]), "ap": ap(test_y[:, i], S[k][:, i]),
                          "recall": rec, "fpr": fpr, "threshold": t, "n_pos": int(test_y[:, i].sum())}
            res[k] = per
        metrics["conditions"][cond] = res
        log(f"[eval] {cond}: AUC before {[_r(res['before'][c]['auc']) for c in CLASSES]} "
            f"after {[_r(res['after'][c]['auc']) for c in CLASSES]}")
    Yp = np.concatenate([test_y] * ncond)
    metrics["pooled"] = {}
    for k in ("before", "after"):
        P = np.concatenate(pooled[k])
        metrics["pooled"][k] = {c: {"auc": auc(Yp[:, i], P[:, i]), "ap": ap(Yp[:, i], P[:, i]),
                                    "recall": rate_at(Yp[:, i], P[:, i], LIVE_ONSET if k == "before" else th[c])[0],
                                    "fpr": rate_at(Yp[:, i], P[:, i], LIVE_ONSET if k == "before" else th[c])[1]}
                                for i, c in enumerate(CLASSES)}
    # per-group false alarms of "after" on speech-only and calm sounds (clean)
    grp = {}
    for i, it in enumerate(items["test"]):
        if sum(it["y"]) == 0:
            g = it["group"].split(":")[0]
            for k in ("before", "after"):
                fired = any(S_clean[k][i, j] >= (LIVE_ONSET if k == "before" else th[c]) for j, c in enumerate(CLASSES))
                grp.setdefault(g, {}).setdefault(k, []).append(fired)
    metrics["false_alarm_by_source"] = {g: {k: float(np.mean(v)) for k, v in d.items()} for g, d in grp.items()}
    # ---- the sweep files
    sweep = []
    if os.path.exists(a.sweep):
        with open(a.sweep, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        sroot = os.path.dirname(os.path.dirname(a.sweep))
        clips = [load_audio(os.path.join(sroot, r["path"].replace("\\", os.sep))) for r in rows]
        S = score_clips(clips, fns, device, a.eval_bs, a.amp)
        for r, b, af in zip(rows, S["before"], S["after"]):
            g = r["group"]
            sweep.append({"file": r["path"], "what": r["emotion"], "group": g,
                          "before": {c: round(float(b[i]), 3) for i, c in enumerate(CLASSES)},
                          "after": {c: round(float(af[i]), 3) for i, c in enumerate(CLASSES)}})
    metrics["sweep"] = sweep
    with open(os.path.join(a.work, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    write_report(a, metrics, ck, items, excluded)
    plot_sweep(a, metrics)
    log(f"[eval] report: {os.path.join(a.work, 'report.md')}")
    return 0


def _r(v, n=3):
    return None if v is None else round(v, n)


def _f(v, pct=False):
    if v is None:
        return "-"
    return f"{v:.0%}" if pct else f"{v:.3f}"


def write_report(a, m, ck, items, excluded):
    L = ["# PANNs fine-tuning for emergency sounds", "",
         f"Base: CNN14 AudioSet checkpoint `{ck.get('base_checkpoint')}`. Chosen variant: **{m['variant']}** "
         f"(validation mAP by variant: {({k: round(v, 3) for k, v in (m.get('val_mAP_by_variant') or {}).items()})}).",
         "", "Classes: " + ", ".join(CLASSES) + ". Test split: ESC-50 fold 1, ASVP-ESD test speakers, CREMA-D test "
         "speakers; never used for training, model choice or thresholds.", "",
         f"Test clips: {m['n_test']}. Positives per class: " +
         ", ".join(f"{c} {int(sum(it['y'][i] for it in items['test']))}" for i, c in enumerate(CLASSES)) + ".", ""]
    if excluded:
        L += [f"Kept out of training as possible sources of the sweep's glass clip: {', '.join(excluded)}.", ""]
    L += ["## AUC per class (test): before = original AudioSet model, after = fine-tuned", "",
          "| Condition | " + " | ".join(f"{c} before / after" for c in CLASSES) + " |",
          "|---|" + "---|" * len(CLASSES)]
    for cond, r in m["conditions"].items():
        L.append(f"| {cond} | " + " | ".join(f"{_f(r['before'][c]['auc'])} / **{_f(r['after'][c]['auc'])}**"
                                              for c in CLASSES) + " |")
    L += ["", "## Detection at the operating threshold, all conditions pooled", "",
          f"Before: live rule (AudioSet label score >= {LIVE_ONSET}). After: per-class threshold chosen on validation "
          f"(false-positive rate <= {a.max_fpr:.0%}).", "",
          "| Class | Threshold after | Recall before | Recall after | False alarms before | False alarms after |",
          "|---|---|---|---|---|---|"]
    for c in CLASSES:
        b, af = m["pooled"]["before"][c], m["pooled"]["after"][c]
        L.append(f"| {c} | {m['thresholds'][c]:.2f} | {_f(b['recall'], True)} | **{_f(af['recall'], True)}** | "
                 f"{_f(b['fpr'], True)} | **{_f(af['fpr'], True)}** |")
    L += ["", "## False alarms on test clips with no target sound (clean, any class firing)", "",
          "| Source | Before | After |", "|---|---|---|"]
    for g, d in m["false_alarm_by_source"].items():
        L.append(f"| {g} | {_f(d.get('before'), True)} | {_f(d.get('after'), True)} |")
    if m["sweep"]:
        L += ["", "## Sweep files (calm voice + sound): strongest window, before -> after", "",
              "| File | fire | glass | siren | alarm | scream_cry |", "|---|---|---|---|---|---|"]
        for s in m["sweep"]:
            L.append(f"| {s['what']} | " + " | ".join(f"{s['before'][c]:.2f} -> **{s['after'][c]:.2f}**"
                                                      for c in CLASSES) + " |")
    L += ["", "## Notes", "",
          "- ESC-50 / ASVP-ESD / CREMA-D are public recordings, not emergency calls; the voice is mixed in digitally.",
          "- 'Before' uses the live rule (onset 0.20 on any label of the group); its AUC uses the raw group score.",
          "- alarm = ESC-50 clock_alarm (a household alarm), scream_cry = ASVP-ESD screams, cries and groans plus ESC-50 crying_baby.",
          "- In the live system the fine-tuned score is ADDED as evidence (max with the original PANNs score); it never removes a detection."]
    with open(os.path.join(a.work, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def plot_sweep(a, m):
    if not m["sweep"]:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    lv = [-15, -10, -5, 0, 5]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for k, (g, c) in enumerate((("fire", "fire"), ("glass", "glass"), ("siren", "siren"))):
        rows = {s["what"]: s for s in m["sweep"] if s["group"] == g}
        b = [rows.get(f"{g} {l:+d} dB vs voice", {}).get("before", {}).get(c, np.nan) for l in lv]
        af = [rows.get(f"{g} {l:+d} dB vs voice", {}).get("after", {}).get(c, np.nan) for l in lv]
        ax[k].plot(lv, b, "o--", color="#888888", label="original PANNs")
        ax[k].plot(lv, af, "o-", color="#E0782C", label="fine-tuned")
        ax[k].axhline(m["thresholds"][c], color="#2F6DB0", ls=":", label=f"fine-tuned threshold {m['thresholds'][c]:.2f}")
        ax[k].set_title(f"{g}: calm voice + {g}")
        ax[k].set_xlabel("sound level vs voice (dB)")
        ax[k].set_ylim(0, 1)
        ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("detection score (strongest 2 s window)")
    ax[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.work, "sweep_before_after.png"), dpi=130)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 - put the full error in the log file too
        import traceback
        log("ERROR:\n" + traceback.format_exc())
        raise
