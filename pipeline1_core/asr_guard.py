"""ASR hallucination guard (model-free, unit-testable).

ASR models invent fluent text on non-speech audio (room noise, music, a cough).  This module
  1. finds the speech regions BEFORE ASR runs (Silero VAD spans, supplied by the caller),
  2. pads them (~300 ms), merges close ones and builds the audio the ASR actually sees, keeping a map back to original time,
  3. scales the decoder's token budget to the amount of speech (so a 1 s noise burst cannot produce 200 tokens),
  4. grades the transcript afterwards: text that looks invented is marked `asr_unverified` -- kept visible, never deleted --
     and is excluded from facts / occupant counts / IES by the pipeline and the incident session.
It does not claim to detect every hallucination; it removes the common ones and flags the rest for the dispatcher.
"""
import re

import numpy as np

PAD_S = 0.30            # context kept around each speech region
MERGE_GAP_S = 0.60      # regions closer than this are one region
TOKENS_PER_S = 5.0      # budget: ~5 tokens per second of speech ...
TOKEN_MARGIN = 32       # ... plus a margin (language tag + short overrun)
MIN_TOKENS = 48
REPETITION_PENALTY = 1.15
WHISPER_VAD_THRESHOLD = 0.35   # Silero default is 0.5; a whisper scores lower, so the pre-ASR pass is more sensitive
NORMALISE_PEAK_DBFS = -3.0
NORMALISE_MAX_GAIN_DB = 30.0
MAX_WPS = 6.5           # more words per second of speech than this is not human speech
MIN_MEAN_TOKEN_PROB = 0.35


def speech_regions(spans, total_s, pad_s=PAD_S, merge_gap_s=MERGE_GAP_S):
    """[(start_s, end_s)] VAD spans -> padded, clipped, merged regions."""
    regs = sorted((max(0.0, s - pad_s), min(total_s, e + pad_s)) for s, e in spans if e > s)
    out = []
    for s, e in regs:
        if out and s - out[-1][1] <= merge_gap_s:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def trim_to_speech(wav, regions, sr):
    """-> (audio_for_asr, segments).  Regions are concatenated; `segments` maps each back to its ORIGINAL time:
    [{"orig_start","orig_end","trim_start","trim_end"}] so timestamps stay in the original recording's time."""
    parts, segs, pos = [], [], 0.0
    for s, e in regions:
        a, b = int(round(s * sr)), int(round(e * sr))
        chunk = np.asarray(wav[a:b])
        if chunk.size == 0:
            continue
        d = chunk.size / sr
        segs.append({"orig_start": round(s, 3), "orig_end": round(e, 3), "trim_start": round(pos, 3), "trim_end": round(pos + d, 3)})
        parts.append(chunk)
        pos += d
    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    return audio, segs


def to_original_time(t, segs):
    """Time in the trimmed audio -> time in the original recording."""
    for g in segs:
        if g["trim_start"] <= t <= g["trim_end"]:
            return round(g["orig_start"] + (t - g["trim_start"]), 3)
    return None


def normalise_for_asr(wav, target_dbfs=NORMALISE_PEAK_DBFS, max_gain_db=NORMALISE_MAX_GAIN_DB):
    """Peak-normalise quiet audio (whispers) so the ASR and VAD see a usable level; gain is capped, never applied to digital silence."""
    x = np.asarray(wav, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak < 1e-5:
        return x, 0.0
    gain_db = min(max_gain_db, target_dbfs - 20.0 * np.log10(peak))
    if gain_db <= 0.5:
        return x, 0.0
    return np.clip(x * (10 ** (gain_db / 20.0)), -1.0, 1.0).astype(np.float32), round(float(gain_db), 1)


def max_new_tokens_for(speech_s, default=None, per_s=TOKENS_PER_S, margin=TOKEN_MARGIN, floor=MIN_TOKENS):
    n = int(round(max(0.0, speech_s) * per_s + margin))
    n = max(floor, n)
    return min(n, int(default)) if default else n


_WORD = re.compile(r"[\wऀ-ॿ]+")


def _repetition(words):
    """Share of the text that is a loop: the same 1-4 word sequence repeated >= 3 times in a row."""
    n, covered = len(words), 0
    if n < 6:
        return 0.0
    for k in range(1, 9):
        i = 0
        while i + 2 * k <= n:
            reps = 1
            while i + (reps + 1) * k <= n and words[i:i + k] == words[i + reps * k:i + (reps + 1) * k]:
                reps += 1
            if reps >= 3:
                covered = max(covered, reps * k)
                i += reps * k
            else:
                i += 1
    return covered / n


def collapse_repetition(text):
    """Remove an obvious decoder loop, keeping the first occurrence ("thank you thank you thank you ..." -> "thank you")."""
    words = text.split()
    for k in (8, 7, 6, 5, 4, 3, 2, 1):
        i, out = 0, []
        while i < len(words):
            reps = 1
            while i + (reps + 1) * k <= len(words) and [w.lower() for w in words[i:i + k]] == [w.lower() for w in words[i + reps * k:i + (reps + 1) * k]]:
                reps += 1
            out += words[i:i + k]
            i += reps * k if reps >= 3 else k
        words = out
    return " ".join(words)


def assess_reliability(text, speech_s, vad_found_speech, decoding=None, token_mean_prob=None, verification_failed=False):
    """Grade a transcript. -> {"asr_unverified": bool, "reasons": [...], "soft_flags": [...]}.
    HARD reasons make the text unverified (kept, but excluded from facts/IES): no speech found by the VAD, impossible speech rate,
    a decoder loop, the decoder hitting its token budget on a very short clip.  Soft flags only warn."""
    words = _WORD.findall(text or "")
    reasons, soft = [], []
    if not words:
        return {"asr_unverified": False, "reasons": [], "soft_flags": []}
    if verification_failed:
        reasons.append("speech_verification_failed")
    if vad_found_speech is False:
        reasons.append("no_vad_speech")
    if speech_s is not None and speech_s > 0 and len(words) / speech_s > MAX_WPS and len(words) >= 5:
        reasons.append("implausible_speech_rate")
    if speech_s is not None and speech_s <= 0 and vad_found_speech:
        reasons.append("no_speech_duration")
    rep = _repetition([w.lower() for w in words])
    if rep >= 0.5:
        reasons.append("repetition_loop")
    elif rep > 0:
        soft.append("repetition_in_text")
    if decoding and decoding.get("hit_token_limit"):
        (reasons if (speech_s is not None and speech_s < 3.0) else soft).append("hit_token_limit")
    if token_mean_prob is not None and token_mean_prob < MIN_MEAN_TOKEN_PROB:
        soft.append("low_token_confidence")
    return {"asr_unverified": bool(reasons), "reasons": reasons, "soft_flags": soft}


MESSAGES = {
    "speech_verification_failed": "the speech check (VAD) could not run, so this text could not be verified as speech",
    "no_vad_speech": "no speech was detected in the audio",
    "implausible_speech_rate": "more words than anyone can speak in that much audio",
    "repetition_loop": "the transcript is a repeating loop",
    "hit_token_limit": "the decoder ran out of its token budget on a short clip",
    "no_speech_duration": "no measurable speech duration",
}


def explain(reasons):
    return "; ".join(MESSAGES.get(r, r) for r in reasons)
