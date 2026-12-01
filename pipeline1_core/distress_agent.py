"""
Voice distress indicators (EVIDENCE ONLY).

Replaces the experimental SER (emotion-class) panel. It is NOT a model and loads nothing: it reads the acoustic
measurements AECI already makes for every caller clip on the CPU (PANNs sound events, loudness, loudness jumps,
pauses, whisper/voicing) plus the word count of the verified transcript, and reports which distress cues are present.

What it does NOT do
  * It never changes emergency type, severity, CRCS, the recommended service or any PANNs threshold.
  * It never says "safe". No cue means "no distress indicator found in this clip", nothing more.
  * It does not name an emotion and it is not validated on emergency calls. The cue weights below are uncalibrated
    starting points (same honesty standard as the rest of acoustic_agent.py).
  * The human dispatcher decides.

Speech cues (added after a held-out study, see CHANGES_distress_vram.md section 8): loudness variation and rapid pitch change,
measured by prosody.py on the clip's speech-only samples.

Cue strengths (points): strong 3, moderate 2, weak 1.   Level: >=4 "indicated", >=2 "possible", else "none_detected".
Whisper / very quiet speech is reported as a CONTEXT cue (0 points): it can mean fear of being overheard (see
protocol SIL-01) but is not by itself a distress sound.
"""
from aeci_status import ok, unavailable

STRONG, MODERATE, WEAK = 3, 2, 1
POINTS = {"strong": STRONG, "moderate": MODERATE, "weak": WEAK}
LEVEL_ORDER = {"unavailable": -1, "none_detected": 0, "possible": 1, "indicated": 2}
LEVEL_TEXT = {
    "indicated": "Distress indicators present",
    "possible": "Possible distress indicators",
    "none_detected": "No distress indicator found in this clip (this does not mean the caller is safe)",
    "unavailable": "Not assessed",
}

# interpretation thresholds of THIS module (the PANNs onset/offset thresholds in aeci_config are untouched)
STRONG_SOUND_SCORE = 0.50     # a PANNs distress event at or above this probability is a strong cue
VERY_STRONG_SOUND_SCORE = 0.70
JUMP_DB = 15.0                # sudden loudness change between consecutive speech seconds
LOUD_SPEECH_DBFS = -15.0      # gain dependent, so only a weak cue
RAPID_WPS = 4.5               # words per second of detected speech (needs >= RAPID_MIN_WORDS words)
RAPID_MIN_WORDS = 8
HALTING_PAUSE_S = 0.8
HALTING_MIN_PAUSES = 3
# Speech-prosody thresholds. Chosen on RAVDESS (670 acted clips) and CONFIRMED on CREMA-D (540 clips, 91 other actors):
#   db_range >= 24.7 dB : held-out recall 58% / false alarm 6%   (angry speech 0.95 AUC, fearful speech only 0.58)
#   f0_delta >= 0.218 st: held-out recall 35% / false alarm 11%  (weaker: AUC 0.65)
# Both are WEAK cues (1 point). They mostly respond to ANGRY/shouted speech, not to quiet fear. Acted studio English only: phone
# compression, background noise and Hindi/Hinglish are untested. db_std (corr 0.93 with db_range) is reported but not counted twice.
DB_RANGE_HIGH = 24.7
F0_DELTA_HIGH = 0.218

CAVEATS = (
    "Evidence for the dispatcher only; it never changes severity, CRCS or the recommended service.",
    "Cue weights are uncalibrated and not validated on emergency calls. Loudness depends on microphone gain and distance.",
    "Absence of a cue does not mean the caller is safe.",
)


def _data(stage):
    return (stage or {}).get("data") if (stage or {}).get("status") == "ok" else None


def _words(text):
    return len([w for w in (text or "").split() if any(ch.isalnum() for ch in w)])


def assess(acoustic, transcript=None, prosody=None):
    """acoustic: the dict returned by AcousticAgent.analyze (or None); transcript: VERIFIED caller text for this clip
    (pass "" / None when unverified or typed); prosody: prosody.prosody_features() of the clip, or None. Returns an aeci_status
    dict. Pure function, no I/O, never raises."""
    try:
        return _assess(acoustic, transcript, prosody)
    except Exception as e:  # noqa: BLE001  - evidence must never break the call
        return unavailable(f"distress assessment failed: {e}")


def _assess(acoustic, transcript, prosody=None):
    if not acoustic:
        return unavailable("No audio for this turn (typed text), so no voice distress cues can be assessed.")
    ev, vol = _data(acoustic.get("events")), _data(acoustic.get("volume"))
    sil, chg = _data(acoustic.get("silence")), _data(acoustic.get("speech_change"))
    if not any((ev, vol, sil, chg)):
        return unavailable("Acoustic analysis did not produce usable results for this clip.")

    cues, context = [], []

    # 1. non-verbal distress sounds from PANNs (screaming, crying, wail, groan, ...), already thresholded upstream
    if ev:
        dist = [e for e in (ev.get("detected_events") or []) if e.get("category") == "distress"]
        if dist:
            top = max(dist, key=lambda e: e.get("score", 0.0))
            labels = sorted({e["label"] for e in dist})
            strong = top.get("score", 0.0) >= STRONG_SOUND_SCORE
            cues.append({
                "id": "distress_sound", "strength": "strong" if strong else "moderate",
                "value": {"labels": labels, "max_score": round(float(top.get("score", 0.0)), 2),
                          "peak_time_s": top.get("peak_time"), "events": len(dist)},
                "detail": ("Sound classifier heard " + ", ".join(labels) + f" (peak probability {top.get('score', 0.0):.2f}"
                           + (f" at {top['peak_time']:.1f}s)" if top.get("peak_time") is not None else ")")),
            })

    # 2. sudden loudness change inside the speech
    if chg and chg.get("max_jump_db") is not None and chg["max_jump_db"] >= JUMP_DB:
        cues.append({"id": "sudden_loudness_change", "strength": "moderate",
                     "value": {"max_jump_db": chg["max_jump_db"]},
                     "detail": f"Speech level changed by {chg['max_jump_db']:.0f} dB between consecutive seconds."})

    # 3. very loud speech (gain dependent)
    if vol and vol.get("active_speech_dbfs") is not None and vol["active_speech_dbfs"] >= LOUD_SPEECH_DBFS:
        cues.append({"id": "loud_speech", "strength": "weak", "value": {"active_speech_dbfs": vol["active_speech_dbfs"]},
                     "detail": f"Speech is very loud ({vol['active_speech_dbfs']:.1f} dBFS); depends on microphone gain."})

    # 4. rapid speech (needs a verified transcript and detected speech time)
    n_words = _words(transcript)
    speech_s = (sil or {}).get("speech_duration_s") or 0.0
    if n_words >= RAPID_MIN_WORDS and speech_s >= 2.0:
        wps = n_words / speech_s
        if wps >= RAPID_WPS:
            cues.append({"id": "rapid_speech", "strength": "weak", "value": {"words_per_second": round(wps, 1)},
                         "detail": f"Fast speech: about {wps:.1f} words per second of detected speech."})

    # 5. halting speech (several noticeable pauses between phrases)
    if sil:
        gaps = [p for p in (sil.get("pauses") or [])
                if p.get("position") == "between_speech" and p.get("duration_s", 0) >= HALTING_PAUSE_S]
        if len(gaps) >= HALTING_MIN_PAUSES:
            cues.append({"id": "halting_speech", "strength": "weak", "value": {"pauses": len(gaps)},
                         "detail": f"{len(gaps)} pauses of {HALTING_PAUSE_S:g}s or more between phrases."})

    # 6. speech prosody: large loudness swings and rapid pitch changes (weak cues; see the constants above)
    if prosody:
        dr = prosody.get("db_range")
        if dr is not None and dr >= DB_RANGE_HIGH:
            cues.append({"id": "loudness_variation", "strength": "weak",
                         "value": {"db_range": dr, "db_std": prosody.get("db_std")},
                         "detail": f"Loudness swings widely within the speech ({dr:.0f} dB between quiet and loud parts)."})
        fd = prosody.get("f0_delta_st")
        if fd is not None and fd >= F0_DELTA_HIGH:
            cues.append({"id": "pitch_agitation", "strength": "weak", "value": {"f0_delta_st": fd},
                         "detail": f"Pitch changes quickly from moment to moment (about {fd:.2f} semitones per frame)."})

    # context cue: whisper / very quiet speech (not counted as distress)
    if acoustic.get("possible_whisper_combined"):
        context.append({"id": "whispered_or_quiet_speech", "strength": "context", "value": True,
                        "detail": "Speech looks whispered or very quiet. This can mean the caller cannot speak freely "
                                  "(see protocol SIL-01); it is not a distress sound by itself."})

    points = sum(POINTS[c["strength"]] for c in cues)
    level = "indicated" if points >= 4 else "possible" if points >= 2 else "none_detected"
    return ok({"level": level, "label": LEVEL_TEXT[level], "points": points, "cues": cues, "context_cues": context,
               "caveats": list(CAVEATS), "basis": "rule-based on existing acoustic measurements (no model, CPU only)"})


def measure_prosody(wav_path, acoustic):
    """Prosody of one clip from its 16 kHz master file and the VAD speech regions in `acoustic`. -> dict or None. Never raises
    (a missing file, missing librosa or too little speech all give None, and the speech cues simply do not fire)."""
    try:
        if not wav_path:
            return None
        import aeci_config as C
        import prosody
        from acoustic_agent import AudioStore
        sil = _data((acoustic or {}).get("silence"))
        spans = [(s["start_time"], s["end_time"]) for s in sil["speech_segments"]] if sil else None
        return prosody.prosody_features(AudioStore(wav_path).get(C.MASTER_SR), spans)
    except Exception:  # noqa: BLE001
        return None


def aggregate(per_turn):
    """per_turn: [{"turn": n, "distress": <assess() result>}]. -> one incident-level evidence dict: the strongest turn
    (latest wins a tie) plus the per-turn list. Never raises."""
    items = [t for t in (per_turn or []) if (t.get("distress") or {}).get("status") == "ok"]
    if not items:
        return {"status": "unavailable", "message": "No caller audio was assessed for distress cues in this incident.",
                "data": None}
    best = None
    for t in items:
        if best is None or LEVEL_ORDER[t["distress"]["data"]["level"]] >= LEVEL_ORDER[best["distress"]["data"]["level"]]:
            best = t
    out = dict(best["distress"])
    out["data"] = dict(out["data"], peak_turn=best["turn"], turns_assessed=len(items))
    return out
