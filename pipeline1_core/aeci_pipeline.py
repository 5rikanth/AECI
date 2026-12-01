"""
aeci_pipeline.py

The one execution path used by the GUI (gui_app.py), the CLI
(voice_pipeline.py) and the tests.

                 16 kHz MASTER WAV (audio_io)
                          |
           +--------------+--------------+      (run in parallel threads:
           |                             |       ASR on GPU, acoustic on CPU)
          ASR                      ACOUSTIC AGENT
      (Qwen3-ASR)           Silero VAD / dBFS / level change
           |                   PANNs temporal events
       transcript                        |
           |                             |
   +-------+---------+--------------+    |
   |                 |              |    |
 Emergency      Conversation     Protocol |
 Extraction     + Implicit-help  retrieval|
 (Qwen2.5)      (deterministic   (RAG)    |
   |             + same LLM)       |      |
 Service agent        |            |      |
 (LoRA/prompt)        |            |      |
   +---------+--------+------------+------+
             |
     RISK SCORING (deterministic, risk_scoring.py)
             |
     FUSION (fusion_agent.py) -> dispatcher support text
             |
        HUMAN DISPATCHER

Every stage result is a status dict; nothing is swallowed. Models load
lazily and only once (one Qwen2.5 instance shared by extractor, service
agent and cue analysis; ASR 0.6B; PANNs and VAD on CPU).
"""

import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import aeci_config as C
import asr_guard
import risk_scoring
from aeci_status import ok, error, unavailable, skipped, run_stage
from audio_io import signal_presence
from audio_io import AudioStore

PLACEHOLDER_EXTRACTION = {"emergency_type": "unknown", "severity": "unknown", "required_service": "unknown",
                          "location": None, "injuries": None, "people_involved": None,
                          "additional_information": None}


def classify_asr_stage(stage):
    """One word for what happened to ASR: transcribed | empty_transcription | no_speech_signal | asr_failed |
    asr_unavailable | not_run (typed / disabled). Used by the GUI and tests; reads the stage only."""
    if not isinstance(stage, dict):
        return "not_run"
    st = stage.get("status")
    if st == "error":
        return "asr_failed"
    if st == "unavailable":
        return "asr_unavailable"
    if st == "not_applicable" and stage.get("reason") == "no_speech_signal":
        return "no_speech_signal"
    if st == "not_applicable" and stage.get("reason") == "no_speech_detected":
        return "no_speech_detected"
    if st == "ok":
        text = ((stage.get("data") or {}).get("text") or "").strip()
        return "transcribed" if text else "empty_transcription"
    return "not_run"


def reconcile_vad(pre, sil):
    """Explicit reconciliation of the two speech checks. `pre` = the pre-ASR (sensitive-retry) VAD record or None, `sil` = the acoustic
    stage's silence data (normal VAD) or None.  -> {"rule", "speech", "verified", "speech_s", "soft_flags", "detail"}
      both found speech            -> verified (rule "both")
      only the sensitive pre-VAD   -> verified, flagged (a whisper the normal VAD missed; the later NEGATIVE normal result does not
                                      invalidate speech that was already detected and transcribed)  (rule "sensitive_only")
      only the normal VAD          -> verified, flagged (rule "normal_only")
      neither                      -> NOT verified (rule "none")
      neither check could run:  disabled by configuration -> not verified-by-VAD but not rejected (rule "not_run_by_configuration");
                                VAD unavailable / raised   -> NOT verified (rule "verification_failed")"""
    pst = (pre or {}).get("status")
    pre_found = bool(pre.get("speech_found")) if pst == "ok" else None
    norm_found = (not sil.get("no_speech_detected")) if isinstance(sil, dict) else None
    soft = []
    if pre_found is None and pst in ("error", "not_supported"):
        soft.append("pre_asr_vad_" + pst)
    if pre_found and norm_found:
        rule, speech, verified = "both", True, True
    elif pre_found and norm_found is False:
        rule, speech, verified = "sensitive_only", True, True
        soft.append("speech_detected_only_by_sensitive_vad")
    elif pre_found is False and norm_found:
        rule, speech, verified = "normal_only", True, True
        soft.append("speech_detected_only_by_normal_vad")
    elif pre_found is False and norm_found is False:
        rule, speech, verified = "none", False, False
    elif pre_found is False and norm_found is None:
        rule, speech, verified = "none", False, False          # the sensitive VAD found nothing and no other check contradicts it
    elif pre_found is None and norm_found is not None:
        rule, speech, verified = ("normal_only" if norm_found else "none"), norm_found, norm_found
    elif pre_found and norm_found is None:
        rule, speech, verified = "sensitive_only_no_second_check", True, True
        soft.append("no_second_vad_check")
    else:                                                       # neither check produced a result
        if pst in ("error", "not_supported"):
            rule, speech, verified = "verification_failed", None, False
        else:
            rule, speech, verified = "not_run_by_configuration", None, None
    if pre_found:
        speech_s = pre.get("speech_s")
    elif norm_found:
        speech_s = sil.get("speech_duration_s")
    else:
        speech_s = (sil or {}).get("speech_duration_s") if isinstance(sil, dict) else None
    return {"rule": rule, "speech": speech, "verified": verified, "speech_s": speech_s, "soft_flags": soft,
            "pre_asr_vad": pst if pst != "ok" else ("speech" if pre_found else "no_speech"),
            "acoustic_vad": None if norm_found is None else ("speech" if norm_found else "no_speech"),
            "detail": (pre or {}).get("error") or (pre or {}).get("reason")}


def apply_asr_guard(asr_stage, acoustic):
    """Grade the transcript (asr_guard.assess_reliability).  Suspicious text is marked `asr_unverified` -- kept visible, never
    deleted -- and is what the pipeline / session must NOT use as evidence.  A decoder loop is collapsed in a copy
    (`text_deduplicated`); the original text is untouched.  Speech presence comes from `reconcile_vad` (explicit rules)."""
    if not (isinstance(asr_stage, dict) and asr_stage.get("status") == "ok" and isinstance(asr_stage.get("data"), dict)):
        return asr_stage
    d = asr_stage["data"]
    text = (d.get("text") or "").strip()
    if not text:
        return asr_stage
    sil_stage = ((acoustic or {}).get("silence") or {}) if isinstance(acoustic, dict) else {}
    sil = sil_stage.get("data") if sil_stage.get("status") == "ok" else None
    rec = reconcile_vad(asr_stage.get("pre_asr_vad"), sil)
    d["speech_verification"] = rec
    tc = (d.get("token_confidence") or {})
    mp = ((tc.get("data") or {}).get("mean_prob")) if tc.get("status") == "ok" else None
    g = asr_guard.assess_reliability(text, rec["speech_s"], rec["speech"] if rec["verified"] is not None else None, d.get("decoding"), mp,
                                     verification_failed=(rec["rule"] == "verification_failed"))
    g["soft_flags"] = list(g["soft_flags"]) + rec["soft_flags"]
    if rec["rule"] == "not_run_by_configuration":
        g["soft_flags"].append("speech_verification_not_run")
    d["reliability"] = g
    if g["asr_unverified"]:
        d["asr_unverified"] = True
        d["asr_unverified_reason"] = asr_guard.explain(g["reasons"])
        asr_stage["warning"] = ("ASR text is UNVERIFIED (" + d["asr_unverified_reason"] + "). It is shown for the dispatcher to check "
                                "against the audio but is NOT used as evidence (facts, occupant counts, IES, service recommendations).")
    elif rec["rule"] == "not_run_by_configuration":
        asr_stage["warning"] = ("Speech verification (VAD) was switched off by configuration: this transcript was not checked for "
                                "invented text on non-speech audio.")
    elif rec["rule"] == "sensitive_only":
        asr_stage["warning"] = ("Speech was found only by the whisper-sensitive VAD (the normal VAD found none): quiet / whispered speech - "
                                "check the audio.")
    if "repetition_in_text" in g["soft_flags"] or "repetition_loop" in g["reasons"]:
        d["text_deduplicated"] = asr_guard.collapse_repetition(text)
    return asr_stage


def flag_asr_without_vad_speech(asr_stage, acoustic):
    """If ASR produced text but the VAD found NO speech, mark it (do not delete it): VAD can miss whispers, so the text
    may be genuine, but it may also be a hallucination on non-speech sound. The dispatcher should check the audio."""
    sil = (((acoustic or {}).get("silence") or {}).get("data")) if isinstance(acoustic, dict) else None
    if (isinstance(asr_stage, dict) and asr_stage.get("status") == "ok" and sil
            and sil.get("no_speech_detected") and ((asr_stage.get("data") or {}).get("text") or "").strip()
            and not (asr_stage.get("pre_asr_vad") or {}).get("speech_found")):
        asr_stage["data"]["vad_found_no_speech"] = True
        asr_stage["warning"] = ("The voice-activity detector found no speech in this audio but ASR returned text. "
                                "It may be a hallucination on non-speech sound, or a whisper the VAD missed: check the audio.")
    return asr_stage


def attach_completeness(asr_stage, acoustic):
    """Attach `completeness` (audio capture vs ASR truncation vs ASR decoding hints) to a successful ASR stage."""
    if isinstance(asr_stage, dict) and asr_stage.get("status") == "ok" and isinstance(asr_stage.get("data"), dict):
        from asr_agent import assess_transcript_completeness
        sil = (((acoustic or {}).get("silence") or {}).get("data")) if isinstance(acoustic, dict) else None
        asr_stage["data"]["completeness"] = assess_transcript_completeness(asr_stage["data"], sil)
    return asr_stage


def _stage_ok(stage):
    return stage.get("data") if isinstance(stage, dict) and stage.get("status") == "ok" else None


class AECIPipeline:
    def __init__(self, enable_asr=True, enable_llm=True, enable_acoustic=True, use_lora=True, use_4bit=None,
                 acoustic_method=None, asr_token_confidence=True, verbose=True,
                 extractor=None, service_agent=None, asr_agent=None, acoustic_agent=None,
                 sequential_vram=True):
        self.enable_asr = enable_asr
        self.enable_llm = enable_llm
        self.enable_acoustic = enable_acoustic
        self.use_lora = use_lora
        self.use_4bit = C.LLM_4BIT if use_4bit is None else use_4bit
        self.acoustic_method = acoustic_method
        self.asr_token_confidence = asr_token_confidence
        self.verbose = verbose
        # True (default): unload ASR right after transcription, before the
        # LLM stage loads -- the actual fix for "ASR+LLM both resident
        # simultaneously eats all the VRAM". Costs a ~3-4s ASR reload on
        # the NEXT call. Set False to keep ASR always resident instead
        # (faster repeated calls, tighter VRAM budget) if your GPU has
        # headroom to spare.
        self.sequential_vram = sequential_vram
        # injected or lazily loaded
        self._extractor = extractor
        self._service = service_agent
        self._asr = asr_agent
        self._acoustic = acoustic_agent
        self._conversation = None
        self._protocols = None
        self.load_status = {}

    def log(self, *a):
        if self.verbose:
            print("[pipeline]", *a, flush=True)

    # ------------------------------------------------------------- loading
    def load_asr(self):
        if not self.enable_asr:
            self.load_status["asr"] = skipped("ASR disabled")
            return None
        if self._asr is None:
            from asr_agent import ASRAgent
            self._asr = ASRAgent(token_confidence=self.asr_token_confidence)
        st = self._asr.load() if hasattr(self._asr, "load") else ok()
        self.load_status["asr"] = st
        return self._asr if st["status"] == "ok" else None

    def load_llm(self):
        if not self.enable_llm:
            self.load_status["llm"] = skipped("LLM disabled")
            return None
        if self._extractor is None and (self.load_status.get("llm") or {}).get("status") == "error":
            return None     # already failed once this session; the error is in load_status
        if self._extractor is None:
            try:
                from emergency_processor import EmergencyExtractor
                self._extractor = EmergencyExtractor(C.BASE_LLM, use_4bit=self.use_4bit)
            except Exception as e:  # noqa: BLE001
                self.load_status["llm"] = error(e)
                return None
        if self._service is None:
            try:
                from service_agent import ServiceAgent
                self._service = ServiceAgent(self._extractor, kb_dir=C.KB_DIR, use_adapter=self.use_lora)
            except Exception as e:  # noqa: BLE001
                self.load_status["service"] = error(e)
        self.load_status["llm"] = ok({"model": C.BASE_LLM})
        if self._service is not None:
            self.load_status["service"] = ok({"adapter_used": getattr(self._service, "adapter_used", None),
                                              "note": getattr(self._service, "adapter_note", None)})
        return self._extractor

    def unload_asr(self):
        """Frees ASR's GPU memory. THE actual VRAM fix: previously load_all()
        / the first call's lazy-loading left ASR AND the LLM both resident
        in VRAM simultaneously for the rest of the session (confirmed: no
        unload/gc.collect/empty_cache anywhere in this class before this
        change) even though they are never used at the same instant --
        run_audio() finishes the ASR+acoustic stage completely before the
        LLM stage (extraction/service) even starts loading. Unloading here
        trades a ~3-4s ASR reload on the NEXT call for materially more VRAM
        headroom during the LLM stage. Controlled by self.sequential_vram
        (default True) -- set False in __init__ if you'd rather keep ASR
        resident and accept the tighter VRAM budget (e.g. if reload latency
        matters more than headroom on your hardware).
        """
        if self._asr is not None and getattr(self._asr, "loaded_device", None) == "cpu":
            # ASR lives in system RAM, so unloading frees no VRAM and only forces a slow reload on the next call
            self.load_status["asr"] = ok({"model": getattr(self._asr, "model_name", None), "device": "cpu",
                                          "note": "resident on CPU (no GPU memory used)"})
            return
        if self._asr is not None:
            unload_fn = getattr(self._asr, "unload", None)
            if callable(unload_fn):
                unload_fn()
            else:
                del self._asr
                self._asr = None
                import gc
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
        self.load_status["asr"] = {"status": "unloaded", "message": "freed after transcription to make room for the LLM stage"}

    def load_acoustic(self):
        if not self.enable_acoustic:
            self.load_status["acoustic"] = skipped("acoustic analysis disabled")
            return None
        if self._acoustic is None:
            from acoustic_agent import AcousticAgent
            self._acoustic = AcousticAgent(device="cpu", method=self.acoustic_method, verbose=self.verbose)
        self.load_status["acoustic"] = ok({"availability": self._acoustic.availability()})
        return self._acoustic

    def conversation_agent(self):
        from conversation_agent import ConversationAgent
        ext = self.load_llm() if self.enable_llm else None
        if self._conversation is None or self._conversation.extractor is not ext:
            self._conversation = ConversationAgent(ext)
        return self._conversation

    def protocols(self):
        if self._protocols is None:
            from rag_retriever import load_protocols
            self._protocols = load_protocols(C.PROTOCOL_DIR)
        return self._protocols

    def vram_status(self):
        try:
            import torch
            if not torch.cuda.is_available():
                return {"available": False}
            free_b, total_b = torch.cuda.mem_get_info()
            return {"available": True, "used_gb": round((total_b - free_b) / 1e9, 2),
                    "free_gb": round(free_b / 1e9, 2), "total_gb": round(total_b / 1e9, 2)}
        except ImportError:
            return {"available": False}

    def load_all(self):
        t0 = time.time()
        self.load_acoustic()
        self.load_asr()
        self.load_llm()
        self.log(f"models ready in {time.time() - t0:.1f}s: "
                 + ", ".join(f"{k}={v['status']}" for k, v in self.load_status.items()))
        return self.load_status

    # ------------------------------------------------------------- stages
    def _asr_stage(self, master_path, store):
        """ASR with a speech-signal gate. Distinguishable outcomes (see classify_asr_stage):
             error / unavailable    ASR failed or is not loaded
             not_applicable         no speech signal (digital silence): ASR is NOT run, so it cannot invent text
             ok + empty text        ASR ran and heard nothing  (reason = empty_transcription)
        Acoustic analysis is a separate stage and is never gated by this."""
        wav16 = store.get(C.MASTER_SR)
        sig = signal_presence(wav16)
        if not sig["has_signal"]:
            return {"status": "not_applicable", "data": None, "reason": "no_speech_signal", "signal": sig,
                    "message": f"No speech signal in this recording (peak {sig['peak_dbfs']} dBFS, below the "
                               f"{sig['threshold_dbfs']} dBFS gate): ASR was not run. This is not an ASR failure."}
        asr = self.load_asr()
        if asr is None:
            st = self.load_status.get("asr") or unavailable("ASR not loaded")
            return {k: v for k, v in st.items()}
        pre = self._pre_asr_vad(wav16)              # VAD BEFORE ASR; always a dict with a "status" (see _pre_asr_vad)
        kw, audio = {}, None
        if pre["status"] == "ok":
            if not pre["speech_found"] and C.ASR_SKIP_IF_NO_SPEECH:
                pre.pop("_audio", None)
                return {"status": "not_applicable", "data": None, "reason": "no_speech_detected", "signal": sig, "pre_asr_vad": pre,
                        "message": "The voice-activity detector (including a whisper-sensitive retry on level-normalised audio) found no "
                                   "speech in this recording: ASR was not run, so it cannot invent text. This is not an ASR failure."}
            if pre["speech_found"]:
                audio = pre.pop("_audio")
                kw["max_new_tokens"] = pre["max_new_tokens"]
        # any other status (disabled / not_supported / error): ASR still runs on the WHOLE recording so nothing is lost, but the
        # transcript is then only as trustworthy as the acoustic stage's own VAD says (see apply_asr_guard) - never silently "verified"
        if audio is not None:
            stage = run_stage("asr", self._call_asr, asr=asr, wav_path=None, wav16=audio, kw=kw, log=self.log)
        else:
            stage = run_stage("asr", asr.transcribe, wav_path=master_path, wav16=wav16, log=self.log)
        pre.pop("_audio", None)
        stage["pre_asr_vad"] = pre
        if stage.get("status") == "ok" and not ((stage.get("data") or {}).get("text") or "").strip():
            stage["reason"] = "empty_transcription"
        return stage

    @staticmethod
    def _call_asr(asr, wav_path, wav16, kw, **_):
        try:
            import inspect
            if "max_new_tokens" in inspect.signature(asr.transcribe).parameters:
                return asr.transcribe(wav_path=wav_path, wav16=wav16, **kw)
        except (TypeError, ValueError):
            pass
        return asr.transcribe(wav_path=wav_path, wav16=wav16)

    def _pre_asr_vad(self, wav16):
        """Speech regions for the ASR (see asr_guard).  ALWAYS returns a dict with "status":
             ok            VAD ran: speech_found, spans, regions, ...           (+ "_audio", popped by the caller)
             disabled      switched off by configuration (ASR_PRE_VAD False, or acoustic analysis disabled)
             not_supported the acoustic agent has no speech_spans()
             error         the VAD raised; "error" holds the message           (the old code silently fell back here)"""
        if not getattr(C, "ASR_PRE_VAD", False):
            return {"status": "disabled", "reason": "ASR_PRE_VAD is False"}
        ag = self._acoustic
        if ag is None and self.enable_acoustic:
            try:
                ag = self.load_acoustic()
            except Exception as e:  # noqa: BLE001
                return {"status": "error", "error": f"acoustic agent could not be loaded: {type(e).__name__}: {e}"}
        if ag is None:
            return {"status": "disabled", "reason": "acoustic analysis is disabled"}
        fn = getattr(ag, "speech_spans", None)
        if fn is None:
            return {"status": "not_supported", "reason": "acoustic agent has no speech_spans()"}
        total = len(wav16) / C.MASTER_SR
        try:
            spans, normalised, gain, found_by = fn(wav16), False, 0.0, "normal_threshold"
            if not spans:                                        # whisper handling: more sensitive VAD on level-normalised audio
                loud, gain = asr_guard.normalise_for_asr(wav16)
                if gain > 0:
                    spans, normalised = fn(loud, threshold=asr_guard.WHISPER_VAD_THRESHOLD), True
                    wav16 = loud
                else:
                    spans = fn(wav16, threshold=asr_guard.WHISPER_VAD_THRESHOLD)
                found_by = "sensitive_retry"
        except Exception as e:  # noqa: BLE001
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}
        regions = asr_guard.speech_regions(spans, total)
        info = {"status": "ok", "speech_found": bool(spans), "num_spans": len(spans), "total_s": round(total, 2),
                "speech_s": round(sum(e - s for s, e in spans), 2), "normalised": normalised, "gain_db": gain,
                "detected_by": found_by if spans else None}
        if spans:
            audio, segs = asr_guard.trim_to_speech(wav16, regions, C.MASTER_SR)
            info.update(regions=segs, asr_audio_s=round(len(audio) / C.MASTER_SR, 2),
                        max_new_tokens=asr_guard.max_new_tokens_for(info["speech_s"] + 2 * asr_guard.PAD_S * len(regions)),
                        _audio=audio)
        return info

    def _acoustic_stage(self, master_path, store):
        ag = self.load_acoustic()
        if ag is None:
            return None
        return ag.analyze(master_path, store=store)

    def _text_stages(self, transcript, acoustic, input_mode=None):
        stages = {}
        silence = ((acoustic or {}).get("silence") or {}).get("data")
        ext = self.load_llm() if (self.enable_llm and transcript.strip()) else None
        if not transcript.strip():
            stages["extraction"] = unavailable("No transcript to extract from.")
            stages["service"] = unavailable("No transcript.")
        elif not self.enable_llm:
            stages["extraction"] = skipped("LLM agents disabled")
            stages["service"] = skipped("LLM agents disabled")
        elif ext is None:
            stages["extraction"] = dict(self.load_status.get("llm") or unavailable("LLM not loaded"))
            stages["service"] = unavailable("LLM not loaded")
        else:
            stages["extraction"] = run_stage("extraction", ext.extract, transcript, log=self.log)
            exd = stages["extraction"].get("data") or PLACEHOLDER_EXTRACTION
            if stages["extraction"].get("status") == "ok" and isinstance(exd, dict) and not exd.get("_parse_error"):
                # same transcript-grounding as the multi-turn session: model proposals only become facts when the caller said them
                import incident_facts as IF
                turns = [dict(t, input_mode=input_mode) for t in IF.parse_transcript(transcript)]
                if turns:
                    import self_state_agent
                    self_state_agent.attach(exd, ext, [t for t in turns if t.get("speaker") == "caller"])
                    stages["extraction"] = dict(stages["extraction"], data=IF.reconcile_incident(exd, turns))
                    exd = stages["extraction"]["data"]
            if self._service is None:
                stages["service"] = self.load_status.get("service") or unavailable("Service agent not loaded")
            else:
                stages["service"] = run_stage("service", self._service.recommend, transcript, exd, log=self.log)
        conv = self.conversation_agent()
        stages["conversation"] = run_stage("conversation", conv.analyze, transcript, silence=silence,
                                           use_llm=bool(ext) and bool(transcript.strip()), log=self.log)
        # protocol retrieval: category from extractor + signals from other agents
        exd = stages["extraction"].get("data") or PLACEHOLDER_EXTRACTION
        vol = ((acoustic or {}).get("volume") or {}).get("data") or {}
        cd = stages["conversation"].get("data") or {}
        # signal categories need real covert-help evidence; one weak contextual cue is not enough (rag_retriever)
        from rag_retriever import signal_categories
        extra, signal_audit = signal_categories(cd.get("implicit_cues"), silence, bool(vol.get("possible_whisper")))

        def _proto():
            from rag_retriever import match_protocols_audited
            import incident_facts as _IF       # protocols are matched on what the CALLER said, never on dispatcher questions
            _ct = _IF.caller_turns(_IF.parse_transcript(transcript))
            proto_text = " ".join(t["text"] for t in _ct) if _ct else transcript
            matches, audit = match_protocols_audited(proto_text, exd.get("emergency_type"), self.protocols(),
                                                     extra_categories=extra, facts=exd)
            return {"matches": matches, "signals_used": extra, "signal_audit": signal_audit, "context_audit": audit}
        stages["protocol"] = run_stage("protocol", _proto, log=self.log)
        return stages

    # ------------------------------------------------------------- runs
    def run_audio(self, master_path, audio_info=None, save=True):
        """master_path: 16 kHz mono WAV from audio_io.prepare_master_*()."""
        t0 = time.time()
        call_id = uuid.uuid4().hex[:8]
        result = {"call_id": call_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
                  "input": audio_info or {"master_path": master_path}, "stages": {}, "timings": {}}
        # Build AudioStore from the ORIGINAL (true native-rate) recording when
        # available, not the already-16kHz-downsampled master. See aeci_config's
        # CAPTURE_SR comment: PANNs needs real content above 8kHz, which a file
        # already downsampled to 16kHz can never have, no matter how it's
        # upsampled afterward.
        store_source = master_path
        orig = (audio_info or {}).get("original_path")
        if orig and os.path.exists(orig):
            store_source = orig
        try:
            store = AudioStore(store_source)
        except Exception as e:  # noqa: BLE001
            result["stages"]["audio"] = error(e)
            result["errors"] = [f"audio: {e}"]
            return result
        # ASR (GPU) and acoustic (CPU) in parallel
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_asr = pool.submit(self._asr_stage, master_path, store)
            f_ac = pool.submit(self._acoustic_stage, master_path, store)
            asr_stage = f_asr.result()
            acoustic = f_ac.result()
        asr_stage = flag_asr_without_vad_speech(asr_stage, acoustic)
        asr_stage = attach_completeness(asr_stage, acoustic)
        asr_stage = apply_asr_guard(asr_stage, acoustic)
        result["timings"]["asr_and_acoustic_parallel_s"] = round(time.time() - t0, 2)
        result["stages"]["asr"] = asr_stage
        result["stages"]["acoustic"] = acoustic if acoustic is not None else skipped("acoustic disabled")
        transcript = ((asr_stage.get("data") or {}).get("text") or "") if asr_stage.get("status") == "ok" else ""
        if (asr_stage.get("data") or {}).get("asr_unverified"):
            result["asr_unverified_text"] = transcript          # visible in the result, but never evidence
            transcript = ""

        # THE VRAM FIX: ASR's job for this call is done -- acoustic (CPU)
        # is also already finished above, and the LLM stage (extraction +
        # service, in _finish -> _text_stages -> load_llm) is about to
        # start. Free ASR's GPU memory now, before that load, rather than
        # letting both sit in VRAM together for the rest of the session.
        if self.sequential_vram and self.enable_asr:
            t_unload = time.time()
            self.unload_asr()
            result["timings"]["asr_unload_s"] = round(time.time() - t_unload, 2)

        return self._finish(result, transcript, acoustic, asr_stage, t0, save)

    def analyse_clip(self, master_path, audio_info=None):
        """ASR + acoustic analysis of ONE audio clip (one caller turn of an ongoing incident) -- the audio half of
        run_audio() without the text stages, so an incident can add a turn without re-running anything over
        earlier audio. Same parallelism and the same sequential-VRAM policy (ASR is unloaded afterwards).
        Returns {"asr": stage, "acoustic": dict|None, "timings": {...}} or {"error": stage}."""
        t0 = time.time()
        source = master_path
        orig = (audio_info or {}).get("original_path")
        if orig and os.path.exists(orig):
            source = orig                       # PANNs needs the true native-rate recording (see run_audio)
        try:
            store = AudioStore(source)
        except Exception as e:  # noqa: BLE001
            return {"error": error(e)}
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_asr = pool.submit(self._asr_stage, master_path, store)
            f_ac = pool.submit(self._acoustic_stage, master_path, store)
            asr_stage, acoustic = f_asr.result(), f_ac.result()
        asr_stage = flag_asr_without_vad_speech(asr_stage, acoustic)
        asr_stage = apply_asr_guard(asr_stage, acoustic)
        timings = {"asr_and_acoustic_parallel_s": round(time.time() - t0, 2)}
        if self.sequential_vram and self.enable_asr:
            t_unload = time.time()
            self.unload_asr()
            timings["asr_unload_s"] = round(time.time() - t_unload, 2)
        return {"asr": asr_stage, "acoustic": acoustic, "timings": timings}

    def run_transcript(self, transcript, master_path=None, save=False):
        """Text-only (or text + audio for acoustics) -- for tests and typed dialogue input."""
        t0 = time.time()
        result = {"call_id": uuid.uuid4().hex[:8], "timestamp": datetime.now().isoformat(timespec="seconds"),
                  "input": {"typed_transcript": True, "master_path": master_path}, "stages": {}, "timings": {}}
        acoustic = None
        if master_path:
            acoustic = self._acoustic_stage(master_path, AudioStore(master_path))
        result["stages"]["asr"] = skipped("typed transcript -- no ASR")
        result["stages"]["acoustic"] = acoustic if acoustic is not None else skipped("no audio")
        return self._finish(result, transcript, acoustic, result["stages"]["asr"], t0, save)

    def _finish(self, result, transcript, acoustic, asr_stage, t0, save):
        t1 = time.time()
        result["stages"].update(self._text_stages(
            transcript, acoustic,
            input_mode="typed" if (result.get("input") or {}).get("typed_transcript") else "asr"))
        result["timings"]["text_agents_s"] = round(time.time() - t1, 2)
        st = result["stages"]
        _tc = ((_stage_ok(asr_stage) or {}).get("token_confidence") or {})
        risk = risk_scoring.compute_v2(transcript, st["extraction"], st["service"], acoustic, st["conversation"],
                                       asr_stage, st["protocol"],
                                       facts=(st["extraction"].get("data") if st["extraction"].get("status") == "ok" else None),
                                       asr_by_turn=({1: _tc["data"].get("mean_prob")} if _tc.get("status") == "ok" and _tc.get("data") else None))
        result["risk"] = risk
        extraction = (st["extraction"].get("data") if st["extraction"].get("status") == "ok" else None) \
            or dict(PLACEHOLDER_EXTRACTION, _unavailable=st["extraction"].get("message"))
        service = (st["service"].get("data") if st["service"].get("status") == "ok" else None) \
            or {"recommended_service": "unknown", "reasoning": None}
        from fusion_agent import fuse
        result["final"] = fuse(transcript, extraction, service, acoustic=acoustic,
                               conversation=st["conversation"], protocol=st["protocol"], risk=risk, asr=asr_stage)
        result["timings"]["total_s"] = round(time.time() - t0, 2)
        result["errors"] = collect_errors(result)
        result["load_status"] = {k: v.get("status") for k, v in self.load_status.items()}
        if save:
            result["saved_to"] = save_result(result)
        return result


def collect_errors(result):
    errs = []
    for name, st in result["stages"].items():
        if not isinstance(st, dict):
            continue
        if name == "acoustic":
            for sub in ("silence", "volume", "speech_change", "events"):
                s = st.get(sub) or {}
                if s.get("status") in ("error", "unavailable"):
                    errs.append({"stage": f"acoustic.{sub}", "status": s["status"],
                                 "message": s.get("message"), "error_type": s.get("error_type")})
        elif st.get("status") in ("error", "unavailable"):
            errs.append({"stage": name, "status": st["status"], "message": st.get("message"),
                         "error_type": st.get("error_type")})
    return errs


def save_result(result):
    os.makedirs(C.RECORDINGS_DIR, exist_ok=True)
    path = os.path.join(C.RECORDINGS_DIR, f'{result["timestamp"].replace(":", "")}_{result["call_id"]}_result.json')

    def _default(o):
        try:
            import numpy as np
            if isinstance(o, np.generic):
                return o.item()
            if isinstance(o, np.ndarray):
                return f"<array {o.shape}>"
        except ImportError:
            pass
        return str(o)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=_default)
    return path
