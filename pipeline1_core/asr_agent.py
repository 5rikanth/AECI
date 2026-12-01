"""
asr_agent.py

Wraps the Hinglish Qwen3-ASR model (moorlee/qwen3-asr-0.6b-hinglish, same
model as the GitHub repo and the original voice_pipeline.py).

WHAT THE ASR API ACTUALLY EXPOSES (qwen-asr 0.0.6, inspected from source):
  Qwen3ASRModel.transcribe(audio, context, language, return_time_stamps)
  -> list[ASRTranscription(language: str, text: str, time_stamps)]
  * no token probabilities, no confidence field
  * time_stamps only with a separate forced-aligner model
  * language is the model's own language tag(s) for the output

Token-level confidence is therefore NOT available from the public API.
The transformers backend does, however, forward extra kwargs to
`thinker.generate(..., return_dict_in_generate=True)`, so passing
output_scores=True yields the per-step logits. `token_confidence=True`
uses that route: it reproduces transcribe()'s single-chunk path with
output_scores=True and reports the softmax probability of each emitted
transcript token. It relies on qwen-asr internals, so it is guarded: any
failure falls back to the public transcribe() and the confidence is
reported as "unavailable" (never guessed).

STATUS: this token-confidence path is implemented against the qwen-asr
0.0.6 source but could NOT be executed in the build environment (the
model download was blocked). Validate on the target machine with:
    python tests/run_model_checks.py --asr path/to/call.wav
"""

import time

import numpy as np

import aeci_config as C
from aeci_status import ok, error, unavailable


def assess_transcript_completeness(asr_data, silence, low_fraction_warn=0.2, edge_s=0.3):
    """Where could missing / garbled words come from?  Pure diagnostics from data AECI already has (never changes the text).
    Three distinct places are checked, because the fix is different for each:
      audio_capture   the recording ends (or starts) while the VAD still hears speech -> part of the call was never recorded
      asr_truncation  the decoder stopped at its token limit -> text was cut by the model, not by the caller
      asr_decoding    many low-probability tokens, or far fewer words than the speech length implies -> words were mis-heard / dropped
    -> {"status": "ok" | "possibly_incomplete", "hints": [{"where", "detail"}], "note"}. These are hints for the dispatcher, not proof."""
    hints = []
    d = asr_data if isinstance(asr_data, dict) else {}
    dec = d.get("decoding") or {}
    if dec.get("hit_token_limit"):
        hints.append({"where": "asr_truncation", "detail": f"the decoder stopped at its {dec.get('max_new_tokens')}-token limit "
                                                          f"({dec.get('generated_tokens')} tokens): the end of the transcript may be cut off by the model"})
    sil = silence if isinstance(silence, dict) else None
    if sil and sil.get("num_speech_segments"):
        segs = sil.get("speech_segments") or []
        total = sil.get("total_duration_s")
        if segs and total:
            if total - segs[-1]["end_time"] < edge_s:
                hints.append({"where": "audio_capture", "detail": f"speech is still detected at the very end of the recording "
                                                                  f"({segs[-1]['end_time']}s of {total}s): the rest of the call may not have been captured"})
            if segs[0]["start_time"] < 0.1:
                hints.append({"where": "audio_capture", "detail": "speech is already present at the very start of the recording: the first words may be clipped"})
        words = len((d.get("text") or "").split())
        sp = sil.get("speech_duration_s") or 0
        if sp >= 3.0 and words / sp < 0.8:
            hints.append({"where": "asr_decoding", "detail": f"only {words} words for {sp}s of detected speech ({words / sp:.2f} words/s): "
                                                             "words may have been dropped by the ASR"})
    tc = d.get("token_confidence") or {}
    tcd = tc.get("data") if tc.get("status") == "ok" else None
    if tcd and tcd.get("low_conf_fraction", 0) >= low_fraction_warn:
        hints.append({"where": "asr_decoding", "detail": f"{round(100 * tcd['low_conf_fraction'])}% of the transcript tokens are low-probability: "
                                                         "proper nouns / place names in this transcript may be mis-heard - verify them with the caller"})
    return {"status": "possibly_incomplete" if hints else "ok", "hints": hints,
            "note": "Diagnostic only. The transcript text is never edited or completed; a missing detail is reported as missing."}


def token_confidence_summary(token_probs, low=0.5):
    """token_probs: list of floats for transcript tokens only."""
    if not token_probs:
        return None
    p = np.asarray(token_probs, dtype=np.float64)
    return {
        "n_tokens": int(p.size),
        "mean_prob": round(float(p.mean()), 4),
        "min_prob": round(float(p.min()), 4),
        "geo_mean_prob": round(float(np.exp(np.mean(np.log(np.clip(p, 1e-9, 1))))), 4),
        "low_conf_fraction": round(float(np.mean(p < low)), 4),
        "low_threshold": low,
    }


class ASRAgent:
    def __init__(self, model_name=C.ASR_MODEL_NAME, token_confidence=True, device=None):
        self.model_name = model_name
        self.token_confidence = token_confidence
        self.device = device
        self.loaded_device = None
        self.model = None
        self.load_error = None

    def load(self):
        if self.model is not None:
            return ok({"model": self.model_name})
        if self.load_error is not None:
            return self.load_error      # do not re-attempt a failed multi-GB load on every call
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
            want = self.device if self.device is not None else C.resolve_asr_device()
            cuda = str(want).startswith("cuda") and torch.cuda.is_available()
            self.loaded_device = "cuda:0" if cuda else "cpu"
            self.model = Qwen3ASRModel.from_pretrained(
                self.model_name,
                dtype=torch.bfloat16 if cuda else torch.float32,
                device_map="cuda:0" if cuda else "cpu",
            )
            return ok({"model": self.model_name, "device": "cuda:0" if cuda else "cpu"})
        except ImportError as e:
            self.load_error = unavailable(f"qwen-asr not installed ({e}). Fix: pip install qwen-asr")
        except Exception as e:  # noqa: BLE001
            self.load_error = error(e)
        return self.load_error

    def unload(self):
        """Frees the ASR model's GPU memory. Called by AECIPipeline between
        the ASR stage and the LLM stage -- see aeci_pipeline.unload_asr()
        and its docstring for why. Safe to call even if never loaded."""
        if self.model is not None:
            del self.model
            self.model = None
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ------------------------------------------------------------------
    def _transcribe_with_scores(self, wav16, max_new_tokens=None):
        """Single-chunk transformers path with output_scores=True."""
        m = self.model
        if getattr(m, "backend", None) != "transformers":
            raise RuntimeError("token scores only implemented for the transformers backend")
        import torch
        from qwen_asr.inference.utils import parse_asr_output, MAX_ASR_INPUT_SECONDS
        if len(wav16) / C.MASTER_SR > MAX_ASR_INPUT_SECONDS:
            raise RuntimeError("audio longer than one ASR chunk")
        prompt = m._build_text_prompt(context="", force_language=None)
        inputs = m.processor(text=[prompt], audio=[wav16.astype(np.float32)], return_tensors="pt", padding=True)
        inputs = inputs.to(m.model.device).to(m.model.dtype)
        budget = min(int(max_new_tokens), int(m.max_new_tokens)) if max_new_tokens else m.max_new_tokens
        # greedy decoding (no sampling) with a repetition penalty: stops "thank you thank you ..." loops on non-speech
        out = m.model.generate(**inputs, max_new_tokens=budget, output_scores=True, do_sample=False, repetition_penalty=1.15)
        prompt_len = inputs["input_ids"].shape[1]
        seq = out.sequences[0, prompt_len:]
        raw = m.processor.batch_decode(seq[None], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        lang, text = parse_asr_output(raw, user_language=None)

        tok = m.processor.tokenizer
        special = set(getattr(tok, "all_special_ids", []) or [])
        probs, pieces, started = [], [], False
        for i, tid in enumerate(seq.tolist()):
            if i >= len(out.scores):
                break
            piece = tok.decode([tid], skip_special_tokens=False)
            if not started:
                # the model first emits "language <X><asr_text>"; transcript tokens follow the marker
                pieces.append(piece)
                if "<asr_text>" in "".join(pieces):
                    started = True
                continue
            if tid in special:
                continue
            p = torch.softmax(out.scores[i][0].float(), dim=-1)[tid].item()
            probs.append(p)
        if not started:  # marker not seen -> everything non-special is transcript
            probs = [torch.softmax(out.scores[i][0].float(), -1)[t].item()
                     for i, t in enumerate(seq.tolist()[:len(out.scores)]) if t not in special]
        max_new = budget
        eos = {getattr(tok, "eos_token_id", None)} - {None}
        n_gen = int(len([x for x in seq.tolist() if x not in eos and x != getattr(tok, "pad_token_id", None)]))
        decoding = {"generated_tokens": n_gen, "max_new_tokens": max_new,
                    "hit_token_limit": bool(max_new and int(seq.shape[0]) >= int(max_new) and not (seq.tolist()[-1] in eos))}
        return {"text": text.strip(), "language": lang, "token_probs": probs, "decoding": decoding}

    def transcribe(self, wav_path=None, wav16=None, max_new_tokens=None):
        st = self.load()
        if st["status"] != "ok":
            return st
        t0 = time.time()
        conf = unavailable("token confidence disabled") if not self.token_confidence else None
        text = lang = decoding = None
        api = "public transcribe()"
        path_used, fallback_reason = "public_transcribe", None
        safeguards = {"token_budget": False, "greedy_decoding": False, "repetition_penalty": False, "post_hoc_reliability_check": True}
        if self.token_confidence:
            try:
                if wav16 is None:
                    from audio_io import AudioStore
                    wav16 = AudioStore(wav_path).get(C.MASTER_SR)
                r = self._transcribe_with_scores(wav16, max_new_tokens=max_new_tokens)
                text, lang, decoding = r["text"], r["language"], r.get("decoding")
                summ = token_confidence_summary(r["token_probs"])
                conf = ok(summ) if summ else unavailable("no transcript tokens emitted")
                api = "transformers generate(output_scores=True)"
                path_used = "generate_with_scores"
                safeguards.update(token_budget=True, greedy_decoding=True, repetition_penalty=True)
            except Exception as e:  # noqa: BLE001 -- documented fallback; reason is kept
                fallback_reason = f"{type(e).__name__}: {e}"
                conf = unavailable(f"token-score path failed, fell back to transcribe(): {fallback_reason}")
        if text is None:
            # FALLBACK: the library's own transcribe().  It cannot take a repetition penalty, so that safeguard is NOT applied; the
            # token budget is applied by temporarily lowering the model's own max_new_tokens; the audio is the same (trimmed) audio
            # the primary path would have used when it was supplied.  Which path ran is reported in "decoding_path".
            if self.token_confidence:
                path_used = "public_transcribe_fallback"
            budget_applied, old_budget = False, None
            try:
                if max_new_tokens and hasattr(self.model, "max_new_tokens"):
                    old_budget = self.model.max_new_tokens
                    self.model.max_new_tokens = min(int(max_new_tokens), int(old_budget)) if old_budget else int(max_new_tokens)
                    budget_applied = True
                audio_in = (wav16, C.MASTER_SR) if wav16 is not None else wav_path
                res = self.model.transcribe(audio=audio_in, language=None)
            except Exception as e:  # noqa: BLE001
                return error(e)
            finally:
                if budget_applied:
                    self.model.max_new_tokens = old_budget
            if not res:
                return error("ASR returned no result", "EmptyASRResult")
            text, lang = (res[0].text or "").strip(), getattr(res[0], "language", None)
            safeguards["token_budget"] = budget_applied
        out = {"text": text, "language": lang or None, "token_confidence": conf,
               "api": api, "model": self.model_name, "elapsed_s": round(time.time() - t0, 2),
               "decoding_path": path_used, "decoding_safeguards": safeguards,
               **({"decoding_fallback_reason": fallback_reason} if fallback_reason else {}),
               **({"decoding": decoding} if decoding else {})}
        if path_used != "generate_with_scores":
            out["decoding_warning"] = ("Decoded without the repetition-penalty / greedy-decoding safeguards"
                                       + ("" if safeguards["token_budget"] else " and without the speech-length token budget")
                                       + "; the transcript is graded after the fact only.")
        return ok(out)

