"""Live engine: microphone (or file) -> acoustic monitoring + VAD turn-taking -> ASR -> dialogue -> TTS.

Threads:
  * audio loop   : reads 100 ms blocks, feeds the streaming acoustic detector (always) and the VAD segmenter,
                   runs the silence policy, detects microphone failure, handles barge-in.
  * ASR worker   : transcribes finished caller utterances and passes them to the ConversationManager.
  * TTS          : synthesis + interruptible playback (Speaker), started on its own thread per agent turn.
`snapshot()` returns a JSON-friendly view of everything for the dashboard.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque

import numpy as np

from ..acoustic.aggregator import AcousticAnalyzer
from ..acoustic.streaming import StreamingAcousticDetector
from ..audio import ptt as ptt_mod
from ..audio.capture import FileSource, MicCapture
from ..audio.vad import UtteranceSegmenter
from ..config import load_settings
from ..dialogue.manager import AgentTurn, ConversationManager
from .old_driver import OldDriver
from ..speech.asr import build_asr
from ..bridge import build_bridge_link
from ..tts.speaker import Speaker
from .session_store import SessionStore

log = logging.getLogger(__name__)
SR = 32000
MAX_RECORD_S = 30 * 60


class _NoVAD:
    """Stand-in segmenter for push-to-talk mode: no model, never ends a turn by itself."""
    kind = "none (push-to-talk)"

    def __init__(self, end_silence_s: float = 0.9):
        self.end_silence = end_silence_s
        self.last_prob = 0.0

    def push(self, x16):
        return []

    def reset(self):
        pass


def memory_status() -> dict | None:
    """This process's memory and the computer's free memory (needs psutil; None without it)."""
    try:
        import psutil
    except ImportError:
        return None
    vm = psutil.virtual_memory()
    return {"process_mb": round(psutil.Process().memory_info().rss / 2**20), "system_total_mb": round(vm.total / 2**20),
            "system_available_mb": round(vm.available / 2**20), "system_percent": vm.percent}


class LiveEngine:
    def __init__(self, settings=None, source=None, speak: bool | None = None, analyzer: AcousticAnalyzer | None = None,
                 asr=None):
        self.cfg = settings or load_settings()
        a = self.cfg["audio"]
        self.source = source or MicCapture(a["capture_sr"], a.get("input_device"), a.get("block_s", 0.1))
        self.analyzer = analyzer or AcousticAnalyzer(self.cfg["acoustic"])
        self.acoustic = StreamingAcousticDetector(self.analyzer)
        v = self.cfg["vad"]
        ptt_on = bool((self.cfg["audio"].get("push_to_talk") or {}).get("enabled")) and isinstance(self.source, MicCapture)
        # push-to-talk decides the turns, so the Silero VAD model is not loaded at all (saves memory)
        self.segmenter = _NoVAD(v["end_of_turn_silence_s"]) if ptt_on else UtteranceSegmenter(
            threshold=v["threshold"], min_speech_s=v["min_speech_s"], end_silence_s=v["end_of_turn_silence_s"],
            max_utterance_s=v["max_utterance_s"])
        self.asr = asr or build_asr(self.cfg["asr"])
        tcfg = dict(self.cfg["tts"])
        if speak is False:
            tcfg["enabled"] = False
        self.speaker = Speaker(tcfg, a.get("output_device"))
        self.barge_in = bool(tcfg.get("barge_in", True))
        self.manager = ConversationManager(self.cfg)
        self.store = SessionStore(self.cfg["storage"]["sessions_dir"])
        # optional display-only link to the older AECI intelligence (config: bridge.enabled); None when off
        self.bridge = build_bridge_link(self.cfg)
        # bridge.drive: the OLDER AECI chooses every spoken question (the agent's rules only fill in when it is
        # unavailable). Each turn waits for the older analysis (~30 s on a 6 GB laptop GPU); a short holding line is
        # spoken meanwhile.
        self.driver = OldDriver(self) if (self.bridge is not None and self.cfg["bridge"].get("drive")) else None
        if self.bridge is not None:
            # the bridge runs the trained V2 LoRA on the GPU every turn: use its label as the primary service decision
            self.bridge.listeners.append(self._on_bridge_assessment)

        import soxr
        self._down = soxr.ResampleStream(SR, 16000, 1, dtype="float32")
        self.asr_q: queue.Queue = queue.Queue()
        self.running = False
        self.threads: list[threading.Thread] = []
        self.record: list[np.ndarray] = []
        self.record_samples = 0
        self.levels: deque = deque(maxlen=150)
        self.log: deque = deque(maxlen=300)
        self.agent_speaking = False
        self.caller_speaking = False
        self.asr_busy = False
        self.last_activity = time.time()
        self.play_t0_stream = 0.0
        self.play_ema_db = -60.0
        self.barged_in = False
        self.utt_started_during_play = False
        self.saved_dir: str | None = None
        self.errors: list[str] = []
        self.status = "idle"            # idle | loading | running | finished | stopped | error
        self.asr_status = "not loaded"
        self.events_new_log: list[dict] = []
        self.lock = threading.RLock()
        # push-to-talk (audio.push_to_talk.enabled): caller audio goes to ASR only while the key is held, instead of
        # VAD end-pointing. Acoustic monitoring (panel B) still runs on ALL audio. Live microphone only.
        p = dict(self.cfg["audio"].get("push_to_talk") or {})
        self.ptt_cfg = {"enabled": False, "key": "t", "port": 8766, "pre_roll_s": 0.3, "post_roll_s": 0.3,
                        "min_s": 0.3, "max_s": 60.0, "stale_s": 1.5, **p}
        self.ptt = None
        if self.ptt_cfg["enabled"] and isinstance(self.source, MicCapture):
            self.ptt = ptt_mod.STATE
            self.ptt.stale_s = float(self.ptt_cfg["stale_s"])
        self.ptt_status = "off"
        self._ptt_on = False
        self._ptt_buf: list[np.ndarray] = []
        self._ptt_pre: deque = deque(maxlen=max(1, int(round(float(self.ptt_cfg["pre_roll_s"]) / 0.1)) + 1))
        self._ptt_release_at: float | None = None
        self._t16 = 0.0
        self.last_asr: dict | None = None
        try:
            from ..scoring import IncidentScorer
            self.scorer = IncidentScorer(prior=float((self.cfg.get("scoring") or {}).get("credibility_prior", 0.5)))
        except Exception as e:  # noqa: BLE001  - the scores are an extra view; never block the engine
            self.scorer = None
            log.warning("incident scores unavailable: %s", e)

    # ------------------------------------------------------------------ lifecycle
    def start(self, greet: bool = True):
        self.status = "loading"
        try:
            self.analyzer.tagger.load()
        except Exception as e:
            self._error(f"acoustic model failed to load: {e}")
        threading.Thread(target=self._load_asr, daemon=True).start()
        self.manager.services.preload()
        try:
            self.source.start()
            self.manager.state.mic_status = "running"
        except Exception as e:
            self._error(f"microphone failed to start: {e}")
            self._agent(self.manager.on_mic_failure(str(e)))
            self.status = "error"
            return
        if self.ptt is not None:
            self.ptt.reset()
            ok, msg = ptt_mod.ensure_server(int(self.ptt_cfg["port"]))
            if ok:
                self.ptt_status = "ready"
                self._log("info", f"push-to-talk: hold {self.ptt_cfg['key'].upper()} to talk ({msg})")
            else:
                self.ptt = None
                self.ptt_status = f"unavailable: {msg}"
                self._error(f"push-to-talk unavailable, using automatic turn detection instead: {msg}")
        self.running = True
        self.status = "running"
        if self.bridge is not None:
            self.bridge.start(self.manager.state.session_id)
        for fn in (self._audio_loop, self._asr_loop):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self.threads.append(t)
        if greet:
            self._agent(self.manager.start())

    def _load_asr(self):
        if getattr(self.asr, "name", "none") == "none":
            self.asr_status = "disabled"
            return
        self.asr_status = "loading"
        try:
            self.asr.load()
            self.asr_status = "ready"
        except Exception as e:
            self.asr_status = f"unavailable: {e}"
            self._error(f"speech recognition unavailable (acoustic monitoring continues): {e}")

    def stop(self, save: bool = True):
        self.running = False
        self.speaker.interrupt()
        if self.bridge is not None:
            self.bridge.finish()
        try:
            self.source.stop()
        except Exception:
            pass
        for t in self.threads:
            t.join(timeout=3)
        if self.status not in ("error", "finished"):
            self.status = "stopped"
        if save:
            self.save()

    def save(self) -> str:
        audio = np.concatenate(self.record) if self.record else None
        extra = {"acoustic_rejected": self.acoustic.rejected, "engine_log": list(self.log), "errors": self.errors,
                 "asr": self.asr_status, "mic": getattr(self.source, "device_name", "")}
        if self.bridge is not None:
            extra["bridge"] = self.bridge.export()
        self.saved_dir = self.store.save(self.manager.state, audio, SR, extra)
        return self.saved_dir

    # ------------------------------------------------------------------ helpers
    def _error(self, msg: str):
        log.error(msg)
        self.errors.append(msg)
        self._log("error", msg)

    def _log(self, kind: str, text: str):
        self.log.append({"t": time.time(), "kind": kind, "text": text})

    def _idle(self) -> bool:
        if self.driver is not None and self.driver.waiting:
            return False                       # waiting for the older AECI: no "are you still there?" prompts
        return not (self.agent_speaking or self.caller_speaking or self.asr_busy or not self.asr_q.empty())

    def _agent(self, turn: AgentTurn | None):
        if turn is None:
            return
        self._log("agent", turn.text)
        if self.bridge is not None:
            self.bridge.note_agent_turn(turn.kind, turn.text)
        self.agent_speaking = self.speaker.enabled
        self.play_t0_stream = self.acoustic.t_total
        self.barged_in = False

        def done(interrupted):
            t1 = self.acoustic.t_total
            self.acoustic.mark_playback(self.play_t0_stream, t1)
            self.agent_speaking = False
            self.last_activity = time.time()
            if interrupted:
                self._log("info", "agent speech interrupted by caller (barge-in)")
            if turn.end_conversation:
                self._finish()

        if self.speaker.enabled:
            threading.Thread(target=self.speaker.say, args=(turn.text, done), daemon=True).start()
        else:
            done(False)

    def _finish(self):
        self.status = "finished"
        self._log("info", "conversation completed by caller; session saved")
        if self.bridge is not None:
            self.bridge.finish()
        self.save()

    # ------------------------------------------------------------------ audio loop
    def _audio_loop(self):
        while self.running:
            x = self.source.read(timeout=0.5)
            if x is None:
                st = getattr(self.source, "status", "")
                if st == "error":
                    self._error(f"microphone failure: {self.source.error}")
                    self._agent(self.manager.on_mic_failure(self.source.error or "unknown"))
                    self.manager.state.mic_status = "error"
                    self.running = False
                    self.status = "error"
                elif st == "finished":
                    self._drain_file_end()
                    self.running = False
                    if self.status != "finished":
                        self.status = "finished"
                continue
            self._process(x)

    def _drain_file_end(self):
        # flush a trailing utterance at the end of an uploaded file
        tail = self.segmenter.push(np.zeros(int(16000 * (self.segmenter.end_silence + 0.2)), np.float32))
        for ev in tail:
            if ev[0] in ("end", "cut"):
                self.asr_q.put((ev[2], ev[1]))
        deadline = time.time() + 120
        while (not self.asr_q.empty() or self.asr_busy) and time.time() < deadline:
            time.sleep(0.1)

    def _process(self, x: np.ndarray):
        if self.record_samples < MAX_RECORD_S * SR and self.cfg["audio"].get("record_sessions", True):
            self.record.append(x)
            self.record_samples += len(x)
        lvl = float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))
        self.levels.append(lvl)
        self._check_digital_silence(lvl)
        if self.agent_speaking:
            self.play_ema_db = 0.9 * self.play_ema_db + 0.1 * lvl

        # 1) acoustic monitoring - always on, independent of speech recognition
        if self.cfg["acoustic"].get("enabled", True):
            new = self.acoustic.push(x)
            if new:
                for e in new:
                    self._log("acoustic", f"{e.group} {e.confidence:.2f} at {e.t_start:.1f}-{e.t_end:.1f}s "
                                          f"[{e.detector}]")
                turn = self.manager.update_acoustic(self.acoustic.snapshot(), idle=self._idle())
                if turn:
                    self._agent(turn)
                elif self.manager.silence_level >= 2 and any(e.group in ("impact", "repeated_impacts") for e in new):
                    self._agent(self.manager.on_nonverbal_response("tapping or knocking"))

        # 2) turn-taking on a 16 kHz copy: push-to-talk when enabled, otherwise VAD end-pointing
        x16 = self._down.resample_chunk(x)
        if self.ptt is not None:
            self._ptt_step(x16)
            x16 = x16[:0]
        for ev in self.segmenter.push(x16):
            if ev[0] == "start":
                self.caller_speaking = True
                self.utt_started_during_play = self.agent_speaking
                self.last_activity = time.time()
                if self.agent_speaking and self.barge_in and lvl > self.play_ema_db + 6:
                    self.barged_in = True
                    self.speaker.interrupt()
            else:
                self.caller_speaking = False
                self.last_activity = time.time()
                if self.utt_started_during_play and not self.barged_in:
                    self._log("info", "ignored audio that overlapped the agent's own speech (possible echo)")
                    continue
                self.asr_q.put((ev[2], ev[1]))

        # 3) older-AECI driver: speak its question when it arrives (never over the caller or the agent)
        if self.driver is not None:
            self.driver.tick()

        # 4) silence policy (in drive mode the older AECI's question is repeated instead of a rules question)
        if self.driver is not None:
            if self._idle():
                self.driver.silence(time.time() - self.last_activity)
        elif self._idle() and self.manager.state.status not in ("completed",):
            turn = self.manager.handle_silence(time.time() - self.last_activity)
            if turn:
                self._agent(turn)

    def _ptt_step(self, x16: np.ndarray):
        """Hold-to-talk: record from key press (plus a short pre-roll) to key release (plus a short post-roll)."""
        self._t16 += len(x16) / 16000.0
        down = self.ptt.is_down()
        c = self.ptt_cfg
        if down and not self._ptt_on:                                  # key pressed
            self._ptt_on, self._ptt_release_at = True, None
            self._ptt_buf = list(self._ptt_pre)
            self._ptt_pre.clear()
            self.caller_speaking = True
            self.utt_started_during_play = False
            if self.agent_speaking:                                    # pressing the key is an explicit barge-in
                self.barged_in = True
                self.speaker.interrupt()
                self._ptt_buf = []                                     # the pre-roll holds the agent's voice, not the caller's
            self._log("info", "push-to-talk: recording")
        if not self._ptt_on:
            self._ptt_pre.append(x16)
            return
        self._ptt_buf.append(x16)
        self.last_activity = time.time()
        if down:
            self._ptt_release_at = None                                # (re-)pressed during the post-roll: keep going
        elif self._ptt_release_at is None:
            self._ptt_release_at = self._t16 + float(c["post_roll_s"])
        dur = sum(len(b) for b in self._ptt_buf) / 16000.0
        released = self._ptt_release_at is not None and self._t16 >= self._ptt_release_at
        if not (released or dur >= float(c["max_s"])):
            return
        audio = np.concatenate(self._ptt_buf) if self._ptt_buf else np.zeros(0, np.float32)
        self._ptt_buf = []
        if released:
            self._ptt_on = False
            self.caller_speaking = False
        if dur < float(c["min_s"]):
            self._log("info", f"push-to-talk: {dur:.1f}s is too short, ignored (hold {c['key'].upper()} while speaking)")
            return
        if not released:
            self._log("info", f"push-to-talk: {dur:.0f}s reached, sending this part and continuing")
        self.asr_q.put((audio, self._t16))

    def _check_digital_silence(self, lvl: float):
        """A working microphone always has a noise floor (~-75..-55 dBFS). Pure zeros for 5 s means it is muted or
        blocked (e.g. Windows microphone privacy setting) - warn and flag review instead of treating it as quiet."""
        if not isinstance(self.source, MicCapture):
            return
        self._max_lvl = max(getattr(self, "_max_lvl", -200.0), lvl)
        if self.acoustic.t_total >= 5.0 and self._max_lvl < -90 and not getattr(self, "_muted_warned", False):
            self._muted_warned = True
            msg = ("the microphone delivers digital silence - it is probably muted or blocked (Windows Settings > "
                   "Privacy & security > Microphone > allow desktop apps, or the mute key)")
            self._error(msg)
            self.manager.state.flag_review("microphone muted or blocked: no audio signal")
            self.manager.state.mic_status = "muted?"
        if lvl > -90 and getattr(self, "_muted_warned", False) and self.manager.state.mic_status == "muted?":
            self.manager.state.mic_status = "running"
            self._log("info", "microphone signal detected")

    def _on_bridge_assessment(self, seq: int, assessment: dict | None, error: str | None):
        """Bridge thread: a turn's older-AECI assessment arrived; take its V2 LoRA label for the services."""
        if not assessment:
            return
        try:
            if self.manager.services.set_external_result(seq, assessment):
                self.manager.refresh_services()
        except Exception:  # noqa: BLE001 - never break the bridge thread
            log.exception("service update from bridge failed")

    # ------------------------------------------------------------------ ASR worker
    def _asr_loop(self):
        while self.running or not self.asr_q.empty():
            try:
                audio, t = self.asr_q.get(timeout=0.5)
            except queue.Empty:
                continue
            self.asr_busy = True
            try:
                t_asr = time.time()
                res = self.asr.transcribe(audio)
                if res.text:
                    # 15 Nov 2026: the agent's own voice (speaker -> microphone) at the start of a turn is not the caller
                    from aeci_agent.nlu.echo import strip_echo
                    cleaned, echo = strip_echo(res.text, self._recent_agent_lines(), res.confidence)
                    if echo:
                        self._log("info", f'removed the agent\'s own voice from the caller turn: "{echo}"')
                        res.text = cleaned
                self.last_asr = {"text": res.text, "confidence": res.confidence, "error": res.error,
                                 "seconds": round(time.time() - t_asr, 2), "audio_s": round(len(audio) / 16000.0, 2),
                                 "model": getattr(self.asr, "model_name", getattr(self.asr, "name", "?")),
                                 "device": getattr(self.asr, "device", None)}
                if res.error:
                    self._log("asr", f"ASR error: {res.error}")
                self._log("caller", f"{res.text or '(no transcript)'}"
                                    + (f"  [conf {res.confidence:.2f}]" if res.confidence is not None else ""))
                if self.bridge is not None:
                    # voice-distress analysis of this utterance's audio (also when ASR heard no words, e.g. a scream);
                    # queue only, own thread, display only
                    self.bridge.submit_utterance_audio(audio, res.text, res.confidence, sr=16000)
                if self.manager.ended and self.driver is None:
                    continue
                n_before = len(self.manager.state.transcript)
                turn = self.manager.handle_caller_utterance(res.text, res.confidence, events=self.acoustic.snapshot())
                rec = None
                if self.bridge is not None and res.text:
                    # queue only; the older system runs in its own thread and never delays the spoken reply.
                    # Called BEFORE _agent(turn) so the question the caller just answered is attached to this turn.
                    rec = self.bridge.submit_caller_turn(res.text, res.confidence)
                    if rec and rec.get("seq") and rec.get("mode") == "queued":
                        self.manager.services.note_external_submitted(rec["seq"])
                if self.driver is not None and self.driver.take_turn(rec, turn, n_before):
                    continue                    # the older AECI answers this turn (holding line spoken now)
                self._agent(turn)
            except Exception as e:
                self._error(f"processing caller turn failed: {e}")
                log.exception("ASR loop")
            finally:
                self.asr_busy = False
                self.last_activity = time.time()

    def _recent_agent_lines(self, n=4):
        """What the agent said since the caller's previous turn (the words that can leak into this turn)."""
        out = []
        for t in reversed(self.manager.state.transcript):
            if t.speaker == "caller":
                break
            if t.speaker == "agent" and t.text:
                out.append(t.text)
                if len(out) >= n:
                    break
        return list(reversed(out))

    # ------------------------------------------------------------------ incident scores (extra view)
    def scores(self) -> dict | None:
        if self.scorer is None:
            return None
        try:
            turns = [("caller" if t.speaker == "caller" else "dispatcher", t.text)
                     for t in self.manager.state.transcript if t.speaker in ("caller", "agent") and t.text]
            sounds = {e.group for e in self.acoustic.snapshot()}
            level = None
            if self.bridge is not None:
                d = self.bridge.snapshot().get("distress") or {}
                level = ((d.get("peak") or {}).get("data") or {}).get("level")
            return self.scorer.score(turns, sounds, level)
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)}

    # ------------------------------------------------------------------ dashboard view
    def snapshot(self) -> dict:
        st = self.manager.state
        evs = self.acoustic.snapshot()
        return {
            "status": self.status,
            "mic": {"status": getattr(self.source, "status", "?"), "device": getattr(self.source, "device_name", ""),
                    "error": getattr(self.source, "error", None), "overflows": getattr(self.source, "overflows", 0)},
            "levels": list(self.levels),
            "vad_prob": self.segmenter.last_prob,
            "caller_speaking": self.caller_speaking,
            "driver": self.driver.view() if self.driver is not None else {"enabled": False},
            "ptt": {"enabled": self.ptt is not None, "status": self.ptt_status, "recording": self._ptt_on,
                    "key": str(self.ptt_cfg["key"]).upper(), "port": int(self.ptt_cfg["port"])},
            "agent_speaking": self.agent_speaking,
            "asr_status": self.asr_status,
            "last_asr": self.last_asr,
            "scores": self.scores(),
            "memory": memory_status(),
            "asr_busy": self.asr_busy,
            "stream_time": self.acoustic.t_total,
            "speech_score": self.acoustic.speech_score,
            "top_labels": self.acoustic.top_labels,
            "events": [e.to_dict() for e in evs],
            "rejected": list(self.acoustic.rejected),
            "transcript": [{"speaker": t.speaker, "text": t.text, "t": t.t, "kind": t.kind,
                            "asr_confidence": t.asr_confidence} for t in st.transcript],
            "summary": st.summary(),
            "state_slots": {n: {"value": st.slot(n).value, "source": st.slot(n).source,
                                "resolved_unknown": st.slot(n).resolved_unknown, "evidence": st.slot(n).evidence}
                            for n in st.SLOT_NAMES},
            "caller_confirmed_emergency": st.caller_confirmed_emergency,
            "hypothesis_evidence": st.hypothesis_evidence,
            "log": list(self.log)[-60:],
            "errors": self.errors[-10:],
            "saved_dir": self.saved_dir,
            "bridge": self.bridge.snapshot() if self.bridge is not None else {"enabled": False, "status": "disabled"},
        }


def file_engine(path: str, settings=None, speed: float = 0.0, speak: bool = False, **kw) -> LiveEngine:
    cfg = settings or load_settings()
    src = FileSource(path, SR, cfg["audio"].get("block_s", 0.1), speed=speed)
    return LiveEngine(cfg, source=src, speak=speak, **kw)
