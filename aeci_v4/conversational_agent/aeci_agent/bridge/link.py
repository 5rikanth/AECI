"""BridgeLink: sends each finished caller turn to the older AECI project in a background thread and keeps the answers.

Properties (all covered by tests/test_bridge_link.py):
  * never blocks the audio / ASR threads: submit_caller_turn() only puts the turn in a queue;
  * ASR text below `min_asr_confidence` is NOT sent (the older session treats text as verified evidence) and is
    recorded as "withheld_low_confidence";
  * the agent's spoken questions since the last caller turn are sent together with the caller turn, so the older
    session records who said what (greeting / question / completion only; clarifications and silence prompts are not);
  * every turn has a contiguous sequence number, so a retry after a timeout can never add a turn twice;
  * if the bridge fails `max_failures` times in a row the link is "down": turns are marked "rules_only" and the agent
    carries on exactly as it would without the bridge; the link probes /health and, once the bridge is back, rebuilds the
    older session from the whole conversation in one step (replay) so the older assessment covers every turn;
  * nothing here changes the agent's questions or classification (display only).

Voice distress (separate channel, same bridge): every caller utterance's audio (even when ASR heard no words, e.g. a
scream) is queued for the older project's acoustic + distress code via POST /distress, on its own worker thread, so a slow
incident turn never delays it. Bounded queue (drops the newest when behind and says so). Results are display only.
"""
from __future__ import annotations

import base64
import io
import logging
import queue
import threading
import time
from typing import Any

from .client import BridgeClient, BridgeError

log = logging.getLogger(__name__)
DEFAULTS = {
    "enabled": False, "url": "http://127.0.0.1:8765", "connect_timeout_s": 2.0, "turn_timeout_s": 90.0, "retries": 1,
    "min_asr_confidence": 0.35, "max_failures": 3, "retry_after_s": 10.0, "retry_backoff_s": 0.5,
    "send_agent_kinds": ["greeting", "question", "completion"],
    "distress": True, "distress_min_s": 0.4, "distress_max_s": 30.0, "distress_queue": 8, "distress_sr": 16000,
}


class BridgeLink:
    def __init__(self, client: BridgeClient, cfg: dict | None = None):
        self.client = client
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.session_id: str | None = None
        self.status = "stopped"          # stopped | connecting | up | degraded | down
        self.lock = threading.RLock()
        self.q: queue.Queue = queue.Queue()
        self.history: list[dict] = []    # every agent/caller event that is evidence, in order (for replay)
        self.pending_agent: list[str] = []
        self.caller_count = 0
        self.records: list[dict] = []
        self.latest: dict | None = None
        self.latest_seq = 0
        self.failures = 0
        self.replayed_upto = 0
        self.session_ready = False
        self.events: list[dict] = []
        self.thread: threading.Thread | None = None
        self.health: dict | None = None
        # called as on_result(seq, assessment_or_None, error_or_None) once per caller turn (used by "drive" mode)
        self.on_result = None
        # extra listeners, called the same way (e.g. the service recommender takes the bridge's V2 LoRA label)
        self.listeners: list = []
        # voice distress channel
        self.dq: queue.Queue = queue.Queue(maxsize=int(self.cfg["distress_queue"]))
        self.dthread: threading.Thread | None = None
        self.d_records: list[dict] = []
        self.d_seq = 0
        self.d_failures = 0
        self.d_latest: dict | None = None
        self.d_peak: dict | None = None
        self.v_call: dict | None = None          # AECI v3: voice add-on, most severe utterance so far
        self.d_available: bool | None = None     # None = unknown, False = bridge says no provider

    # ------------------------------------------------------------------------------------------------ lifecycle
    def start(self, session_id: str):
        with self.lock:
            self.session_id = session_id
            self.status = "connecting"
        self.thread = threading.Thread(target=self._run, daemon=True, name="aeci-bridge-link")
        self.thread.start()
        if self.cfg["distress"]:
            self.dthread = threading.Thread(target=self._distress_run, daemon=True, name="aeci-bridge-distress")
            self.dthread.start()

    def finish(self, wait_s: float = 3.0):
        """End of call: tell the older session it is finished, stop the worker (waits a little, never long)."""
        if not self.thread:
            return
        self.q.put(("finish", None))
        self.q.put(("stop", None))
        if self.dthread:
            try:
                self.dq.put_nowait(("stop", None))
            except queue.Full:
                pass
        self.thread.join(timeout=wait_s)
        if self.dthread:
            self.dthread.join(timeout=0.5)

    # ---------------------------------------------------------------------------------------- called by the engine
    def note_agent_turn(self, kind: str, text: str):
        if kind in self.cfg["send_agent_kinds"] and (text or "").strip():
            with self.lock:
                self.pending_agent.append(text.strip())

    def submit_caller_turn(self, text: str, asr_confidence: float | None = None) -> dict | None:
        text = (text or "").strip()
        if not text:
            return None
        now = time.time()
        with self.lock:
            low = asr_confidence is not None and asr_confidence < self.cfg["min_asr_confidence"]
            if low:
                rec = {"seq": None, "text": text, "asr_confidence": asr_confidence, "mode": "withheld_low_confidence",
                       "submitted_at": now, "error": "ASR confidence below the evidence threshold; not sent to the older system"}
                self.records.append(rec)
                return rec
            agent_texts, self.pending_agent = self.pending_agent, []
            hist_start = len(self.history)
            self.history += [{"speaker": "agent", "text": a} for a in agent_texts] + [{"speaker": "caller", "text": text}]
            self.caller_count += 1
            rec = {"seq": self.caller_count, "text": text, "agent_texts": agent_texts, "asr_confidence": asr_confidence,
                   "hist_start": hist_start, "mode": "queued", "submitted_at": now, "error": None, "assessment": None}
            self.records.append(rec)
            if self.status == "down":
                rec["mode"], rec["error"] = "rules_only", "bridge down; the agent used its own rules for this turn"
                return rec
        self.q.put(("turn", rec))
        return rec

    def submit_utterance_audio(self, audio, text: str = "", asr_confidence: float | None = None, sr: int | None = None):
        """Queue one caller utterance's audio (mono float32, 16 kHz as given to ASR) for voice-distress analysis. Never blocks.
        Called for EVERY utterance, including ones with no words. The transcript is passed only when ASR confidence is not
        low (the older rapid-speech cue needs a verified transcript)."""
        if not self.cfg["distress"] or audio is None:
            return None
        sr = int(sr or self.cfg["distress_sr"])
        n = len(audio)
        dur = n / float(sr) if sr else 0.0
        with self.lock:
            low = asr_confidence is not None and asr_confidence < self.cfg["min_asr_confidence"]
            verified = None if (low or not (text or "").strip()) else text.strip()
            self.d_seq += 1
            rec = {"seq": self.d_seq, "text": (text or "").strip(), "duration_s": round(dur, 2), "mode": "queued",
                   "submitted_at": time.time(), "error": None, "level": None, "points": None, "cues": [], "context": [],
                   "transcript_used": bool(verified)}
            self.d_records.append(rec)
            if dur < float(self.cfg["distress_min_s"]):
                rec["mode"], rec["error"] = "skipped_short", "clip too short to assess"
                return rec
            if self.status == "down" or self.d_available is False:
                rec["mode"] = "rules_only"
                rec["error"] = "bridge down" if self.status == "down" else "bridge has no distress provider"
                return rec
        try:
            import numpy as np
            import soundfile as sf
            y = np.asarray(audio, dtype=np.float32)[: int(float(self.cfg["distress_max_s"]) * sr)]
            buf = io.BytesIO()
            sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
            rec["_wav_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            rec["_transcript"] = verified
        except Exception as e:  # noqa: BLE001
            rec["mode"], rec["error"] = "rules_only", f"could not encode audio: {e}"
            return rec
        try:
            self.dq.put_nowait(("clip", rec))
        except queue.Full:
            rec["mode"], rec["error"] = "skipped_busy", "distress analysis is behind; this clip was not analysed"
            rec.pop("_wav_b64", None)
        return rec

    # ------------------------------------------------------------------------------------------------ views
    def snapshot(self) -> dict:
        with self.lock:
            sent = [r for r in self.records if r["mode"] in ("bridge", "bridge_replayed")]
            return {"enabled": True, "status": self.status, "url": self.client.base, "session_id": self.session_id,
                    "latest": self.latest, "latest_seq": self.latest_seq,
                    "turns_sent": len(sent), "turns_rules_only": sum(r["mode"] == "rules_only" for r in self.records),
                    "turns_withheld": sum(r["mode"] == "withheld_low_confidence" for r in self.records),
                    "turns_pending": sum(r["mode"] == "queued" for r in self.records),
                    "last_latency_s": next((r.get("latency_s") for r in reversed(self.records) if r.get("latency_s") is not None), None),
                    "recent_turns": [{k: v for k, v in r.items() if k not in ("assessment", "agent_texts", "hist_start")}
                                     for r in self.records[-8:]],
                    "events": list(self.events[-12:]), "health": self.health, "distress": self._distress_view()}

    def export(self) -> dict:
        """Everything for the saved session (full per-turn assessments)."""
        with self.lock:
            return {"enabled": True, "schema": 1, "url": self.client.base, "session_id": self.session_id, "status": self.status,
                    "turns": [dict(r) for r in self.records], "events": list(self.events), "latest": self.latest,
                    "distress": {"clips": [self._public(r) for r in self.d_records], "peak": self.d_peak,
                                 "voice_call": self.v_call}}

    @staticmethod
    def _public(r: dict) -> dict:
        return {k: v for k, v in r.items() if not k.startswith("_")}

    def _distress_view(self) -> dict:
        """Caller holds self.lock."""
        recs = self.d_records
        done = [r for r in recs if r["mode"] == "bridge"]
        return {"enabled": bool(self.cfg["distress"]), "available": self.d_available,
                "clips": len(recs), "analysed": len(done),
                "skipped": sum(r["mode"].startswith("skipped") for r in recs),
                "rules_only": sum(r["mode"] == "rules_only" for r in recs),
                "pending": sum(r["mode"] == "queued" for r in recs),
                "latest": self.d_latest, "peak": self.d_peak, "voice_call": self.v_call,
                "recent": [self._public(r) for r in recs[-8:]]}

    # ------------------------------------------------------------------------------------------------ worker
    def _event(self, kind: str, text: str):
        with self.lock:
            self.events.append({"t": time.time(), "kind": kind, "text": text})
        log.info("bridge %s: %s", kind, text)

    def _set_status(self, s: str, why: str = ""):
        with self.lock:
            changed = s != self.status
            self.status = s
        if changed:
            self._event("status", f"{s}" + (f" ({why})" if why else ""))

    def _run(self):
        self._probe()
        while True:
            try:
                kind, payload = self.q.get(timeout=max(0.2, float(self.cfg["retry_after_s"])))
            except queue.Empty:
                if self.status == "down":
                    self._probe()
                continue
            if kind == "stop":
                return
            if kind == "finish":
                self._do_finish()
            elif kind == "turn":
                try:
                    self._process(payload)
                except Exception as e:  # noqa: BLE001  - the link must never kill the worker
                    log.exception("bridge worker")
                    self._fail(payload, f"internal: {e}")

    def _distress_run(self):
        while True:
            kind, rec = self.dq.get()
            if kind == "stop":
                return
            try:
                self._distress_process(rec)
            except Exception as e:  # noqa: BLE001  - never kill the worker
                log.exception("bridge distress worker")
                with self.lock:
                    rec["mode"], rec["error"] = "rules_only", f"internal: {e}"
                    rec.pop("_wav_b64", None)

    def _distress_process(self, rec: dict):
        if self.status == "down":
            with self.lock:
                rec["mode"], rec["error"] = "rules_only", "bridge down"
                rec.pop("_wav_b64", None)
            return
        # the probe may not have finished yet: wait briefly for the first status decision
        for _ in range(50):
            if self.status not in ("connecting", "stopped"):
                break
            time.sleep(0.1)
        attempts = int(self.cfg["retries"]) + 1
        last: BridgeError | None = None
        for i in range(attempts):
            try:
                resp = self.client.distress(self.session_id, rec["seq"], rec["_wav_b64"], rec["_transcript"])
                data = (resp.get("distress") or {}).get("data") or {}
                with self.lock:
                    rec["mode"], rec["error"] = "bridge", None
                    rec["status"] = (resp.get("distress") or {}).get("status")
                    rec["message"] = (resp.get("distress") or {}).get("message")
                    rec["level"], rec["points"] = data.get("level"), data.get("points")
                    rec["label"] = data.get("label")
                    rec["cues"] = data.get("cues") or []
                    rec["context"] = data.get("context_cues") or []
                    rec["caveats"] = data.get("caveats") or []
                    rec["acoustic"] = resp.get("acoustic")
                    rec["voice"] = resp.get("voice")
                    if isinstance(resp.get("voice_call"), dict) and resp["voice_call"].get("decision"):
                        self.v_call = resp["voice_call"]
                    rec["elapsed_s"] = resp.get("elapsed_s")
                    rec["latency_s"] = round(time.time() - rec["submitted_at"], 2)
                    rec.pop("_wav_b64", None)
                    self.d_available = True
                    if rec["seq"] >= (self.d_latest or {}).get("seq", 0):
                        self.d_latest = self._public(rec)
                    if (resp.get("peak") or {}).get("status") == "ok":
                        self.d_peak = resp["peak"]
                self.d_failures = 0
                return
            except BridgeError as e:
                last = e
                if e.status == 503 and e.error == "distress_unavailable":
                    with self.lock:
                        self.d_available = False
                    break
                if i < attempts - 1:
                    time.sleep(float(self.cfg["retry_backoff_s"]))
        with self.lock:
            rec["mode"] = "rules_only"
            rec["error"] = f"{last.kind}: {last.message}" if last else "unknown"
            rec.pop("_wav_b64", None)
        self.d_failures += 1

    def _probe(self):
        try:
            self.health = self.client.health()
            self._replay(upto_event=None)
            self.failures = 0
            self._set_status("up", "bridge reachable")
        except BridgeError as e:
            self.session_ready = False
            self._set_status("down", f"{e.kind}: {e.message}")

    def _replay(self, upto_event: int | None):
        """(Re)create the older session from the conversation so far. upto_event=None -> everything recorded."""
        with self.lock:
            hist = list(self.history if upto_event is None else self.history[:upto_event])
            n_caller = sum(1 for h in hist if h["speaker"] == "caller")
        resp = self.client.create_session(self.session_id, replay=hist if n_caller else None)
        self.session_ready = True
        if upto_event is None:
            with self.lock:
                self.replayed_upto = n_caller
                if n_caller and resp.get("assessment"):
                    self.latest, self.latest_seq = resp["assessment"], n_caller
                for r in self.records:
                    if r["mode"] in ("rules_only", "queued") and r.get("seq") and r["seq"] <= n_caller:
                        r["mode"] = "bridge_replayed"
                        r["error"] = None
            if n_caller:
                self._event("replay", f"older session rebuilt from {n_caller} caller turn(s)")

    def _process(self, rec: dict):
        if rec["mode"] != "queued":
            return
        if rec["seq"] <= self.replayed_upto:
            with self.lock:
                rec["mode"], rec["error"] = "bridge_replayed", None
                latest = self.latest
            self._notify(rec, latest, None if latest else "replayed without an assessment")
            return
        if self.status == "down":
            with self.lock:
                rec["mode"], rec["error"] = "rules_only", "bridge down; the agent used its own rules for this turn"
            self._notify(rec, None, rec["error"])
            return
        attempts = int(self.cfg["retries"]) + 1
        last: BridgeError | None = None
        rec["sent_at"] = time.time()
        for i in range(attempts):
            try:
                if not self.session_ready:
                    self._replay(upto_event=rec["hist_start"])
                resp = self.client.turn(self.session_id, rec["seq"], rec["text"], rec["agent_texts"], rec["asr_confidence"])
                with self.lock:
                    rec["mode"], rec["error"] = "bridge", None
                    rec["assessment"] = resp.get("assessment")
                    rec["bridge_elapsed_s"] = resp.get("bridge_elapsed_s")
                    rec["duplicate"] = bool(resp.get("duplicate"))
                    rec["done_at"] = time.time()
                    rec["latency_s"] = round(rec["done_at"] - rec["submitted_at"], 2)
                    if rec["seq"] >= self.latest_seq:
                        self.latest, self.latest_seq = resp.get("assessment"), rec["seq"]
                self.failures = 0
                self._set_status("up")
                self._notify(rec, resp.get("assessment"), None)
                return
            except BridgeError as e:
                last = e
                if e.kind == "conflict":                       # bridge restarted or lost the session: rebuild, then retry
                    self.session_ready = False
                    continue
                if e.status == 503 and e.error == "gpu_oom":    # bridge ran out of memory and dropped the session:
                    self.session_ready = False                  # let memory settle, rebuild it, retry this turn
                    self._event("oom", "bridge ran out of memory on this turn; rebuilding the session and retrying")
                    time.sleep(2.0)
                    continue
                if i < attempts - 1:
                    time.sleep(float(self.cfg["retry_backoff_s"]))
        self._fail(rec, f"{last.kind}: {last.message}" if last else "unknown")

    def _fail(self, rec: dict, why: str):
        with self.lock:
            rec["mode"], rec["error"] = "rules_only", why
            self.failures += 1
            n = self.failures
        self.session_ready = False
        self._set_status("down" if n >= int(self.cfg["max_failures"]) else "degraded", why)
        self._notify(rec, None, why)

    def _notify(self, rec: dict, assessment, error):
        if rec.get("seq") is None:
            return
        for cb in [self.on_result] + list(self.listeners):
            if cb is None:
                continue
            try:
                cb(rec["seq"], assessment, error)
            except Exception:  # noqa: BLE001  - a display/driver callback must never break the link
                log.exception("bridge on_result callback")

    def _do_finish(self):
        if self.status in ("down",) or not self.session_ready or not self.caller_count:
            return
        try:
            resp = self.client.finish(self.session_id)
            if resp.get("assessment"):
                with self.lock:
                    self.latest = resp["assessment"]
            self._event("finish", "older session finished")
        except BridgeError as e:
            self._event("finish", f"could not finish the older session: {e.kind}")


def build_bridge_link(cfg) -> BridgeLink | None:
    raw = cfg.get("bridge") if hasattr(cfg, "get") else None
    b = {**DEFAULTS, **(raw or {})}
    if not b["enabled"]:
        return None
    return BridgeLink(BridgeClient(b["url"], b["connect_timeout_s"], b["turn_timeout_s"]), b)
