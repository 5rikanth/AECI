"""aeci_bridge.py - local HTTP bridge to the OLDER AECI project (aeci_fixed_merged).

Run it in the OLDER project's Python environment (conda env `indicconformer`). It imports the older project
UNCHANGED (nothing in that folder is edited) and exposes one call at a time as an HTTP API on 127.0.0.1, so the
new conversational agent can send each finished caller turn to the older `IncidentSession` and read the
assessment back. Standard library only: no new package is needed in either environment.

    set AECI_OLD_DIR=D:\\aeci_distress_vram\\aeci_fixed_merged
    python aeci_bridge.py --warmup            (the GPU model loads once, at start-up)

Endpoints (JSON in, JSON out):
    GET  /health
    POST /session   {"session_id": str, "replay": [{"speaker": "agent"|"caller", "text": str}, ...] (optional)}
    POST /turn      {"session_id": str, "seq": int, "caller_text": str, "agent_texts": [str, ...],
                     "asr_confidence": float|null}
    POST /finish    {"session_id": str}
    POST /distress  {"session_id": str, "seq": int, "wav_b64": base64 of a mono PCM16 wav, "transcript": str|null}
                    voice distress cues for ONE caller utterance (older AcousticAgent + distress_agent, CPU only,
                    no language model, no GPU, no ASR). Own lock, so it never waits for a slow incident turn.
                    AECI v3: the response also carries "voice" (Pipeline 2 add-on: WavLM stress model + QnAce emotion
                    + the same PANNs/whisper/loudness measurements -> voice score and ESCALATE/MONITOR/NO_ACTION, CPU)
                    and "voice_call" (the most severe turn so far).
    GET  /session/<session_id>

Guarantees:
  * One lock serialises all model work (IncidentSession is not thread-safe and the GPU holds one model).
  * Turns are idempotent: a repeated `seq` returns the cached answer and never adds the turn twice
    (a client timeout does not cancel server work, so the client may safely retry).
  * `seq` must be contiguous (1, 2, 3, ...). A gap or an unknown session answers HTTP 409 so the client can
    re-create the session with `replay` (one refresh for the whole conversation).
  * The agent's spoken questions are recorded with IncidentSession.add_dispatcher_turn (source "agent");
    the bridge never invents a question.
  * Only the summary fields the agent needs are returned; the full result stays in the older project's own
    recordings/*_incident.json, written by IncidentSession exactly as the GUI does.
  * Nothing is dispatched or sent anywhere. Bound to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCHEMA_VERSION = 1
MAX_BODY = 12_000_000          # a 60 s utterance at 16 kHz PCM16 is ~1.9 MB (2.6 MB as base64)
MAX_WAV_BYTES = 8_000_000


# ------------------------------------------------------------------------------------------ summary of one result
# STABILITY_PATCH_NOV11 ------------------------------------------------------------------------------------------
# The RTX 3050 runs at ~96 % of its 6 GB during a turn (latency_report.json: peak 5905 of 6144 MiB), so:
#  * GPU cache is returned after every turn / replay / ASR call (fragmentation would otherwise build up),
#  * a CUDA out-of-memory error no longer kills anything: the call's older session is dropped and the agent rebuilds
#    it from the whole conversation (its replay), the bridge keeps serving,
#  * each turn logs GPU peak and free RAM, and everything printed goes to bridge\logs\ (crashes included),
#  * /distress (display-only) is skipped when the computer is nearly out of RAM.
LOW_RAM_MB = int(os.environ.get("AECI_LOW_RAM_MB", "700"))


def _is_oom(ex: BaseException) -> bool:
    name = type(ex).__name__
    return name in ("OutOfMemoryError", "MemoryError") or "out of memory" in str(ex).lower()


def _cleanup(gpu: bool = True):
    """Give memory back after a model call: Python garbage + the unused CUDA cache (milliseconds)."""
    import gc
    gc.collect()
    if not gpu:
        return
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _gpu_reset_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass


def _resources() -> dict:
    """GPU (this process: peak since the last reset, reserved) and computer RAM. Missing parts are left out."""
    out = {}
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            out.update(gpu_peak_mb=round(torch.cuda.max_memory_allocated() / 2**20),
                       gpu_reserved_mb=round(torch.cuda.memory_reserved() / 2**20),
                       gpu_free_mb=round(free / 2**20), gpu_total_mb=round(total / 2**20))
    except Exception:  # noqa: BLE001
        pass
    try:
        import psutil
        vm = psutil.virtual_memory()
        out.update(ram_free_mb=round(vm.available / 2**20), ram_total_mb=round(vm.total / 2**20),
                   process_mb=round(psutil.Process().memory_info().rss / 2**20))
    except Exception:  # noqa: BLE001
        pass
    return out


def _res_line(r: dict) -> str:
    parts = []
    if "gpu_peak_mb" in r:
        parts.append(f"GPU peak {r['gpu_peak_mb']} MB, free {r['gpu_free_mb']} of {r['gpu_total_mb']} MB")
    if "ram_free_mb" in r:
        parts.append(f"RAM free {r['ram_free_mb']} of {r['ram_total_mb']} MB")
    return "; ".join(parts) or "memory not measurable (no torch/psutil)"


class _Tee:
    """Write everything printed to the console AND to the log file."""
    def __init__(self, stream, logf):
        self.stream, self.logf = stream, logf

    def write(self, x):
        try:
            self.stream.write(x)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.logf.write(x)
            self.logf.flush()
        except Exception:  # noqa: BLE001
            pass
        return len(x)

    def flush(self):
        for f in (self.stream, self.logf):
            try:
                f.flush()
            except Exception:  # noqa: BLE001
                pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_log(folder: str | None = None) -> str | None:
    """bridge/logs/bridge_<time>.log gets every printed line and, via faulthandler, native crash tracebacks."""
    try:
        import faulthandler
        folder = folder or os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime("bridge_%Y%m%d_%H%M%S.log"))
        logf = open(path, "a", encoding="utf-8", buffering=1)
        sys.stdout = _Tee(sys.stdout, logf)
        sys.stderr = _Tee(sys.stderr, logf)
        faulthandler.enable(file=logf, all_threads=True)
        print(f"[bridge] log file: {path}", flush=True)
        return path
    except Exception as ex:  # noqa: BLE001
        print(f"[bridge] could not open a log file: {ex}", flush=True)
        return None
# ----------------------------------------------------------------------------------------------------------------


def _g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
    return default if d is None else d


def summarise(result: dict | None) -> dict:
    """Trim IncidentSession.result to what the conversational agent shows or uses. Never raises on missing keys."""
    if not isinstance(result, dict):
        return {}
    f = result.get("final") or {}
    rc = f.get("risk_confidence") if isinstance(f.get("risk_confidence"), dict) else {}
    nq = f.get("next_questions") if isinstance(f.get("next_questions"), dict) else {}
    ih = f.get("implicit_help") if isinstance(f.get("implicit_help"), dict) else {}
    ha = f.get("help_assessment") if isinstance(f.get("help_assessment"), dict) else {}
    fu = f.get("followup") if isinstance(f.get("followup"), dict) else {}
    dist = _g(f, "distress_evidence", "data", default={}) or {}
    flow = f.get("call_flow") if isinstance(f.get("call_flow"), dict) else {}
    adapter = f.get("adapter_agreement") if isinstance(f.get("adapter_agreement"), dict) else {}

    def q(x):
        return {"slot": x.get("slot"), "text": x.get("text"), "closed": x.get("closed"), "hinglish": x.get("hinglish"),
                "why": x.get("why"), "priority": x.get("priority")}

    return {
        "incident_id": f.get("incident_id") or result.get("call_id"),
        "turn_count": f.get("turn_count"),
        "emergency_type": f.get("emergency_type"),
        "severity": f.get("severity"),
        "incident_established": f.get("incident_established"),
        "location": f.get("location"),
        "people_involved": f.get("people_involved"),
        "injuries": f.get("injuries"),
        "recommended_services": f.get("recommended_services") or [],
        "service_details": [{"service": s.get("service"), "sources": s.get("sources")}
                            for s in (f.get("service_details") or []) if isinstance(s, dict)],
        "service_scores": f.get("service_scores"),
        "adapter_label": f.get("adapter_label"),
        "adapter_consistent": adapter.get("consistent"),
        "agent_agreement": f.get("agent_agreement"),
        "risk": {"name": rc.get("name"), "score": rc.get("score"), "band": rc.get("band"),
                 "evidence_coverage": rc.get("evidence_coverage"), "measurement_coverage": rc.get("measurement_coverage")},
        "implicit_help": {"status": ih.get("status"), "level": ih.get("level")},
        "help_assessment": {"classification": ha.get("classification"),
                            "dispatcher_review_warranted": ha.get("dispatcher_review_warranted")},
        "followup": {"level": fu.get("level"), "headline": fu.get("headline")},
        "distress": {"level": dist.get("level"), "label": dist.get("label")},
        "protocols": [{"protocol_id": p.get("protocol_id"), "title": p.get("title"), "priority": p.get("priority")}
                      for p in (f.get("protocol_matches") or [])[:3] if isinstance(p, dict)],
        "next_questions": {"status": nq.get("status"), "scenario": nq.get("scenario"), "mode": nq.get("mode"),
                           "next": [q(x) for x in (nq.get("next") or []) if isinstance(x, dict)],
                           "later_count": len(nq.get("later") or []), "known": nq.get("known") or [],
                           "notes": nq.get("notes") or []},
        "call_flow": [{"n": s.get("n"), "key": s.get("key"), "title": s.get("title"), "status": s.get("status")}
                      for s in (flow.get("stages") or []) if isinstance(s, dict)],
        "dispatcher_support": f.get("dispatcher_support") or [],
        "errors": result.get("errors") or [],
        "model_calls": result.get("model_calls"),
        "timings": {k: v for k, v in (result.get("timings") or {}).items() if k in ("total_s", "text_agents_s")},
        "saved_to": result.get("saved_to"),
        "agents": _agents(result),
    }


def _agents(result: dict) -> dict:
    """Per-agent / per-model outputs of the older pipeline for the dashboard's "Agents and models" panel.
    Defensive: every field may be missing (LLM off, stage skipped, older result layout)."""
    f = result.get("final") or {}
    S = result.get("stages") or {}

    def st(name):
        v = S.get(name) if isinstance(S.get(name), dict) else {}
        d = v.get("data") if isinstance(v.get("data"), dict) else {}
        return v.get("status"), v.get("message"), d

    es, em, e = st("extraction")
    ss, sm, sv = st("service")
    cs, cm, c = st("conversation")
    ps, pm, pr = st("protocol")
    llm = (c.get("llm") or {}) if isinstance(c.get("llm"), dict) else {}
    lld = llm.get("data") if isinstance(llm.get("data"), dict) else {}
    ih = f.get("implicit_help") if isinstance(f.get("implicit_help"), dict) else {}
    learned = ih.get("learned") if isinstance(ih.get("learned"), dict) else {}
    comp = _g(result, "risk", "composite", default={}) or {}
    ad = sv.get("adapter_agreement") if isinstance(sv.get("adapter_agreement"), dict) else {}
    nq = f.get("next_questions") if isinstance(f.get("next_questions"), dict) else {}
    agree = f.get("agent_agreement_detail") if isinstance(f.get("agent_agreement_detail"), dict) else {}
    haz = e.get("hazard_status") if isinstance(e.get("hazard_status"), dict) else {}

    def flag(k):
        v = lld.get(k) if isinstance(lld.get(k), dict) else {}
        return {"flagged": v.get("flagged"), "supported": v.get("supported"), "quotes": (v.get("quotes") or [])[:2]}

    return {
        "extraction": {"status": es, "message": em, "emergency_type": e.get("emergency_type"), "severity": e.get("severity"),
                       "location": e.get("location"), "people_involved": e.get("people_involved"),
                       "injuries": e.get("injuries"), "symptoms": e.get("symptoms"), "occupant_count": e.get("occupant_count"),
                       "incident_established": e.get("incident_established"), "caller_role": e.get("caller_role"),
                       "fire_status": haz.get("fire_status"),
                       "affected_people": [{"role": p.get("role"), "description": p.get("description"),
                                            "conditions": p.get("conditions")}
                                           for p in (e.get("affected_people") or [])[:4] if isinstance(p, dict)],
                       "unverified_claims": len(e.get("unverified_claims") or [])},
        "service": {"status": ss, "message": sm, "adapter_used": sv.get("adapter_used"), "label": ad.get("label"),
                    "label_score": ad.get("label_score"), "consistent": ad.get("consistent"),
                    "scores": sv.get("service_scores"), "reasoning": sv.get("reasoning"),
                    "severity_adjustment": sv.get("severity_adjustment"),
                    "recommended_services": sv.get("recommended_services") or f.get("recommended_services")},
        "severity": {"final": f.get("severity"), "source": f.get("severity_source"), "text_only": f.get("severity_text_only"),
                     "rule_based": f.get("severity_rule_based"), "trained_model": f.get("severity_trained_model")},
        "conversation": {"status": cs, "message": cm, "llm_status": llm.get("status"),
                         "implicit_help_seeking": flag("implicit_help_seeking"), "contradiction": flag("contradiction"),
                         "context_change": flag("context_change"), "implicit_reason": lld.get("implicit_reason"),
                         "cues": [x.get("cue") for x in (f.get("conversation_cues") or []) if isinstance(x, dict)],
                         "implicit_cues": [x.get("cue") for x in (f.get("implicit_cues") or []) if isinstance(x, dict)]},
        "implicit_help": {"status": ih.get("status"), "score": ih.get("implicit_help_score"), "level": ih.get("level"),
                          "signals": ih.get("signals") or [], "direct_cues": ih.get("direct_cues") or [],
                          "classifier": {"model": learned.get("model"), "label": learned.get("label"),
                                         "probs": learned.get("probs")},
                          "stage2": (ih.get("stage2") or {}).get("status") if isinstance(ih.get("stage2"), dict) else None},
        "protocols": {"status": ps, "matches": [{"id": m.get("protocol_id"), "title": m.get("title"),
                                                 "priority": m.get("priority"), "strength": m.get("match_strength")}
                                                for m in (pr.get("matches") or [])[:3] if isinstance(m, dict)]},
        "evidence_strength": {"name": comp.get("name"), "score": comp.get("score"), "band": comp.get("band"),
                              "coverage": comp.get("evidence_coverage"),
                              "rows": [{"component": r.get("label") or r.get("component"), "outcome": r.get("outcome"),
                                        "score": r.get("score"), "contribution": r.get("contribution")}
                                       for r in (comp.get("rows") or []) if isinstance(r, dict)]},
        "agreement": {"overall": agree.get("overall"), "problems": agree.get("problems") or [],
                      "summary": f.get("agent_disagreement_summary")},
        "questions": {"scenario": nq.get("scenario"), "mode": nq.get("mode"),
                      "planner": [x.get("text") for x in (nq.get("next") or []) if isinstance(x, dict) and x.get("slot") != "generated"],
                      "generator": [x.get("text") for x in (nq.get("next") or []) if isinstance(x, dict) and x.get("slot") == "generated"]},
        "ser": {"status": _g(f, "ser_evidence", "status"), "message": _g(f, "ser_evidence", "message")},
    }


# ---------------------------------------------------------------------------------------------------- core logic
class BridgeError(Exception):
    def __init__(self, code: int, kind: str, message: str):
        super().__init__(message)
        self.code, self.kind, self.message = code, kind, message


def _acoustic_brief(ac) -> dict:
    """The few acoustic measurements worth showing next to the distress cues (the full dict is large)."""
    def d(k):
        st = (ac or {}).get(k) or {}
        return st.get("data") if st.get("status") == "ok" and isinstance(st.get("data"), dict) else {}
    ev, vol, sil, chg = d("events"), d("volume"), d("silence"), d("speech_change")
    return {"status": (ac or {}).get("status"), "errors": [str(e)[:200] for e in list((ac or {}).get("_errors") or [])[:4]],
            "elapsed_s": (ac or {}).get("elapsed_s"),
            "active_speech_dbfs": vol.get("active_speech_dbfs"), "max_jump_db": chg.get("max_jump_db"),
            "speech_duration_s": sil.get("speech_duration_s"), "possible_whisper": (ac or {}).get("possible_whisper_combined"),
            "detected_events": [{"label": e.get("label"), "category": e.get("category"), "score": e.get("score")}
                                for e in (ev.get("detected_events") or [])][:6]}


class _Entry:
    def __init__(self, session):
        self.session = session
        self.last_seq = 0
        self.cache: dict[int, dict] = {}
        self.finished = False
        self.created = time.time()
        self.last_summary: dict = {}


class BridgeCore:
    """Everything except HTTP, so it can be tested directly. `session_factory()` returns a fresh IncidentSession."""

    def __init__(self, session_factory, pipeline_status=None, max_sessions: int = 20, distress_provider=None,
                 voice_status=None):
        self.session_factory = session_factory
        self.oom_recovered = 0                         # CUDA out-of-memory errors survived (session rebuilt by replay)
        self.distress_provider = distress_provider   # callable(wav_path, transcript) -> (assess_result, acoustic_dict)
        self.acoustic_lock = threading.Lock()        # PANNs/VAD are not thread-safe; separate from the model lock
        self.distress_state: dict[str, dict] = {}    # sid -> {"per_turn": [...], "cache": {seq: resp}}
        self.distress_done = 0
        self.voice_status = voice_status or (lambda: None)
        self.pipeline_status = pipeline_status or (lambda: {})
        self.max_sessions = max_sessions
        self.sessions: dict[str, _Entry] = {}
        self.lock = threading.RLock()          # serialises ALL model work
        self.state_lock = threading.Lock()     # protects the dict itself (so /health never waits for a model)
        self.busy = False
        self.started = time.time()
        self.turns_done = 0

    # ---- helpers
    def _entry(self, sid: str) -> _Entry:
        with self.state_lock:
            e = self.sessions.get(sid)
        if e is None:
            raise BridgeError(409, "unknown_session", f"session {sid!r} is not known; create it (with replay) first")
        return e

    def _evict(self):
        with self.state_lock:
            if len(self.sessions) < self.max_sessions:
                return
            done = sorted((e.created, k) for k, e in self.sessions.items() if e.finished)
            for _, k in done[: max(1, len(self.sessions) - self.max_sessions + 1)]:
                self.sessions.pop(k, None)

    # ---- API
    @staticmethod
    def memory() -> dict | None:
        try:
            import psutil
        except ImportError:
            return None
        vm = psutil.virtual_memory()
        return {"process_mb": round(psutil.Process().memory_info().rss / 2**20),
                "system_available_mb": round(vm.available / 2**20), "system_total_mb": round(vm.total / 2**20)}

    def health(self) -> dict:
        with self.state_lock:
            n = len(self.sessions)
        return {"ok": True, "schema": SCHEMA_VERSION, "sessions": n, "busy": self.busy,
                "turns_done": self.turns_done, "distress": self.distress_provider is not None, "memory": self.memory(),
                "resources": _resources(), "oom_recovered": self.oom_recovered,
                "distress_done": self.distress_done, "voice": self.voice_status(),
                "uptime_s": round(time.time() - self.started, 1),
                "pipeline": self.pipeline_status()}

    def create_session(self, sid: str, replay=None) -> dict:
        if not sid or not isinstance(sid, str):
            raise BridgeError(400, "bad_request", "session_id is required")
        self._evict()
        with self.lock:
            session = self.session_factory()
            e = _Entry(session)
            with self.state_lock:
                self.sessions[sid] = e           # a repeated create replaces the old (replay after a bridge restart)
            summary = {}
            if replay:
                lines = []
                n_caller = 0
                for t in replay:
                    sp, tx = (t.get("speaker") or "").lower(), (t.get("text") or "").strip()
                    if not tx:
                        continue
                    if sp in ("agent", "dispatcher"):
                        lines.append("D: " + tx.replace("\n", " "))
                    elif sp == "caller":
                        lines.append("C: " + tx.replace("\n", " "))
                        n_caller += 1
                if n_caller:
                    self.busy = True
                    _gpu_reset_peak()
                    try:
                        session.add_typed_dialogue("\n".join(lines))
                    except Exception as ex:  # noqa: BLE001
                        if _is_oom(ex):
                            with self.state_lock:
                                self.sessions.pop(sid, None)
                            self.oom_recovered += 1
                            _cleanup()
                            print(f"[bridge] OUT OF MEMORY while rebuilding {sid} ({_res_line(_resources())}); "
                                  f"the agent will retry", flush=True)
                            raise BridgeError(503, "gpu_oom", "out of memory while rebuilding the session; retry") from ex
                        raise
                    finally:
                        self.busy = False
                        _cleanup()
                    e.last_seq = n_caller
                    summary = summarise(session.result)
                    e.last_summary = summary
            return {"ok": True, "session_id": sid, "replayed_caller_turns": e.last_seq, "assessment": summary}

    def add_turn(self, sid: str, seq: int, caller_text: str, agent_texts=None, asr_confidence=None) -> dict:
        if not isinstance(seq, int) or seq < 1:
            raise BridgeError(400, "bad_request", "seq must be an integer >= 1")
        caller_text = (caller_text or "").strip()
        if not caller_text:
            raise BridgeError(400, "bad_request", "caller_text is empty")
        with self.state_lock:
            known = sid in self.sessions
        if not known:
            if seq != 1:
                raise BridgeError(409, "unknown_session", f"session {sid!r} unknown and seq={seq}; replay needed")
            self.create_session(sid)
        e = self._entry(sid)
        with self.lock:
            if seq in e.cache:                                   # retry of an answered turn: never process twice
                return dict(e.cache[seq], duplicate=True)
            if e.finished:
                raise BridgeError(409, "finished", "this session is finished")
            if seq != e.last_seq + 1:
                raise BridgeError(409, "bad_seq", f"expected seq {e.last_seq + 1}, got {seq}")
            t0 = time.time()
            self.busy = True
            _gpu_reset_peak()
            try:
                for a in agent_texts or []:
                    if isinstance(a, str) and a.strip():
                        e.session.add_dispatcher_turn(a.strip(), source="agent")
                out = e.session.add_caller_text(caller_text, label="conversational_agent")
            except Exception as ex:  # noqa: BLE001
                if _is_oom(ex):
                    # the older session may hold a half-processed turn: drop it; the agent's next call gets 409
                    # unknown_session and rebuilds it from the whole conversation (replay). The bridge stays up.
                    with self.state_lock:
                        self.sessions.pop(sid, None)
                    self.oom_recovered += 1
                    _cleanup()
                    print(f"[bridge] OUT OF MEMORY on turn {seq} of {sid}; session dropped for a rebuild "
                          f"({_res_line(_resources())})", flush=True)
                    raise BridgeError(503, "gpu_oom", "GPU/RAM out of memory on this turn; the session will be "
                                                      "rebuilt from the conversation") from ex
                traceback.print_exc()
                raise BridgeError(500, "pipeline_error", f"{type(ex).__name__}: {ex}") from ex
            finally:
                self.busy = False
                res = _resources()
                _cleanup()
                print(f"[bridge] turn {seq}: {time.time() - t0:.1f}s; {_res_line(res)}", flush=True)
                if res.get("ram_free_mb") is not None and res["ram_free_mb"] < LOW_RAM_MB:
                    print(f"[bridge] WARNING: only {res['ram_free_mb']} MB RAM free - close other programs",
                          flush=True)
            if not isinstance(out, dict) or out.get("status") != "ok":
                raise BridgeError(422, "turn_rejected", json.dumps(out, default=str)[:300])
            e.last_seq = seq
            self.turns_done += 1
            summary = summarise(e.session.result)
            e.last_summary = summary
            resp = {"ok": True, "session_id": sid, "seq": seq, "duplicate": False,
                    "bridge_elapsed_s": round(time.time() - t0, 2), "asr_confidence_received": asr_confidence,
                    "assessment": summary}
            e.cache[seq] = resp
            return resp

    # ---- voice distress (older acoustic_agent + distress_agent, unchanged)
    def distress(self, sid: str, seq: int, wav_b64: str, transcript=None) -> dict:
        if self.distress_provider is None:
            raise BridgeError(503, "distress_unavailable", "this bridge was started without the distress provider")
        if not sid or not isinstance(sid, str):
            raise BridgeError(400, "bad_request", "session_id is required")
        if not isinstance(seq, int) or seq < 1:
            raise BridgeError(400, "bad_request", "seq must be an integer >= 1")
        with self.state_lock:
            st = self.distress_state.setdefault(sid, {"per_turn": {}, "cache": {}})
            if seq in st["cache"]:
                return dict(st["cache"][seq], duplicate=True)
        try:
            raw = base64.b64decode(wav_b64 or "", validate=True)
        except (binascii.Error, ValueError) as ex:
            raise BridgeError(400, "bad_request", f"wav_b64 is not valid base64: {ex}") from ex
        if len(raw) < 100 or len(raw) > MAX_WAV_BYTES:
            raise BridgeError(400, "bad_request", f"wav size {len(raw)} bytes is outside 100..{MAX_WAV_BYTES}")
        if raw[:4] != b"RIFF":
            raise BridgeError(400, "bad_request", "not a RIFF/wav file")
        ram = _resources().get("ram_free_mb")
        if ram is not None and ram < LOW_RAM_MB:
            # display-only evidence: never risk the machine (and the models) for it
            print(f"[bridge] distress skipped: only {ram} MB RAM free", flush=True)
            raise BridgeError(503, "low_memory", f"distress skipped: only {ram} MB RAM free")
        t0 = time.time()
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="aeci_dist_")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            with self.acoustic_lock:
                try:
                    out = self.distress_provider(path, (transcript or "").strip() or None)
                    res, ac = out[0], out[1]
                    voice = out[2] if len(out) > 2 else None
                except Exception as ex:  # noqa: BLE001
                    traceback.print_exc()
                    raise BridgeError(500, "distress_error", f"{type(ex).__name__}: {ex}") from ex
                finally:
                    _cleanup(gpu=False)
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
        entry = {"seq": seq, "status": (res or {}).get("status"), "message": (res or {}).get("message"),
                 "data": (res or {}).get("data")}
        with self.state_lock:
            st["per_turn"][seq] = {"turn": seq, "distress": res}
            ordered = [st["per_turn"][k] for k in sorted(st["per_turn"])]
            if voice is not None:
                st.setdefault("voice", {})[seq] = dict(voice, seq=seq)
            voices = [st.get("voice", {})[k] for k in sorted(st.get("voice", {}))]
            self.distress_done += 1
        peak = self._aggregate(ordered)
        resp = {"ok": True, "session_id": sid, "seq": seq, "duplicate": False, "elapsed_s": round(time.time() - t0, 2),
                "distress": entry, "peak": peak, "acoustic": _acoustic_brief(ac)}
        if voice is not None:
            resp["voice"] = dict(voice, seq=seq)
            resp["voice_call"] = _voice_call(voices)
        with self.state_lock:
            st["cache"][seq] = resp
        return resp

    @staticmethod
    def _aggregate(per_turn):
        try:
            import distress_agent                   # the older module (on sys.path once the older project is added)
            return distress_agent.aggregate(per_turn)
        except Exception as ex:  # noqa: BLE001
            return {"status": "unavailable", "message": f"aggregate failed: {ex}", "data": None}

    def finish(self, sid: str) -> dict:
        e = self._entry(sid)
        with self.lock:
            if not e.finished:
                e.session.finish()
                e.finished = True
            return {"ok": True, "session_id": sid, "turns": e.last_seq, "assessment": e.last_summary}

    def get(self, sid: str) -> dict:
        e = self._entry(sid)
        return {"ok": True, "session_id": sid, "last_seq": e.last_seq, "finished": e.finished,
                "assessment": e.last_summary}


# ------------------------------------------------------------------------------------------------------- HTTP
def make_handler(core: BridgeCore):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet; the bridge prints its own one-line turn log
            pass

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise BridgeError(413, "too_large", "request body too large")
            raw = self.rfile.read(n) if n else b"{}"
            try:
                d = json.loads(raw.decode("utf-8"))
            except Exception as ex:  # noqa: BLE001
                raise BridgeError(400, "bad_json", str(ex)) from ex
            if not isinstance(d, dict):
                raise BridgeError(400, "bad_json", "body must be a JSON object")
            return d

        def _run(self, fn):
            try:
                try:
                    code, obj = 200, fn()
                except BridgeError as e:
                    code, obj = e.code, {"ok": False, "error": e.kind, "message": e.message}
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    code, obj = 500, {"ok": False, "error": "internal", "message": f"{type(e).__name__}: {e}"}
                self._send(code, obj)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                # the dashboard went away (stopped, restarted or closed) before the answer was ready: nothing to send to.
                # The work itself is done and cached, so a replay after the dashboard comes back gets it instantly.
                print(f"[bridge] client disconnected before the answer to {self.path} was sent (dashboard stopped?)",
                      flush=True)

        def do_GET(self):  # noqa: N802
            p = self.path.split("?")[0].rstrip("/")
            if p == "/health":
                return self._run(core.health)
            if p.startswith("/session/"):
                return self._run(lambda: core.get(p[len("/session/"):]))
            self._send(404, {"ok": False, "error": "not_found", "message": self.path})

        def do_POST(self):  # noqa: N802
            p = self.path.split("?")[0].rstrip("/")

            def go():
                d = self._body()
                if p == "/session":
                    return core.create_session(d.get("session_id"), d.get("replay"))
                if p == "/turn":
                    t0 = time.time()
                    r = core.add_turn(d.get("session_id"), d.get("seq"), d.get("caller_text"),
                                      d.get("agent_texts"), d.get("asr_confidence"))
                    a = r.get("assessment") or {}
                    print(f"[bridge] {d.get('session_id')} turn {d.get('seq')}: {a.get('emergency_type')}/{a.get('severity')} "
                          f"services={a.get('recommended_services')} IES={_g(a, 'risk', 'score')} {time.time() - t0:.1f}s", flush=True)
                    return r
                if p == "/distress":
                    t0 = time.time()
                    r = core.distress(d.get("session_id"), d.get("seq"), d.get("wav_b64"), d.get("transcript"))
                    lv = ((r.get("distress") or {}).get("data") or {}).get("level")
                    print(f"[bridge] {d.get('session_id')} distress {d.get('seq')}: {lv} {time.time() - t0:.1f}s", flush=True)
                    return r
                if p == "/finish":
                    return core.finish(d.get("session_id"))
                raise BridgeError(404, "not_found", self.path)

            self._run(go)

    return Handler


class BridgeServer:
    def __init__(self, core: BridgeCore, host="127.0.0.1", port=8765):
        self.core = core
        self.httpd = ThreadingHTTPServer((host, port), make_handler(core))
        self.httpd.daemon_threads = True
        self.thread = None

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    def start_background(self):
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def serve_forever(self):
        self.httpd.serve_forever()

    def shutdown(self):
        self.httpd.shutdown()
        self.httpd.server_close()


# ------------------------------------------------------------------------------ building the older pipeline
def add_old_project_to_path(old_dir: str) -> str:
    old_dir = os.path.abspath(old_dir)
    if not os.path.exists(os.path.join(old_dir, "aeci_pipeline.py")) or not os.path.exists(os.path.join(old_dir, "incident_session.py")):
        raise SystemExit(f"AECI_OLD_DIR / --old-dir does not look like aeci_fixed_merged (no aeci_pipeline.py): {old_dir}")
    if old_dir not in sys.path:
        sys.path.insert(0, old_dir)
    return old_dir


def _voice_call(voices):
    try:
        from voice_addon.scorer import call_level
        return call_level(voices)
    except Exception as ex:  # noqa: BLE001
        return {"status": "error", "message": f"{type(ex).__name__}: {ex}"}


def make_distress_provider(old_dir: str, agent=None, voice=None):
    """Distress for one clip with the older code UNCHANGED: AcousticAgent.analyze -> prosody -> distress_agent.assess.
    CPU only (VAD + PANNs); loads lazily on the first clip so the bridge starts without it.
    `voice` (AECI v3): a VoiceScorer; it reuses the same acoustic result and adds the stress + emotion models."""
    add_old_project_to_path(old_dir)
    holder: dict = {"agent": agent} if agent is not None else {}     # `agent` lets tests inject a PANNs stand-in

    def provider(wav_path, transcript):
        import distress_agent
        if "agent" not in holder:
            from acoustic_agent import AcousticAgent
            holder["agent"] = AcousticAgent(device="cpu", verbose=False)
        ac = holder["agent"].analyze(wav_path)
        pr = distress_agent.measure_prosody(wav_path, ac)
        res = distress_agent.assess(ac, transcript, pr)
        if voice is None:
            return res, ac
        return res, ac, voice.score(wav_path, ac)

    return provider


def _free_load_memory():
    """Give back what loading left behind (temporary CPU copies of weights, unused GPU cache) and report memory."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    m = BridgeCore.memory()
    if m:
        print(f"[bridge] memory: this process {m['process_mb']} MB, computer free {m['system_available_mb']} of "
              f"{m['system_total_mb']} MB", flush=True)


def build_core(old_dir: str, llm: bool = True, lora: bool = True, warmup: bool = False, no_qgen: bool = False,
               max_sessions: int = 20, distress: bool = True, voice: bool = True) -> BridgeCore:
    add_old_project_to_path(old_dir)
    from aeci_pipeline import AECIPipeline                       # the older project, unchanged
    from incident_session import IncidentSession

    if no_qgen:
        # bridge-local switch: the older file is not edited, only this process skips the model-written question step
        import question_generator
        question_generator.augment = lambda plan, *a, **k: plan
    pipe = AECIPipeline(enable_asr=False, enable_llm=llm, enable_acoustic=False, use_lora=lora, verbose=True)
    if warmup and llm:
        print("[bridge] loading the language model (once) ...", flush=True)
        t0 = time.time()
        pipe.load_llm()
        print(f"[bridge] model load finished in {time.time() - t0:.1f}s: {json.dumps(pipe.load_status, default=str)[:300]}", flush=True)
        _free_load_memory()
    scorer = None
    if distress and voice:
        from voice_addon.scorer import VoiceScorer               # Pipeline 2 add-on (CPU)
        scorer = VoiceScorer()
        if warmup:
            print("[bridge] loading the voice add-on (stress + emotion models, CPU) ...", flush=True)
            scorer.load()
    return BridgeCore(lambda: IncidentSession(pipe), pipeline_status=lambda: {
        k: (v.get("status") if isinstance(v, dict) else v) for k, v in pipe.load_status.items()}, max_sessions=max_sessions,
        distress_provider=make_distress_provider(old_dir, voice=scorer) if distress else None,
        voice_status=(scorer.status if scorer is not None else None))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Local HTTP bridge to the older AECI project")
    ap.add_argument("--old-dir", default=os.environ.get("AECI_OLD_DIR"), help="folder of aeci_fixed_merged (or env AECI_OLD_DIR)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("AECI_BRIDGE_PORT", "8765")))
    ap.add_argument("--warmup", action="store_true", help="load the language model at start-up instead of on the first turn")
    ap.add_argument("--no-llm", action="store_true", help="rules only (no language model); for wiring tests")
    ap.add_argument("--no-lora", action="store_true", help="do not attach the service LoRA")
    ap.add_argument("--no-distress", action="store_true", help="do not offer the /distress endpoint")
    ap.add_argument("--no-voice", action="store_true", help="AECI v3: run /distress without the voice add-on")
    ap.add_argument("--no-log", action="store_true", help="do not write bridge\\logs\\bridge_<time>.log")
    ap.add_argument("--no-qgen", action="store_true", help="skip the model-written question step (one LLM pass less per turn)")
    a = ap.parse_args(argv)
    if not a.no_log:
        start_log()
    if not a.old_dir:
        raise SystemExit("set AECI_OLD_DIR or pass --old-dir (the folder that holds aeci_pipeline.py)")
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("the bridge only binds to the local machine")
    core = build_core(a.old_dir, llm=not a.no_llm, lora=not a.no_lora, warmup=a.warmup, no_qgen=a.no_qgen, distress=not a.no_distress,
                      voice=not a.no_voice)
    srv = BridgeServer(core, a.host, a.port)
    print(f"[bridge] listening on http://{a.host}:{srv.port}  (older project: {a.old_dir})", flush=True)
    print(f"[bridge] after loading: {_res_line(_resources())}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[bridge] stopped", flush=True)


if __name__ == "__main__":
    main()
