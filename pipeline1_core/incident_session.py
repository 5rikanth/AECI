"""
incident_session.py

ONE emergency call as a conversation: caller turn -> (dispatcher question) -> caller turn -> ...
The dispatcher is always in control: this module never speaks, sends or simulates a dispatcher turn. A dispatcher
turn exists only when the dispatcher marks a question as asked (add_dispatcher_turn).

What happens when a caller turn arrives (audio or text):
  * ASR + acoustic run on THAT clip only (AECIPipeline.analyse_clip). Earlier audio is never re-analysed.
  * The conversation (dispatcher + caller turns, speaker-labelled) is re-evaluated: contextual implicit-help
    detection and the Suggested Dispatcher Follow-up are recomputed from the full turn list.
  * The incident assessment is refreshed: extraction runs over the whole conversation, and facts from earlier
    turns are CARRIED OVER (flagged) instead of silently replaced; services are recomputed from the extractor's
    evidence plus the adapter, so they change only when the evidence changes.
  * CRCS / fusion are the unchanged functions (risk_scoring.compute, fusion_agent.fuse) fed with merged evidence:
    each turn's audio is analysed once and each turn's evidence is counted once (events are a union of distinct
    events; ASR token confidence is token-weighted over all caller turns). The ConversationAgent's own
    deterministic/quote-verified implicit cues are one CRCS evidence channel. The separate contextual
    implicit_help_agent score and SER evidence are attached for dispatcher review but are NOT inputs to CRCS,
    severity or service recommendation.

Nothing here claims a caller is safe: absence of signals is never reported as safety.
Nothing here imports Streamlit, so the whole flow is testable headlessly.
"""
import copy
import hashlib
import json
import os
import time
import uuid
from datetime import datetime

import aeci_config as C
import distress_agent
import incident_facts as IF
import risk_scoring
from aeci_pipeline import PLACEHOLDER_EXTRACTION, classify_asr_stage, collect_errors
from aeci_status import error, ok, run_stage, skipped, unavailable
from emergency_processor import summarise_people
from followup_support import build_followup
import call_flow
import question_planner
import self_state_agent
import question_generator
from fusion_agent import fuse
from implicit_help_agent import ConversationBuffer, analyze_safe

SEV_ORDER = {"unknown": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


# ----------------------------------------------------------------------------- text views of the conversation
def _has_both(turns):
    return {t["speaker"] for t in turns} >= {"dispatcher", "caller"}


def caller_text(turns):
    return " ".join(t["text"] for t in turns if t["speaker"] == "caller").strip()


def dialogue_text(turns):
    """'D:' / 'C:' lines (what conversation_agent.parse_turns understands) once both roles exist, else caller text."""
    if not _has_both(turns):
        return caller_text(turns)
    return "\n".join(("D: " if t["speaker"] == "dispatcher" else "C: ") + t["text"] for t in turns)


def extraction_text(turns):
    """What the extractor reads. A one-turn incident is exactly the caller's words (same input as before)."""
    if not _has_both(turns):
        return caller_text(turns)
    return "\n".join(("Dispatcher: " if t["speaker"] == "dispatcher" else "Caller: ") + t["text"] for t in turns)


# ----------------------------------------------------------------------------- evidence merging (pure)
def merge_asr(stages):
    """One ASR stage for CRCS from all caller clips: text joined, token confidence TOKEN-WEIGHTED (each token once)."""
    stages = [s for s in stages if isinstance(s, dict)]
    oks = [s for s in stages if s.get("status") == "ok" and s.get("data")]
    if not oks:
        return stages[-1] if stages else None
    if len(oks) == 1:
        return oks[0]
    tcs = [s["data"].get("token_confidence") for s in oks]
    tc = {"status": "unavailable", "message": "token confidence not available for every caller turn"}
    if all(isinstance(t, dict) and t.get("status") == "ok" and t.get("data") for t in tcs):
        n = sum(t["data"]["n_tokens"] for t in tcs)
        if n > 0:
            w = lambda key: sum(t["data"][key] * t["data"]["n_tokens"] for t in tcs) / n  # noqa: E731
            tc = {"status": "ok", "data": {"n_tokens": n, "mean_prob": round(w("mean_prob"), 4),
                                           "min_prob": min(t["data"]["min_prob"] for t in tcs),
                                           "low_conf_fraction": round(w("low_conf_fraction"), 4),
                                           "low_threshold": tcs[-1]["data"].get("low_threshold")}}
    data = dict(oks[-1]["data"])
    data.update({"text": " ".join((s["data"].get("text") or "").strip() for s in oks).strip(),
                 "token_confidence": tc, "n_clips": len(oks)})
    return dict(oks[-1], data=data)


def merge_acoustic(items):
    """items: [(turn_no, acoustic_dict)]. Silence / level / speech-change describe the CURRENT behaviour of the
    caller, so the latest clip's are used; background events are a union of distinct events from all clips
    (each clip analysed once, so nothing is counted twice). One clip -> returned unchanged."""
    items = [(n, a) for n, a in items if isinstance(a, dict)]
    if not items:
        return None
    if len(items) == 1:
        return items[0][1]
    merged = dict(items[-1][1])
    groups, detected, base, last_ev = [], [], None, None
    for n, a in items:
        ev = a.get("events")
        if isinstance(ev, dict) and ev.get("status") == "ok" and ev.get("data"):
            d, last_ev = ev["data"], ev
            base = base or d
            for g in d.get("event_groups", []):
                groups.append(dict(g, turn=n, group=f'T{n}: {g.get("group")}'))
            for e in d.get("detected_events", []):
                detected.append(dict(e, turn=n))
    if base is not None:
        data = dict(base)
        data.update({"event_groups": groups, "detected_events": detected,
                     "merged_from_turns": [n for n, _ in items]})
        merged["events"] = dict(last_ev, data=data)
    return merged


def _k(s):
    return (s or "").strip().lower()


def _grounded_merge(prev, new, turns):
    """Identity-aware merge: people are keyed by role/slot (not description strings), every claim is re-verified
    against CALLER turns (incident_facts), vehicles are separate from people. Returns (merged, notes)."""
    base = copy.deepcopy(new)
    if prev:
        if base.get("emergency_type") in (None, "unknown", "other") and prev.get("emergency_type") not in (None, "unknown"):
            base["emergency_type"] = prev["emergency_type"]
        if SEV_ORDER.get(prev.get("severity"), 0) > SEV_ORDER.get(base.get("severity"), 0):
            base["severity"] = prev["severity"]
        for key in ("additional_information",):
            if not base.get(key) and prev.get(key):
                base[key] = prev[key]
    prev_ids = {c.get("description") for c in (prev or {}).get("affected_people") or []}
    out = IF.reconcile_incident(base, turns, prev=prev)
    notes = list(out.get("_merge_notes") or [])
    if prev and not out.get("affected_people") and prev.get("affected_people"):
        notes.append("no grounded people in latest turns; earlier assessment people were re-verified and dropped")
    for p in out.get("affected_people") or []:
        for c in p.get("conditions") or []:
            if c.get("carried_from_earlier_turn"):
                notes.append(f'condition kept from earlier turn: {p["description"]}: {c["condition"]}')
    del prev_ids
    if notes:
        out["_merge_notes"] = notes
    return out, notes


def merge_extractions(prev, new, turns=None):
    """Refresh the incident assessment WITHOUT losing earlier supported facts. Anything carried over from an earlier
    turn is flagged (carried_from_earlier_turn) and listed in _merge_notes. Returns (merged, notes).
    With `turns` the merge is transcript-grounded and identity-aware (incident_facts); without, the legacy
    description-keyed merge is used (kept for callers that have no transcript)."""
    if turns:
        return _grounded_merge(prev, new, turns)
    if not prev:
        return dict(new), []
    out, notes = copy.deepcopy(new), []
    if out.get("emergency_type") in (None, "unknown", "other") and prev.get("emergency_type") not in (None, "unknown"):
        out["emergency_type"] = prev["emergency_type"]
        notes.append(f'emergency type kept from earlier turn: {prev["emergency_type"]}')
    if SEV_ORDER.get(prev.get("severity"), 0) > SEV_ORDER.get(out.get("severity"), 0):
        out["severity"] = prev["severity"]
        notes.append(f'severity not lowered: kept {prev["severity"]} from earlier turn')
    for key in ("location", "additional_information", "injuries", "people_involved"):
        if not out.get(key) and prev.get(key):
            out[key] = prev[key]
            notes.append(f"{key} kept from earlier turn")

    if "affected_people" in out or "affected_people" in prev:
        people = out.setdefault("affected_people", [])
        by_key = {_k(p["description"]): p for p in people}
        carried = []
        for pp in copy.deepcopy(prev.get("affected_people") or []):
            tgt = by_key.get(_k(pp["description"]))
            if tgt is None:
                pp["carried_from_earlier_turn"] = True
                people.append(pp)
                carried.append(pp)
                notes.append(f'person kept from earlier turn: {pp["description"]}')
                continue
            have = {_k(c["condition"]) for c in tgt["conditions"]}
            for c in pp["conditions"]:
                if _k(c["condition"]) not in have:
                    tgt["conditions"].append(dict(c, carried_from_earlier_turn=True))
                    notes.append(f'condition kept from earlier turn: {pp["description"]}: {c["condition"]}')
            if pp.get("possibly_trapped") and not tgt.get("possibly_trapped"):
                tgt["possibly_trapped"] = dict(pp["possibly_trapped"], carried_from_earlier_turn=True)
                notes.append(f'possible entrapment kept from earlier turn: {pp["description"]}')
        if people:
            pi, inj, trap = summarise_people(people)
            out["people_involved"], out["injuries"] = pi, inj
            if trap and trap not in (out.get("additional_information") or ""):
                out["additional_information"] = ((out.get("additional_information") or "") + " " + trap).strip()

    if "required_services" in out or "required_services" in prev:
        svcs = out.setdefault("required_services", [])
        have = {s["service"] for s in svcs}
        for s in copy.deepcopy(prev.get("required_services") or []):
            if s["service"] not in have:
                svcs.append(dict(s, carried_from_earlier_turn=True))
                notes.append(f'service evidence kept from earlier turn: {s["service"]}')
        if len(svcs) >= 2:
            out["required_service"] = "multiple"
        elif len(svcs) == 1:
            out["required_service"] = svcs[0]["service"]
    if notes:
        out["_merge_notes"] = notes
    return out, notes


# ----------------------------------------------------------------------------- the session
class IncidentSession:
    def __init__(self, pipeline, ser_agent=None, judge_factory=None, save=True):
        self.pipe = pipeline
        self.ser_agent = ser_agent
        self.judge_factory = judge_factory          # callable -> LLM judge for implicit-help Stage 2, or None
        self.save = save
        self.id = uuid.uuid4().hex[:8]
        self.started = datetime.now().isoformat(timespec="seconds")
        self.buffer = ConversationBuffer()
        self.meta = []                              # one record per turn (audio, ASR, acoustic, SER, ...)
        self.assessment = None                      # merged extraction (earlier facts carried)
        self.extraction_log = []                    # raw extraction of every update (audit trail)
        self.dispatcher_events = []                 # what the dispatcher decided / asked
        self.clarification = None                   # dispatcher's review decision: None | "needed" | "not_needed"
        self.finished = False
        self.result = None
        self._cache = {}                            # key -> value; skips model calls over unchanged inputs
        self.model_calls = {"asr": 0, "extraction": 0, "service": 0, "conversation_llm": 0, "implicit_stage2": 0,
                            "ser": 0}

    # ---- turn bookkeeping --------------------------------------------------
    @property
    def turns(self):
        """The turns the pipeline reasons over (the evidence buffer).  Each carries the session's stable turn id as "turn"
        (the same number the GUI shows as #n), NOT its position in the buffer: unverified / empty caller turns are skipped by the buffer."""
        out = []
        for t in self.buffer.as_turns():
            t = dict(t)
            if t.get("meta_n") is not None:
                t["turn"] = t["meta_n"]
            out.append(t)
        return out

    def _meta_by_id(self):
        return {m["n"]: m for m in self.meta}

    def _provenance_of(self, m):
        """Speaker / turn id / input mode / ASR verification / evidence status of ONE session turn, read from its own meta record."""
        if m["speaker"] == "dispatcher":
            return {"speaker": "dispatcher", "turn": m["n"], "input_mode": None, "asr_verified": None, "evidence_status": "dispatcher_words_not_evidence",
                    "source": m.get("source")}
        a = m.get("asr") or {}
        typed = m.get("audio") is None and (a.get("status") in (None, "skipped", "not_applicable") or m.get("label") == "typed")
        unverified = bool(m.get("asr_unverified"))
        if typed:
            ev, ver = "evidence", None
        elif unverified:
            ev, ver = "excluded_unverified_asr", False
        elif m.get("no_transcript"):
            ev, ver = "no_transcript", None
        else:
            ev, ver = "evidence", True
        return {"speaker": "caller", "turn": m["n"], "input_mode": "typed" if typed else "asr", "asr_verified": ver, "evidence_status": ev,
                "source": m.get("label"), "asr_state": m.get("asr_state")}

    def turns_with_provenance(self):
        """The evidence-buffer turns plus HOW each caller turn entered AECI, matched to its session meta record by the stable turn id
        (never by position).  input_mode: "typed" (a person typed it, no ASR) or "asr"; ASR-uncertainty flags are only ever assigned to
        "asr" turns.  Unverified ASR turns are NOT in this list (they are not evidence); see `all_turns_with_provenance`."""
        by_id = self._meta_by_id()
        out = []
        for i, t in enumerate(self.turns):
            # turns added through the session carry their stable id; a buffer filled directly (legacy / tests) has none, and only
            # THOSE fall back to the old positional pairing
            m = by_id.get(t["meta_n"]) if t.get("meta_n") is not None else (self.meta[i] if i < len(self.meta) else None)
            if m is None:                       # a buffer turn without a meta record cannot be attributed: keep it, mark it
                out.append(dict(t, input_mode=None, asr_verified=None, evidence_status="unknown_provenance"))
                continue
            pv = self._provenance_of(m)
            out.append(dict(t, input_mode=pv["input_mode"], asr_verified=pv["asr_verified"], evidence_status=pv["evidence_status"],
                            source=pv["source"]))
        return out

    def all_turns_with_provenance(self):
        """EVERY session turn in order, including unverified / empty ones, each with its provenance and its (visible) text."""
        return [dict(self._provenance_of(m), text=m.get("text") if m["speaker"] == "dispatcher" else (m.get("unverified_text") or m.get("text")))
                for m in self.meta]

    def last_dispatcher_question(self):
        t = self.turns
        return t[-1]["text"] if t and t[-1]["speaker"] == "dispatcher" else None

    def awaiting_caller(self):
        return self.last_dispatcher_question() is not None

    def add_dispatcher_turn(self, text, source="custom"):
        """The dispatcher marks a question as ASKED. Records it; runs no model; says nothing to the caller."""
        text = (text or "").strip()
        if not text:
            return None
        self.buffer.add_dispatcher(text, meta_n=len(self.meta) + 1)
        rec = {"n": len(self.meta) + 1, "speaker": "dispatcher", "text": text, "source": source,
               "timestamp": datetime.now().isoformat(timespec="seconds")}
        self.meta.append(rec)
        self.dispatcher_events.append({"event": "question_marked_asked", "turn": rec["n"], "source": source})
        return rec

    def add_caller_audio(self, prep, label="audio", progress=None):
        """prep: audio_io.prepare_master_*()['data']. ASR + acoustic on this clip only, then refresh the incident."""
        progress = progress or (lambda msg: None)
        t0 = time.time()
        progress("Transcribing caller audio (ASR) and analysing the audio signal…")
        clip = self.pipe.analyse_clip(prep["master_path"], audio_info=prep)
        self.model_calls["asr"] += 1
        if "error" in clip:
            return {"status": "error", "stage": clip["error"]}
        asr = clip["asr"]
        text = ((asr.get("data") or {}).get("text") or "").strip() if asr.get("status") == "ok" else ""
        rec = {"n": len(self.meta) + 1, "speaker": "caller", "text": text, "label": label, "audio": prep,
               "asr": asr, "acoustic": clip.get("acoustic"), "clip_timings": clip.get("timings"),
               "timestamp": datetime.now().isoformat(timespec="seconds"), "no_transcript": not text,
               "asr_state": classify_asr_stage(asr)}
        # text the ASR guard marked unverified stays visible (rec["text"]) but is NOT evidence: the evidence buffer gets nothing
        unverified = bool(text and (asr.get("data") or {}).get("asr_unverified"))
        if unverified:
            rec.update(asr_unverified=True, unverified_text=text, no_transcript=True,
                       asr_unverified_reason=(asr.get("data") or {}).get("asr_unverified_reason"))
        # voice distress cues: rule-based on this clip's acoustic measurements, no model, evidence only
        rec["distress"] = distress_agent.assess(rec.get("acoustic"), "" if unverified else text,
                                                distress_agent.measure_prosody(prep.get("master_path"), rec.get("acoustic")))
        if self.ser_agent is not None:
            progress("Analysing voice emotion (experimental SER)…")
            try:
                rec["ser"] = self.ser_agent.analyze_file(prep["master_path"])
            except Exception as e:  # noqa: BLE001
                rec["ser"] = error(e)
            self.model_calls["ser"] += 1
        self.meta.append(rec)
        self.buffer.add_caller("" if unverified else text, meta_n=rec["n"])
        self._update(progress, t0)
        return {"status": "ok", "turn": rec}

    def add_caller_text(self, text, label="typed", progress=None):
        progress = progress or (lambda msg: None)
        t0 = time.time()
        text = (text or "").strip()
        if not text:
            return {"status": "error", "message": "empty text"}
        rec = {"n": len(self.meta) + 1, "speaker": "caller", "text": text, "label": label, "audio": None,
               "asr": skipped("typed text, no ASR"), "acoustic": None,
               "timestamp": datetime.now().isoformat(timespec="seconds"), "no_transcript": False}
        self.meta.append(rec)
        self.buffer.add_caller(text, meta_n=rec["n"])
        self._update(progress, t0)
        return {"status": "ok", "turn": rec}

    def add_typed_dialogue(self, text, progress=None):
        """Typed text with 'D:' / 'C:' lines becomes real dispatcher/caller turns (one refresh at the end)."""
        from conversation_agent import parse_turns
        progress = progress or (lambda msg: None)
        t0 = time.time()
        parsed = parse_turns(text)
        if not parsed:
            return self.add_caller_text(text, progress=progress)
        for t in parsed:
            if t["role"] == "dispatcher":
                self.add_dispatcher_turn(t["text"], source="typed")
            else:
                self.buffer.add_caller(t["text"], meta_n=len(self.meta) + 1)
                self.meta.append({"n": len(self.meta) + 1, "speaker": "caller", "text": t["text"], "label": "typed",
                                  "audio": None, "asr": skipped("typed text, no ASR"), "acoustic": None,
                                  "timestamp": datetime.now().isoformat(timespec="seconds"), "no_transcript": False})
        self._update(progress, t0)
        return {"status": "ok"}

    # ---- the refresh -----------------------------------------------------------
    def _llm_stages(self, ext_text, svc_text, progress):
        """Extraction (whole conversation) + service (caller words). Skipped when their inputs are unchanged."""
        pipe = self.pipe
        if not ext_text.strip():
            return unavailable("No transcript to extract from."), unavailable("No transcript.")
        if not pipe.enable_llm:
            return skipped("LLM agents disabled"), skipped("LLM agents disabled")
        ext = pipe.load_llm()
        if ext is None:
            return dict(pipe.load_status.get("llm") or unavailable("LLM not loaded")), unavailable("LLM not loaded")
        key = ("llm", ext_text, svc_text)
        if self._cache.get("llm_key") == key:
            return self._cache["ext_stage"], self._cache["svc_stage"]
        progress("Extracting incident details (LLM)…")
        ext_stage = run_stage("extraction", ext.extract, ext_text, log=pipe.log)
        self.model_calls["extraction"] += 1
        new = ext_stage.get("data") if ext_stage.get("status") == "ok" else None
        if new and not new.get("_parse_error"):
            progress("Checking whether the caller can leave (LLM)…")
            self.model_calls["self_state"] = self.model_calls.get("self_state", 0) + self_state_agent.attach(
                new, ext, [t for t in self.turns if t.get("speaker") == "caller"], self._cache.setdefault("self_state", {}))
            self.extraction_log.append({"turn_count": len(self.meta), "extraction": copy.deepcopy(new)})
            merged, _ = merge_extractions(self.assessment, new, turns=self.turns_with_provenance())
            self.assessment = merged
        if new is not None and new.get("_parse_error") and self.assessment:
            ext_stage = dict(ext_stage, data=self.assessment,
                             message="latest extraction did not parse; the earlier assessment is retained")
        elif self.assessment and new is not None:
            ext_stage = dict(ext_stage, data=self.assessment)
        if pipe._service is None:
            svc_stage = pipe.load_status.get("service") or unavailable("Service agent not loaded")
        else:
            progress("Recommending services (V2 adapter + extractor evidence)…")
            exd = (self.assessment if ext_stage.get("status") == "ok" and self.assessment else None) \
                or ext_stage.get("data") or PLACEHOLDER_EXTRACTION
            svc_stage = run_stage("service", pipe._service.recommend, svc_text, exd, log=pipe.log)
            self.model_calls["service"] += 1
        self._cache.update({"llm_key": key, "ext_stage": ext_stage, "svc_stage": svc_stage})
        return ext_stage, svc_stage

    def _update(self, progress, t0):
        progress = progress or (lambda msg: None)
        pipe = self.pipe
        turns = self.turns
        caller_metas = [m for m in self.meta if m["speaker"] == "caller"]
        latest = caller_metas[-1] if caller_metas else None
        ext_text, svc_text, dlg = extraction_text(turns), caller_text(turns), dialogue_text(turns)

        asr_stage = merge_asr([m["asr"] for m in caller_metas if m.get("asr") and not m.get("asr_unverified")]) or skipped("no ASR")
        acoustic = merge_acoustic([(m["n"], m["acoustic"]) for m in caller_metas if m.get("acoustic")])
        t1 = time.time()
        ext_stage, svc_stage = self._llm_stages(ext_text, svc_text, progress)

        ext = pipe._extractor if pipe.enable_llm else None
        silence = ((acoustic or {}).get("silence") or {}).get("data")
        progress("Analysing conversation cues…")
        ckey = ("conv", dlg, json.dumps(silence, sort_keys=True, default=str))
        if self._cache.get("conv_key") == ckey:
            conv_stage = self._cache["conv_stage"]
        else:
            conv = pipe.conversation_agent()
            conv_stage = run_stage("conversation", conv.analyze, dlg, silence=silence,
                                   use_llm=bool(ext) and bool(dlg.strip()), log=pipe.log)
            self.model_calls["conversation_llm"] += int(bool(ext) and bool(dlg.strip()))
            self._cache.update({"conv_key": ckey, "conv_stage": conv_stage})

        exd = ext_stage.get("data") if ext_stage.get("status") == "ok" else None
        exd = exd or PLACEHOLDER_EXTRACTION
        progress("Retrieving protocols…")
        vol = ((acoustic or {}).get("volume") or {}).get("data") or {}
        cd = conv_stage.get("data") or {}
        from rag_retriever import signal_categories
        extra, signal_audit = signal_categories(cd.get("implicit_cues"), silence, bool(vol.get("possible_whisper")))
        proto_text = caller_text(turns) or dlg     # protocols are matched on what the CALLER said, never on dispatcher questions

        def _proto():
            from rag_retriever import match_protocols_audited
            matches, audit = match_protocols_audited(proto_text, exd.get("emergency_type"), pipe.protocols(),
                                                     extra_categories=extra, facts=exd)
            return {"matches": matches, "signals_used": extra, "signal_audit": signal_audit, "context_audit": audit}
        proto_stage = run_stage("protocol", _proto, log=pipe.log)
        text_s = round(time.time() - t1, 2)

        progress("Scoring evidence (CRCS) and fusing…")
        asr_by_turn = {}
        for m in (x for x in caller_metas if not x.get("asr_unverified")):         # ASR reliability of EACH caller turn: a poorly heard turn weakens only its own facts
            tc = (((m.get("asr") or {}).get("data") or {}).get("token_confidence") or {}) if (m.get("asr") or {}).get("status") == "ok" else {}
            if tc.get("status") == "ok" and tc.get("data"):
                asr_by_turn[m["n"]] = tc["data"].get("mean_prob")
        risk = risk_scoring.compute_v2(dlg, ext_stage, svc_stage, acoustic, conv_stage, asr_stage, proto_stage,
                                       facts=exd, asr_by_turn=asr_by_turn)
        service = (svc_stage.get("data") if svc_stage.get("status") == "ok" else None) \
            or {"recommended_service": "unknown", "reasoning": None}
        final = fuse(dlg, exd, service, acoustic=acoustic, conversation=conv_stage, protocol=proto_stage,
                     risk=risk, asr=asr_stage)

        # ---- additive, display-only evidence (none of it feeds CRCS, severity or service) ----
        progress("Evaluating implicit-distress signals and follow-up…")
        final["conversation_turns"] = turns
        ih_key = ("ih", json.dumps(turns, ensure_ascii=False), bool(self.judge_factory))
        if self._cache.get("ih_key") == ih_key:
            ih = self._cache["ih"]
        else:
            judge = None
            if self.judge_factory:
                try:
                    judge = self.judge_factory()
                except Exception:  # noqa: BLE001 -- Stage 2 is optional; Stage 1 still runs
                    judge = None
            ih = analyze_safe(turns, llm=judge)
            self.model_calls["implicit_stage2"] += int(judge is not None)
            self._cache.update({"ih_key": ih_key, "ih": ih})
        final["implicit_help"] = ih
        if isinstance(final.get("risk_confidence"), dict) and isinstance(risk, dict):
            final["risk_confidence"]["implicit_help_reconciliation"] = risk_scoring.implicit_reconciliation(
                risk.get("components"), ih)
        import implicit_help_agent as _IHA
        final["help_assessment"] = _IHA.adjudicate(ih, final.get("incident_established") is not False
                                                   and final.get("emergency_type") not in ("unknown", None, "other"))
        final["followup"] = build_followup(ih, turns)
        final["next_questions"] = None   # filled below, after the extraction facts are merged into `final`
        for key in ("affected_people", "required_services", "_merge_notes", "vehicle_details", "occupant_count",
                    "unverified_claims", "assessment_prompts", "services_to_assess", "hazard_status", "location_details"):
            if exd.get(key) is not None:
                final[key] = exd[key]
        _extra_assess = _IHA.service_assessments(final.get("help_assessment"), (ih or {}).get("level") or "none",
                                                 final.get("services_to_assess"), final.get("required_services"))
        if _extra_assess:
            final["services_to_assess"] = list(final.get("services_to_assess") or []) + _extra_assess
        _svc_keys = ("recommended_services", "service_details", "adapter_label", "adapter_path",
                     "multiple_unresolved", "service_notes", "service_scores", "adapter_agreement")
        if final.get("service_suggestion"):
            # not a grounded recommendation: the adapter's output is kept only as a marked audit record
            final["service_agent_audit"] = {k: service[k] for k in _svc_keys if service.get(k) is not None}
            final["service_agent_audit"]["status"] = "NOT a recommendation: no caller-grounded support (see service_suggestion)"
            final["recommended_services"], final["service_details"] = [], []
            final["service_suggestion"]["adapter_scores"] = service.get("service_scores")
        else:
            for key in _svc_keys:
                if service.get(key) is not None:
                    final[key] = service[key]
        sers = [{"turn": m["n"], "ser": m["ser"]} for m in caller_metas if m.get("ser")]
        final["ser_evidence"] = sers[-1]["ser"] if sers else {"status": "unavailable",
                                                              "message": "SER not run for this incident", "data": None}
        final["ser_by_turn"] = sers
        _dby = [{"turn": m["n"], "distress": m["distress"]} for m in caller_metas if m.get("distress")]
        final["distress_evidence"] = distress_agent.aggregate(_dby)
        final["distress_by_turn"] = _dby
        final["next_questions"] = question_planner.plan(final, turns)
        if self.pipe.enable_llm and getattr(self.pipe, "_extractor", None) is not None:   # model already loaded; no extra load here
            _qn = final["next_questions"]
            if _qn.get("status") == "ok" and _qn.get("scenario"):
                _before = self._cache.get("qgen", {}).get("key")
                final["next_questions"] = question_generator.augment(_qn, question_generator.resolve_model(self.pipe), final, turns, self._cache.setdefault("qgen", {}))
                if self._cache["qgen"].get("key") != _before:
                    self.model_calls["question_generator"] = self.model_calls.get("question_generator", 0) + 1
        final["call_flow"] = call_flow.stages(final, turns)
        names = final.get("recommended_services") or []
        if len(names) >= 2 and final.get("dispatcher_support"):
            final["dispatcher_support"][0] = ("Suggested services: " + " + ".join(n.replace("_", " ").upper() for n in names)
                                              + ("" if final.get("agent_agreement", True)
                                                 else f" ({final.get('agent_disagreement_summary') or 'agents disagree'})"))
        if final.get("multiple_unresolved") and final.get("dispatcher_support"):
            final["dispatcher_support"].insert(1, "Service adapter indicated MORE THAN ONE service, but the evidence "
                                                  "names only: " + (", ".join(names) or "none")
                                                  + ". Dispatcher to assess whether another service is needed.")
        final["incident_id"] = self.id
        final["turn_count"] = len(self.meta)

        res = {"call_id": self.id, "timestamp": self.started, "incident": True,
               "input": (latest or {}).get("audio") or {"typed_transcript": True},
               "input_label": (latest or {}).get("label", "typed"),
               "stages": {"asr": asr_stage, "acoustic": acoustic if acoustic is not None else skipped("no audio"),
                          "extraction": ext_stage, "service": svc_stage, "conversation": conv_stage,
                          "protocol": proto_stage},
               "timings": dict((latest or {}).get("clip_timings") or {}), "risk": risk, "final": final,
               "turns": self.meta, "dispatcher_events": self.dispatcher_events, "model_calls": dict(self.model_calls)}
        res["timings"]["text_agents_s"] = text_s
        res["timings"]["total_s"] = round(time.time() - t0, 2)
        res["errors"] = collect_errors(res)
        res["load_status"] = {k: v.get("status") for k, v in pipe.load_status.items()}
        self.result = res
        if self.save:
            res["saved_to"] = self._save(res)

    def _save(self, res):
        """One JSON file per incident, rewritten on every update (the audit trail survives a crash)."""
        try:
            os.makedirs(C.RECORDINGS_DIR, exist_ok=True)
            path = os.path.join(C.RECORDINGS_DIR, f'{self.started.replace(":", "")}_{self.id}_incident.json')
            slim = dict(res)
            slim["turns"] = [{k: v for k, v in m.items() if k not in ("acoustic",)} for m in self.meta]
            with open(path, "w", encoding="utf-8") as f:
                json.dump(slim, f, indent=2, ensure_ascii=False, default=str)
            return path
        except Exception as e:  # noqa: BLE001 -- saving must never break the call
            return f"(not saved: {e})"

    def finish(self):
        self.finished = True
        self.dispatcher_events.append({"event": "call_finished"})
        if self.result is not None:
            self.result["dispatcher_events"] = self.dispatcher_events
            if self.save:
                self.result["saved_to"] = self._save(self.result)
        return self.result
