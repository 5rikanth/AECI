"""Conversation manager: multi-turn dialogue over the structured IncidentState.

Inputs are caller utterances (text from ASR, with an optional confidence), acoustic events, silence durations and
device failures. Output is always ONE short agent turn (at most one question). The manager never ends a conversation
because of a turn count: it ends only when the caller accepts the completion question.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass

from ..acoustic.events import AcousticEvent
from ..config import load_settings
from ..nlu.analyzer import SpeechAnalysis, analyze_utterance
from ..nlu.text import parse_number
from ..nlu.yesno import AnswerReading, read_yes_no
from ..reasoning.fusion import EmergencyReasoner
from ..services.engine import ServiceRecommender
from . import question_bank as QB
from .incident_state import IncidentState
from .policy import MAX_ASKS, SLOT_LABEL, DialoguePolicy
from .question_bank import Q, Question

LOCATION_MAX_ASKS = 3
CRITICAL_SLOTS = ("immediate_danger", "injuries", "threat_nearby", "victim_conscious")


@dataclass
class AgentTurn:
    text: str
    question_id: str | None = None
    kind: str = "question"          # greeting | question | completion | closing | clarify | silence | notice
    end_conversation: bool = False


class ConversationManager:
    def __init__(self, settings=None):
        cfg = settings or load_settings()
        self.dcfg = cfg["dialogue"]
        r = cfg["reasoning"]
        self.state = IncidentState()
        self.reasoner = EmergencyReasoner(r["emergency_threshold"], r["clarify_threshold"])
        self.policy = DialoguePolicy()
        self.services = ServiceRecommender(cfg.get("services", {}) if hasattr(cfg, "get") else {})
        self.pending_q: Question | None = None
        self.pending_args: dict = {}
        self.unclear_streak = 0
        self.silent_caller_mode = False
        self.silence_level = 0
        self.location_will_tell = False
        self.announced_escalation = False
        self._after_reject_reprompted = False
        self._yesno_hints = 0
        self.lock = threading.RLock()

    # ================================================================ public API
    def start(self) -> AgentTurn:
        with self.lock:
            text = self.dcfg.get("greeting") or QB.GREETING
            self.state.add_turn("agent", text, kind="greeting")
            self.pending_q = None
            return AgentTurn(text, None, "greeting")

    @property
    def ended(self) -> bool:
        return self.state.status == "completed"

    def handle_caller_utterance(self, text: str, asr_confidence: float | None = None,
                                events: list[AcousticEvent] | None = None) -> AgentTurn:
        turn = self._handle_caller_utterance(text, asr_confidence, events)
        self.refresh_services()
        return turn

    def _handle_caller_utterance(self, text, asr_confidence, events) -> AgentTurn:
        with self.lock:
            st = self.state
            if self.ended:
                return AgentTurn("This conversation has ended.", None, "notice", True)
            if events is not None:
                self.reasoner.add_events(events)
            self.silence_level = 0
            if st.status == "needs_review":
                st.status = "active"            # caller is back; review flag stays
            st.turn_index += 1
            text = (text or "").strip()
            if not text or (asr_confidence is not None and asr_confidence < 0.35):
                st.add_turn("caller", text or "(unclear speech)", kind="unclear", asr_confidence=asr_confidence)
                return self._clarify()

            reading = read_yes_no(text)
            a = analyze_utterance(text)
            turn = st.add_turn("caller", text, kind="answer", asr_confidence=asr_confidence, yesno=reading.value)
            self.reasoner.add_speech(a)
            st.speech_evidence += [f"turn {st.turn_index}: {e}" for e in a.evidence]
            changed = self._apply_content(a)

            if st.status == "awaiting_completion":
                return self._handle_completion_answer(reading, changed)

            q = self.pending_q
            if q is not None:
                outcome = self._apply_answer(q, reading, a, changed, turn)
                if outcome == "unclear" and not changed:
                    return self._clarify()
            self.unclear_streak = 0
            self.silent_caller_mode = False
            return self._next_turn(changed)

    def update_acoustic(self, events: list[AcousticEvent], idle: bool = True) -> AgentTurn | None:
        """New acoustic evidence between turns. May return a proactive question (only when the agent is idle)."""
        turn = self._update_acoustic(events, idle)
        self.refresh_services()
        return turn

    def _update_acoustic(self, events, idle) -> AgentTurn | None:
        with self.lock:
            st = self.state
            self.reasoner.add_events(events)
            self.reasoner.update(st)
            if self.ended or not idle:
                return None
            ac = self.policy.acoustic_clarification(st, self.reasoner)
            if ac is None:
                return None
            qid, args = ac
            reopen = st.status == "awaiting_completion"
            if reopen:
                st.status = "active"
                st.completion_asked = False
            turn = self._ask(Q[qid], args, prefix="Before we finish: " if reopen else "")
            return turn

    def handle_silence(self, silent_s: float) -> AgentTurn | None:
        """Called periodically with the time since the agent stopped speaking and the caller has not spoken."""
        with self.lock:
            st, c = self.state, self.dcfg
            if self.ended:
                return None
            if silent_s >= c["silence_review_s"] and self.silence_level < 3:
                self.silence_level = 3
                st.flag_review(f"caller stopped responding for {silent_s:.0f}s - situation unknown, NOT assumed safe")
                st.add_uncertainty("caller stopped responding")
                st.status = "needs_review"
                return self._say(QB.SILENCE_REVIEW, "silence")
            if silent_s >= c["silence_yesno_hint_s"] and self.silence_level < 2:
                self.silence_level = 2
                return self._say(QB.SILENCE_HINT, "silence")
            if silent_s >= c["silence_reprompt_s"] and self.silence_level < 1:
                self.silence_level = 1
                q = self.pending_q
                tail = f" {q.text.format(**self.pending_args)}" if q is not None and q.kind != "open" else ""
                return self._say(QB.SILENCE_REPROMPT + tail, "silence")
            return None

    def on_nonverbal_response(self, description: str = "a tapping sound") -> AgentTurn | None:
        """Caller made a sound (tapping) after the silence hint: present but possibly unable to speak."""
        with self.lock:
            if self.silence_level < 2 or self.ended:
                return None
            st = self.state
            st.can_speak_freely.set(False, "acoustic", st.turn_index, f"responded with {description} only")
            st.flag_review(f"caller responded only with {description}; may be unable to speak")
            self.silence_level = 0
            if st.status == "needs_review":
                st.status = "active"
            nq = self.policy.next_question(st, self.reasoner)
            if nq is None:
                return self._say("I heard you. I will keep listening.", "notice")
            return self._ask(nq[0], nq[1], prefix="I heard you. ")

    def on_mic_failure(self, message: str) -> AgentTurn:
        with self.lock:
            st = self.state
            st.mic_status = f"error: {message}"
            st.flag_review(f"microphone failure: {message}")
            st.add_uncertainty("audio input was lost; information may be incomplete")
            if not self.ended:
                st.status = "interrupted"
            return self._say(QB.MIC_FAILURE, "notice")

    def confirm_escalation_by_human(self, operator: str = "operator") -> None:
        """Records a human decision. This prototype never contacts emergency services."""
        with self.lock:
            self.state.escalation_confirmed_by_human = True
            self.state.add_turn("system", f"Escalation confirmed by {operator} (recorded only; no external contact).",
                                kind="escalation")

    def refresh_services(self, wait_for_model: bool = False) -> dict:
        """Recompute service recommendations (rules now; model in the background when its inputs change)."""
        with self.lock:
            rec = self.services.recommend(self.state, self.reasoner)
            self.state.service_recommendation = rec
            self.state.risk_level = rec["risk_level"]
        self.services.request_model(self.state, self.reasoner, on_update=self._model_updated, block=wait_for_model)
        if wait_for_model:
            return self._model_updated()
        return rec

    def _model_updated(self) -> dict:
        with self.lock:
            rec = self.services.recommend(self.state, self.reasoner)
            self.state.service_recommendation = rec
            self.state.risk_level = rec["risk_level"]
            return rec

    # ================================================================ internals
    def _say(self, text: str, kind: str, qid: str | None = None, end: bool = False) -> AgentTurn:
        self.state.add_turn("agent", text, kind=qid or kind)
        return AgentTurn(text, qid, kind, end)

    def _ask(self, q: Question, args: dict, prefix: str = "") -> AgentTurn:
        st = self.state
        text = q.text.format(**args) if args else q.text
        if self.policy.yes_no_mode(st) and q.kind == "yesno" and "yes or no" not in text and self._yesno_hints < 2:
            self._yesno_hints += 1
            text += " " + QB.YESNO_HINT
        if q.slot:
            st.slot(q.slot).asked += 1
        self.policy.q_asked[q.id] = self.policy.q_asked.get(q.id, 0) + 1
        if args.get("family"):
            self.policy.asked_acoustic.add(args["family"])
        if q.id == "acoustic_fire":
            self.policy.fire_checked = True
        self.pending_q, self.pending_args = q, args
        return self._say((prefix + text).strip(), "question", q.id)

    def _clarify(self) -> AgentTurn:
        st = self.state
        self.unclear_streak += 1
        if self.unclear_streak >= 4:
            st.flag_review("caller's speech was repeatedly unclear")
        q = self.pending_q
        if self.unclear_streak >= QB.SILENT_CALLER_AFTER and st.status != "awaiting_completion":
            # possible silent caller: stop asking for repeats; the pending question stays open for a clear answer
            st.flag_review("possible silent caller: sound but no clear words for several turns")
            first = not self.silent_caller_mode
            self.silent_caller_mode = True
            return self._say(QB.SILENT_CALLER if first else QB.SILENT_CALLER_AGAIN, "clarify", "silent_caller")
        if st.status == "awaiting_completion":
            return self._say(f"{QB.UNCLEAR_PREFIX} {QB.COMPLETION_QUESTION}", "clarify", "completion")
        if q is None:
            return self._say(f"{QB.UNCLEAR_PREFIX} Could you say that again?", "clarify")
        if q.slot and st.slot(q.slot).asked >= MAX_ASKS and self.unclear_streak >= 2:
            self._give_up_slot(q)
            return self._next_turn(set(), prefix=f"{QB.UNCLEAR_PREFIX} ")
        if q.slot:
            st.slot(q.slot).asked += 1
        hint = f" {QB.YESNO_HINT}" if q.kind != "open" and "yes or no" not in q.text else ""
        return self._say(f"{QB.UNCLEAR_PREFIX} {q.text.format(**self.pending_args)}{hint}", "clarify", q.id)

    def _give_up_slot(self, q: Question):
        st = self.state
        if q.slot and not st.slot(q.slot).known:
            s = st.slot(q.slot)
            s.resolved_unknown = True
            s.evidence = "no clear answer after repeated questions"
            st.add_uncertainty(f"no clear answer about {SLOT_LABEL.get(q.slot, q.slot)}")

    def _apply_content(self, a: SpeechAnalysis) -> set[str]:
        """Copy facts the caller volunteered (source=speech). Returns the slot names that changed."""
        st, n = self.state, self.state.turn_index
        ch: set[str] = set()
        if not a.location.empty():
            st.location.merge(a.location)
            ch.add("location_slot")
            if st.location.completeness == "full":
                st.location_slot.set(st.location.text(), "speech", n, ", ".join(a.location.fragments))
        if a.people_count:
            st.people_count.set(a.people_count if a.people_qualifier != "at_least" else f"at least {a.people_count}",
                                "speech", n, a.people_evidence)
            ch.add("people_count")
        if a.injuries is not None:
            st.injuries.set(a.injuries, "speech", n, ", ".join(a.injury_evidence))
            ch.add("injuries")
        if a.immediate_danger is not None:
            st.immediate_danger.set(a.immediate_danger, "speech", n, ", ".join(a.danger_evidence))
            ch.add("immediate_danger")
        if a.threat_nearby is not None:
            st.threat_nearby.set(a.threat_nearby, "speech", n, ", ".join(a.danger_evidence))
            ch.add("threat_nearby")
        if a.can_speak_freely is False:
            st.can_speak_freely.set(False, "speech", n, a.constraint_evidence)
            ch.add("can_speak_freely")
        new_req = [s for s in a.requested_services if s not in st.requested_services]
        if new_req:
            st.requested_services += new_req
            st.add_turn("system", "Caller asked for: " + ", ".join(new_req) + " (recorded for the operator; "
                        "nothing is dispatched automatically)", kind="note")
            if st.needs_help.value is None:          # asking for a service = asking for help
                st.needs_help.set(True, "speech", n, a.text)
        if a.requested_services:                     # a repeated request is still answered (reassurance), not "unclear"
            ch.add("requested_services")
        if a.types and st.situation.value is None:
            st.situation.set(a.text[:200], "speech", n, ", ".join(a.types.values()))
            ch.add("situation")
        return ch

    def _apply_answer(self, q: Question, r: AnswerReading, a: SpeechAnalysis, changed: set[str], turn) -> str:
        """Interpret the reply to the pending question. Returns 'ok' | 'unclear'."""
        st, n = self.state, self.state.turn_index
        t = a.text.lower()

        if q.id == "coded_check":
            unsafe = re.search(r"\b(unsafe|not safe|help|danger|second|asking for help|scared|please come)\b", t)
            normal = re.search(r"\b(normal|just (?:an? )?order|food order|first|ordering|only food)\b", t)
            if unsafe and not normal:
                st.coded_clarified.set("unsafe", "answer", n, a.text)
                st.can_speak_freely.set(False, "inferred", n, "caller indicated distress in a coded call")
                return "ok"
            if normal and not unsafe:
                st.coded_clarified.set("normal", "answer", n, a.text)
                return "ok"
            if r.value in ("yes", "no"):          # a bare yes/no to an either-or question is ambiguous
                self.policy.followups.insert(0, "coded_yesno")
                st.add_uncertainty(f'ambiguous "{a.text}" to the coded-call question')
                return "ok"
            return "ok" if changed else "unclear"

        if q.slot and q.slot in changed and q.slot != "location_slot":
            return "ok"                                   # the caller answered with content

        if q.kind == "open":
            return self._apply_open_answer(q, r, a, changed, turn)
        if q.id == "people_others" and r.value == "unclear":
            m = re.search(r"\b(\d+|two|three|four|five|six|seven|eight|nine|ten)\b", t)
            if m and parse_number(m.group(1)):
                st.people_count.set(parse_number(m.group(1)), "answer", n, a.text)
                return "ok"

        if q.id == "completion":
            return "ok"
        if r.value not in ("yes", "no"):
            if r.value == "unsure":
                st.add_uncertainty(f"caller unsure about {SLOT_LABEL.get(q.slot or '', q.id)}")
                if q.slot and st.slot(q.slot).asked >= MAX_ASKS:
                    self._give_up_slot(q)
                return "ok"
            if changed:
                return "ok"
            return "unclear"
        yes = r.value == "yes"

        if q.id == "location_can":
            if yes:
                self.location_will_tell = True
                st.location_slot.value = None
                self.policy.followups.insert(0, "location_open")
            else:
                st.location_slot.resolved_unknown = True
                st.location_slot.evidence = "caller cannot safely give the location"
                st.flag_review("caller could not safely give a location")
            return "ok"
        if q.id == "location_home_yesno":
            if yes:
                st.location.place_type = st.location.place_type or "home"
                st.location_slot.set(st.location.text() or "caller's home (address not stated)", "answer", n, a.text)
                if st.location.completeness != "full":
                    st.flag_review("exact address not given (caller says they are at home)")
            else:
                st.location_slot.resolved_unknown = True
                st.location_slot.evidence = "caller is not at home; address not given"
                st.flag_review("location unknown")
            return "ok"
        if q.id == "people_others":
            if yes:
                fu = "people_more_than_two" if self.policy.yes_no_mode(st) else "people_count_open"
                self.policy.followups.insert(0, fu)
                st.people_count.value = None
                st.people_count.evidence = "caller says others are present"
            else:
                st.people_count.set(1, "answer", n, a.text)
            return "ok"
        if q.id == "acoustic_fire":
            if yes:
                self.reasoner.type_mentions["fire"].append("caller confirmed fire/smoke")
            else:
                st.add_uncertainty("alarm-like sound heard but caller reports no fire")
            return "ok"
        if q.slot:
            st.slot(q.slot).set(q.yes if yes else q.no, "answer", n, a.text)
        return "ok"

    def _apply_open_answer(self, q, r, a, changed, turn) -> str:
        st, n = self.state, self.state.turn_index
        if q.id in ("location_open", "location_city", "location_street"):
            if "location_slot" in changed:
                return "ok"
            if r.value in ("yes", "no") and not r.has_content:
                turn.kind = "open_answer_failed"
                return "ok"
            if r.value == "unsure":
                st.add_uncertainty("caller does not know the exact location")
                if st.location_slot.asked >= LOCATION_MAX_ASKS:
                    self._finalize_location()
                return "ok"
            # free text with no recognisable address parts: keep it verbatim as a location fragment
            if len(a.text.split()) >= 2:
                st.location.fragments.append(a.text)
                st.location.landmark = st.location.landmark or a.text.strip(" .")
                return "ok"
            return "unclear"
        if q.id == "people_count_open":
            m = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", a.text.lower())
            if m and parse_number(m.group(1)):
                st.people_count.set(parse_number(m.group(1)), "answer", n, a.text)
                return "ok"
            if r.value in ("yes", "no"):
                turn.kind = "open_answer_failed"
                self.policy.followups.insert(0, "people_more_than_two")
                return "ok"
            return "unclear"
        if q.id in ("situation_open", "situation_detail"):
            if r.value in ("yes", "no") and not r.has_content:
                turn.kind = "open_answer_failed"
                if r.value == "yes" and q.id == "situation_open":
                    st.needs_help.set(True, "answer", n, a.text)
                    self.policy.followups.insert(0, "situation_detail")
                else:
                    st.situation.resolved_unknown = True
                    st.situation.evidence = "caller did not describe the situation (yes/no answers only)"
                    st.add_uncertainty("caller did not describe what is happening")
                return "ok"
            st.situation.set(a.text[:200], "answer", n, a.text)
            return "ok"
        if q.id == "after_reject":
            if r.value == "yes" and not r.has_content and not self._after_reject_reprompted:
                self._after_reject_reprompted = True
                self.policy.followups.insert(0, "after_reject_detail")
                return "ok"
            st.add_turn("system", f"Additional request after completion was declined: {a.text}", kind="note")
            return "ok"
        return "ok"

    def _finalize_location(self):
        st = self.state
        if st.location.completeness == "partial":
            st.location_slot.set(st.location.text(), "speech", st.turn_index, "partial location accepted")
            st.add_uncertainty("location is incomplete: " + (st.location.missing_part() or "details") + " missing")
            st.flag_review("location is incomplete")
        elif not st.location_slot.known:
            st.location_slot.resolved_unknown = True
            st.flag_review("location unknown")

    def _auto_resolve(self):
        st = self.state
        if not st.location_slot.resolved and st.location.completeness != "full" and \
                st.location_slot.asked >= LOCATION_MAX_ASKS:
            self._finalize_location()
        for name in ("people_count", "immediate_danger", "injuries", "victim_conscious", "threat_nearby",
                     "everyone_out", "situation", "needs_help", "coded_clarified"):
            s = st.slot(name)
            if not s.resolved and s.asked >= MAX_ASKS + 1:
                s.resolved_unknown = True
                st.add_uncertainty(f"no clear answer about {SLOT_LABEL.get(name, name)}")

    def _ack(self, changed: set[str]) -> str:
        st = self.state
        if "immediate_danger" in changed and st.immediate_danger.value is True:
            return "I understand you may be in danger."
        if "injuries" in changed and st.injuries.value is True:
            return "I understand someone is hurt."
        if st.coded_clarified.value == "unsafe" and st.coded_clarified.turn == st.turn_index:
            return "I understand. You can answer with just yes or no."
        if "requested_services" in changed:
            names = {"police": "the police", "ambulance": "an ambulance", "fire_rescue": "the fire brigade"}
            asked = " and ".join(names.get(s, s) for s in st.requested_services)
            return f"I have noted that you are asking for {asked}. A human operator will see this right away."
        if "location_slot" in changed:
            return "Thank you."
        return ""

    def _next_turn(self, changed: set[str], prefix: str = "") -> AgentTurn:
        st = self.state
        self.reasoner.update(st)
        self._auto_resolve()
        st.missing_critical = self.policy.missing_labels(st)
        ack = prefix + self._ack(changed)
        if st.escalation_recommended and not self.announced_escalation:
            self.announced_escalation = True
            st.add_turn("system", "Escalation recommended - awaiting human confirmation (never automatic).",
                        kind="escalation")
            ack = (ack + " I am flagging this as urgent for a human operator.").strip()
        nq = self.policy.next_question(st, self.reasoner)
        if nq is None:
            return self._ask_completion(ack)
        st.sufficient_information = False
        return self._ask(nq[0], nq[1], prefix=(ack + " ") if ack else "")

    def _final_review_checks(self):
        st = self.state
        emergency = self.policy.in_emergency_path(st)
        if st.classification == "possible_emergency":
            st.flag_review("situation remains ambiguous")
        if emergency and st.location.completeness != "full":
            st.flag_review("exact location not confirmed")
        for name in CRITICAL_SLOTS + ("location_slot", "people_count"):
            if st.slot(name).resolved_unknown:
                st.flag_review(f"caller could not answer: {SLOT_LABEL.get(name, name)}")
        if st.can_speak_freely.value is False:
            st.flag_review("caller may not be able to speak freely")
        if st.hypotheses.get("coded_distress", 0) >= 0.3 and st.coded_clarified.value != "normal":
            st.flag_review("possible coded request for help")

    def _ask_completion(self, ack: str) -> AgentTurn:
        st = self.state
        st.sufficient_information = True
        st.missing_critical = []
        st.status = "awaiting_completion"
        st.completion_asked = True
        st.completion_asked_count += 1
        self._final_review_checks()
        self.pending_q, self.pending_args = Q["completion"], {}
        return self._say(((ack + " ") if ack else "") + QB.COMPLETION_QUESTION, "completion", "completion")

    def _handle_completion_answer(self, r: AnswerReading, changed: set[str]) -> AgentTurn:
        st = self.state
        critical_change = bool(changed & {"immediate_danger", "injuries", "threat_nearby"})
        if r.value == "yes" and not critical_change:
            st.completion_answer = "accepted"
            st.status = "completed"
            st.ended_at = time.time()
            st.end_reason = "caller accepted completion"
            self.reasoner.update(st)
            self._final_review_checks()
            self.pending_q = None
            return self._say(QB.CLOSING_ACCEPTED, "closing", end=True)
        if r.value == "no" or critical_change or (r.value == "unclear" and changed):
            st.completion_answer = "rejected"
            st.status = "active"
            st.completion_asked = False
            st.sufficient_information = False
            if changed:
                return self._next_turn(changed, prefix="Okay. ")
            return self._ask(Q["after_reject"], {}, prefix="Okay. ")
        return self._clarify()

    # ---------------------------------------------------------------- convenience
    def summary(self) -> dict:
        with self.lock:
            return self.state.summary()
