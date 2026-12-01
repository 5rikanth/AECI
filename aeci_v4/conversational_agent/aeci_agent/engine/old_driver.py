""""Older AECI asks everything" mode (config: bridge.drive: true).

Per caller turn:
  1. the agent's own rules still run (panels A-E keep their rule view), but their question is NOT spoken;
  2. the turn goes to the older AECI through the bridge, and a short holding line is spoken right away;
  3. when the older analysis arrives (~30 s on a 6 GB laptop GPU), its top next question is spoken
     (closed yes/no wording when the older planner says the caller may not speak freely);
  4. if the older system is unavailable for this turn (bridge down / error / ASR too unsure to send), the agent's own
     question is spoken instead and the transcript says so. A call never stalls on the bridge.
Only the newest caller turn's answer is spoken (if the caller spoke again meanwhile, older answers are skipped).

12 Nov 2026 - two guards on the older planner's questions (seen in the coded "pizza" calls 20261112T09xx):
  * LOCATION: in a call where the caller cannot talk freely (planner in yes/no-only mode), once they confirm they
    need help the agent asks where they are next (short closed-call wording) - that planner mode holds location back
    and finally offered nothing, so the call went to "anything else?" with no address. In EVERY call the agent also
    asks for the location before wrapping up if none is known. In open calls the older planner's own order (which
    already puts location early) is kept. At most 2 location asks; partial answers (area / landmark) count.
  * NO "WHICH SERVICE?" QUESTIONS: the planner's service_police / service_medical / service_fire questions ("Do you
    need the police?") are replaced by situation questions ("Is someone there threatening you?", "Is anyone hurt?").
    The service is RECOMMENDED by the trained V2 LoRA + safety net from the answers, never chosen by the caller.
"""
from __future__ import annotations

import re
import threading
import time

from ..dialogue import question_bank as QB
from ..dialogue.manager import AgentTurn
from ..nlu.yesno import read_yes_no

HOLDING = ("Okay, noting that. One moment.", "Got it. One moment please.", "Understood. One moment.")
STILL_HERE = "I'm still with you. Just a moment."
NOTHING_LEFT = "Thank you. I have noted the details for the operator. Is there anything else I should know?"
LOCATION_OPEN = "Where are you right now? Please tell me the address, or a landmark nearby."
LOCATION_CLOSED = "If you can, tell me where you are. Just the area or a landmark nearby is enough."
LOCATION_MAX = 2
# reply to NOTHING_LEFT ("Is there anything else I should know?") that means "no, finish" - EN / Hinglish
_DONE = re.compile(r"^\W*(no|nope|nah|nothing|nothing else|nothing more|that'?s (it|all)|that is (it|all)|no thanks?|"
                   r"no thank you|thank you|thanks|ok(ay)?|bas|bas itna|kuch nahi|kuch bhi nahi|nahi|nahin|nai|"
                   r"नहीं|बस|धन्यवाद|shukriya|dhanyavaad)\b", re.I)
# 14 Nov 2026: "There's nothing else", "I think that's all", "I don't have anything else" - the same answer, anywhere
# in a short reply (the _DONE pattern above only matches at the start)
_DONE_ANYWHERE = re.compile(r"\b(nothing (else|more)|that'?s (all|it|everything)|that is (all|it|everything)|"
                            r"(i'?m|i am) done|(don'?t|do not) have anything (else|more)|no(thing)? more to (add|say)|"
                            r"nothing to add|kuch (aur )?nahi|bas itna( hi)?|aur kuch nahi)\b", re.I)
# the caller describes the situation; the trained model recommends the service
# 14 Nov 2026 (session 20261114T082404): the answer to the SPOKEN older-AECI question must be filed under that
# question, not under the rules' unspoken one ("Is anyone hurt? - No" was stored as "threat still nearby").
# Older planner slot -> the agent's question that records the same fact (None = do not file a yes/no anywhere).
SLOT_TO_QUESTION = {                     # older planner slot -> agent question id (see question_bank.Q)
    "emergency_check": "needs_help", "service_police": "danger", "service_medical": "injuries", "injuries": "injuries",
    "conscious": "victim_conscious", "suspect": "threat_nearby", "people_count": "people_count_open",
    "others_inside": "people_others", "what_happened": "situation_open",
    "location": "location_open", "location_confirm": "location_open", "location_verify": "location_open",
    "location_slot": "location_open",
}
# older slots with no matching agent question: (state slot, value on yes, value on no)
SLOT_TO_STATE = {"free_to_talk": ("can_speak_freely", True, False), "caller_safe": ("immediate_danger", False, True),
                 "trapped": ("everyone_out", False, True)}
# 14 Nov 2026: a coded / implicit call (caller cannot talk freely) must stay SHORT - every extra question keeps a
# caller in danger on the line. Once the older AECI flags it, at most CODED_MAX_QUESTIONS questions are spoken
# (the location ask always fits in), then the call is closed with CODED_CLOSING.
CODED_MAX_QUESTIONS = 3
CODED_CLOSING = ("Thank you. I have passed this to an officer, who will send help to that address. "
                 "If it is not safe to talk, you can hang up now.")
CODED_CLOSING_NO_LOCATION = ("Thank you. I have passed this to an officer. If it is not safe to talk, you can hang up now; "
                             "we may call you back.")
# 14 Nov 2026 (session 20261114T110056, armed intruder): the planner's open "emergency_check" wording ends with
# "Do you need the police, an ambulance or the fire service?" - the caller must never choose the service.
EMERGENCY_CHECK = "Is there an emergency, or are you in any danger right now? A yes or a no is enough."
# ...and it asked "Are you awake?" / "Is the person in the house breathing?" about an INTRUDER. Patient questions are
# only asked once someone is hurt or the incident is medical / an accident / a fire.
MEDICAL_SLOTS = {"conscious", "breathing", "bleeding", "age", "medical_history", "caller_with_person"}
MEDICAL_TYPES = {"medical_emergency", "medical", "accident", "fire", "trapped", "drowning", "fall"}
# 14 Nov 2026: no call may go on indefinitely. Every call has an end:
#   * question budget - normal call MAX_QUESTIONS, implicit-help (moderate) IMPLICIT_MAX_QUESTIONS, coded 3 (above);
#     when it is spent the agent wraps up ("anything else?" once), then closes. The location ask always fits in.
#   * "Is there anything else I should know?" is asked at most NOTHING_LEFT_MAX times, then the call is closed.
#   * hard backstop - MAX_CALLER_TURNS caller turns or MAX_CALL_S seconds, whatever the planner still wants to ask.
#   * silence - after the two "are you still there?" prompts, SILENCE_CLOSE_S of silence closes the call.
MAX_QUESTIONS = 8
IMPLICIT_MAX_QUESTIONS = 5
NOTHING_LEFT_MAX = 2
MAX_CALLER_TURNS = 14
MAX_CALL_S = 600.0
SILENCE_CLOSE_S = 60.0
SILENT_CLOSING = ("I cannot hear you any more. I have passed what you told me to an officer, who will decide what help "
                  "to send. We may call you back. Goodbye.")
SERVICE_SLOT_REWRITE = {
    "service_police": "Is someone there who is threatening you or hurting you? A yes or a no is fine.",
    "service_medical": "Is anyone hurt? A yes or a no is fine.",
    "service_fire": "Is there a fire or smoke? A yes or a no is fine.",
}


class OldDriver:
    def __init__(self, engine, still_here_after_s: float = 15.0, give_up_after_s: float = 100.0):
        self.e = engine
        self.still_here_after_s = still_here_after_s
        self.give_up_after_s = give_up_after_s
        self.lock = threading.Lock()
        self.wait: dict | None = None         # {"seq", "since", "fallback": AgentTurn, "still_said": bool}
        self.pending: AgentTurn | None = None  # ready to speak at the next quiet moment
        self.spoken: list[str] = []
        self.n_holding = 0
        self.stats = {"old_questions": 0, "fallbacks": 0, "stale_skipped": 0}
        self.early: dict[int, tuple] = {}      # results that arrived before take_turn() registered the wait
        self.coded = False                      # older AECI says: coded / implicit call, caller may not talk freely
        self.coded_asked = 0                    # older-AECI questions spoken since the call was flagged coded
        self._close_after = False
        self._close_reason = ""
        self.questions_asked = 0                # older-AECI questions spoken in this call (all kinds of call)
        self.implicit = False                   # older AECI: implicit help (moderate) - shorter budget
        self.q_spoken_at: float | None = None   # when the last older-AECI question was spoken
        self.prompts = 0                        # silence prompts since then
        self.asked_slots: set[str] = set()      # planner slots already spoken (rewritten ones included)
        self.location_asks = 0
        self.stats["location_asks"] = 0
        self.stats["service_rewrites"] = 0
        engine.bridge.on_result = self.on_result

    # ------------------------------------------------------------------ called from the ASR thread
    def take_turn(self, rec: dict | None, rules_turn: AgentTurn | None, n_before: int) -> bool:
        """True when the older AECI will answer this turn (the rules' question was removed from the transcript)."""
        st = self.e.manager.state
        self.q_spoken_at, self.prompts = None, 0
        if self._caller_is_done(st, n_before):
            return True
        if self._over_hard_limit(st):
            st.transcript[:] = st.transcript[:n_before] + [t for t in st.transcript[n_before:] if t.speaker != "agent"]
            self._close_call(self._hard_limit_reason(st), AgentTurn(self._closing_text(), None, "closing", True))
            return True
        if not rec or rec.get("mode") != "queued":
            if rec and rec.get("mode") in ("withheld_low_confidence", "rules_only"):
                self.stats["fallbacks"] += 1
                self.e._log("info", f"older AECI not used for this turn ({rec['mode']}); built-in question spoken")
            with self.lock:
                self.wait = None               # a newer turn supersedes anything still pending
                self.pending = None
            return False
        # remove the rule-based agent line(s) the manager just added: they are not spoken in this mode
        removed = [t for t in st.transcript[n_before:] if t.speaker == "agent"]
        st.transcript[:] = st.transcript[:n_before] + [t for t in st.transcript[n_before:] if t.speaker != "agent"]
        if removed:
            self.e._log("info", "(not used) backup rules would have asked: " + " / ".join(t.text for t in removed))
        with self.lock:
            if self.wait is not None:
                self.stats["stale_skipped"] += 1
            self.wait = {"seq": rec["seq"], "since": time.time(), "fallback": rules_turn, "still_said": False}
            self.pending = None
            early = self.early.pop(rec["seq"], None)
            self.early.clear()
        if early is not None:
            self.on_result(rec["seq"], *early)
        text = HOLDING[self.n_holding % len(HOLDING)]
        self.n_holding += 1
        self._speak(text, "holding")
        return True

    # ------------------------------------------------------------------ called from the bridge worker thread
    def on_result(self, seq: int, assessment: dict | None, error: str | None):
        with self.lock:
            w = self.wait
            if w is None or seq != w["seq"]:
                if w is None or seq > w["seq"]:
                    self.early[seq] = (assessment, error)   # arrived before take_turn() for this seq
                return                         # otherwise an older turn's answer: the caller has spoken since
            self.wait = None
            if assessment and self._is_coded(assessment):
                if not self.coded:
                    self.e._log("info", f"coded / implicit call: at most {CODED_MAX_QUESTIONS} questions, then close")
                self.coded = True
            if assessment and ((assessment.get("implicit_help") or {}).get("level") == "moderate"):
                if not self.implicit and not self.coded:
                    self.e._log("info", f"implicit help (moderate): at most {IMPLICIT_MAX_QUESTIONS} questions")
                self.implicit = True
            if not self.coded and assessment and self.questions_asked >= self._budget() and \
                    not (self._need_location(assessment) and self.location_asks < LOCATION_MAX):
                self._wrap_up(f"question limit reached ({self._budget()} questions)", max_asks=1)
                return
            if self.coded and assessment and self.coded_asked >= CODED_MAX_QUESTIONS and \
                    not (self._need_location(assessment) and self.location_asks < LOCATION_MAX):
                stt = self.e.manager.state
                known = bool(assessment.get("location") or stt.location_slot.known
                             or stt.location.completeness in ("partial", "full"))
                self.pending = AgentTurn(CODED_CLOSING if known else CODED_CLOSING_NO_LOCATION, None, "closing", True)
                self._tag = "older AECI (coded call kept short)"
                self._slot, self._close_after = None, True
                self._close_reason = "coded call kept short: closed after the key questions"
                self.stats["coded_closed"] = self.stats.get("coded_closed", 0) + 1
                return
            picked = self._pick(assessment) if assessment else None
            q = picked[0] if picked else None
            nq = (assessment or {}).get("next_questions") or {}
            closed = nq.get("mode") == "closed_only"
            planner_asks_location = any(str(i.get("slot") or "").startswith("location")
                                        for i in (nq.get("next") or []) if isinstance(i, dict))
            if assessment and self._need_location(assessment) and not planner_asks_location and \
                    ((closed and self.location_asks == 0) or not q):
                # location first once help is confirmed, and always before wrapping up
                self.location_asks += 1
                self.stats["location_asks"] += 1
                self.pending = AgentTurn(LOCATION_CLOSED if closed else LOCATION_OPEN, None, "question")
                self._tag = "older AECI + location guard"
                self._slot = "location_slot"
            elif q:
                if picked[1]:
                    self.asked_slots.add(picked[1])       # counted only when it is actually spoken
                self.pending = AgentTurn(q, None, "question")
                self._tag = "older AECI"
                self._slot = picked[1]
            elif assessment and not error:
                self._wrap_up("nothing left to ask")
            elif w["fallback"] is not None:
                self.pending = w["fallback"]
                self._tag = f"built-in rules (older AECI unavailable: {error or 'no result'})"
                self.stats["fallbacks"] += 1

    def _caller_is_done(self, st, n_before: int) -> bool:
        """After NOTHING_LEFT the caller said "no / that's it / thank you": end the call with the closing message.
        (The agent's own completion question is the opposite - "Is it okay to finish?" - so its rules would read this
        "no" as "do not finish" and the call looped; 12 Nov 2026 session 095738.)"""
        if not self.spoken or self.spoken[-1] != NOTHING_LEFT:
            return False
        caller = [t for t in st.transcript[n_before:] if t.speaker == "caller"]
        text = caller[-1].text.strip() if caller else ""
        if not text or len(text.split()) > 12:
            return False
        r = read_yes_no(text)
        if r.value == "yes":
            return False
        short = len(text.split()) <= 8
        if not ((short and (_DONE.search(text) or (r.value == "no" and not r.has_content)))
                or _DONE_ANYWHERE.search(text)):
            return False
        m = self.e.manager
        # drop the rules' line(s) for this turn, then close exactly like the agent's own accepted completion
        st.transcript[:] = st.transcript[:n_before] + [t for t in st.transcript[n_before:] if t.speaker != "agent"]
        st.completion_answer = "accepted"
        st.status = "completed"
        st.ended_at = time.time()
        st.end_reason = "caller had nothing more to add"
        try:
            m.reasoner.update(st)
            m._final_review_checks()
            m.refresh_services()
        except Exception:  # noqa: BLE001 - closing must never fail
            pass
        m.pending_q = None
        with self.lock:
            self.wait, self.pending = None, None
        self.e._log("info", f'caller had nothing more to add ("{text}"); call closed')
        st.add_turn("agent", QB.CLOSING_ACCEPTED, kind="closing")
        self.e._agent(AgentTurn(QB.CLOSING_ACCEPTED, None, "closing", True))
        return True

    def _need_location(self, assessment: dict) -> bool:
        """Help confirmed, no usable location yet (agent or older AECI), and fewer than LOCATION_MAX asks."""
        if self.location_asks >= LOCATION_MAX:
            return False
        st = self.e.manager.state
        confirmed = (st.caller_confirmed_emergency or st.needs_help.value is True or st.immediate_danger.value is True
                     or bool(getattr(st, "requested_services", None)) or bool(assessment.get("incident_established")))
        if not confirmed:
            return False
        # a real address / area / landmark only: in drive mode the rules' own (unspoken) location question can mark
        # the slot "resolved" from an answer the caller gave to a different, spoken question
        if assessment.get("location") or st.location_slot.known or st.location.completeness in ("partial", "full"):
            return False
        return True

    def _pick(self, assessment: dict) -> tuple[str, str] | None:
        nq = assessment.get("next_questions") or {}
        items = [i for i in (nq.get("next") or []) if isinstance(i, dict)]
        closed = nq.get("mode") == "closed_only"
        texts = []
        for i in items:
            slot = str(i.get("slot") or "")
            t = (i.get("closed") if closed and i.get("closed") else i.get("text")) or ""
            if slot in MEDICAL_SLOTS and not self._medical_relevant(assessment):
                self.stats["medical_skipped"] = self.stats.get("medical_skipped", 0) + 1
                continue
            if slot == "emergency_check" and re.search(r"police|ambulance|fire service", t, re.I):
                t = EMERGENCY_CHECK            # keep the planner's own short yes/no wording when it has no service menu
            if slot.startswith("service_"):
                # never ask the caller to choose a service: ask about the situation, once
                if slot in self.asked_slots:
                    continue
                t = SERVICE_SLOT_REWRITE.get(slot, "")
                if t:
                    self.stats["service_rewrites"] += 1
            if t.strip():
                texts.append((t.strip(), slot))
        if not texts:
            return None
        recent = self.spoken[-2:]
        for t, slot in texts:                  # do not ask the same question a third time in a row
            if recent != [t, t]:
                return t, slot
        return texts[0]

    # ------------------------------------------------------------------ called from the audio thread (~10x / s)
    def tick(self):
        e = self.e
        busy = e.agent_speaking or e.caller_speaking
        with self.lock:
            w, p = self.wait, self.pending
            if w is not None and time.time() - w["since"] > self.give_up_after_s:
                self.wait, self.pending = None, w["fallback"]
                w = None
                self._tag = "built-in rules (older AECI too slow)"
                self.stats["fallbacks"] += 1
                p = self.pending
            if p is not None and not busy:
                self.pending = None
            else:
                p = None
            say_still = (w is not None and not busy and not w["still_said"]
                         and time.time() - w["since"] > self.still_here_after_s)
            if say_still:
                w["still_said"] = True
        if p is not None:
            if self._close_after:
                self._close_after = False
                self._close_call(self._close_reason or "call closed", p)
                return
            if self._tag.startswith("older AECI"):
                self._file_answers_under(getattr(self, "_slot", None), p.text)
                if p.kind == "question":
                    self.questions_asked += 1
                    if self.coded:
                        self.coded_asked += 1
                self.stats["old_questions"] += 1
                self.spoken.append(p.text)
                self.q_spoken_at, self.prompts = time.time(), 0
            self._speak(p.text, p.kind, source=self._tag, turn=p)
        elif say_still:
            self._speak(STILL_HERE, "holding")

    def silence(self, silent_s: float = 0.0) -> None:
        """Replaces the agent's own silence prompts (they would repeat a RULES question): 12 s and 30 s after the
        older AECI's question with no caller turn, prompt once each, repeating that question. Then stay quiet."""
        if self.waiting or not self.spoken or self.q_spoken_at is None or self.e.caller_speaking:
            return
        if self.e.manager.state.status == "completed":
            return                             # never prompt after the call has been closed
        quiet = time.time() - self.q_spoken_at
        if self.prompts >= 2 and quiet >= 30.0 + SILENCE_CLOSE_S:
            self.prompts = 3
            self.q_spoken_at = None
            self._close_call("caller silent after two prompts: call closed", AgentTurn(SILENT_CLOSING, None, "closing", True))
            return
        for i, limit in enumerate((12.0, 30.0)):
            if self.prompts == i and quiet >= limit:
                self.prompts = i + 1
                self._speak("Are you still there? If you cannot talk, you can just say yes or no. " + self.spoken[-1],
                            "silence")
                return

    # ------------------------------------------------------------------ helpers
    def _medical_relevant(self, assessment: dict) -> bool:
        st = self.e.manager.state
        et = str(assessment.get("emergency_type") or "").lower()
        inj = assessment.get("injuries")
        return (st.injuries.value is True or et in MEDICAL_TYPES or any(m in et for m in ("medical", "accident"))
                or bool(inj) and str(inj).lower() not in ("none", "no", "unknown", "[]"))

    def _budget(self) -> int:
        return IMPLICIT_MAX_QUESTIONS if self.implicit else MAX_QUESTIONS

    def _closing_text(self) -> str:
        if self.coded:
            st = self.e.manager.state
            known = st.location_slot.known or st.location.completeness in ("partial", "full")
            return CODED_CLOSING if known else CODED_CLOSING_NO_LOCATION
        return QB.CLOSING_ACCEPTED

    def _wrap_up(self, why: str, max_asks: int = NOTHING_LEFT_MAX):
        """Called with self.lock held: ask "anything else?" (at most max_asks times), otherwise close.
        Once the question budget is spent it is asked only once."""
        self._slot = None
        self._tag = "older AECI"
        if self.spoken.count(NOTHING_LEFT) < max_asks:
            self.pending = AgentTurn(NOTHING_LEFT, None, "completion")
            return
        self.pending = AgentTurn(self._closing_text(), None, "closing", True)
        self._close_after = True
        self._close_reason = f"wrapped up: {why}; 'anything else' already asked"
        self.stats["limit_closed"] = self.stats.get("limit_closed", 0) + 1

    @staticmethod
    def _caller_turns(st) -> int:
        return sum(1 for t in st.transcript if t.speaker == "caller")

    def _over_hard_limit(self, st) -> bool:
        return self._caller_turns(st) >= MAX_CALLER_TURNS or time.time() - st.started_at >= MAX_CALL_S

    def _hard_limit_reason(self, st) -> str:
        if self._caller_turns(st) >= MAX_CALLER_TURNS:
            return f"call closed: {MAX_CALLER_TURNS} caller turns reached"
        return f"call closed: {int(MAX_CALL_S // 60)} minute limit reached"

    @staticmethod
    def _is_coded(assessment: dict) -> bool:
        nq = assessment.get("next_questions") or {}
        ih = assessment.get("implicit_help") or {}
        return nq.get("mode") == "closed_only" or ih.get("level") == "strong"

    def _close_call(self, reason: str, turn: AgentTurn):
        st, m = self.e.manager.state, self.e.manager
        st.completion_answer = "accepted"
        st.status = "completed"
        st.ended_at = time.time()
        st.end_reason = reason
        try:
            m.reasoner.update(st)
            m._final_review_checks()
            m.refresh_services()
        except Exception:  # noqa: BLE001 - closing must never fail
            pass
        m.pending_q = None
        with self.lock:
            self.wait, self.pending = None, None
        self.e._log("info", reason)
        st.add_turn("agent", turn.text, kind="closing")
        self.e._agent(turn)

    def _file_answers_under(self, slot, text=""):
        """Make the manager read the caller's next answer as the answer to the question actually spoken.
        Unknown older slots file nothing (better than storing the answer under the wrong question)."""
        from ..dialogue.question_bank import Q, Question
        s = str(slot or "")
        q = None
        if s in SLOT_TO_QUESTION:
            q = Q.get(SLOT_TO_QUESTION[s])
        elif s in SLOT_TO_STATE:
            st_slot, yes, no = SLOT_TO_STATE[s]
            q = Question(f"older_{s}", text or s, st_slot, "yesno", yes=yes, no=no)
        elif s.startswith("location"):
            q = Q.get("location_open")
        m = self.e.manager
        try:
            with m.lock:
                m.pending_q, m.pending_args = q, {}
        except Exception:  # noqa: BLE001 - never break speaking
            pass

    def _speak(self, text: str, kind: str, source: str = "", turn: AgentTurn | None = None):
        st = self.e.manager.state
        if turn is not None and source.startswith("built-in"):
            # the manager already counted this question as asked; put its line back in the transcript
            st.add_turn("agent", text, kind=turn.question_id or kind)
        else:
            st.add_turn("agent", text, kind=f"older_{kind}")
        if source:
            self.e._log("info", f"spoken question from {source}")
        self.e._agent(turn if turn is not None else AgentTurn(text, None, kind))

    @property
    def waiting(self) -> bool:
        return self.wait is not None or self.pending is not None

    def view(self) -> dict:
        w = self.wait
        return {"enabled": True, "waiting": w is not None, "waiting_s": round(time.time() - w["since"], 1) if w else None,
                "pending": self.pending is not None, **self.stats}

    _tag = ""
