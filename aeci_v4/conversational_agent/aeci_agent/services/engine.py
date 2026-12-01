"""Service recommendation coordinator.

DEFAULT (services.primary: model) - the trained V2 LoRA decides (11 Nov 2026):
  On the project's independent test (60 distinct sentences, EN/HI/Hinglish) the LoRA chose the right service for
  47/60, the rules for 38/60 (rules found only 3/10 police cases). So:
  * the LoRA's label is the PRIMARY recommendation. Its result comes from the agent's own copy (services.model) or,
    at no extra cost, from the bridge, which runs the same LoRA on the GPU every turn;
  * until the first LoRA result arrives (~25-30 s), or when it is invalid / unavailable, the rule cards are shown
    and labelled as a rules fallback with the reason;
  * a SAFETY NET of rules may ADD a service on hard evidence the LoRA does not see or tends to miss (the caller asked
    for it, gunshot / fire-alarm sound, weapon or threat nearby, someone not breathing, confirmed injuries, caller
    said fire, someone trapped). It never removes or overrides the LoRA's choice;
  * the decider of every card is recorded ("decided_by") and shown in the dashboard.
services.primary: rules restores the earlier behaviour (rules decide, model opinion only).

Earlier behaviour (rules primary), kept for comparison:
* Rules produce the per-service cards (labelled source "rule-based").
* The LoRA model gives ONE label (ambulance / police / fire_brigade / rescue / multiple / unknown) with a
  first-token confidence and a one-sentence reasoning, shown as a separate "model opinion". Its label is compared
  with the rule cards: agreement is marked on each card ("rule-based; model agrees"); a disagreement is shown and
  requires human review. The model never creates a card on its own.
* The model is re-run only when the facts it reads change (debounced) because it takes ~25 s on this CPU.
* Every model state is visible: disabled / loading / running / ready / unavailable (+ error text).
"""
from __future__ import annotations

import logging
import re
import threading
import time

from .rules import PRIORITY_ORDER, SERVICES, ServiceCard, coded_pending, rule_recommend

log = logging.getLogger(__name__)

MODEL_TO_SERVICES = {"ambulance": {"ambulance"}, "police": {"police"}, "fire_brigade": {"fire_rescue"},
                     "rescue": {"fire_rescue"}, "multiple": None, "unknown": set()}
MODEL_LABEL_NAMES = {"ambulance": "Ambulance", "police": "Police", "fire_brigade": "Fire Brigade",
                     "rescue": "Rescue", "multiple": "Multiple services", "unknown": "Unknown / insufficient"}
SEVERITY = {"none": "low", "low": "low", "medium": "medium", "high": "high", "critical": "critical"}


def model_inputs(st, reasoner) -> tuple[str, dict, str | None]:
    """Transcript + the adapter's 7-key extraction. `required_service` is deliberately 'unknown' so the model is
    not told the rule engine's answer. Acoustic events go into additional_information."""
    callers = [t.text for t in st.transcript if t.speaker == "caller" and t.text]
    transcript = " ".join(callers)
    inj = st.injuries
    injuries = ("yes: " + inj.evidence if inj.value is True and inj.evidence else "yes" if inj.value is True else
                "no" if inj.value is False else "unknown")
    sounds = "; ".join(f"background sound: {e.wording} (confidence {e.confidence:.2f})"
                       for e in reasoner.events if e.confidence >= 0.3 and e.category != "context")
    extras = [sounds] if sounds else []
    if st.immediate_danger.value is not None:
        extras.append(f"caller in immediate danger: {'yes' if st.immediate_danger.value else 'no'}")
    if st.threat_nearby.value is not None:
        extras.append(f"threat still nearby: {'yes' if st.threat_nearby.value else 'no'}")
    from .rules import risk_level
    extraction = {
        "emergency_type": st.emergency_type or "unknown",
        "severity": SEVERITY.get(risk_level(st, reasoner), "unknown"),
        "required_service": "unknown",
        "location": st.location.text() or "unknown",
        "injuries": injuries,
        "people_involved": st.people_count.value if st.people_count.known else "unknown",
        "additional_information": "; ".join(extras),
    }
    return transcript, extraction, st.emergency_type


LABEL_SERVICES = {"ambulance": ["ambulance"], "police": ["police"], "fire_brigade": ["fire_rescue"],
                  "rescue": ["fire_rescue"]}
# only used to NAME the services when the model says "multiple" and the rules do not name two
MULTIPLE_HINTS = {
    "ambulance": r"\b(medical|injur\w*|bleed\w*|blood|unconscious|hurt|wounded|attention|pain|breath\w*|heart|"
                 r"ghayal|chot|behosh|saans|dard|khoon)\b",
    "fire_rescue": r"\b(fire|smoke|flames|burning|flood\w*|trapped|stuck|collaps\w*|debris|isolated|drown\w*|"
                   r"rescue|aag|dhuan|phans\w*|phas\w*|paani)\b",
    "police": r"\b(police|threat\w*|attack\w*|robb\w*|thief|thieves|chor|assault\w*|stalk\w*|following|"
              r"violence|fight\w*|kidnap\w*|missing|dhamki|maar)\b",
}
MODEL_SOURCE_NAMES = {"local": "V2 LoRA (agent copy)", "bridge": "V2 LoRA (via bridge, GPU)"}


def safety_net(st, reasoner) -> list[tuple[str, str]]:
    """Hard evidence that a service is needed, independent of the LoRA. Returns [(service, reason)].
    Only ADDS services; each reason is shown on the card."""
    out: list[tuple[str, str]] = []

    def add(svc, why):
        if not any(s == svc for s, _ in out):
            out.append((svc, why))
    for svc in getattr(st, "requested_services", []) or []:
        add(svc, "caller explicitly asked for this service")
    strong = reasoner.strong_critical_events(0.35)
    groups = {e.group for e in strong}
    if "gunshot" in groups:
        add("police", "a sound consistent with gunfire was detected")
    if groups & {"smoke_fire_alarm", "fire", "explosion"}:
        add("fire_rescue", "a fire alarm / fire / explosion sound was detected")
    said = " ".join(st.speech_evidence).lower()
    if st.threat_nearby.value is True:
        add("police", f'threat still nearby ("{st.threat_nearby.evidence}")')
    elif "gunfire" in reasoner.type_mentions or re.search(
            r"\b(gun|guns|pistol|rifle|knife|knives|armed|weapon|machete|bandook|banduk|goli|chaku|chakku|chhura|"
            r"katta|talwar)\b", said):
        add("police", "a weapon was mentioned")
    if st.victim_conscious.value is False or any(w in said for w in ("not breathing", "unconscious", "behosh",
                                                                       "saans nahi", "stopped breathing")):
        add("ambulance", "someone is not breathing / unconscious")
    elif st.injuries.value is True and st.injuries.source == "answer":
        add("ambulance", f'caller confirmed injuries ("{st.injuries.evidence}")' if st.injuries.evidence
            else "caller confirmed injuries")
    if reasoner.type_mentions.get("fire") or reasoner.type_mentions.get("explosion") or \
            reasoner.type_mentions.get("gas_leak"):
        add("fire_rescue", "caller said: \"" + ", ".join((reasoner.type_mentions.get("fire") or
                                                         reasoner.type_mentions.get("explosion") or
                                                         reasoner.type_mentions.get("gas_leak"))[:2]) + "\"")
    if any(w in said for w in ("trapped", "stuck", "can't get out", "cannot get out", "phas", "phans")):
        add("fire_rescue", "someone is trapped")
    return out


class ServiceRecommender:
    def __init__(self, cfg: dict | None = None, model=None):
        cfg = cfg or {}
        self.primary_mode = str(cfg.get("primary", "model")).lower()      # model | rules
        # the same LoRA's result computed elsewhere (the bridge runs it on the GPU every turn)
        self.external_result: dict | None = None
        self.external_seq = 0
        self.expected_external_seq = 0
        mcfg = cfg.get("model", {})
        self.model_enabled = bool(mcfg.get("enabled", False)) or model is not None
        self.model = model
        self._mcfg = mcfg
        self.model_status = "disabled" if not self.model_enabled else "not loaded"
        self.model_error: str | None = None
        self.model_result: dict | None = None
        self.model_signature = None
        self._pending = None
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._on_update = None

    # ------------------------------------------------------------------ model plumbing
    def _ensure_model(self):
        if self.model is None:
            from .lora_model import LoraServiceModel
            self.model = LoraServiceModel(self._mcfg.get("adapter_path"), dtype=self._mcfg.get("dtype", "float32"),
                                          threads=int(self._mcfg.get("threads", 8)))
        return self.model

    def preload(self):
        if not self.model_enabled:
            return
        def run():
            try:
                self.model_status = "loading"
                self._ensure_model().load()
                self.model_status = "ready"
            except Exception as e:
                self.model_status, self.model_error = "unavailable", f"{type(e).__name__}: {e}"
        threading.Thread(target=run, daemon=True).start()

    def _signature(self, transcript, extraction):
        return (transcript, tuple(sorted((k, str(v)) for k, v in extraction.items())))

    def request_model(self, st, reasoner, on_update=None, block: bool = False):
        """Queue a model run if the model's inputs changed. Only the latest request is kept."""
        if not self.model_enabled:
            return
        transcript, extraction, itype = model_inputs(st, reasoner)
        if not transcript:
            return
        sig = self._signature(transcript, extraction)
        if sig == self.model_signature:
            return
        with self._lock:
            self._pending = (sig, transcript, extraction, itype)
            self._on_update = on_update or self._on_update
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run_pending, daemon=True)
                self._worker.start()
        if block:
            while self._worker is not None and self._worker.is_alive():
                time.sleep(0.2)

    def _run_pending(self):
        while True:
            with self._lock:
                job, self._pending = self._pending, None
            if job is None:
                return
            sig, transcript, extraction, itype = job
            try:
                self.model_status = "running"
                res = self._ensure_model().predict(transcript, extraction, itype)
                res["inputs"] = {"transcript": transcript, "extraction": extraction}
                self.model_result, self.model_signature, self.model_error = res, sig, None
                self.model_status = "ready"
            except Exception as e:
                log.exception("service model failed")
                self.model_status, self.model_error = "unavailable", f"{type(e).__name__}: {e}"
                self.model_signature = sig
            cb = self._on_update
            if cb:
                try:
                    cb()
                except Exception:
                    log.exception("service update callback failed")

    # ------------------------------------------------------------------ external LoRA result (bridge)
    def note_external_submitted(self, seq: int):
        """A caller turn was sent to the bridge; results for earlier turns are now one step behind."""
        self.expected_external_seq = max(self.expected_external_seq, int(seq or 0))

    def set_external_result(self, seq: int, assessment: dict | None) -> bool:
        """Take the V2 LoRA's label from a bridge assessment (agents.service). Returns True if it was usable."""
        sv = ((assessment or {}).get("agents") or {}).get("service") or {}
        label = sv.get("label")
        if not sv.get("adapter_used") or label not in MODEL_LABEL_NAMES:
            return False
        if int(seq or 0) < self.external_seq:
            return False                                     # an older turn finishing late
        scores = sv.get("scores") if isinstance(sv.get("scores"), dict) else None
        self.external_result = {"label": label, "scores": scores, "reasoning": sv.get("reasoning"),
                                "severity_adjustment": sv.get("severity_adjustment"),
                                "label_score": sv.get("label_score"), "parsed_ok": True,
                                "recommended_services": (assessment or {}).get("recommended_services") or [],
                                "received_at": time.time()}
        self.external_seq = int(seq or 0)
        return True

    def best_model_result(self, st, reasoner) -> tuple[dict | None, str | None, bool]:
        """(result, source, fresh). The agent's own fresh result first, then the bridge's, then a stale own one."""
        own = self.model_result if (self.model_result and self.model_result.get("parsed_ok", True)
                                    and self.model_result.get("label") in MODEL_LABEL_NAMES) else None
        own_fresh = False
        if own:
            transcript, extraction, _ = model_inputs(st, reasoner)
            own_fresh = self._signature(transcript, extraction) == self.model_signature and \
                self.model_status != "running"
        if own and own_fresh:
            return own, "local", True
        if self.external_result:
            return self.external_result, "bridge", self.external_seq >= self.expected_external_seq
        if own:
            return own, "local", False
        return None, None, False

    # ------------------------------------------------------------------ combine
    def recommend(self, st, reasoner) -> dict:
        if self.primary_mode != "rules":
            res, src, fresh = self.best_model_result(st, reasoner)
            if res is not None:
                return self._recommend_model_primary(st, reasoner, res, src, fresh)
        out = self._recommend_rules_primary(st, reasoner)
        if self.primary_mode != "rules":
            why = {"disabled": "the LoRA is not running here and no bridge result has arrived",
                   "unavailable": "the LoRA is unavailable" + (f" ({self.model_error})" if self.model_error else ""),
                   }.get(self.model_status, "waiting for the first LoRA result (~25-30 s)")
            out["decided_by"] = f"rules fallback - {why}"
            out["engine"] = "V2 LoRA primary (no result yet) - rule-based cards shown meanwhile"
        else:
            out["decided_by"] = "rules (services.primary: rules)"
        return out

    def _recommend_model_primary(self, st, reasoner, res: dict, src: str, fresh: bool) -> dict:
        """The LoRA's label decides; rules supply evidence/missing info for the same services and the safety net
        may add services. Never removes the LoRA's choice."""
        r = rule_recommend(st, reasoner)
        rule_cards = {c.service: c for c in r["cards"]}
        rule_active = {c.service for c in r["cards"] if c.role in ("primary", "additional")}
        label = res["label"]
        conf = (res.get("scores") or {}).get(label) or res.get("label_score") or 0.5
        src_name = MODEL_SOURCE_NAMES.get(src, "V2 LoRA")
        reasoning = res.get("reasoning")
        notes: list[str] = []

        if label == "multiple":
            # which services: the bridge's merged set, else the rules' services (any role), else to be confirmed
            svc = [s for s in (res.get("recommended_services") or []) if s in SERVICES]
            svc = [{"fire_brigade": "fire_rescue", "rescue": "fire_rescue"}.get(s, s) for s in svc] or \
                [c.service for c in r["cards"]]
            svc = list(dict.fromkeys(svc + [s for s, _ in safety_net(st, reasoner)]))
            if len(svc) < 2:
                words = " ".join(t.text for t in st.transcript if t.speaker == "caller").lower()
                svc = list(dict.fromkeys(svc + [s for s, pat in MULTIPLE_HINTS.items() if re.search(pat, words)]))
            if len(svc) < 2:
                notes.append("The LoRA says more than one service is needed; the second service is not yet clear - "
                             "operator to decide.")
        else:
            svc = list(LABEL_SERVICES.get(label, []))

        cards: list[ServiceCard] = []
        for i, s in enumerate(svc):
            base = rule_cards.get(s)
            ev = [f'{src_name} chose "{MODEL_LABEL_NAMES[label]}"']
            if reasoning:
                ev.append(f"model reasoning (unverified): {reasoning}")
            if base:
                ev += base.evidence
            card = ServiceCard(s, SERVICES[s], "primary" if i == 0 else "additional",
                               base.reason if base else f"Recommended by the trained service model ({label})",
                               ev, float(conf), base.priority if base else ("high" if label != "unknown" else "medium"),
                               missing=list(base.missing) if base else
                               ([] if st.location.completeness == "full" else ["exact location"]),
                               source=src_name + ("; rules agree" if s in rule_active else ""),
                               model_agreement="decided by the model")
            card.decided_by = "model"
            cards.append(card)

        # safety net: hard evidence may ADD a service (never remove)
        for s, why in safety_net(st, reasoner):
            existing = next((c for c in cards if c.service == s), None)
            if existing:
                if why not in existing.evidence:
                    existing.evidence.insert(1, "also: " + why)
                continue
            base = rule_cards.get(s)
            card = ServiceCard(s, SERVICES[s], "primary" if not cards else "additional",
                               base.reason if base else why[:1].upper() + why[1:], [why] + (base.evidence if base else []),
                               max(0.7, base.confidence if base else 0.0),
                               base.priority if base else "high", missing=list(base.missing) if base else [],
                               source="rules safety net", model_agreement="added by the safety net - the model did not "
                                                                         "name this service")
            card.decided_by = "safety_net"
            cards.append(card)
            if label not in ("unknown",):
                notes.append(f"{SERVICES[s]} added by the safety net ({why}); the model chose "
                             f"'{MODEL_LABEL_NAMES[label]}'. Operator to confirm.")
        if any(c.decided_by == "safety_net" for c in cards) and label != "unknown":
            st.flag_review("safety net added a service the trained model did not choose")

        # other rule cards (e.g. conditional ambulance, provisional police) stay visible but are not recommended
        for s, c in rule_cards.items():
            if any(x.service == s for x in cards):
                continue
            if c.role == "conditional" or label == "unknown":
                c.role = "conditional" if c.role == "conditional" else "provisional"
                c.source = "rule-based (not chosen by the model)"
                c.model_agreement = "model did not choose this service"
                c.decided_by = "rules (shown only)"
                cards.append(c)

        # status
        caller_denied = st.caller_confirmed_emergency is False and not reasoner.strong_critical_events(0.35)
        chosen = [c for c in cards if c.role in ("primary", "additional")]
        if not chosen:
            if label == "unknown" and any(c.role == "provisional" for c in cards):
                status = "clarification_needed"
                expl = ("The trained model says there is not enough information yet; rule-based candidates are shown "
                        "as provisional while the agent asks more questions.")
            elif label == "unknown":
                status = "insufficient_information" if st.classification != "no_emergency_indicated" else \
                    "no_service_indicated"
                expl = ("The trained model says there is not enough information to choose a service yet."
                        if status == "insufficient_information" else
                        "No emergency is indicated and the trained model does not choose a service.")
            else:
                status, expl = "insufficient_information", "The model's choice could not be mapped to a service."
        elif caller_denied or coded_pending(st):
            status = "clarification_needed"
            for c in chosen:
                c.role = "provisional"
            expl = ("The trained model suggests the services below, but the caller has not confirmed an emergency "
                    "(or a possible coded call is not yet clarified), so they are PROVISIONAL.")
        else:
            status = "recommended"
            expl = (f"Decided by the trained service model ({src_name})"
                    + (" plus the rules safety net" if any(c.decided_by == "safety_net" for c in cards) else "")
                    + ". Awaiting human confirmation.")
        if not fresh:
            notes.append("The model's answer is based on an earlier turn; it is re-running on the newest information.")

        cards.sort(key=lambda c: ({"primary": 0, "additional": 1, "conditional": 2, "provisional": 3}[c.role],
                                  PRIORITY_ORDER[c.priority], -c.confidence))
        main = [c for c in cards if c.role in ("primary", "additional")]
        if main:
            main[0].role = "primary"
            for c in main[1:]:
                c.role = "additional"
        primary = main[0].service if main and status == "recommended" else None
        recs = []
        for c in cards:
            d = c.to_dict()
            d["decided_by"] = getattr(c, "decided_by", "rules")
            recs.append(d)
        model = self._model_view(st, reasoner)
        model.update(source=src, source_name=src_name, label=label, label_name=MODEL_LABEL_NAMES[label],
                     confidence=round(float(conf), 2), reasoning=reasoning, fresh=fresh,
                     agreement="primary (the model decides)",
                     rules_would_choose=sorted(rule_active))
        if src == "bridge":
            model.update(status="ready", scores=res.get("scores"), latency_s=None)
        decided = f"{src_name}" + (" + rules safety net" if any(c.decided_by == "safety_net" for c in cards) else "")
        result = {
            "status": status,
            "engine": "V2 LoRA primary + rules safety net",
            "decided_by": decided,
            "explanation": expl,
            "primary": primary, "primary_name": SERVICES.get(primary) if primary else None,
            "additional": [c.service for c in main[1:]] if status == "recommended" else [],
            "recommendations": recs,
            "overall_confidence": round(max((c.confidence for c in main), default=0.0), 2),
            "risk_level": r["risk_level"],
            "missing_information": list(dict.fromkeys(r["missing"] + [m for c in main for m in c.missing])),
            "human_confirmation_required": bool(recs) or status != "no_service_indicated",
            "human_confirmed": st.escalation_confirmed_by_human,
            "model": model,
            "notes": notes,
            "updated_at": time.time(),
        }
        if status in ("recommended", "clarification_needed") and st.location.completeness != "full":
            result["notes"].append("Exact location not confirmed.")
        return result

    def _recommend_rules_primary(self, st, reasoner) -> dict:
        r = rule_recommend(st, reasoner)
        cards = r["cards"]
        model = self._model_view(st, reasoner)
        notes = []
        if model["status"] == "ready" and model.get("fresh"):
            label = model["label"]
            mset = MODEL_TO_SERVICES.get(label, set())
            rule_set = {c.service for c in cards if c.role in ("primary", "additional")}
            for c in cards:
                if mset is None:          # "multiple"
                    agrees = len(rule_set) >= 2 and c.service in rule_set
                else:
                    agrees = c.service in mset
                c.model_agreement = "agrees" if agrees else "does not name this service"
                if agrees:
                    c.source = "rule-based; model agrees"
                    c.confidence = min(0.97, 1 - (1 - c.confidence) * (1 - 0.5 * model["confidence"]))
            any_set = {c.service for c in cards}            # includes provisional / conditional cards
            if label == "unknown" and rule_set:
                agreement = "model: insufficient information"
            elif mset is None:
                agreement = "agrees" if len(rule_set) >= 2 else (
                    "agrees on services; rules still require clarification" if len(any_set) >= 2 else "disagrees")
            elif not rule_set:
                if not mset:
                    agreement = "agrees"
                elif mset <= any_set:
                    agreement = "agrees on the service; rules still require clarification"
                else:
                    agreement = "disagrees"
            else:
                agreement = "agrees" if (mset and mset <= rule_set) else "disagrees"
            model["agreement"] = agreement
            if agreement == "disagrees":
                names = ", ".join(SERVICES[s] for s in sorted(rule_set)) or "no service"
                notes.append(f"The model suggests '{MODEL_LABEL_NAMES[label]}' but the rules recommend {names} - "
                             "human review required.")
                st.flag_review("service recommendation: model and rules disagree")
        else:
            for c in cards:
                c.model_agreement = {"disabled": "model disabled", "unavailable": "model unavailable",
                                     "ready": "model result outdated - re-running"}.get(model["status"], "pending")
        recs = [c.to_dict() for c in cards]
        active = [c for c in cards if c.role in ("primary", "additional")]
        overall = max((c.confidence for c in active), default=0.0)
        result = {
            "status": r["status"],
            "engine": "rule-based (transparent rules)" + (" + V2 LoRA model opinion" if self.model_enabled else ""),
            "explanation": r["explanation"],
            "primary": r["primary"], "primary_name": SERVICES.get(r["primary"]) if r["primary"] else None,
            "additional": r["additional"],
            "recommendations": recs,
            "overall_confidence": round(overall, 2),
            "risk_level": r["risk_level"],
            "missing_information": r["missing"],
            "human_confirmation_required": bool(recs) or r["status"] != "no_service_indicated",
            "human_confirmed": st.escalation_confirmed_by_human,
            "model": model,
            "notes": notes,
            "updated_at": time.time(),
        }
        if r["status"] in ("recommended", "clarification_needed") and st.location.completeness != "full":
            result["notes"].append("Exact location not confirmed.")
        return result

    def _model_view(self, st, reasoner) -> dict:
        v = {"name": "Service recommender V2 LoRA (Qwen2.5-1.5B-Instruct + adapter, reused, not retrained)",
             "status": self.model_status, "error": self.model_error}
        if self.model is not None and getattr(self.model, "status", None) in ("loading", "unavailable") and \
                self.model_status in ("not loaded", "loading"):
            v["status"] = self.model.status
            v["error"] = self.model_error or getattr(self.model, "error", None)
        res = self.model_result
        if res:
            transcript, extraction, _ = model_inputs(st, reasoner)
            fresh = self._signature(transcript, extraction) == self.model_signature
            v.update(label=res["label"], label_name=MODEL_LABEL_NAMES.get(res["label"], res["label"]),
                     confidence=round(res["scores"].get(res["label"], 0.0), 2) if res.get("scores") else None,
                     scores=res.get("scores"), reasoning=res.get("reasoning"),
                     severity=res.get("severity_adjustment"), latency_s=res.get("latency_s"),
                     parsed_ok=res.get("parsed_ok"), fresh=fresh, raw_output=res.get("raw_output"))
            if v["confidence"] is None:
                v["confidence"] = 0.5
            if v["status"] == "running":
                v["fresh"] = False
        return v
