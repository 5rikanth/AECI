"""
fusion_agent.py

Decision / Fusion Agent: deterministically merges every agent's structured
output into the final dispatcher-facing result. Deliberately rule-based
(no LLM call) so the merge is transparent, fast and auditable.

Inputs (all optional except transcript/extraction/service_rec):
  extraction    EmergencyExtractor JSON
  service_rec   ServiceAgent JSON
  acoustic      AcousticAgent.analyze() result (stage dicts)
  conversation  ConversationAgent.analyze() stage
  protocol      {"status": ..., "data": {"matches": [...]}}
  risk          risk_scoring.compute() result

SEVERITY (unchanged rule, updated to the new acoustic structure):
  - default: extractor severity, raised by the service agent's correction,
    then raised to at least "high" if PANNs detected a distress or hazard
    sound. "context" sounds (horn, crowd) never raise severity.
  - optional trained SeverityFusionModel (severity_model=...), with the
    rule kept alongside for ablation.
Severity is the categorical call-type urgency; the Composite Risk
Confidence Score is a separate evidence-strength indicator. Both are shown;
neither decides anything.
"""

SEVERITY_ORDER = {"unknown": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def _data(stage):
    return stage.get("data") if isinstance(stage, dict) and stage.get("status") == "ok" else None


def _events_data(acoustic):
    if not acoustic:
        return None
    ev = acoustic.get("events")
    if isinstance(ev, dict) and "status" in ev:
        return _data(ev)
    return ev  # legacy structure (flat dict)


def _more_urgent(sev_a, sev_b):
    a = SEVERITY_ORDER.get(sev_a, 0)
    b = SEVERITY_ORDER.get(sev_b, 0)
    return sev_a if a >= b else sev_b


def _rule_based_severity(extracted_sev, sev_adjustment, acoustic):
    final_severity = _more_urgent(extracted_sev, sev_adjustment) if sev_adjustment else extracted_sev
    ev = _events_data(acoustic)
    if ev and (ev.get("has_distress_sound") or ev.get("has_hazard_sound")):
        final_severity = _more_urgent(final_severity, "high")
    return final_severity


def _acoustic_notes(acoustic):
    notes = []
    if not acoustic:
        return notes
    ev = _events_data(acoustic)
    if ev:
        for g in ev.get("event_groups", []):
            if g["category"] in ("distress", "hazard"):
                notes.append(f'{g["category"].title()} sound: {g["label"]} (model p={g["score"]:.2f}) '
                             f'at {g["start_time"]:.1f}-{g["end_time"]:.1f}s.')
    elif isinstance(acoustic.get("events"), dict) and acoustic["events"].get("status") != "ok":
        notes.append(f'Background-sound analysis unavailable: {acoustic["events"].get("message", "")[:120]}')
    vol = _data(acoustic.get("volume")) or {}
    if vol.get("possible_whisper"):
        notes.append(f'Speech unusually quiet ({vol.get("active_speech_dbfs")} dBFS, possible whisper) -- '
                     "caller may be trying not to be overheard, or is far from the phone.")
    sil = _data(acoustic.get("silence")) or {}
    if sil.get("has_long_pause"):
        notes.append(f'Long pause(s) between speech, up to {sil.get("longest_pause_s")}s.')
    if sil.get("no_speech_detected"):
        notes.append("No speech detected on the line (possible silent call -- see protocol SIL-01).")
    return notes


def display_service_reasoning(final, reasoning):
    """Text the console may show for the service model's free-text reasoning. It is model-generated and unverified (it can invent
    facts the caller never said), so it is withheld while no incident is established and otherwise clearly labelled."""
    if not reasoning:
        return "none"
    if (final or {}).get("incident_established") is False:
        return "withheld (model-generated, unverified; no incident is established by the caller's words) - kept in the audit record only"
    return f'UNVERIFIED model-generated text, not from the caller: "{reasoning}"'


def dispatcher_support(final, risk, conversation, protocol):
    """Deterministic, evidence-linked recommendation text for the human dispatcher."""
    lines = []
    svc = final.get("recommended_service", "unknown")
    lines.append(f"Suggested service: {svc.replace('_', ' ').upper()}"
                 + ("" if final.get("agent_agreement", True) else f" ({final.get('agent_disagreement_summary') or 'agents disagree'})"))
    ha = final.get("help_assessment") or {}
    if ha.get("dispatcher_message"):
        lines.insert(0, ha["dispatcher_message"])
    if final.get("incident_established") is False:
        lines.append("No incident is established by the caller's own words: emergency type, severity and service are left unknown. "
                     "Ask what the caller needs help with.")
    _affirmed = {t.get("service") for t in (final.get("services_to_assess") or []) if t.get("origin") == "caller_service_affirmation"}
    if final.get("service_suggestion") and final["service_suggestion"].get("service") not in _affirmed:
        ss = final["service_suggestion"]
        lines.append(f"Service SUGGESTION only ({ss['service'].replace('_', ' ')}) - {ss['reason']}; clarify before any dispatch.")
    comp = (risk or {}).get("composite") or {}
    if comp.get("score") is not None:
        lines.append(f'{comp["name"]}: {comp["score"]:.0f}/100 ({comp["band"]}); evidence coverage '
                     f'{comp["evidence_coverage"]:.0f}%' + (" -- LOW COVERAGE, treat with caution" if comp.get("low_coverage") else ""))
    conv = _data(conversation) or {}
    if conv.get("implicit_cues"):
        lines.append("Possible indirect request for help -- consider closed yes/no questions the caller can "
                     "answer safely (e.g. 'Are you able to talk freely?'), per protocols SIL-01 / VIO-DV-01.")
    matches = ((_data(protocol) or {}).get("matches") or [])[:2]
    for m in matches:
        acts = m.get("dispatcher_actions") or []
        if acts:
            lines.append(f'Protocol {m["protocol_id"]} ({m["title"]}): {acts[0]}')
    _ta_list = sorted((final.get("services_to_assess") or []), key=lambda t: 0 if t.get("origin") == "caller_service_affirmation" else 1)
    _ss_svc = (final.get("service_suggestion") or {}).get("service")
    for ta in _ta_list[:3]:
        extra = (" The service agent's model also leaned this way (a model opinion, not evidence)."
                 if ta.get("origin") == "caller_service_affirmation" and ta.get("service") == _ss_svc else "")
        lines.append(f"Dispatcher to ASSESS {ta['service'].replace('_', ' ').upper()} (not recommended on this evidence alone): {ta['reason']}{extra}")
    lines.append("Decision: HUMAN DISPATCHER. AECI output is decision support only.")
    return lines


def _medical_support(extraction):
    """Does the CALLER-GROUNDED extraction contain a medical condition / symptom / ambulance need? (an adapter score is not)"""
    import incident_facts as IF
    for p in extraction.get("affected_people") or []:
        if p.get("symptoms") or p.get("signs"):
            return True
        if any(set(IF.concepts_in(c.get("condition", ""))) & IF.CLAIM_CONCEPTS for c in p.get("conditions") or []):
            return True
    return any(s.get("service") == "ambulance" and s.get("evidence_verified") for s in extraction.get("required_services") or [])


def fuse(transcript: str, extraction: dict, service_rec: dict, acoustic: dict = None,
         severity_model=None, conversation: dict = None, protocol: dict = None, risk: dict = None,
         asr: dict = None) -> dict:
    extracted_service = extraction.get("required_service", "unknown")
    recommended_service = service_rec.get("recommended_service", "unknown")

    # The service agent's label (and the adapter scores behind it) are a model opinion, not evidence. With NO established incident,
    # or an ambulance label with no caller-grounded medical condition / need, it is not a grounded recommendation: it is kept as a
    # clearly-marked suggestion for the dispatcher and the final service stays unknown.
    not_established = extraction.get("incident_established") is False
    service_suggestion = None
    import incident_facts as IF
    # When the model's crime label was rejected and corrected from the caller's words (incident_facts.type_corrected), a POLICE
    # recommendation that rested on that label is demoted to a suggestion unless the caller really described a crime.
    _caller_lines = [ln[2:].strip() for ln in (transcript or "").splitlines() if ln.startswith("C:")]
    _caller_said = " ".join(_caller_lines) if _caller_lines else (transcript or "")
    _police_asked = "police" in (extracted_service, recommended_service)
    if _police_asked and not not_established and extraction.get("type_corrected") and not IF.crime_stated(_caller_said) \
            and not any((s.get("service") == "police" and s.get("evidence_verified")) for s in extraction.get("required_services") or []):
        service_suggestion = {"service": "police", "status": "suggestion_requires_clarification",
                              "reason": "the caller did not describe a crime, threat or weapon, so police is not supported",
                              "basis": "extractor / service-agent label (model opinion, not evidence)",
                              "adapter_scores": service_rec.get("service_scores"),
                              "not_used_for": "recommended_service, severity, protocols, evidence strength"}
        if extracted_service == "police":
            extracted_service = "unknown"
        if recommended_service == "police":
            recommended_service = "unknown"
    if recommended_service not in ("unknown", None) and extracted_service in ("unknown", None):
        why = None
        if not_established:
            why = "no incident is established by anything the caller said"
        elif recommended_service == "ambulance" and "emergency_validation" in extraction and not _medical_support(extraction):
            why = "no caller-stated symptom, injury or ambulance need supports an ambulance"
        if why:
            service_suggestion = {"service": recommended_service, "status": "suggestion_requires_clarification",
                                  "reason": why, "basis": "service-agent label / adapter score (model opinion, not evidence)",
                                  "adapter_scores": service_rec.get("service_scores"),
                                  "not_used_for": "recommended_service, severity, protocols, evidence strength"}
            recommended_service = "unknown"

    # Service decision (unchanged): agree -> that; one unknown -> the other;
    # both concrete but different -> "multiple" and flag the disagreement.
    if extracted_service == recommended_service:
        final_service, service_conflict = extracted_service, False
    elif extracted_service == "unknown":
        final_service, service_conflict = recommended_service, False
    elif recommended_service == "unknown":
        final_service, service_conflict = extracted_service, False
    else:
        final_service, service_conflict = "multiple", True

    extracted_sev = extraction.get("severity", "unknown")
    sev_adjustment = service_rec.get("severity_adjustment")
    if not_established:                         # nothing to apply the (unchanged) severity rules to; the proposal stays in the audit
        extracted_sev, sev_adjustment = "unknown", None
    rule_based_severity = _rule_based_severity(extracted_sev, sev_adjustment, acoustic)

    model_severity, model_error = None, None
    if severity_model is not None:
        try:
            model_severity = severity_model.predict(extracted_sev, acoustic)
        except Exception as e:  # noqa: BLE001 -- recorded in output, rule-based fallback used
            model_error = str(e)
    final_severity = model_severity if model_severity is not None else rule_based_severity
    severity_source = "trained_model" if model_severity is not None else "rule_based"

    acoustic_notes = _acoustic_notes(acoustic)
    if model_error:
        acoustic_notes.append(f"Trained severity model failed, used rule-based fallback: {model_error}")

    info = []
    if extraction.get("additional_information"):
        info.append(str(extraction["additional_information"]))
    # The service agent's free-text reasoning is a SECONDARY opinion. It is shown in its own field
    # (service_agent_opinion), checked against the canonical facts, and never mixed into additional_information.
    if service_conflict:
        info.append(f"Note: extractor suggested '{extracted_service}', service agent recommended "
                    f"'{recommended_service}' -- dispatching both.")
    info.extend(acoustic_notes)

    opinion = None
    if service_rec.get("reasoning") or sev_adjustment:
        import incident_facts as IF
        facts = dict(extraction, severity_rule_based=rule_based_severity)
        val = IF.validate_narrative(service_rec.get("reasoning") or "", facts)
        opinion = {"reasoning": service_rec.get("reasoning"), "suggested_severity": sev_adjustment,
                   "unverified_model_text": True,
                   "label": "UNVERIFIED model-generated reasoning - not said by the caller, not caller-grounded",
                   "status": "secondary suggestion - not part of the canonical facts and not used to write them",
                   "consistent_with_caller_evidence": val["consistent"], "validation": val}
        if not val["consistent"]:
            opinion["status"] = ("INCONSISTENT with the caller-grounded facts - shown for audit only; not used for services, "
                                 "severity or the incident narrative")
        if sev_adjustment and SEVERITY_ORDER.get(sev_adjustment, 0) < SEVERITY_ORDER.get(rule_based_severity, 0):
            opinion["severity_note"] = (f"suggested severity '{sev_adjustment}' is lower than the rule-based '{rule_based_severity}'; "
                                        "rule-based severity is kept")

    # ONE agreement answer, with its parts: extractor vs service agent, the adapter's label vs its own scores, and whether the
    # service agent's free-text reasoning is consistent with the caller-grounded facts. None of them can contradict the headline.
    adapter = service_rec.get("adapter_agreement") or {}
    parts = {"extractor_vs_service_agent": not service_conflict,
             "adapter_label_vs_scores": adapter.get("consistent"),
             "service_agent_reasoning_consistent": (opinion or {}).get("consistent_with_caller_evidence")}
    why = []
    if service_conflict:
        why.append(f"extractor said '{extracted_service}', service agent '{recommended_service}'")
    if adapter.get("consistent") is False:
        why.append(f"adapter label '{adapter.get('label')}' contradicts its own highest score '{adapter.get('top_by_score')}'")
    if parts["service_agent_reasoning_consistent"] is False:
        why.append("service-agent reasoning is not supported by the caller's words")
    overall_agree = not why

    final = {
        "transcription": transcript,
        "emergency_type": extraction.get("emergency_type", "unknown"),
        "severity": final_severity,
        "location": extraction.get("location"),
        "people_involved": extraction.get("people_involved"),
        "symptoms": extraction.get("symptoms"),
        "injuries": extraction.get("injuries"),
        "additional_information": " | ".join(info) if info else None,
        "recommended_service": final_service,
        "agent_agreement": overall_agree,
        "agent_agreement_detail": dict(parts, overall=overall_agree, problems=why,
                                       note="services are taken from caller-grounded evidence, never from the adapter label alone"),
        "agent_disagreement_summary": "; ".join(why) or None,
        "kb_source_category": service_rec.get("source_category"),
        "kb_fallback_search_used": service_rec.get("used_fallback_kb_search", False),
        "service_adapter_used": service_rec.get("adapter_used"),
        "acoustic_notes": acoustic_notes,
        "acoustic_analysis": acoustic if acoustic else None,
        "severity_source": severity_source,
        "severity_text_only": _more_urgent(extracted_sev, sev_adjustment) if sev_adjustment else extracted_sev,
        "severity_rule_based": rule_based_severity,
        "severity_trained_model": model_severity,
        "asr_language": (_data(asr) or {}).get("language"),
    }
    if opinion is not None:
        final["service_agent_opinion"] = opinion
        if not_established:
            opinion["status"] = ("AUDIT ONLY - no incident is established by the caller's words; this reasoning is not used for services, "
                                 "severity or the narrative" + (" (and it is INCONSISTENT with the caller-grounded facts)"
                                                                if not opinion.get("consistent_with_caller_evidence") else ""))
    if service_suggestion:
        final["service_suggestion"] = service_suggestion
    for k in ("incident_established", "emergency_validation", "model_proposal"):
        if k in extraction:
            final[k] = extraction[k]
    final["emergency_classification"] = {
        "emergency_type": final["emergency_type"], "severity": final_severity,
        "status": ("unestablished" if not_established else "established" if final["emergency_type"] not in ("unknown", None, "other")
                   else "no_type_claimed"),
        "note": ("No incident is supported by the caller's statements; type / severity / service are left unknown and the "
                 "model's proposal is kept in model_proposal for audit." if not_established else None)}
    if extraction.get("incident_summary") or extraction.get("additional_information"):
        final["incident_summary"] = extraction.get("additional_information")
    for k in ("affected_people", "required_services", "vehicle_details", "occupant_count", "unverified_claims",
              "assessment_prompts", "services_to_assess", "hazard_status", "location_details", "caller_role", "confirmed_by_answer"):
        if k in extraction and k not in final:
            final[k] = extraction[k]
    if risk is not None:
        final["risk_confidence"] = risk.get("composite")
        meas = (final["risk_confidence"] or {}).get("measurements") if isinstance(final["risk_confidence"], dict) else None
        if isinstance(meas, dict):          # severity is reported next to, never derived from, the two evidence measurements
            meas["severity"] = {"value": final_severity, "label": {"unknown": "Unknown", "low": "Low", "medium": "Moderate",
                                                                   "high": "High", "critical": "Critical"}.get(final_severity),
                                "source": f"{severity_source} (unchanged; independent of evidence strength and extraction confidence)"}
        final["risk_components"] = risk.get("components")
    if protocol is not None:
        final["protocol_matches"] = (_data(protocol) or {}).get("matches", [])
    if conversation is not None:
        c = _data(conversation) or {}
        final["conversation_cues"] = c.get("conversation_cues", [])
        final["implicit_cues"] = c.get("implicit_cues", [])
    if conversation is not None:
        import implicit_help_agent as IHA
        ch = ((_data(conversation) or {}).get("deterministic") or {}).get("contextual_help") or {}
        final["help_assessment"] = IHA.adjudicate(ch, not not_established and final["emergency_type"] not in ("unknown", None, "other"))
        # A yes to "do you need the police / ambulance / fire brigade?", or a confirmed weapon, is surfaced as a service the dispatcher
        # should ASSESS (caller-stated evidence; no emergency type, severity or recommended service is set, nothing is dispatched).
        _extra = IHA.service_assessments(final["help_assessment"], (ch or {}).get("level") or "none",
                                         final.get("services_to_assess"), final.get("required_services"))
        if _extra:
            final["services_to_assess"] = list(final.get("services_to_assess") or []) + _extra
    final["dispatcher_support"] = dispatcher_support(final, risk, conversation, protocol)
    return final
