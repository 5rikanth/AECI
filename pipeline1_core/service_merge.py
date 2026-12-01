"""
service_merge.py

Pure helper (no torch / model imports) that turns the two independent service signals into ONE explicit list
of services, so an incident is no longer forced into a single category:

  * service adapter : the V2 LoRA's single label (it was trained to output ONE of
                      ambulance / police / fire_brigade / rescue / multiple / unknown)
  * extractor       : EmergencyExtractor's `required_services` list (each with a transcript quote), or,
                      for old-style extractor output, its single `required_service`

The adapter's "multiple" is never taken as proof of WHICH services (see the reconciliation block below).
The union is reported with provenance per service. `recommended_service` stays a single string for existing
consumers: the service name when exactly one is needed, "multiple" when two or more are (the schema's existing
value), "unknown" when none. `recommended_services` always names the actual services, so "multiple" is never
the only information.

No scoring, severity, CRCS or fusion logic lives here.
"""

CONCRETE = ("ambulance", "police", "fire_brigade", "rescue")
SCORE_THRESHOLD = 0.15     # same value the GUI already used when it had to infer services from V2 scores
SCORE_MAX = 3


def _name(value):
    return str(value).strip().lower().replace(" ", "_") if value else None


AGREE_FLOOR = 0.15      # a label scoring below this while another label dominates is treated as contradicting the scores


def adapter_agreement(label, scores):
    """Compare the adapter's generated LABEL with its own per-label SCORES. The label comes from greedy generation;
    the scores are teacher-forced log-probabilities renormalised over the 6 labels (not calibrated probabilities), so
    the two can disagree. This only REPORTS the disagreement; it never overrides the label or invents a service."""
    if not scores or not label:
        return {"status": "no_scores", "consistent": None, "label": label, "note": None}
    top, top_p = max(scores.items(), key=lambda kv: kv[1])
    lp = scores.get(label)
    consistent = label == top or (lp is not None and lp >= AGREE_FLOOR)
    note = None
    if not consistent:
        note = (f"Adapter label '{label}' (score {lp if lp is None else round(lp, 3)}) disagrees with its own per-label "
                f"scores (highest: '{top}' {top_p:.2f}). The label is greedy generation, the scores are renormalised "
                "log-probabilities; neither is a calibrated probability. Services listed come from caller-grounded "
                "evidence; the dispatcher decides.")
    return {"status": "ok", "consistent": consistent, "label": label, "label_score": lp, "top_by_score": top,
            "top_score": round(top_p, 4), "note": note}


def merge_services(extraction, adapter_label, scores=None):
    extraction = extraction or {}
    entries = {}

    def add(service, source, reason=None, evidence=None, verified=None):
        e = entries.setdefault(service, {"service": service, "sources": [], "reason": None,
                                         "evidence": None, "evidence_verified": None})
        if source not in e["sources"]:
            e["sources"].append(source)
        if reason and not e["reason"]:
            e["reason"] = reason
        if evidence and not e["evidence"]:
            e["evidence"], e["evidence_verified"] = evidence, verified

    label = _name(adapter_label)
    if label in CONCRETE:
        add(label, "service_adapter")

    listed = extraction.get("required_services")
    if isinstance(listed, list) and listed:
        for item in listed:
            if isinstance(item, dict) and _name(item.get("service")) in CONCRETE:
                add(_name(item["service"]), "extractor", item.get("reason"), item.get("evidence"),
                    item.get("evidence_verified"))
    elif _name(extraction.get("required_service")) in CONCRETE:      # old-style extractor output
        add(_name(extraction["required_service"]), "extractor")

    # The adapter's single label "multiple" only says "two or more services are needed". It does NOT say which.
    # Reconcile it with the extractor's evidence instead of trusting it or discarding it:
    #   * extractor already names >= 2 services -> nothing to add
    #   * fewer than 2 named -> look for further individual services in the adapter's OWN per-service scores
    #     (model evidence, labelled "service_scores", not transcript-grounded)
    #   * still fewer than 2 -> keep the services we can support, and FLAG the gap (multiple_unresolved) rather
    #     than silently collapsing to a single service or inventing one
    notes = []
    unresolved = False
    agreement = adapter_agreement(label, scores)
    if label == "multiple" and len(entries) < 2:
        ranked = sorted(((k, v) for k, v in (scores or {}).items() if k in CONCRETE and k not in entries),
                        key=lambda kv: -kv[1])
        for k, v in ranked[:SCORE_MAX]:
            if v >= SCORE_THRESHOLD and len(entries) < SCORE_MAX:
                add(k, "service_scores", f"adapter score {v:.2f} (inferred, not quoted from the transcript)")
        unresolved = len(entries) < 2
        if unresolved and agreement.get("consistent") is False and agreement["top_by_score"] in entries:
            # the label said "multiple" but the adapter's own scores single out a service the evidence supports:
            # report the contradiction instead of presenting an unresolved "more than one service" claim
            unresolved = False
            notes.append(agreement["note"])
        elif unresolved:
            notes.append("The service adapter indicated that more than one service is needed, but only "
                         + (entries and ", ".join(entries) or "no service")
                         + " is supported by the extracted evidence. Dispatcher should assess whether another service is needed.")

    if agreement.get("note") and agreement["note"] not in notes:
        notes.append(agreement["note"])
    details = list(entries.values())
    for e in details:       # a service with no caller-quoted evidence is flagged, never presented as established
        e["inferred_from_scores_only"] = e["sources"] == ["service_scores"]
    services = [e["service"] for e in details]
    if len(services) >= 2:
        out_label = "multiple"
    elif services:
        out_label = services[0]
    else:
        out_label = "multiple" if label == "multiple" else "unknown"   # adapter said "multiple" but nothing names them
    return {"recommended_service": out_label, "recommended_services": services, "service_details": details,
            "multiple_unresolved": unresolved, "service_notes": notes, "adapter_agreement": agreement}
