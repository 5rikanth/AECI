#!/usr/bin/env python3
"""
REAL-MODEL check for the victim-extraction and multi-service fix.  NOT part of pytest.

Run this on the machine that has the GPU, Qwen2.5-1.5B-Instruct and the V2 LoRA:

    set AECI_V2_ADAPTER=D:\\Final_year_project\\claude_finetune\\service_recommender_v2_lora     (if not next to the code)
    python tests\\run_victim_service_real_check.py

It loads the REAL EmergencyExtractor and ServiceAgent, runs the five scenarios through extract -> recommend ->
fuse, prints the structured output and PASS/FAIL per expectation. The pytest suite cannot do this because it
scripts the model's answers; this script is the only thing that measures the actual model.
Exit code 1 if any expectation fails.
"""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

SCENARIOS = {
    "1. exact reported transcript": (
        "हैलो एक बिल्डिंग के बेसमेंट में एक loud blast हुआ और glass टूटने की आवाज भी आई थी और बहुत सरा smoke आ रहा है "
        "एक आदमी बेहोश पड़ा है और नीचे पसा हुआ है और साँस लेने में दिक्कत हो रही है मुझे मदद चाहिए", "blast"),
    "2. fire, no medical victim": ("ghar mein aag lag gayi hai jaldi fire brigade bhejo", "fire_only"),
    "3. medical, no fire": ("मेरे पिताजी को सीने में दर्द हो रहा है और वो बेहोश हो गए हैं जल्दी ambulance भेजिए", "medical_only"),
    "4. fire + unconscious person with breathing difficulty":
        ("गोदाम में आग लगी है एक औरत बेहोश है और उसे सांस लेने में तकलीफ है", "fire_medical"),
    "5. normal conversation": ("hello कल की meeting कितने बजे है", "normal"),
}


def _all_text(extraction):
    return " ".join(str(extraction.get(k) or "") for k in ("injuries", "people_involved", "additional_information")).lower()


def check(kind, extraction, rec, final):
    """Return [(description, passed)]. Every expectation is reported individually."""
    svcs = set(rec.get("recommended_services") or [])
    people = extraction.get("affected_people") or []
    conds = [c["condition"].lower() for p in people for c in p.get("conditions", [])]
    info = (extraction.get("additional_information") or "").lower()
    r = []
    if kind == "blast":
        r += [("victim is not 'the caller'", "caller" not in (extraction.get("people_involved") or "").lower()),
              ("one affected person reported", len(people) == 1),
              ("unconsciousness is a separate condition", any("unconscious" in c or "faint" in c for c in conds)),
              ("breathing difficulty is a SEPARATE condition of that person", any("breath" in c for c in conds)),
              ("breathing is not attributed to the caller in additional_information",
               not ("caller" in info and "breath" in info)),
              ("fire_brigade AND ambulance both listed in recommended_services", {"fire_brigade", "ambulance"} <= svcs),
              ("adapter 'multiple' did not collapse to a single service", len(svcs) >= 2 or rec.get("multiple_unresolved")),
              ("hazards kept (blast/glass/smoke in additional_information)", any(w in info for w in ("blast", "glass", "smoke"))),
              ("location says basement (not 'base')", "basement" in (extraction.get("location") or "").lower()),
              ("no extracted claim left unverified in the summary",
               all(p.get("evidence_verified") is not False for p in people if p["description"] in (extraction.get("people_involved") or "")))]
    elif kind == "fire_only":
        r += [("fire_brigade recommended", "fire_brigade" in svcs), ("no ambulance", "ambulance" not in svcs),
              ("no victim invented", not (extraction.get("people_involved") or extraction.get("injuries")))]
    elif kind == "medical_only":
        r += [("ambulance recommended", "ambulance" in svcs), ("no fire_brigade", "fire_brigade" not in svcs),
              ("chest pain is kept as chest pain", any(("chest" in c or "heart" in c) for c in conds)),
              ("chest pain NOT changed into dizziness", not any("dizz" in c for c in conds)),
              ("unconsciousness captured separately", any("unconscious" in c or "faint" in c for c in conds))]
    elif kind == "fire_medical":
        woman = [p for p in people if any(w in p["description"].lower() for w in ("woman", "lady", "female", "she"))]
        r += [("fire_brigade AND ambulance recommended", {"fire_brigade", "ambulance"} <= svcs),
              ("the WOMAN is the unconscious person", any(any("unconscious" in c["condition"].lower() for c in p["conditions"]) for p in woman)),
              ("caller is not described as unconscious/affected", "caller" not in (extraction.get("people_involved") or "").lower()),
              ("breathing difficulty captured separately", any("breath" in c for c in conds))]
    elif kind == "normal":
        r += [("no services recommended", not svcs), ("emergency_type unknown", extraction.get("emergency_type") == "unknown"),
              ("no victim invented", not people)]
    return r


def main():
    import aeci_config as C
    from emergency_processor import EmergencyExtractor, print_env_info
    from fusion_agent import fuse
    which = os.environ.get("AECI_CHECK_SERVICE_AGENT", "gui")      # "gui" = service_agent.py (what gui_app.py runs)
    if which == "enhanced":
        from service_agent_enhanced import ServiceAgent
    else:
        from service_agent import ServiceAgent
    print_env_info()
    ex = EmergencyExtractor(os.environ.get("EMERGENCY_MODEL", C.BASE_LLM))
    agent = ServiceAgent(ex, kb_dir=C.KB_DIR) if which != "enhanced" else ServiceAgent(ex)
    failed = 0
    print(f"\nservice agent under test: {'service_agent.py (gui_app.py path)' if which != 'enhanced' else 'service_agent_enhanced.py'}")
    print("adapter folder searched/used:", getattr(agent, "adapter_path", None))
    ok_adapter = bool(getattr(agent, "adapter_used", False))
    print(("  PASS  " if ok_adapter else "  FAIL  ") + "V2 service LoRA is loaded", getattr(agent, "adapter_note", "") or "")
    failed += (not ok_adapter)
    ok_leak = ex._adapter_host is getattr(agent, "model", None)
    print(("  PASS  " if ok_leak else "  FAIL  ") + "extractor disables the service adapter for its own calls")
    failed += (not ok_leak)
    for title, (text, kind) in SCENARIOS.items():
        extraction = ex.extract(text)
        rec = agent.recommend(text, extraction)
        final = fuse(text, extraction, rec)
        print("\n" + "=" * 78 + f"\n{title}\n{text}\n" + "-" * 78)
        print(json.dumps({"extraction": extraction, "adapter_label": rec.get("adapter_label"),
                          "recommended_service": rec["recommended_service"],
                          "recommended_services": rec["recommended_services"],
                          "service_details": rec.get("service_details"),
                          "multiple_unresolved": rec.get("multiple_unresolved"),
                          "final_service": final["recommended_service"]}, ensure_ascii=False, indent=1))
        for desc, ok in check(kind, extraction, rec, final):
            print(("  PASS  " if ok else "  FAIL  ") + desc)
            failed += (not ok)
    print(f"\n{'ALL CHECKS PASSED' if not failed else str(failed) + ' CHECK(S) FAILED'} (real model, {len(SCENARIOS)} scenarios)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
