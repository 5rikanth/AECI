import json
from pathlib import Path

from rag_retriever import load_protocols, match_protocols

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_DIR = ROOT / "knowledge_base" / "protocols"


def _ids(transcript, emergency_type="unknown", extra=None):
    return {m["protocol_id"] for m in match_protocols(
        transcript, emergency_type, load_protocols(str(PROTOCOL_DIR)), extra_categories=extra
    )}


def test_all_protocol_files_are_valid_and_have_sources():
    protocols = load_protocols(str(PROTOCOL_DIR))
    assert len(protocols) >= 17
    ids = [p["protocol_id"] for p in protocols]
    assert len(ids) == len(set(ids))
    for p in protocols:
        assert p.get("title") and p.get("category") and p.get("verification_status")
        assert p.get("sources"), p["protocol_id"]
        for src in p["sources"]:
            assert src.get("url") and src.get("publisher")


def test_hinglish_road_accident_retrieves_traffic_protocol():
    ids = _ids("Meri bike aur car ki takkar ho gayi, ek aadmi road par gira hai.", "accident")
    assert "ACC-RT-01" in ids


def test_hinglish_missing_child_retrieves_missing_person_protocol():
    ids = _ids("Mera bachcha kal se laapata hai.", "missing_person")
    assert "MIS-01" in ids


def test_hinglish_flood_retrieves_disaster_protocol():
    ids = _ids("Hamare area mein baadh aa gayi hai aur paani ghar mein ghus raha hai.", "natural_disaster")
    assert "DIS-01" in ids


def test_hinglish_trapped_person_retrieves_rescue_protocol():
    ids = _ids("Mera bhai lift mein phas gaya hai.", "trapped_person")
    assert "RES-01" in ids


def test_poisoning_and_snakebite_retrieve_medical_protocols():
    poisoning = _ids("Bachche ne galti se pesticide pee liya.", "medical_emergency")
    snakebite = _ids("Mujhe saanp ne kaat liya.", "medical_emergency")
    assert "MED-POI-01" in poisoning
    assert "MED-ANI-01" in snakebite


def test_hinglish_personal_safety_retrieves_following_protocol():
    ids = _ids("Ek aadmi mera peecha kar raha hai.", "personal_safety")
    assert "VIO-PS-01" in ids


def test_hinglish_gas_leak_retrieves_hazard_protocol():
    ids = _ids("Cylinder se gas leak ho rahi hai aur gas ki smell aa rahi hai.", "fire")
    assert "FIRE-02" in ids


def test_medical_keyword_match_does_not_return_unrelated_medical_protocols():
    ids = _ids("Mere papa ko chest pain ho raha hai.", "medical_emergency")
    assert "MED-GEN-01" in ids
    assert "MED-BR-01" not in ids
    assert "MED-CA-01" not in ids
    assert "MED-POI-01" not in ids
    assert "MED-ANI-01" not in ids


def test_unknown_normal_chat_does_not_retrieve_emergency_protocol():
    ids = _ids("Kal college aa rahe ho? Assignment complete hua?", "unknown")
    assert ids == set()


def test_silent_caller_extra_signal_keeps_silent_protocol_available():
    ids = _ids("The caller gives no response to the dispatcher.", "unknown", extra=["silent_caller"])
    assert "SIL-01" in ids


def test_contextual_covert_call_cues_retrieve_silent_caller_protocol():
    ids = _ids(
        "Dispatcher: Are you able to speak freely? Caller: Someone is listening; act normal.",
        "unknown",
    )
    assert "SIL-01" in ids
