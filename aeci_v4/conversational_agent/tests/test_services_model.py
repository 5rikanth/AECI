"""The reused V2 LoRA service model, run for real (slow: ~20 s load + ~25 s per case, ~6 GB RAM)."""
import os

import pytest

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def lora():
    from aeci_agent.services.lora_model import DEFAULT_ADAPTER, LoraServiceModel
    if not os.path.isfile(os.path.join(DEFAULT_ADAPTER, "adapter_config.json")):
        pytest.skip("service LoRA adapter not present")
    m = LoraServiceModel()
    try:
        m.load()
    except Exception as e:
        pytest.skip(f"service model cannot load here: {e}")
    return m


def converse(settings, lora, lines):
    from aeci_agent.dialogue.manager import ConversationManager
    m = ConversationManager(settings)
    m.services.model_enabled = True
    m.services.model = lora
    m.start()
    for line in lines:
        m.handle_caller_utterance(line)
    return m.refresh_services(wait_for_model=True)


def test_model_fire(settings, lora):
    rec = converse(settings, lora, ["There is a fire in my kitchen and the whole house is full of smoke."])
    mv = rec["model"]
    assert mv["status"] == "ready" and mv["fresh"] and mv["label"] == "fire_brigade", mv
    card = next(r for r in rec["recommendations"] if r["service"] == "fire_rescue")
    assert card["source"] == "rule-based; model agrees"


def test_model_accident(settings, lora):
    rec = converse(settings, lora, ["There has been a road accident. A man is injured and bleeding."])
    assert rec["model"]["label"] in ("ambulance", "multiple"), rec["model"]
    assert rec["primary"] == "ambulance"


def test_model_never_creates_cards_alone(settings, lora):
    rec = converse(settings, lora, ["I want to order two pizzas to my house.", "no"])
    assert rec["recommendations"] == []          # whatever the model says, no card without rule support
