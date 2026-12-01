import json

import pytest

from evaluate_threat_context import dataset_profile, load_dataset, make_group_split, metric_report
from threat_context_agent import ThreatContextAgent, validate_result


class FakeGenerator:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate_chat(self, messages, max_new_tokens=300):
        self.calls.append((messages, max_new_tokens))
        value = self.outputs.pop(0)
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def evidence(quote, *, actor="Other person", action="harm the caller", **extra):
    data = {"actor": actor, "action": action, "target": "Caller", "condition": None,
            "timeframe": None, "means": None, "evidence_quote": quote,
            "contextual_evidence": None}
    data.update(extra)
    return data


def classification(label, quote=None, action="harm the caller", **extra):
    data = {"classification": label, "actor": "Other person", "action": action,
            "target": "Caller", "condition": None, "timeframe": None,
            "means": None, "evidence_quote": quote, "contextual_evidence": None,
            "reason": "Mocked unit-test response."}
    data.update(extra)
    return data


def test_explicit_threat_requires_exact_quote_and_dispatcher_review():
    transcript = "Caller: He said, 'I will kill you.'"
    model = FakeGenerator([evidence("I will kill you."),
                           classification("explicit_threat", "I will kill you.", action="kill the caller")])
    result = ThreatContextAgent(model).analyze(transcript)
    assert result["classification"] == "explicit_threat"
    assert result["actor"] == "Other person"
    assert result["evidence_quote"] in transcript
    assert result["requires_dispatcher_review"] is True
    assert len(model.calls) == 2


def test_conditional_retaliation_is_an_implicit_threat_and_attributed_to_reported_person():
    transcript = 'Caller: He told me, "If you call police, I will break your legs."'
    quote = "If you call police, I will break your legs."
    model = FakeGenerator([evidence(quote, actor="He", action="break the caller's legs",
                                   condition="if the caller contacts police"),
                           classification("implicit_threat", quote, actor="He",
                                          action="break the caller's legs",
                                          condition="if the caller contacts police")])
    result = ThreatContextAgent(model).analyze(transcript)
    assert result["classification"] == "implicit_threat"
    assert result["actor"] == "He"
    assert result["condition"] == "if the caller contacts police"


@pytest.mark.parametrize("transcript, quote", [
    ("Caller: I am upset with my neighbour after an argument.", None),
    ("Caller: The song lyric says, 'I will kill you,' but it is only a song.", "I will kill you"),
    ("Caller: In the movie scene, the character says 'I will kill you.'", "I will kill you"),
])
def test_non_threat_and_quoted_hypothetical_content(transcript, quote):
    model = FakeGenerator([evidence(quote, actor=None, action=None),
                           classification("non_threat", quote, actor=None, action=None)])
    result = ThreatContextAgent(model).analyze(transcript)
    assert result["classification"] == "non_threat"
    assert result["requires_dispatcher_review"] is True


def test_ambiguous_statement_and_missing_context_can_be_uncertain():
    transcript = "Caller: You'll see what happens."
    model = FakeGenerator([evidence("You'll see what happens.", actor=None, action=None),
                           classification("uncertain", "You'll see what happens.", actor=None,
                                          action=None, reason="Meaning and target are unclear.")])
    result = ThreatContextAgent(model).analyze(transcript)
    assert result["classification"] == "uncertain"
    assert result["actor"] is None and result["action"] is None
    assert result["evidence_quote"] == "You'll see what happens."


def test_hindi_and_hinglish_quotes_are_preserved_verbatim():
    transcript = "Caller: उसने कहा, 'अगर police को call किया तो देख लेना।'"
    quote = "अगर police को call किया तो देख लेना।"
    model = FakeGenerator([evidence(quote, actor="उसने", action="possible retaliation"),
                           classification("implicit_threat", quote, actor="उसने",
                                          action="possible retaliation")])
    result = ThreatContextAgent(model).analyze(transcript)
    assert result["classification"] == "implicit_threat"
    assert result["evidence_quote"] == quote


def test_direct_baseline_uses_one_generation_without_evidence_extraction():
    transcript = "Caller: I will hurt him."
    model = FakeGenerator([classification("explicit_threat", "I will hurt him.", actor="Caller",
                                          target="him", action="hurt him")])
    result = ThreatContextAgent(model).analyze(transcript, structured=False)
    assert result["classification"] == "explicit_threat"
    assert len(model.calls) == 1


def test_invalid_extraction_json_fails_safely_without_classification_call():
    model = FakeGenerator(["{not json"])
    result = ThreatContextAgent(model).analyze("Caller: I will hurt him.")
    assert result["classification"] == "uncertain"
    assert result["error"].startswith("evidence extraction returned invalid JSON")
    assert len(model.calls) == 1


def test_invalid_classification_json_fails_safely():
    model = FakeGenerator([evidence("I will hurt him."), "{broken"])
    result = ThreatContextAgent(model).analyze("Caller: I will hurt him.")
    assert result["classification"] == "uncertain" and result["error"] == "invalid_json"


def test_non_matching_extraction_quote_stops_before_classification():
    model = FakeGenerator([evidence("I will hurt the dispatcher.")])
    result = ThreatContextAgent(model).analyze("Caller: I will hurt him.")
    assert result["classification"] == "uncertain"
    assert "exact transcript substring" in result["error"]
    assert len(model.calls) == 1


def test_non_matching_classifier_quote_is_downgraded_to_uncertain():
    transcript = "Caller: I will hurt him."
    result = validate_result(classification("explicit_threat", "I will kill him.", action="kill him"), transcript)
    assert result["classification"] == "uncertain"
    assert result["error"] == "unsupported_evidence_quote"
    assert result["requires_dispatcher_review"] is True


@pytest.mark.parametrize("response", [
    classification("explicit_threat", None),
    classification("implicit_threat", "I will hurt him.", action=None),
    classification("mystery", "I will hurt him."),
])
def test_threat_without_evidence_action_or_valid_label_fails_closed(response):
    result = validate_result(response, "Caller: I will hurt him.")
    assert result["classification"] == "uncertain"


def test_model_inference_exception_returns_reviewable_uncertain():
    class Broken:
        def generate_chat(self, messages, max_new_tokens=300):
            raise RuntimeError("mock GPU failure")
    result = ThreatContextAgent(Broken()).analyze("Caller: I will hurt him.")
    assert result["classification"] == "uncertain"
    assert "mock GPU failure" in result["error"]


def test_threatcore_csv_profile_multiline_rows_duplicates_and_group_split():
    data = 'Text,Class,Origin\n"First line\nsecond line",explicit threat,Dataset\n' \
           '" same text ",implicit threat,Generated\n' \
           '"I will hurt you",explicit,Dataset\n' \
           '"A conditional warning",implicit,Generated\n' \
           '"No threat here",non threat,Dataset\n' \
           '"Another safe text",non threat,Generated\n'
    rows = load_dataset(data)
    assert len(rows) == 6
    assert rows[0]["text"] == "First line\nsecond line"
    profile = dataset_profile(rows)
    assert profile["class_distribution"]["explicit_threat"] == 2
    assert profile["origin_distribution"] == {"original": 3, "generated": 3}
    train, test, conflicts = make_group_split(rows, 0.5, 7)
    assert conflicts == 0
    assert {r["group"] for r in train}.isdisjoint({r["group"] for r in test})


def test_conflicting_duplicate_labels_are_excluded_from_splits():
    data = "Text,Class,Origin\nSame statement,explicit threat,Dataset\n" \
           "same   statement,non threat,Generated\n" \
           "A,implicit threat,Dataset\nB,implicit threat,Generated\n" \
           "C,non threat,Dataset\nD,non threat,Generated\n"
    rows = load_dataset(data)
    _, test, conflict_rows = make_group_split(rows, 0.5, 2)
    assert conflict_rows == 2
    assert all(r["group"] != "same statement" for r in test)


def test_metrics_report_per_class_macro_f1_implicit_recall_and_uncertain_column():
    report = metric_report(["explicit_threat", "implicit_threat", "non_threat"],
                           ["explicit_threat", "uncertain", "non_threat"])
    assert report["per_class"]["explicit_threat"]["f1"] == 1
    assert report["per_class"]["implicit_threat"]["recall"] == 0
    assert report["implicit_threat_recall"] == 0
    assert report["confusion_matrix"]["implicit_threat"]["uncertain"] == 1
    assert report["macro_f1"] == pytest.approx(2 / 3)
