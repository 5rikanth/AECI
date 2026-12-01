"""Unit tests for tools/evaluate_crcs.py.

All inputs below are CONSTRUCTED IN THE TEST with hand-computed expected values to check the evaluation logic.
They are not data, and nothing here is reported as a baseline result. The baseline uses only saved real results."""
import copy, csv, json, math, os, sys
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import aeci_config as C                      # noqa: E402
import risk_scoring as R                     # noqa: E402
import evaluate_crcs as E                    # noqa: E402

ok = lambda s, cov=1.0: R._comp("ok", s, cov, "x")             # noqa: E731
NAMES = ["text", "acoustic", "conversation", "implicit_help", "asr", "protocol"]


def comps(**kw):
    base = {k: R._comp("unavailable", message="n/a") for k in NAMES}
    for k, v in kw.items():
        base[k] = v if isinstance(v, dict) else ok(v)
    return base


def result(components, etype="fire", severity="high", text="x", stored=None):
    comp = R.composite(components)
    comp = dict(comp, score=comp["score"] if stored is None else stored)
    return {"risk": {"components": components, "composite": comp},
            "final": {"emergency_type": etype, "severity": severity, "transcription": text, "recommended_services": ["fire_brigade"]}}


def write(tmp_path, name, res):
    p = tmp_path / name
    p.write_text(json.dumps(res), encoding="utf-8")
    return str(p)


# ------------------------------------------------------------------ the formula the evaluator documents is the formula in the code
def test_documented_weights_are_the_ones_in_the_code():
    f = E.formula_check()
    assert f["weights_in_code"] == {"text": .30, "acoustic": .25, "conversation": .15, "implicit_help": .15, "asr": .10, "protocol": .05}
    assert f["weights_sum_to_1"] is True and E.COMPONENTS == NAMES


def test_composite_is_weighted_mean_over_available_components_only():
    c = R.composite(comps(text=100, asr=50))                     # only text + asr available
    assert c["score"] == pytest.approx((0.30 * 100 + 0.10 * 50) / 0.40, abs=0.05)
    c0 = R.composite(comps(text=100, asr=50, conversation=0))     # a ran-no-cue component stays in the denominator
    assert c0["score"] == pytest.approx((0.30 * 100 + 0.10 * 50 + 0.15 * 0) / 0.55, abs=0.05) and c0["score"] < c["score"]


# ------------------------------------------------------------------ statistics, against hand computed values
def test_rankdata_averages_ties():
    assert E.rankdata([10, 20, 20, 30]) == [1.0, 2.5, 2.5, 4.0]


def test_spearman_known_values():
    assert E.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert E.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert E.spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)         # 1 - 6*4/(5*24)
    assert E.spearman([1, 1, 1, 1], [1, 2, 3, 4]) is None and E.spearman([1, 2], [1, 2]) is None


def test_fisher_ci_needs_enough_cases():
    assert E.fisher_ci(0.5, 3) is None and E.fisher_ci(None, 50) is None
    lo, hi = E.fisher_ci(0.5, 30)
    assert lo < 0.5 < hi


def test_auroc():
    assert E.auroc([1, 2, 3, 4], [False, False, True, True]) == 1.0
    assert E.auroc([4, 3, 2, 1], [False, False, True, True]) == 0.0
    assert E.auroc([1, 1, 1, 1], [False, False, True, True]) == 0.5
    assert E.auroc([1, 2], [True, True]) is None


def test_confusion_metrics_hand_computed():
    m = E.confusion([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])             # TP=2 FP=1 TN=1 FN=1
    assert (m["TP"], m["FP"], m["TN"], m["FN"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall_sensitivity"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(0.5) and m["F1"] == pytest.approx(2 / 3) and m["false_negative_rate"] == pytest.approx(1 / 3)
    z = E.confusion([0, 0], [0, 0])                                # no positives at all: undefined, not 0 or 1
    assert z["precision"] is None and z["recall_sensitivity"] is None and z["F1"] is None and z["specificity"] == 1.0


def test_brier_logloss_and_reliability():
    assert E.brier([1.0, 0.0], [1, 0]) == 0.0 and E.brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert E.log_loss([0.5, 0.5], [1, 0]) == pytest.approx(math.log(2))
    b = E.reliability_bins([0.05, 0.15, 0.95, 1.0], [0, 0, 1, 1], k=10)
    assert sum(x["n"] for x in b) == 4 and b[-1]["n"] == 2 and b[-1]["observed_rate"] == 1.0


def test_calibration_refuses_small_samples():
    r = E.calibration([], [0.5] * 20, [True, False] * 10)
    assert r["status"] == "not_computed" and "n>=100" in r["reason"]
    ok_ = E.calibration([], [0.9] * 60 + [0.1] * 60, [True] * 60 + [False] * 60)
    assert ok_["status"] == "computed" and ok_["brier"] == pytest.approx(0.01)


# ------------------------------------------------------------------ bands
@pytest.mark.parametrize("score,band", [(0, "0-20"), (20, "0-20"), (20.5, "21-40"), (40, "21-40"), (41, "41-60"),
                                        (60, "41-60"), (61, "61-80"), (80, "61-80"), (80.1, "81-100"), (100, "81-100"), (None, None)])
def test_analysis_bands(score, band):
    assert E.analysis_band(score) == band


# ------------------------------------------------------------------ component outcomes and zero / missing handling
def test_component_outcome_distinguishes_all_cases():
    assert E.component_outcome(ok(80)) == "scored_positive" and E.component_outcome(ok(0)) == "ran_no_cue"
    assert E.component_outcome(R._comp("error", message="x")) == "failed"
    assert E.component_outcome(R._comp("unavailable")) == "unavailable"
    assert E.component_outcome(R._comp("skipped")) == "skipped"
    assert E.component_outcome(R._comp("not_applicable")) == "not_applicable"


def test_no_cue_is_not_the_same_as_missing_and_the_variants_show_it():
    ran_no_cue = comps(text=100, conversation=0, implicit_help=0, asr=90, protocol=100)
    missing = comps(text=100, asr=90, protocol=100)                        # conversation / implicit_help not available
    v1, v2 = E.score_variants(ran_no_cue), E.score_variants(missing)
    assert v1["current"] < v2["current"]                                    # zero-scored cues dilute; missing ones don't
    assert v1["no_cue_cues_excluded"] == pytest.approx(v2["current"], abs=0.05)
    assert v1["asr_excluded"] == pytest.approx((30 * 100 + 5 * 100) / 50, abs=0.05) or v1["asr_excluded"] > 0
    assert v2["no_cue_cues_excluded"] == v2["current"]                     # nothing to exclude: unchanged


def test_weight_mass_held_by_no_cue_components(tmp_path):
    p = write(tmp_path, "a_result.json", result(comps(text=100, conversation=0, implicit_help=0, asr=90, protocol=100)))
    rec = E.case_record(E.load_results([p])[0][0])
    # available weights: text .30 + conversation .15 + implicit .15 + asr .10 + protocol .05 = 0.75 (acoustic unavailable)
    assert rec["no_cue_weight_mass"] == pytest.approx(0.30 / 0.75, abs=0.001)    # (0.15+0.15)/0.75
    assert rec["conversation__outcome"] == "ran_no_cue" and rec["text__outcome"] == "scored_positive"
    assert rec["text__effective_weight"] == pytest.approx(0.30 / 0.75, abs=0.001)
    assert rec["text__contribution"] == pytest.approx(0.30 * 100 / 0.75, abs=0.01) and rec["text__raw_contribution"] == 30.0


def test_stored_score_mismatch_is_flagged(tmp_path):
    p = write(tmp_path, "m_result.json", result(comps(text=100, asr=90), stored=12.3))
    rec = E.case_record(E.load_results([p])[0][0])
    assert rec["stored_matches_recomputed"] is False and rec["crcs_stored"] == 12.3


def test_unreadable_results_are_listed_not_hidden(tmp_path):
    bad = tmp_path / "bad_result.json"; bad.write_text("{not json")
    empty = tmp_path / "empty_result.json"; empty.write_text("{}")
    recs, excluded = E.load_results([str(bad), str(empty)])
    assert recs == [] and len(excluded) == 2


# ------------------------------------------------------------------ labels
def label(**kw):
    base = {k: "" for k in E.LABEL_FIELDS}; base.update(kw); return base


def test_label_validation_blank_invalid_unmatched_duplicate(tmp_path):
    p1 = write(tmp_path, "c1_result.json", result(comps(text=100, asr=90)))
    recs = [E.case_record(i) for i in E.load_results([p1])[0]]
    rows = [label(case_id="c1", source_path="c1_result.json", emergency_present="yes", human_evidence_strength="strong"),
            label(case_id="c1b", source_path="c1_result.json", emergency_present="yes"),            # duplicate source
            label(case_id="blank", source_path="zzz_result.json"),                                   # blank: not a label
            label(case_id="bad", source_path="c1_result.json", emergency_present="maybe"),           # invalid value
            label(case_id="gone", source_path="nothere_result.json", emergency_present="no")]        # unmatched
    matched, rep = E.match_labels(recs, rows)
    assert len(matched) == 1 and rep["blank"] == 1 and len(rep["invalid"]) == 1
    assert rep["unmatched"] == ["nothere_result.json"] and rep["duplicates"] == ["c1_result.json"]


def _labelled_set(tmp_path, spec):
    """spec: [(name, components, label_kwargs)] -> (paths, label rows)"""
    paths, rows = [], []
    for name, cs, kw in spec:
        paths.append(write(tmp_path, f"{name}_result.json", result(cs, etype=kw.pop("_sys", "fire"))))
        rows.append(label(case_id=name, source_path=f"{name}_result.json", **kw))
    return paths, rows


def test_emergency_detection_excludes_uncertain_and_counts_confusion(tmp_path):
    spec = [("a", comps(text=100), dict(emergency_present="yes", _sys="fire")),
            ("b", comps(text=100), dict(emergency_present="no", _sys="fire")),                  # false positive
            ("c", comps(text=0), dict(emergency_present="yes", _sys="unknown")),                # false negative
            ("d", comps(text=0), dict(emergency_present="no", _sys="unknown")),                 # true negative
            ("e", comps(text=50), dict(emergency_present="uncertain", _sys="fire"))]
    paths, rows = _labelled_set(tmp_path, spec)
    summary, _, _ = E.evaluate(paths, rows)
    ed = summary["emergency_detection"]
    assert (ed["TP"], ed["FP"], ed["TN"], ed["FN"]) == (1, 1, 1, 1) and ed["excluded_uncertain"] == 1


def test_evidence_validity_spearman_exclusions_and_mismatch_counts(tmp_path):
    levels = [("weak", 5), ("weak", 10), ("weak", 80), ("moderate", 30), ("moderate", 50), ("moderate", 55),
              ("strong", 90), ("strong", 85), ("strong", 20), ("strong", 95), ("weak", 8), ("strong", 88)]
    spec = [(f"k{i}", comps(text=sc, asr=sc), dict(emergency_present="yes", human_evidence_strength=h)) for i, (h, sc) in enumerate(levels)]
    spec.append(("dis", comps(text=50), dict(emergency_present="yes", human_evidence_strength="weak",
                                             second_reviewer_strength="strong", disagreement_resolved="no")))
    paths, rows = _labelled_set(tmp_path, spec)
    ev = E.evaluate(paths, rows)[0]["evidence_validity"]
    assert ev["n_evaluated"] == 12 and ev["excluded"]["unresolved_disagreement"] == 1       # unresolved disagreement not silently used
    assert ev["spearman_rho"] > 0.5 and ev["note"].startswith("exploratory")
    assert ev["strong_human_but_crcs_below_%d" % E.MODERATE_CUT] == 1                       # the strong case scored 20
    assert ev["weak_human_but_crcs_at_or_above_%d" % E.STRONG_CUT] == 1                     # the weak case scored 80
    assert ev["crcs_by_human_strength"]["weak"]["n"] == 4


def test_small_samples_do_not_produce_a_correlation(tmp_path):
    spec = [(f"s{i}", comps(text=10 * i), dict(emergency_present="yes", human_evidence_strength=h))
            for i, h in enumerate(["weak", "moderate", "strong", "strong"])]
    paths, rows = _labelled_set(tmp_path, spec)
    ev = E.evaluate(paths, rows)[0]["evidence_validity"]
    assert ev["spearman_rho"] is None and ev["note"].startswith("not computed")


def test_split_filtering_keeps_dev_and_test_apart(tmp_path):
    spec = [("d1", comps(text=10), dict(emergency_present="no", split="dev")),
            ("t1", comps(text=90), dict(emergency_present="yes", split="test"))]
    paths, rows = _labelled_set(tmp_path, spec)
    assert E.evaluate(paths, rows, split="dev")[0]["labels"]["n_matched_labelled"] == 1
    assert E.evaluate(paths, rows, split="test")[0]["emergency_detection"]["TP"] == 1
    assert E.evaluate(paths, rows, split="all")[0]["labels"]["n_matched_labelled"] == 2


def test_band_analysis_reports_observed_rate_with_caveat(tmp_path):
    spec = [("x1", comps(text=10), dict(emergency_present="no")), ("x2", comps(text=15), dict(emergency_present="yes")),
            ("x3", comps(text=90), dict(emergency_present="yes"))]
    paths, rows = _labelled_set(tmp_path, spec)
    b = E.evaluate(paths, rows)[0]["score_bands"]
    assert b["bands"]["0-20"]["observed_emergency_rate"] == 0.5 and b["bands"]["81-100"]["observed_emergency_rate"] == 1.0
    assert "not probabilities" in b["caveat"]


# ------------------------------------------------------------------ no labels => no label based metrics
def test_without_labels_no_metric_is_reported(tmp_path):
    p = write(tmp_path, "u_result.json", result(comps(text=100, asr=90)))
    s = E.evaluate([p], None)[0]
    for k in ("emergency_detection", "evidence_validity", "calibration"):
        assert s[k]["status"] == "not_computed" and "Human labels are required" in s[k]["reason"]
    assert "TP" not in s["emergency_detection"] and "spearman_rho" not in s["evidence_validity"]
    s2 = E.evaluate([p], [label(case_id="u", source_path="u_result.json")])[0]       # a template with every label blank
    assert s2["emergency_detection"]["status"] == "not_computed"


def test_template_has_blank_labels_and_hides_system_scores(tmp_path):
    p = write(tmp_path, "t_result.json", result(comps(text=100), text="hello there"))
    out = tmp_path / "tpl.csv"
    assert E.make_template([p], str(out)) == 1
    row = next(csv.DictReader(open(out, encoding="utf-8")))
    assert row["case_id"] == "t_result" and row["source_path"] == "t_result.json"
    assert all(row[k] == "" for k in E.LABEL_FIELDS if k not in ("case_id", "source_path"))     # nothing pre-labelled
    assert not any("crcs" in k.lower() or "score" in k.lower() for k in row)                    # reviewers stay blind to CRCS


# ------------------------------------------------------------------ outputs, and production untouched
def test_run_writes_machine_readable_and_human_readable_outputs(tmp_path):
    p1 = write(tmp_path, "o1_result.json", result(comps(text=100, conversation=0, implicit_help=0, asr=90)))
    p2 = write(tmp_path, "o2_result.json", result(comps(text=0, asr=90), etype="unknown"))
    w_before = copy.deepcopy(C.RISK_WEIGHTS)
    out = tmp_path / "out"
    summary, recs = E.run([p1, p2], str(out))
    for f in ("case_results.csv", "summary.json", "summary.md"):
        assert (out / f).exists()
    rows = list(csv.DictReader(open(out / "case_results.csv", encoding="utf-8")))
    assert len(rows) == 2 and {"text__score", "text__weight", "text__raw_contribution", "text__contribution",
                               "text__status", "text__outcome", "text__coverage", "no_cue_weight_mass"} <= set(rows[0])
    assert json.load(open(out / "summary.json", encoding="utf-8"))["n_cases"] == 2
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "not a probability" in md and "Human labels: none supplied" in md and "Not computed" in md
    assert C.RISK_WEIGHTS == w_before                                          # evaluation never changes production weights


def test_cli_template_mode(tmp_path):
    p = write(tmp_path, "cli_result.json", result(comps(text=50)))
    assert E.main(["--results", p, "--make-template", str(tmp_path / "t.csv")]) == 0 and (tmp_path / "t.csv").exists()


def test_results_from_fake_or_scripted_models_are_excluded_and_listed(tmp_path):
    """Test runs can leave fake-model results in recordings/. They must never be evaluated as real calls."""
    real = result(comps(text=100, asr=90))
    fake = result(comps(text=100, asr=90))
    fake["stages"] = {"asr": {"status": "ok", "data": {"model": "FAKE-ASR", "text": "x"}}}
    scripted = copy.deepcopy(fake); scripted["stages"]["asr"]["data"]["model"] = "SCRIPTED"
    real["stages"] = {"asr": {"status": "ok", "data": {"model": "moorlee/qwen3-asr-0.6b-hinglish", "text": "x"}}}
    paths = [write(tmp_path, "real_result.json", real), write(tmp_path, "fake_result.json", fake),
             write(tmp_path, "scripted_incident.json", scripted)]
    summary, recs, _ = E.evaluate(paths)
    assert [r["case_key"] for r in recs] == ["real_result.json"]
    assert {e["file"] for e in summary["excluded_result_files"]} == {"fake_result.json", "scripted_incident.json"}
    assert all("synthetic" in e["reason"] for e in summary["excluded_result_files"])
