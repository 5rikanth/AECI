"""tools/evaluate_distress.py: manifest builders, scoring loop, metrics and calibration. No downloads, no real PANNs."""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import evaluate_distress as E  # noqa: E402
import distress_agent as D  # noqa: E402
from acoustic_agent import AcousticAgent  # noqa: E402
from fakes import oracle_tagging_model  # noqa: E402


def touch(p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(b"x")


# ------------------------------------------------------------------ manifests
def test_ravdess_labels_from_filenames(tmp_path):
    for n in ("03-01-05-02-01-01-03.wav",   # angry strong, actor 3 -> distress
              "03-01-06-01-02-01-04.wav",   # fearful -> distress
              "03-01-01-01-01-01-03.wav",   # neutral -> none
              "03-01-02-02-01-02-04.wav",   # calm -> none
              "03-01-04-01-01-01-05.wav",   # sad -> excluded
              "03-01-03-01-01-01-05.wav",   # happy -> excluded
              "01-01-05-01-01-01-05.wav",   # video-only modality -> excluded
              "notes.txt"):
        touch(str(tmp_path / "Actor_03" / n))
    rows = E.build_ravdess_manifest(str(tmp_path))
    got = {os.path.basename(r["path"]): (r["label"], r["group"], r["detail"]) for r in rows}
    assert got["03-01-05-02-01-01-03.wav"] == ("distress", "ravdess_actor03", "angry/strong")
    assert got["03-01-06-01-02-01-04.wav"][0] == "distress" and got["03-01-06-01-02-01-04.wav"][2] == "fearful/normal"
    assert got["03-01-01-01-01-01-03.wav"][0] == "none" and got["03-01-02-02-01-02-04.wav"][0] == "none"
    assert len(rows) == 4


def test_esc50_manifest_picks_cry_and_listed_negatives_only(tmp_path):
    root = tmp_path / "ESC-50-master"
    (root / "meta").mkdir(parents=True)
    (root / "audio").mkdir()
    cats = [("crying_baby", 20), ("rain", 10), ("keyboard_typing", 32), ("siren", 42), ("laughing", 26), ("dog", 0)]
    with open(root / "meta" / "esc50.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "fold", "target", "category", "esc10", "src_file", "take"])
        for cat, t in cats:
            for i in range(10):
                w.writerow([f"{(i % 5) + 1}-{t}-{i}.wav", (i % 5) + 1, t, cat, "False", "x", "A"])
    rows = E.build_esc50_manifest(str(tmp_path), per_class=3)
    cats_got = {r["detail"] for r in rows}
    assert cats_got == {"crying_baby", "rain", "keyboard_typing"}            # siren/laughing/dog are NOT used as 'none'
    assert sum(r["label"] == "distress" for r in rows) == 10
    assert sum(r["detail"] == "rain" for r in rows) == 3
    assert E.build_esc50_manifest(str(tmp_path / "empty")) == []


def test_folder_manifest(tmp_path):
    touch(str(tmp_path / "distress" / "a.wav"))
    touch(str(tmp_path / "none" / "b.mp3"))
    touch(str(tmp_path / "none" / "c.txt"))
    rows = E.build_folder_manifest(str(tmp_path))
    assert sorted((r["label"], os.path.basename(r["path"])) for r in rows) == [("distress", "a.wav"), ("none", "b.mp3")]
    assert E.build_folder_manifest(str(tmp_path / "nowhere")) == []


# ------------------------------------------------------------------ scoring loop
class FakeAgent:
    def __init__(self, table):
        self.table = table

    def analyze(self, path):
        return self.table[os.path.basename(path)]


def ac(events=None, jump=None, dbfs=-25.0):
    return {"events": {"status": "ok", "data": {"detected_events": events or []}},
            "volume": {"status": "ok", "data": {"active_speech_dbfs": dbfs}},
            "silence": {"status": "ok", "data": {"speech_duration_s": 4.0, "pauses": []}},
            "speech_change": {"status": "ok", "data": {"max_jump_db": jump}}, "possible_whisper_combined": False}


def scream(score=0.8):
    return {"label": "Screaming", "category": "distress", "score": score, "peak_time": 1.0}


def test_score_manifest_runs_every_clip_and_survives_errors():
    rows = [{"path": "x/a.wav", "label": "distress", "source": "s", "group": "g1", "detail": ""},
            {"path": "x/b.wav", "label": "none", "source": "s", "group": "g2", "detail": ""},
            {"path": "x/c.wav", "label": "none", "source": "s", "group": "g3", "detail": ""}]
    agent = FakeAgent({"a.wav": ac([scream()], jump=20.0), "b.wav": ac()})     # c.wav -> KeyError inside analyze
    out = E.score_manifest(rows, agent, D.assess, log=lambda *_: None)
    assert [r["status"] for r in out] == ["ok", "ok", "error"]
    assert out[0]["level"] == "indicated" and out[0]["points"] == 5 and "distress_sound" in out[0]["cues"]
    assert out[1]["level"] == "none_detected" and out[2]["error"]


def test_real_acoustic_agent_with_oracle_scream_on_real_audio(labels, audio_dir):
    """Real Silero VAD + loudness stages on an existing test clip, a scripted 'PANNs' scream. Not real PANNs."""
    path = os.path.join(audio_dir, "A_speech_only.wav")
    scream_ag = AcousticAgent(verbose=False, tagging_model=oracle_tagging_model(labels, [("Screaming", 1.0, 3.0, 0.85)]),
                              labels=labels)
    calm_ag = AcousticAgent(verbose=False, tagging_model=oracle_tagging_model(labels, []), labels=labels)
    a = E.score_clip(scream_ag, path, D.assess)
    b = E.score_clip(calm_ag, path, D.assess)
    assert a["status"] == "ok" and "distress_sound" in a["cues"] and a["points"] >= 3
    assert b["status"] == "ok" and "distress_sound" not in b["cues"]
    assert a["points"] > b["points"]


# ------------------------------------------------------------------ metrics
def srow(label, points, level, cues="", group="g", source="s", detail="d", status="ok"):
    return {"path": "p", "label": label, "source": source, "group": group, "detail": detail, "status": status,
            "level": level, "points": str(points), "cues": cues, "context_cues": "", "max_sound_score": "0", "error": ""}


def lvl(p):
    return "indicated" if p >= 4 else "possible" if p >= 2 else "none_detected"


def separated(n=10):
    rows = []
    for i in range(n):
        rows.append(srow("distress", 5, "indicated", "distress_sound|sudden_loudness_change", group=f"d{i}"))
        rows.append(srow("none", 0, "none_detected", "", group=f"n{i}"))
    return rows


def test_perfect_separation_metrics():
    r = E.analyse(separated())
    assert r["n_assessed"] == 20 and r["n_distress"] == 10 and r["n_none"] == 10
    assert r["possible_or_above"]["recall"] == 1.0 and r["possible_or_above"]["false_alarm"] == 0.0
    assert r["indicated"]["precision"] == 1.0
    assert r["auc_points"] == 1.0
    assert r["level_table"]["indicated"] == {"distress": 10, "none": 0}
    assert r["cue_firing"]["distress_sound"] == {"distress": 1.0, "none": 0.0}


def test_no_information_gives_chance_auc_and_flags_it():
    rows = [srow(l, 2, "possible", "loud_speech", group=f"{l}{i}") for i in range(6) for l in ("distress", "none")]
    r = E.analyse(rows)
    assert r["auc_points"] == 0.5
    assert r["cue_firing"]["loud_speech"] == {"distress": 1.0, "none": 1.0}
    assert "no information" in E.render(r)


def test_false_alarms_and_misses_are_counted():
    rows = [srow("distress", 5, "indicated", group="a"), srow("distress", 0, "none_detected", group="b"),
            srow("none", 3, "possible", group="c"), srow("none", 0, "none_detected", group="d")]
    r = E.analyse(rows)
    po = r["possible_or_above"]
    assert (po["tp"], po["fn"], po["fp"], po["tn"]) == (1, 1, 1, 1)
    assert po["recall"] == 0.5 and po["false_alarm"] == 0.5
    assert r["indicated"]["fp"] == 0 and r["indicated"]["tp"] == 1


def test_not_assessed_and_unknown_labels_are_excluded_but_counted():
    rows = separated(3) + [srow("none", 0, "", status="unavailable"), srow("maybe", 3, "possible")]
    r = E.analyse(rows)
    assert r["n_total"] == 8 and r["n_assessed"] == 6 and r["n_not_assessed"] == 2


def test_empty_input_does_not_crash():
    r = E.analyse([])
    assert r["n_assessed"] == 0 and r["auc_points"] is None and r["calibration"] is None
    assert "Distress indicator evaluation" in E.render(r)


def test_sweep_is_monotone_in_recall():
    rows = [srow("distress", p, lvl(p), group=f"d{p}{i}") for i, p in enumerate([0, 1, 2, 3, 4, 5, 6])] + \
           [srow("none", p, lvl(p), group=f"n{p}{i}") for i, p in enumerate([0, 0, 1, 2, 3])]
    sw = E.analyse(rows)["sweep"]
    rec = [s["recall"] for s in sw if s["recall"] is not None]
    assert rec == sorted(rec, reverse=True)


# ------------------------------------------------------------------ calibration
def test_logistic_fit_recovers_direction_and_is_monotone():
    x = [0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 5]
    y = [0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]
    a, b = E.fit_logistic(x, y)
    assert a > 0
    ps = [E.sigmoid_p(a, b, t) for t in range(6)]
    assert ps == sorted(ps) and 0 < ps[0] < ps[-1] < 1


def test_group_folds_never_split_a_group():
    rows = [{"group": f"g{i % 7}", "y": i % 2, "points": i % 5} for i in range(70)]
    folds, k = E.group_folds(rows, 5)
    seen = {}
    for r, f in zip(rows, folds):
        assert seen.setdefault(r["group"], f) == f
    assert k == 5 and len(set(folds)) == 5


def test_calibration_is_cross_validated_and_beats_prevalence_when_signal_exists():
    rows = []
    for i in range(30):
        rows.append(srow("distress", 5 if i % 5 else 2, "indicated", group=f"d{i}"))
        rows.append(srow("none", 0 if i % 5 else 3, "none_detected", group=f"n{i}"))
    c = E.analyse(rows)["calibration"]
    assert c and c["cv_folds_by_group"] and c["n"] == 60
    assert c["brier_cv"] < c["brier_baseline_prevalence"]
    probs = list(c["points_to_probability"].values())
    assert probs == sorted(probs)
    assert 0.0 <= c["ece_cv"] <= 1.0


def test_calibration_refuses_tiny_or_single_group_sets():
    assert E.analyse(separated(2))["calibration"] is None
    one_group = [srow(l, p, lvl(p), group="same") for l, p in [("distress", 5)] * 5 + [("none", 0)] * 5]
    assert E.analyse(one_group)["calibration"] is None


def test_ece_and_brier_basics():
    assert E.brier([1.0, 0.0], [1, 0]) == 0.0
    assert E.ece([0.9] * 10, [1] * 9 + [0]) == pytest.approx(0.0, abs=1e-9)
    assert E.ece([0.9] * 10, [1] * 5 + [0] * 5) == pytest.approx(0.4)


# ------------------------------------------------------------------ report + CLI
def test_report_states_limits_and_never_claims_accuracy():
    text = E.render(E.analyse(separated()))
    for needle in ("not emergency calls", "behaviour check", "Never quote", "evidence only", "no Hindi"):
        assert needle.lower() in text.lower()


def test_report_cli_roundtrip(tmp_path, capsys):
    sp = tmp_path / "scores.csv"
    E.write_csv(str(sp), E.SCORE_COLS, separated(6))
    out = tmp_path / "rep.md"
    assert E.main(["report", "--scores", str(sp), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Distress indicator evaluation")
    assert (tmp_path / "rep.json").exists()


def test_folders_cli_and_missing_folder(tmp_path):
    touch(str(tmp_path / "c" / "distress" / "a.wav"))
    assert E.main(["folders", "--root", str(tmp_path / "c"), "--out", str(tmp_path / "m.csv")]) == 0
    assert len(E.read_csv(str(tmp_path / "m.csv"))) == 1
    assert E.main(["folders", "--root", str(tmp_path / "none_here"), "--out", str(tmp_path / "m2.csv")]) == 1
