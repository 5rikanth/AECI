"""prosody.py, tools/extract_prosody.py, tools/analyse_prosody.py, tools/fetch_cremad.py. Synthetic signals and constructed tables only."""
import csv
import os
import random
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import prosody  # noqa: E402
import analyse_prosody as AP  # noqa: E402
import extract_prosody as EP  # noqa: E402
import fetch_cremad as FC  # noqa: E402

SR = 16000


def voice(f0=150.0, dur=2.5, vibrato_st=0.0, vib_hz=5.0, am=0.0, noise=0.0, amp=0.3, seed=0):
    t = np.arange(int(dur * SR)) / SR
    inst = f0 * 2 ** ((vibrato_st * np.sin(2 * np.pi * vib_hz * t)) / 12.0)
    phase = 2 * np.pi * np.cumsum(inst) / SR
    x = sum(np.sin(k * phase) / k for k in range(1, 8))
    x = x / np.max(np.abs(x))
    x = x * (1 + am * np.sin(2 * np.pi * 3.0 * t)) / (1 + am)
    x = amp * x + noise * np.random.default_rng(seed).standard_normal(len(t))
    return x.astype(np.float32)


def test_too_little_speech_returns_none():
    assert prosody.prosody_features(voice(dur=0.4)) is None
    assert prosody.prosody_features(np.zeros(SR * 2, np.float32)) is None


def test_pitch_variation_is_measured_in_semitones_relative_to_own_median():
    flat, wob = prosody.prosody_features(voice()), prosody.prosody_features(voice(vibrato_st=3.0))
    assert flat["f0_median_hz"] == pytest.approx(150, rel=0.05)
    assert flat["f0_std_st"] < 0.6 and wob["f0_std_st"] > 1.5 and wob["f0_range_st"] > flat["f0_range_st"] + 2
    hi = prosody.prosody_features(voice(f0=300.0))                        # same shape, different pitch: std_st unchanged
    assert hi["f0_std_st"] == pytest.approx(flat["f0_std_st"], abs=0.5) and hi["f0_median_hz"] > 250


def test_loudness_variation_is_gain_independent():
    steady, mod = prosody.prosody_features(voice()), prosody.prosody_features(voice(am=0.9))
    assert mod["db_std"] > steady["db_std"] + 2
    quiet = prosody.prosody_features(voice(amp=0.03))
    assert quiet["db_std"] == pytest.approx(steady["db_std"], abs=1.0)    # 20 dB quieter, same variation
    assert quiet["speech_level_db"] < steady["speech_level_db"] - 15      # the level itself is NOT gain independent


def test_spectral_balance_rises_with_high_frequency_content():
    dull = prosody.prosody_features(voice(noise=0.0))
    bright = prosody.prosody_features(voice(noise=0.12))
    assert bright["hf_ratio_db"] > dull["hf_ratio_db"] + 3 and bright["centroid_hz"] > dull["centroid_hz"]


def test_spans_restrict_the_measurement_to_speech_only():
    x = np.concatenate([np.zeros(SR * 2, np.float32), voice(dur=2.0), np.zeros(SR * 2, np.float32)])
    whole, spans = prosody.prosody_features(x), prosody.prosody_features(x, [(2.0, 4.0)])
    assert spans["voiced_fraction"] > whole["voiced_fraction"] + 0.2


# ---------------------------------------------------------------- analysis maths
def test_auc_known_values():
    assert AP.auc([1, 2, 3, 10, 11, 12], [0, 0, 0, 1, 1, 1]) == 1.0
    assert AP.auc([10, 11, 12, 1, 2, 3], [0, 0, 0, 1, 1, 1]) == 0.0
    assert AP.auc([5, 5, 5, 5], [0, 0, 1, 1]) == 0.5
    assert AP.auc([1, float("nan"), 3, 9], [0, 1, 0, 1]) == 1.0
    assert AP.auc([1, 2], [1, 1]) is None


def make_rows(n_actors, effect, noise, seed, gain_effect=0.0, prefix="a"):
    rnd, rows = random.Random(seed), []
    for a in range(n_actors):
        base = rnd.gauss(0, 1.0)
        for y in (0, 1):
            for k in range(6):
                r = {"y": y, "group": f"{prefix}{a}", "detail": "angry/x" if y else "neutral/x", "source": "s"}
                for f in AP.FEATURES:
                    r[f] = rnd.gauss(0, 1.0) + base * 0.3
                r["f0_std_st"] = rnd.gauss(0, noise) + effect * y + base * 0.3
                r["speech_level_db"] = rnd.gauss(0, noise) + gain_effect * y
                rows.append(r)
    return rows


def test_a_feature_that_holds_on_new_actors_is_recommended_and_noise_features_are_not():
    res = AP.analyse(make_rows(20, 2.0, 1.0, 1, prefix="d"), make_rows(20, 2.0, 1.0, 2, prefix="t"))
    assert "f0_std_st" in res["recommended"]
    assert res["features"]["f0_std_st"]["direction"] == "higher in distress"
    assert not {"db_std", "hf_ratio_db", "flatness", "centroid_hz"} & set(res["recommended"])


def test_a_dev_only_effect_that_reverses_on_test_is_not_recommended():
    res = AP.analyse(make_rows(20, 2.0, 1.0, 1, prefix="d"), make_rows(20, -2.0, 1.0, 2, prefix="t"))
    assert "f0_std_st" not in res["recommended"]


def test_gain_dependent_feature_is_never_recommended_even_if_it_separates():
    res = AP.analyse(make_rows(20, 0.0, 1.0, 1, gain_effect=3.0, prefix="d"), make_rows(20, 0.0, 1.0, 2, gain_effect=3.0, prefix="t"))
    assert res["features"]["speech_level_db"]["auc_dev"] > 0.9 and "speech_level_db" not in res["recommended"]


def test_no_test_set_never_recommends_anything():
    assert AP.analyse(make_rows(10, 2.0, 1.0, 1), [])["recommended"] == []


def test_bootstrap_interval_is_wide_for_few_actors_and_narrow_for_many():
    few = AP.actor_bootstrap_ci(make_rows(4, 1.0, 1.0, 3), "f0_std_st")
    many = AP.actor_bootstrap_ci(make_rows(40, 1.0, 1.0, 3), "f0_std_st")
    assert (few[1] - few[0]) > (many[1] - many[0]) and many[0] < AP.auc([r["f0_std_st"] for r in make_rows(40, 1.0, 1.0, 3)], [r["y"] for r in make_rows(40, 1.0, 1.0, 3)]) < many[1]


def test_report_states_limits_and_empty_recommendation_message():
    res = AP.analyse(make_rows(10, 0.0, 1.0, 1), make_rows(10, 0.0, 1.0, 2))
    text = AP.render(res)
    assert "Do not add a speech cue" in text and "not emergency calls" in text
    assert "Speech prosody features" in text


def test_analyse_cli(tmp_path):
    cols = ["path", "label", "source", "group", "detail"] + list(AP.FEATURES) + ["speech_s", "status"]

    def dump(p, rows):
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({"path": "x", "label": "distress" if r["y"] else "none", "source": r["source"], "group": r["group"],
                            "detail": r["detail"], "status": "ok", "speech_s": 2, **{f: r[f] for f in AP.FEATURES}})
    dump(tmp_path / "d.csv", make_rows(12, 2.0, 1.0, 1, prefix="d"))
    dump(tmp_path / "t.csv", make_rows(12, 2.0, 1.0, 2, prefix="t"))
    out = tmp_path / "r.md"
    assert AP.main(["--dev", str(tmp_path / "d.csv"), "--test", str(tmp_path / "t.csv"), "--out", str(out)]) == 0
    assert "f0_std_st" in out.read_text(encoding="utf-8")


# ---------------------------------------------------------------- extraction on real test audio (VAD runs, no PANNs)
def test_extract_prosody_cli_on_real_clip(tmp_path):
    import soundfile as sf
    wav = os.path.join(HERE, "tests", "audio", "A_speech_only.wav")
    ok_clip = str(tmp_path / "a.wav")
    sf.write(ok_clip, sf.read(wav)[0], 16000)
    man = tmp_path / "m.csv"
    with open(man, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "source", "group", "detail"])
        w.writerow([ok_clip, "none", "own", "g1", "x"])
        w.writerow([str(tmp_path / "missing.wav"), "none", "own", "g2", "x"])
        w.writerow([ok_clip, "none", "esc50", "g3", "x"])                   # skipped: not speech
    out = tmp_path / "f.csv"
    assert EP.main(["--manifest", str(man), "--out", str(out)]) == 0
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["status"] for r in rows][0] == "ok" and rows[1]["status"].startswith("error") and len(rows) == 2
    assert float(rows[0]["db_std"]) > 0 and float(rows[0]["speech_s"]) > 1
    assert EP.main(["--manifest", str(man), "--out", str(out)]) == 0       # resumable: reruns without redoing the good row


# ---------------------------------------------------------------- CREMA-D helper
def test_cremad_parse_and_balanced_sample(tmp_path):
    names = [f"{a}_{s}_{e}_{l}.wav" for a in (1001, 1002) for s in ("DFA", "IEO", "TIE") for e in ("ANG", "FEA", "NEU", "HAP", "SAD", "DIS")
             for l in ("XX", "HI")]
    picked = FC.sample(names, per_actor=2)
    emos = [FC.parse(n)["emotion"] for n in picked]
    assert set(emos) == {"ANG", "FEA", "NEU"} and len(picked) == 2 * 3 * 2 and emos.count("NEU") == 4
    assert FC.parse("1001_DFA_HAP_XX.wav") is None and FC.parse("junk.wav") is None      # HAP/SAD/DIS are left out
    assert FC.parse("1001_DFA_ANG_XX.wav")["actor"] == "1001"
    rows = FC.build_rows(picked, "D:/clips")
    assert {r["label"] for r in rows} == {"distress", "none"} and rows[0]["group"].startswith("cremad_actor")
    assert FC.sample(names, 2, seed=1) == FC.sample(names, 2, seed=1)


def test_cremad_from_dir(tmp_path):
    d = tmp_path / "AudioWAV"
    d.mkdir()
    for n in ("1001_DFA_ANG_XX.wav", "1001_IEO_FEA_HI.wav", "1001_DFA_NEU_XX.wav", "1001_DFA_SAD_XX.wav", "notes.txt"):
        (d / n).write_bytes(b"x" * 10)
    assert FC.main(["--from-dir", str(d), "--out", str(tmp_path)]) == 0
    rows = list(csv.DictReader(open(tmp_path / "manifest_cremad.csv", encoding="utf-8")))
    assert sorted(r["label"] for r in rows) == ["distress", "distress", "none"]
    assert FC.main(["--from-dir", str(tmp_path), "--out", str(tmp_path / "o")]) == 1
