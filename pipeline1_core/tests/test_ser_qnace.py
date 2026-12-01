import io, os, pickle, sys, zipfile
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ser_qnace_agent as S  # noqa: E402

REAL_BIN = "/mnt/user-data/uploads/1792415133723_pytorch_model.bin"
EM = S.EMOTIONS_DEFAULT


def fake_agent(predict):
    a = S.QnAceSERAgent(model_dir="/nonexistent")
    a.model, a._predict = object(), predict
    return a


def tone(seconds, amp, sr=16000, f=220.0):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


# ---- windowing -------------------------------------------------------------
def test_plan_windows_short_and_exact():
    assert S.plan_windows(16000 * 3) == [(0, 48000)]
    assert S.plan_windows(16000 * 8) == [(0, 128000)]


def test_plan_windows_long_covers_tail_and_caps():
    w = S.plan_windows(16000 * 20)
    assert w[0][0] == 0 and w[-1][1] == 16000 * 20 and all(e - s == 128000 for s, e in w)
    assert len(S.plan_windows(16000 * 300, max_windows=6)) == 6


def test_aggregate_and_top():
    sc = S.aggregate_scores([[1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]], EM)
    assert sc["anger"] == 0.5 and sc["neutral"] == 0.5 and abs(sum(sc.values()) - 1) < 1e-6
    assert S.top_of({"a": 0.2, "b": 0.8}) == ("b", 0.8)


# ---- checkpoint key compatibility ------------------------------------------
def test_remap_old_to_new_and_back():
    new = {"wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original0",
           "wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original1", "classifier.0.weight"}
    old_sd = {"module.wav2vec2.encoder.pos_conv_embed.conv.weight_g": 1,
              "wav2vec2.encoder.pos_conv_embed.conv.weight_v": 2, "classifier.0.weight": 3}
    assert set(S.remap_weight_norm_keys(old_sd, new)) == new
    old = {"wav2vec2.encoder.pos_conv_embed.conv.weight_g", "wav2vec2.encoder.pos_conv_embed.conv.weight_v"}
    sd = {"wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original0": 1,
          "wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original1": 2}
    assert set(S.remap_weight_norm_keys(sd, old)) == old


# ---- pickle preflight --------------------------------------------------------
@pytest.mark.skipif(not os.path.exists(REAL_BIN), reason="uploaded checkpoint not present")
def test_real_checkpoint_passes_preflight():
    r = S.scan_checkpoint_pickle(REAL_BIN)
    assert r["ok"] is True and r["flagged"] == [] and r["n_tensor_keys"] > 200


def test_malicious_pickle_is_flagged(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    p = tmp_path / "evil.bin"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("archive/data.pkl", pickle.dumps(Evil(), protocol=2))
    r = S.scan_checkpoint_pickle(str(p))
    assert r["ok"] is False and r["flagged"]


def test_non_zip_checkpoint_refused(tmp_path):
    p = tmp_path / "legacy.bin"; p.write_bytes(pickle.dumps({"a": 1}))
    assert S.scan_checkpoint_pickle(str(p))["ok"] is False


# ---- agent behaviour (stub model) ------------------------------------------
def test_unavailable_when_weights_missing():
    r = S.QnAceSERAgent(model_dir="/definitely/not/here").availability()
    assert r["status"] == "unavailable" and "QnAce" in r["message"]


def test_silence_and_short_are_not_applicable():
    a = fake_agent(lambda c: [1 / 6] * 6)
    assert a.analyze_array(np.zeros(16000 * 3, np.float32))["status"] == "not_applicable"
    assert a.analyze_array(tone(0.2, 0.3))["status"] == "not_applicable"


def test_ok_result_shape_and_scores_sum_to_one():
    a = fake_agent(lambda c: [0.05, 0.6, 0.05, 0.1, 0.1, 0.1])
    r = a.analyze_array(tone(3, 0.2))
    d = r["data"]
    assert r["status"] == "ok" and d["top_label"] == "fear" and abs(sum(d["scores"].values()) - 1) < 1e-3
    assert "Not calibrated" in d["note"] and d["behaviour_change"] is None


def test_behaviour_change_detected_across_long_call():
    a = fake_agent(lambda c: [1, 0, 0, 0, 0, 0] if np.abs(c).max() < 0.1 else [0, 1, 0, 0, 0, 0])
    wav = np.concatenate([tone(10, 0.03), tone(10, 0.4)])
    d = a.analyze_array(wav)["data"]
    assert d["behaviour_change"]["changed"] is True
    assert (d["behaviour_change"]["first_part_top"], d["behaviour_change"]["last_part_top"]) == ("anger", "fear")


def test_resamples_other_rates():
    a = fake_agent(lambda c: [0, 0, 0, 1, 0, 0])
    assert a.analyze_array(tone(3, 0.2, sr=44100, f=300), sr=44100)["data"]["top_label"] == "neutral"


def test_predict_exception_is_non_fatal():
    def boom(c): raise RuntimeError("cuda oom")
    r = fake_agent(boom).analyze_array(tone(3, 0.2))
    assert r["status"] == "error" and "cuda oom" in r["message"]


def test_missing_file_is_error_not_crash():
    assert fake_agent(lambda c: [1 / 6] * 6).analyze_file("/no/such.wav")["status"] == "error"
