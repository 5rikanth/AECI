"""
QnAce SER: REAL checkpoint tests (skipped unless the original package is present; point QNACE_MODEL_DIR at it, or place it in ./qnace_model).
These load the actual 381 MB pytorch_model.bin and run actual inference - on whatever device the machine has (CPU here; the RTX 3050 run
is only claimed when the 'gpu' field of the load info says so).  Plus pure device-selection tests that always run.
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
import ser_qnace_agent as S                                    # noqa: E402

CANDIDATES = [os.environ.get("QNACE_MODEL_DIR"), os.path.join(HERE, "qnace_model"), "/mnt/user-data/uploads/ESR"]
MODEL_DIR = next((d for d in CANDIDATES if d and os.path.isfile(os.path.join(d, "pytorch_model.bin"))), None)
real = pytest.mark.skipif(MODEL_DIR is None, reason="QnAce package (pytorch_model.bin) not present")
AUDIO = os.path.join(HERE, "tests", "audio")


def test_device_resolution():
    assert S.resolve_device(None, True) == "cuda" and S.resolve_device("auto", False) == "cpu"
    assert S.resolve_device("cuda", False) == "cpu" and S.resolve_device("cuda:0", True) == "cuda:0" and S.resolve_device("cpu", True) == "cpu"


def test_default_device_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("QNACE_DEVICE", "cpu")
    assert S.QnAceSERAgent(model_dir="/nonexistent").device_requested == "cpu"
    monkeypatch.delenv("QNACE_DEVICE")
    assert S.QnAceSERAgent(model_dir="/nonexistent").device_requested == "auto"


def test_cuda_oom_falls_back_to_cpu_and_says_so(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)      # no GPU here: let the "cuda" move be a no-op

    class Boom(torch.nn.Module):
        calls = 0
        def forward(self, x):
            Boom.calls += 1
            if Boom.calls == 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return torch.zeros(1, 6)
    a = S.QnAceSERAgent(model_dir="/x", device="cpu")
    a._torch, a.model, a.device = torch, Boom(), "cuda"
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    p = a._predict(np.zeros(16000, dtype=np.float32))
    assert len(p) == 6 and abs(sum(p) - 1) < 1e-5 and a.device == "cpu" and "out of memory" in a.load_info["device_note"]


@real
class TestRealCheckpoint:
    @pytest.fixture(scope="class")
    def agent(self):
        a = S.QnAceSERAgent(model_dir=MODEL_DIR)
        st = a.availability()
        assert st["status"] == "ok", st
        return a

    def test_checkpoint_structure_and_labels(self):
        torch = pytest.importorskip("torch")
        ck = torch.load(os.path.join(MODEL_DIR, "pytorch_model.bin"), map_location="cpu", weights_only=True)      # safe unpickler
        assert set(ck) == {"model_state_dict", "emotions", "config"}
        cfg = json.load(open(os.path.join(MODEL_DIR, "config.json")))
        labels = [cfg["id2label"][str(i)] for i in range(cfg["num_labels"])]
        assert labels == ck["emotions"] == ["anger", "fear", "happy", "neutral", "sad", "surprise"]
        assert ck["model_state_dict"]["classifier.12.weight"].shape[0] == cfg["num_labels"] == 6

    def test_strict_load_into_emotionmodel_and_labels_reach_the_output(self, agent):
        assert agent.emotions == ["anger", "fear", "happy", "neutral", "sad", "surprise"]
        assert agent.load_info["pickle_preflight"]["ok"] and agent.load_info["construction"] in ("offline_from_config", "network_from_pretrained")

    @pytest.mark.parametrize("clip", ["A_speech_only.wav", "F_speech_rain_noise.wav", "D_speech_shout_proxy.wav"])
    def test_actual_inference_on_recordings(self, agent, clip):
        r = agent.analyze_file(os.path.join(AUDIO, clip))
        assert r["status"] == "ok", r
        d = r["data"]
        assert list(d["scores"]) == agent.emotions and abs(sum(d["scores"].values()) - 1) < 0.01
        assert d["top_label"] in agent.emotions and d["top_score"] == max(d["scores"].values()) and d["windows"]
        assert "not a distress or emergency probability" in d["note"]

    def test_inference_is_deterministic(self, agent):
        a = agent.analyze_file(os.path.join(AUDIO, "A_speech_only.wav"))["data"]["scores"]
        b = agent.analyze_file(os.path.join(AUDIO, "A_speech_only.wav"))["data"]["scores"]
        assert a == b

    def test_silence_is_not_scored(self, agent):
        assert agent.analyze_array(np.zeros(16000 * 3, dtype=np.float32))["status"] == "not_applicable"

    def test_ser_reaches_the_incident_as_evidence_only(self, agent):
        """PIPELINE-LEVEL: a real clip through IncidentSession with the REAL SER agent and a stub ASR/VAD.  SER output is attached to the
        turn and to final['ser_evidence']; it must not change emergency type, severity or service."""
        import audio_io
        import incident_session as IS
        from test_panel_fixes import StubVADAcoustic, RecordingASR, mk
        prep = audio_io.prepare_master_from_file(os.path.join(AUDIO, "A_speech_only.wav"))["data"]
        base = IS.IncidentSession(mk(RecordingASR("a man has chest pain"), StubVADAcoustic([(0.5, 6.0)])), save=False)
        base.add_caller_audio(prep, "speech")
        s = IS.IncidentSession(mk(RecordingASR("a man has chest pain"), StubVADAcoustic([(0.5, 6.0)])), ser_agent=agent, save=False)
        s.add_caller_audio(prep, "speech")
        f = s.result["final"]
        assert s.meta[-1]["ser"]["status"] == "ok" and f["ser_evidence"]["status"] == "ok" and s.model_calls["ser"] == 1
        assert f["ser_by_turn"][0]["turn"] == 1
        b = base.result["final"]
        for k in ("emergency_type", "severity", "recommended_service"):
            assert f.get(k) == b.get(k), k
