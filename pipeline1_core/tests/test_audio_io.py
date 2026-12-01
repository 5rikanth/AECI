"""Tests 1-6: device enumeration, recording, WAV validity, sample rate, mono, silence."""

import os
import subprocess
import time
import wave

import numpy as np
import pytest
import soundfile as sf

import aeci_config as C
import audio_io as A
from conftest import pulse_virtual_mic

VIRTUAL_SINK = os.environ.get("AECI_TEST_VIRTUAL_SINK")  # e.g. "virtspk" (see tools/setup_virtual_mic.sh)


def tone(sec, sr, f=440.0, amp=0.3):
    t = np.arange(int(sec * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def dominant_freq(x, sr):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / sr)[int(np.argmax(spec))]


# 1 ------------------------------------------------------------------------
def test_list_audio_devices_structure():
    res = A.list_audio_devices()
    assert res["status"] == "ok"
    for backend in ("sounddevice", "pulse"):
        st = res["data"][backend]
        assert st["status"] in ("ok", "unavailable", "error")
        if st["status"] != "ok":
            assert st["message"], "a failing backend must say why"
    sd_st = res["data"]["sounddevice"]
    if sd_st["status"] == "ok":
        for d in sd_st["data"]["devices"]:
            assert {"index", "name", "max_input_channels", "default_samplerate"} <= set(d)
            assert d["max_input_channels"] > 0


def test_missing_portaudio_is_reported(monkeypatch):
    monkeypatch.setattr(A, "_import_sounddevice", lambda: (None, "PortAudio missing (simulated)"))
    res = A.list_audio_devices()
    assert res["data"]["sounddevice"]["status"] == "unavailable"
    assert "PortAudio" in res["data"]["sounddevice"]["message"]
    rec = A.SoundDeviceRecorder()
    assert rec.start()["status"] == "unavailable"


def test_bad_device_index_gives_diagnostic():
    sd, err = A._import_sounddevice()
    if sd is None:
        pytest.skip(err)
    rec = A.SoundDeviceRecorder(device_index=9999)
    st = rec.start()
    assert st["status"] == "error"
    assert st.get("hint")


# 2 ------------------------------------------------------------------------
@pytest.mark.skipif(not (VIRTUAL_SINK and pulse_virtual_mic()),
                    reason="needs a PulseAudio virtual mic: source fed by sink $AECI_TEST_VIRTUAL_SINK")
@pytest.mark.parametrize("backend", ["sounddevice", "parec"])
def test_record_through_virtual_mic(backend, tmp_path):
    """Plays a 440 Hz tone into the virtual speaker and records it from the
    virtual mic -- exercises the real capture code end to end (software
    loopback, not a physical microphone)."""
    src = tmp_path / "tone.wav"
    sf.write(src, tone(2.5, 44100), 44100)
    device = None
    if backend == "sounddevice":
        devs = A.list_audio_devices()["data"]["sounddevice"]["data"]["devices"]
        device = next((d["index"] for d in devs if d["name"] == "pulse"), devs[0]["index"])
    rec = A.make_recorder(backend, device, C.MASTER_SR)
    assert rec.start()["status"] == "ok"
    time.sleep(0.3)
    subprocess.run(["paplay", "-d", VIRTUAL_SINK, str(src)], check=True)
    time.sleep(0.3)
    res = rec.stop()
    assert res["status"] == "ok"
    d = res["data"]
    prep = A.prepare_master_from_array(d["audio"], d["samplerate"], out_dir=str(tmp_path))
    assert prep["status"] == "ok", prep
    v = prep["data"]["validation"]
    assert v["duration_s"] >= 2.0 and not v["is_silent"]
    x = A.AudioStore(prep["data"]["master_path"]).get(16000)
    assert abs(dominant_freq(x, 16000) - 440) < 5


def test_record_audio_blocking_api(tmp_path, monkeypatch):
    """record_audio() glue with an in-memory recorder (no hardware)."""
    class Dummy:
        def start(self):
            return {"status": "ok", "data": {}}

        def stop(self):
            return {"status": "ok", "data": {"audio": tone(1.0, 48000)[:, None], "samplerate": 48000, "channels": 1}}
    monkeypatch.setattr(A, "make_recorder", lambda *a, **k: Dummy())
    res = A.record_audio(duration=0.01, out_dir=str(tmp_path))
    assert res["status"] == "ok"
    assert res["data"]["original_samplerate"] == 48000
    assert os.path.exists(res["data"]["original_path"])


# 3, 4, 5 ------------------------------------------------------------------
@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 48000])
def test_master_is_valid_16k_mono_pcm16(sr, tmp_path):
    stereo = np.stack([tone(2.0, sr, 440), tone(2.0, sr, 440, amp=0.1)], axis=1)
    res = A.prepare_master_from_array(stereo, sr, out_dir=str(tmp_path))
    assert res["status"] == "ok"
    mp = res["data"]["master_path"]
    with wave.open(mp, "rb") as w:            # stdlib parser = independent WAV check
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert abs(w.getnframes() - 32000) <= 2
    info = sf.info(mp)
    assert info.subtype == "PCM_16"
    x = A.AudioStore(mp).get(16000)
    assert abs(dominant_freq(x, 16000) - 440) < 3
    # mono = mean of channels -> amplitude (0.3+0.1)/2
    assert abs(np.max(np.abs(x)) - 0.2) < 0.01
    # original preserved untouched, at its own rate and channel count
    o = sf.info(res["data"]["original_path"])
    assert o.samplerate == sr and o.channels == 2


def test_audiostore_32k_cached(tmp_path):
    res = A.prepare_master_from_array(tone(3.0, 16000), 16000, out_dir=str(tmp_path))
    st = A.AudioStore(res["data"]["master_path"])
    a = st.get(32000)
    assert len(a) == 96000
    assert st.get(32000) is a                     # resampled once, then cached
    assert abs(dominant_freq(a, 32000) - 440) < 3


def test_prepare_from_m4a_file(audio_dir, tmp_path):
    """Compressed formats go through ffmpeg; original kept byte-identical."""
    import shutil
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    src = os.path.join(audio_dir, "sources", "speech_hinglish.wav")
    m4a = tmp_path / "call.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-c:a", "aac", str(m4a)], check=True)
    res = A.prepare_master_from_file(str(m4a), out_dir=str(tmp_path / "out"))
    assert res["status"] == "ok", res
    assert open(res["data"]["original_path"], "rb").read() == open(m4a, "rb").read()
    assert sf.info(res["data"]["master_path"]).samplerate == 16000


def test_browser_bytes_path(tmp_path):
    import io
    buf = io.BytesIO()
    sf.write(buf, tone(1.5, 48000), 48000, format="WAV")
    res = A.prepare_master_from_bytes(buf.getvalue(), "browser.wav", out_dir=str(tmp_path))
    assert res["status"] == "ok"
    assert A.prepare_master_from_bytes(b"", "x.wav", out_dir=str(tmp_path))["status"] == "error"
    bad = A.prepare_master_from_bytes(b"not audio at all", "x.wav", out_dir=str(tmp_path))
    assert bad["status"] == "error" and bad["message"]


# 6 ------------------------------------------------------------------------
def test_silent_recording_is_rejected(tmp_path):
    res = A.prepare_master_from_array(np.zeros(16000 * 3, np.float32), 16000, out_dir=str(tmp_path))
    assert res["status"] == "error"
    assert res["error_type"] == "InvalidRecording"
    assert res["data"]["validation"]["is_silent"]
    assert "No signal" in res["message"]


def test_too_short_and_clipping(tmp_path):
    short = A.prepare_master_from_array(tone(0.2, 16000), 16000, out_dir=str(tmp_path))
    assert short["status"] == "error" and "only" in short["message"]
    clipped = np.clip(tone(2, 16000, amp=3.0), -1, 1)
    v = A.validate_audio(clipped, 16000)
    assert v["valid"] and any("clipped" in i for i in v["issues"])


def test_quiet_but_real_signal_not_called_silent():
    v = A.validate_audio(tone(2, 16000, amp=0.003), 16000)   # about -50 dBFS
    assert v["valid"] and not v["is_silent"]
