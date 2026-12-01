"""Item 18: silence handling and microphone failure."""
import time

import numpy as np

from aeci_agent.dialogue import question_bank as QB


def test_silence_policy_escalates_without_assuming_safe(manager, settings):
    m = manager()
    m.handle_caller_utterance("Someone is trying to break in")
    c = settings.dialogue
    assert m.handle_silence(c["silence_reprompt_s"] - 1) is None
    t1 = m.handle_silence(c["silence_reprompt_s"] + 0.1)
    assert t1 and t1.text.startswith(QB.SILENCE_REPROMPT)
    assert m.handle_silence(c["silence_reprompt_s"] + 1) is None          # no repeated prompts at the same level
    t2 = m.handle_silence(c["silence_yesno_hint_s"] + 0.1)
    assert t2 and t2.text == QB.SILENCE_HINT
    t3 = m.handle_silence(c["silence_review_s"] + 0.1)
    st = m.state
    assert t3 and st.status == "needs_review" and st.human_review_required
    assert any("NOT assumed safe" in r for r in st.human_review_reasons)
    assert st.immediate_danger.value is not False                          # silence never sets "safe"
    assert not t3.end_conversation and st.status != "completed"
    # caller comes back: conversation resumes, review flag stays
    m.handle_caller_utterance("yes")
    assert st.status == "active" and st.human_review_required


def test_tapping_after_silence_hint(manager, settings):
    m = manager()
    m.handle_caller_utterance("help")
    m.handle_silence(settings.dialogue["silence_yesno_hint_s"] + 1)
    m.handle_silence(settings.dialogue["silence_yesno_hint_s"] + 1.5)
    t = m.on_nonverbal_response("tapping")
    assert t and t.text.startswith("I heard you")
    assert m.state.can_speak_freely.value is False and m.state.human_review_required


def test_mic_failure_marks_review(manager):
    m = manager()
    t = m.on_mic_failure("device unplugged")
    st = m.state
    assert st.status == "interrupted" and st.human_review_required
    assert "microphone" in t.text.lower()
    assert any("microphone failure" in r for r in st.human_review_reasons)


class BrokenMic:
    status, error, device_name, overflows = "stopped", None, "broken", 0

    def start(self):
        self.status, self.error = "error", "PortAudio error: device unavailable"
        raise RuntimeError(self.error)

    def read(self, timeout=0.5):
        return None

    def stop(self):
        pass


class DyingMic:
    """Delivers 1 s of audio then stops producing callbacks (like an unplugged USB mic)."""
    device_name, overflows = "dying", 0

    def __init__(self):
        self.status, self.error, self.n = "running", None, 0

    def start(self):
        pass

    def read(self, timeout=0.5):
        self.n += 1
        if self.n <= 10:
            return np.zeros(3200, np.float32)
        time.sleep(0.05)
        self.status, self.error = "error", "no audio received from the microphone for 3 s"
        return None

    def stop(self):
        pass


def test_engine_mic_cannot_open(settings, analyzer):
    from aeci_agent.engine.live_engine import LiveEngine
    from aeci_agent.speech.asr import NullASR
    eng = LiveEngine(settings, source=BrokenMic(), speak=False, analyzer=analyzer, asr=NullASR())
    eng.start()
    snap = eng.snapshot()
    assert snap["status"] == "error"
    assert snap["summary"]["human_review_required"]
    assert any("microphone" in e for e in snap["errors"])


def test_engine_mic_dies_midway(settings, analyzer, tmp_path):
    from aeci_agent.engine.live_engine import LiveEngine
    from aeci_agent.speech.asr import NullASR
    s = dict(settings)
    s["storage"] = {"sessions_dir": str(tmp_path)}
    eng = LiveEngine(s, source=DyingMic(), speak=False, analyzer=analyzer, asr=NullASR())
    eng.start()
    deadline = time.time() + 10
    while eng.status == "running" and time.time() < deadline:
        time.sleep(0.1)
    eng.stop(save=True)
    st = eng.manager.state
    assert eng.status == "error" and st.status == "interrupted" and st.human_review_required
    assert eng.saved_dir and (tmp_path / st.session_id / "incident_summary.json").exists()
