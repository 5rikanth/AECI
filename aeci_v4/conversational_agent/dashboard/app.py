"""AECI Emergency Intelligence Console (Streamlit).

Run:  .\\run_dashboard.ps1   (or  .venv\\Scripts\\streamlit.exe run dashboard\\app.py)
The audio engine runs in background threads inside this Streamlit process (local microphone and speakers).
"""
from __future__ import annotations

import os
import sys
import tempfile

import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import components as ui  # noqa: E402

from aeci_agent.audio.capture import MicCapture, list_input_devices  # noqa: E402
from aeci_agent.config import load_settings  # noqa: E402
from aeci_agent.engine.live_engine import LiveEngine, file_engine  # noqa: E402
from aeci_agent.engine.session_store import SessionStore  # noqa: E402

st.set_page_config(page_title="AECI Emergency Console", page_icon="🛟", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the acoustic model (PANNs Cnn14, CPU)...")
def shared_analyzer():
    from aeci_agent.acoustic.aggregator import AcousticAnalyzer
    an = AcousticAnalyzer(load_settings().acoustic)
    an.tagger.load()
    return an


@st.cache_resource(show_spinner=False)
def shared_asr():
    from aeci_agent.speech.asr import build_asr
    return build_asr(load_settings().asr)


@st.cache_resource(show_spinner=False)
def shared_service_model():
    """One copy of the ~6 GB service LoRA per Streamlit process; loads in the background on first use."""
    from aeci_agent.services.lora_model import LoraServiceModel
    m = load_settings().services["model"]
    return LoraServiceModel(m.get("adapter_path"), dtype=m.get("dtype", "float32"), threads=int(m.get("threads", 8)))


def current_engine() -> LiveEngine | None:
    return st.session_state.get("engine")


def stop_engine():
    eng = current_engine()
    if eng is not None and eng.status in ("running", "loading"):
        eng.stop(save=True)


def settings_for(use_asr: bool, use_model: bool):
    return load_settings({"asr": {"enabled": use_asr}, "services": {"model": {"enabled": use_model}}})


def attach_model(eng: LiveEngine, use_model: bool):
    if use_model:
        eng.manager.services.model = shared_service_model()


# ------------------------------------------------------------------ sidebar (controls)
with st.sidebar:
    st.header("🛟 AECI Console")
    mode = st.radio("Mode", ["Live microphone", "Upload audio file", "Saved sessions"])
    cfg = load_settings()
    speak = st.toggle("Speak responses (TTS)", value=True)
    use_asr = st.toggle("Speech recognition", value=True,
                        help="Acoustic event detection runs with or without speech recognition.")
    if (cfg.get("bridge") or {}).get("enabled") and not cfg.services["model"].get("enabled", True):
        # with the bridge on, the same LoRA runs in the older AECI on the GPU; a second CPU copy here (~6 GB RAM)
        # ran the laptop out of memory and crashed speech recognition. No toggle, so an old browser tab cannot
        # switch it back on.
        use_model = False
        st.caption("Service model (V2 LoRA): runs in the older AECI on the GPU (the agent's own CPU copy is off to "
                   "save memory).")
    else:
        use_model = st.toggle("Service model (V2 LoRA)", value=bool(cfg.services["model"].get("enabled", True)),
                              help="Adds the reused service-recommender model's opinion (~6 GB RAM, ~25 s per run on "
                                   "CPU). Rule-based recommendations are always shown.")
    if mode == "Live microphone":
        try:
            devs = list_input_devices()
        except Exception as e:
            devs = []
            st.error(f"Cannot list microphones: {e}")
        names = ["System default"] + [f"{d['index']}: {d['name']} ({d['hostapi']})" for d in devs]
        choice = st.selectbox("Microphone", names)
        dev = None if choice == "System default" else int(choice.split(":")[0])
        c1, c2 = st.columns(2)
        if c1.button("▶ Start", type="primary", width="stretch"):
            stop_engine()
            s = settings_for(use_asr, use_model)
            eng = LiveEngine(s, source=MicCapture(s.audio["capture_sr"], dev, s.audio["block_s"]), speak=speak,
                             analyzer=shared_analyzer(), asr=shared_asr() if use_asr else None)
            attach_model(eng, use_model)
            eng.start()
            st.session_state.engine = eng
        if c2.button("⏹ Stop", width="stretch"):
            stop_engine()
        ptt_cfg = cfg["audio"].get("push_to_talk") or {}
        if ptt_cfg.get("enabled"):
            st.caption(f"Push-to-talk: hold **{str(ptt_cfg.get('key', 't')).upper()}** while you speak, release to "
                       "send. Click an empty part of the page first (not a text box). Sounds are still monitored "
                       "all the time.")
        st.caption("Use a headset: laptop speakers leak the agent's voice into the microphone.")
    elif mode == "Upload audio file":
        up = st.file_uploader("Audio file", type=["wav", "flac", "mp3", "ogg", "m4a"])
        realtime = st.toggle("Play in real time", value=False, help="Off = analyse as fast as possible")
        if up is not None and st.button("▶ Analyse file", type="primary", width="stretch"):
            stop_engine()
            d = tempfile.mkdtemp(prefix="aeci_upload_")
            path = os.path.join(d, up.name)
            with open(path, "wb") as f:
                f.write(up.getbuffer())
            s = settings_for(use_asr, use_model)
            eng = file_engine(path, s, speed=1.0 if realtime else 0.0, speak=speak and realtime,
                              analyzer=shared_analyzer(), asr=shared_asr() if use_asr else None)
            attach_model(eng, use_model)
            eng.start()
            st.session_state.engine = eng
    eng = current_engine()
    if eng is not None:
        with st.expander("Testing aid: type a caller reply"):
            typed = st.text_input("Caller says", key="typed_reply")
            if st.button("Send", width="stretch") and typed:
                eng._agent(eng.manager.handle_caller_utterance(typed, None, events=eng.acoustic.snapshot()))
        if st.button("💾 Save session now", width="stretch"):
            st.success(f"Saved to {eng.save()}")
    st.divider()
    st.caption("🛡️ Academic prototype - decision support only. It never contacts emergency services or dispatches "
               "responders. Detections are evidence, not proof.")

st.markdown("## 🛟 AECI Emergency Intelligence Console · v4")

_ptt = cfg["audio"].get("push_to_talk") or {}
if mode == "Live microphone" and _ptt.get("enabled"):
    import streamlit.components.v1 as components
    from aeci_agent.audio import ptt as ptt_mod
    components.html(ptt_mod.page_script(int(_ptt.get("port", 8766)), str(_ptt.get("key", "t"))), height=0)

if mode == "Saved sessions":
    sessions = SessionStore(cfg["storage"]["sessions_dir"]).list_sessions()
    if not sessions:
        st.info("No saved sessions yet.")
    for s in sessions[:30]:
        rec = s.get("service_recommendation") or {}
        with st.expander(f"{s['session_id']} · {s['status']} · {s['classification']} · "
                         f"{s.get('emergency_type') or '-'} · services: {rec.get('primary_name') or '-'}"):
            st.json(s)
    st.stop()


def confirm_services():
    eng = current_engine()
    if eng is not None:
        eng.manager.confirm_escalation_by_human("dashboard operator")
        eng.manager.refresh_services()


@st.fragment(run_every=1.0)
def console():
    eng = current_engine()
    if eng is None:
        st.info("Press **Start** (live microphone) or upload a file in the sidebar. The agent greets the caller, "
                "listens continuously for emergency sounds and speech, asks one short question at a time, and "
                "recommends emergency services for a human operator to confirm.")
        return
    snap = eng.snapshot()
    user_errors = [e for e in snap["errors"] if "microphone" in e or "unavailable" in e]
    for e in user_errors[-2:]:
        st.error(e, icon="⚠️")
    # AECI v4 (14 Nov 2026): decision-first dispatcher layout. Same snapshot, same panels; the detailed v3 panels
    # moved into tabs under the live view (tabs, not expanders: several panels hold expanders of their own).
    st.markdown(ui.V4_CSS, unsafe_allow_html=True)
    ui.v4_header(snap)
    ui.models_banner(snap)
    ui.v4_banner(snap)
    ui.v4_tiles(snap, on_confirm=confirm_services)
    st.write("")
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        ui.v4_transcript(snap)
        ui.transcript_panel(snap)
    with right:
        ui.v4_voice(snap)
    st.write("")
    t_srv, t_old, t_inc, t_mod, t_log = st.tabs(["Service details", "Older AECI analysis", "Incident, sounds & review",
                                                  "Agents & scores", "Technical log"])
    with t_srv:
        ui.services(snap, on_confirm=confirm_services)
    with t_old:
        ui.older_analysis(snap)
        ui.voice_panel(snap)
    with t_inc:
        ui.section("A · Incident overview")
        ui.overview(snap)
        c1, c2 = st.columns([1.55, 1], gap="large")
        with c1:
            ui.analysis(snap, snap.get("state_slots", {}))
        with c2:
            ui.audio(snap)
        ui.conversation(snap)
        c3, c4 = st.columns([1.3, 1], gap="large")
        with c3:
            ui.collection(snap)
        with c4:
            ui.human_review(snap)
    with t_mod:
        ui.scores_panel(snap)
        ui.agents_panel(snap)
    with t_log:
        ui.memory_line(snap)
        ui.tech_log(snap)

console()
