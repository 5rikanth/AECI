"""
gui_app.py -- AECI dispatcher console (canonical GUI)

    streamlit run gui_app.py

Consolidates gui_app.py / gui_app_fixed.py / Gui_app_2.py (now in legacy/)
into one app on top of aeci_pipeline.AECIPipeline. Dark dispatch-console
styling; the dashboard layout (header status dot, metric tiles, audio card,
processing timeline) is visually modelled on legacy/Gui_app_2.py, but every
value shown comes from the current pipeline result -- nothing is simulated.

Call input options
  * Browser microphone (st.audio_input) -- records in the browser; on WSL
    this reaches the Windows mic directly and is the most reliable choice.
  * Server microphone (sounddevice/PortAudio) -- pick the device by index.
  * PulseAudio (parec) -- pick the source (e.g. RDPSource on WSLg).
  * Audio file upload, or a bundled sample call.
  * Typed transcript / D:-C: dialogue (text agents only).

AECI is assistive: every panel shows evidence and its source. The
Composite Risk Confidence Score is evidence strength, not a probability.
No per-service confidence percentages are shown: the service agent does
not produce a legitimate one.

UI TEST MODE: AECI_FAKE_MODELS=1 streamlit run gui_app.py replaces the
three large models with fixed stand-ins (tests/fakes.py). A red banner is
shown on every page in that mode. Never use it for a demo of results.
"""

import glob
import html
import json
import os
import sys
import time
from datetime import datetime

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import aeci_config as C  # noqa: E402
import audio_io  # noqa: E402
import risk_scoring  # noqa: E402
from incident_session import IncidentSession  # noqa: E402
import followup_support as FU  # noqa: E402

FAKE_MODE = os.environ.get("AECI_FAKE_MODELS") == "1"
SAMPLE_DIR = os.path.join(C.PROJECT_DIR, "tests", "audio")

st.set_page_config(page_title="AECI - Dispatcher Support", layout="wide", page_icon="🚨",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
:root { --bg:#0a0e14; --card:#12161f; --inset:#0e1219; --border:#232a36; --txt:#e6e8eb; --muted:#8b93a1;
  --red:#dc2626; --red-bg:rgba(220,38,38,.12); --amber:#f59e0b; --amber-bg:rgba(245,158,11,.12);
  --green:#22c55e; --green-bg:rgba(34,197,94,.12); --blue:#3b82f6; --blue-bg:rgba(59,130,246,.12); }
.stApp { background:var(--bg); color:var(--txt); }
.block-container { max-width:1400px; margin:0 auto; padding-top:3.5rem; padding-bottom:3rem; }
[data-testid="stVerticalBlockBorderWrapper"] { background:var(--card); border-color:var(--border) !important;
  border-radius:10px; }
.stButton>button { border-radius:6px; font-weight:600; }

.hdr { display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap;
  padding:16px 20px; background:var(--card); border:1px solid var(--border); border-radius:10px; margin-bottom:16px; }
.hdr-title { font-size:22px; font-weight:700; letter-spacing:1px; }
.hdr-sub { font-size:12px; color:var(--muted); margin-top:2px; }
.hdr-right { text-align:right; font-size:12px; color:var(--muted); line-height:1.7; }
.hdr-state { font-weight:700; letter-spacing:1px; color:var(--txt); }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; vertical-align:middle;
  animation:pulse 2s infinite; }
.dot-green { background:var(--green); box-shadow:0 0 6px var(--green); }
.dot-amber { background:var(--amber); box-shadow:0 0 6px var(--amber); }
.dot-red { background:var(--red); box-shadow:0 0 6px var(--red); animation-duration:1s; }
@keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.45; } }
.hdr-issues { margin-top:4px; }
.hdr-issues .badge { font-size:10px; padding:2px 7px; margin:2px 0 2px 4px; }

.sec { font-size:11px; font-weight:700; letter-spacing:1.2px; text-transform:uppercase; color:var(--muted);
  margin:22px 0 8px 0; border-bottom:1px solid var(--border); padding-bottom:4px; }
.card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:10px; }
.card-h { font-size:10px; font-weight:700; letter-spacing:1px; text-transform:uppercase; color:var(--muted); margin-bottom:10px; }
.row { display:flex; justify-content:space-between; gap:12px; padding:6px 0; border-bottom:1px solid var(--border); font-size:13px; }
.row:last-child { border-bottom:none; }
.lbl { color:var(--muted); } .val { color:var(--txt); font-weight:500; text-align:right; max-width:70%; }
.badge { display:inline-block; padding:4px 10px; border-radius:4px; font-weight:700; font-size:12px; margin-right:6px; }
.b-red { background:var(--red-bg); color:var(--red); border:1px solid var(--red); }
.b-amber { background:var(--amber-bg); color:var(--amber); border:1px solid var(--amber); }
.b-green { background:var(--green-bg); color:var(--green); border:1px solid var(--green); }
.b-grey { background:var(--blue-bg); color:var(--muted); border:1px solid var(--border); }
.b-blue { background:var(--blue-bg); color:var(--blue); border:1px solid var(--blue); }

.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:10px; margin-bottom:12px; }
.tile { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
.tile-l { font-size:10px; font-weight:700; letter-spacing:.8px; text-transform:uppercase; color:var(--muted); margin-bottom:6px; }
.tile-v { font-size:20px; font-weight:700; color:var(--txt); line-height:1.2; }
.tile-s { font-size:11px; color:var(--muted); margin-top:4px; }
.tile.inset { background:var(--inset); }

.transcript { background:var(--inset); border:1px solid var(--border); border-radius:10px; padding:12px 14px;
  font-size:15px; line-height:1.55; max-height:220px; overflow-y:auto; }
.score-big { font-size:46px; font-weight:800; line-height:1; }
.score-sub { font-size:12px; color:var(--muted); }
.bar { background:var(--inset); border:1px solid var(--border); border-radius:4px; height:10px; overflow:hidden; }
.fill { height:100%; background:linear-gradient(90deg,var(--blue),var(--amber)); }
.cue { padding:6px 8px; margin:4px 0; border-left:3px solid var(--amber); background:var(--inset); font-size:13px; border-radius:0 4px 4px 0; }
.cue-muted { border-left-color:var(--border); color:var(--muted); }
.warn { padding:8px 10px; border:1px solid var(--amber); background:var(--amber-bg); border-radius:6px; font-size:13px; margin:6px 0; }
.err { padding:8px 10px; border:1px solid var(--red); background:var(--red-bg); border-radius:6px; font-size:13px; margin:6px 0; }
.fake { padding:10px; border:2px solid var(--red); background:var(--red-bg); color:#fff; font-weight:700; border-radius:6px; margin-bottom:10px; }
.empty { text-align:center; color:var(--muted); padding:28px 12px; }
.empty-t { font-size:15px; font-weight:600; color:var(--txt); margin-bottom:6px; }

.tbl-wrap { overflow-x:auto; }
.tbl-wrap table { width:100%; font-size:13px; border-collapse:collapse; }
.tbl-wrap th { font-size:11px; color:var(--muted); font-weight:700; text-transform:uppercase; letter-spacing:.5px;
  padding:6px 8px; border-bottom:1px solid var(--border); }
.tbl-wrap td { padding:6px 8px; border-bottom:1px solid var(--border); }
.tbl-wrap tr:last-child td { border-bottom:none; }

.tl-group { font-size:11px; font-weight:700; letter-spacing:.8px; text-transform:uppercase; color:var(--muted);
  margin:10px 0 4px 0; display:flex; justify-content:space-between; }
.tl-row { display:grid; grid-template-columns:minmax(150px, 220px) 120px 1fr 70px; align-items:center; gap:10px;
  padding:4px 0; font-size:13px; }
.tl-row .badge { font-size:10px; padding:2px 7px; }
.tl-bar { background:var(--inset); border:1px solid var(--border); border-radius:4px; height:8px; overflow:hidden; }
.tl-fill { height:100%; background:linear-gradient(90deg,var(--blue),var(--green)); }
.tl-t { text-align:right; color:var(--muted); font-variant-numeric:tabular-nums; }
</style>
""", unsafe_allow_html=True)


def esc(x):
    return html.escape("" if x is None else str(x))


def sec(title):
    st.markdown(f'<div class="sec">{esc(title)}</div>', unsafe_allow_html=True)


_CARD = []   # stack of open card buffers (Streamlit cannot nest separate markdown calls)


def card_open(title=None):
    _CARD.append([f'<div class="card-h">{esc(title)}</div>'] if title else [])


def card_close():
    body = "".join(_CARD.pop())
    st.markdown(f'<div class="card">{body}</div>', unsafe_allow_html=True)


def emit(html_str):
    if _CARD:
        _CARD[-1].append(html_str)
    else:
        st.markdown(html_str, unsafe_allow_html=True)


def row(label, value):
    emit(f'<div class="row"><span class="lbl">{esc(label)}</span><span class="val">{esc(value)}</span></div>')


def status_badge(status):
    cls = {"ok": "b-green", "unavailable": "b-amber", "error": "b-red", "partial": "b-amber",
           "skipped": "b-grey", "not_applicable": "b-grey", "measured_none": "b-grey",
           "metadata": "b-grey"}.get(status, "b-grey")
    return f'<span class="badge {cls}">{esc(status).upper()}</span>'


def wide_button(label, key=None, primary=False, disabled=False):
    kw = dict(key=key, type="primary" if primary else "secondary", disabled=disabled)
    try:
        return st.button(label, width="stretch", **kw)
    except TypeError:  # older Streamlit
        return st.button(label, use_container_width=True, **kw)


def box():
    """Bordered container for widget groups (HTML cards cannot wrap widgets)."""
    try:
        return st.container(border=True)
    except TypeError:  # older Streamlit
        return st.container()


def tile(label, value, sub="", value_style=""):
    return (f'<div class="tile"><div class="tile-l">{esc(label)}</div>'
            f'<div class="tile-v" style="{value_style}">{value}</div>'
            + (f'<div class="tile-s">{sub}</div>' if sub else "") + "</div>")


def pretty(x):
    return esc(str(x or "unknown").replace("_", " ").title())


def data(stage):
    return stage.get("data") if isinstance(stage, dict) and stage.get("status") == "ok" else None


SEV_CLS = {"critical": "b-red", "high": "b-amber", "medium": "b-amber", "low": "b-green"}
CAT_CLS = {"hazard": "b-red", "distress": "b-amber", "context": "b-blue"}


@st.cache_data(show_spinner=False, max_entries=16)
def waveform_envelope(path, mtime, n_bins=1200):
    """Min/max envelope of the real master WAV for plotting (display only)."""
    import numpy as np
    audio, sr, _ = audio_io.read_any(path)
    x = audio.mean(axis=1) if audio.ndim == 2 else audio
    n = len(x)
    if n == 0:
        return None
    bins = min(n_bins, n)
    edges = np.linspace(0, n, bins + 1).astype(int)
    lo = np.minimum.reduceat(x, edges[:-1])
    hi = np.maximum.reduceat(x, edges[:-1])
    return {"t": (edges[:-1] / sr).round(3).tolist(), "lo": lo.round(4).tolist(), "hi": hi.round(4).tolist()}


def event_extra(group, detected):
    """Temporal type / speech overlap of the strongest detected event behind a group (display lookup)."""
    cands = [e for e in detected if e.get("label") == group["label"]
             and e.get("start_time", 0) <= group["end_time"] + 0.01 and e.get("end_time", 0) >= group["start_time"] - 0.01]
    return max(cands, key=lambda e: e.get("score", 0)) if cands else {}


# ---------------------------------------------------------------------------
# Pipeline (loaded once per server process)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_pipeline(enable_asr, enable_llm, enable_acoustic, use_lora, acoustic_method):
    from aeci_pipeline import AECIPipeline
    if FAKE_MODE:
        sys.path.insert(0, os.path.join(C.PROJECT_DIR, "tests"))
        from fakes import FakeASR, FakeExtractor, FakeService
        p = AECIPipeline(asr_agent=FakeASR(default="Mujhe koi follow kar raha hai, main railway station ke paas hoon. "
                                                   "Please jaldi police bhejo."),
                         extractor=FakeExtractor(), service_agent=FakeService(),
                         enable_acoustic=enable_acoustic, acoustic_method=acoustic_method)
    else:
        p = AECIPipeline(enable_asr=enable_asr, enable_llm=enable_llm, enable_acoustic=enable_acoustic,
                         use_lora=use_lora, acoustic_method=acoustic_method)
    p.load_all()
    return p


for k, v in {"history": [], "recorder": None, "rec_backend": None, "rec_started": None,
             "last_input_error": None, "weights": dict(C.RISK_WEIGHTS),
             "incident": None, "hide_dashboard": False, "ser_agent": None}.items():
    st.session_state.setdefault(k, v)

# ---------------------------------------------------------------------------
# Sidebar: system status + settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### System")
    enable_asr = st.checkbox("Hinglish ASR (Qwen3-ASR)", value=True)
    enable_llm = st.checkbox("LLM agents (Qwen2.5 extractor / service / cues)", value=True)
    enable_acoustic = st.checkbox("Acoustic agent (VAD / dBFS / PANNs)", value=True)
    use_lora = st.checkbox("Use service-recommender LoRA if present", value=True)
    method = st.selectbox("PANNs method", ["windowed", "sed", "both"],
                          index=["windowed", "sed", "both"].index(C.PANNS_METHOD),
                          help="windowed = Cnn14 tagging on 2 s windows (0.5 s hop). sed = frame-wise "
                               "Cnn14_DecisionLevelMax (needs its own checkpoint).")
    use_stage2 = st.checkbox("Implicit-help Stage 2 (LLM judge, optional)", value=False,
                             help="Optional small LLM judgement on top of the deterministic contextual detector. "
                                  "Uses the already-loaded Qwen2.5 (adapter disabled for the call). Evidence only.")
    with st.spinner("Loading models (first run can take a few minutes)..."):
        pipe = get_pipeline(enable_asr, enable_llm, enable_acoustic, use_lora, method)
    st.markdown("**Component status**")
    for name, stt in pipe.load_status.items():
        msg = stt.get("message") or ""
        st.markdown(f"{status_badge(stt['status'])} {esc(name)}", unsafe_allow_html=True)
        if msg:
            st.caption(msg[:300])
    _svc_ls = pipe.load_status.get("service") or {}
    if use_lora and enable_llm and _svc_ls.get("status") == "ok":
        _sd = _svc_ls.get("data") or {}
        if _sd.get("adapter_used"):
            st.caption("Service LoRA loaded from: " + str(getattr(pipe._service, "adapter_path", "?")))
        elif getattr(pipe._service, "adapter_configured_missing", False):
            st.error("The service LoRA you configured was NOT FOUND, so the prompt-only service agent is running. "
                     + str(_sd.get("note") or "")[:500])
        else:
            st.warning("Service LoRA NOT loaded - prompt-only service agent. " + str(_sd.get("note") or "")[:400])
    ac_av = ((pipe.load_status.get("acoustic") or {}).get("data") or {}).get("availability") or {}
    for k in ("vad", "panns_tagging_ckpt", "panns_sed_ckpt"):
        if k in ac_av:
            st.markdown(f"{status_badge(ac_av[k]['status'])} {esc(k)}", unsafe_allow_html=True)
            if ac_av[k].get("message"):
                st.caption(ac_av[k]["message"][:200])
    try:
        import torch
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            st.caption(f"GPU {torch.cuda.get_device_name(0)} - VRAM used {(total_b-free_b)/1e9:.1f} / {total_b/1e9:.1f} GB")
        else:
            st.caption("GPU: not available (CPU mode, slow)")
    except ImportError:
        st.caption("torch not installed")
    st.markdown("---")
    if st.button("Clear call history"):
        st.session_state.history = []
        st.session_state.incident = None
        st.session_state.hide_dashboard = False
        st.rerun()

# ---------------------------------------------------------------------------
# Header (component status comes straight from pipe.load_status)
# ---------------------------------------------------------------------------
if FAKE_MODE:
    st.markdown('<div class="fake">UI TEST MODE — ASR, extractor and service agent are FIXED STAND-INS '
                '(tests/fakes.py). Transcript/extraction shown are NOT model output.</div>', unsafe_allow_html=True)

_load = {n: (s or {}).get("status", "unknown") for n, s in pipe.load_status.items()}
_n_ok = sum(1 for s in _load.values() if s == "ok")
# acoustic sub-models (VAD, PANNs checkpoints) can be missing while the agent itself loads
_issues = [(n, s) for n, s in _load.items() if s != "ok"] + \
          [(k, v.get("status", "unknown")) for k, v in ac_av.items() if v.get("status") != "ok"]
if st.session_state.recorder:
    _dot, _state = "dot-red", "RECORDING"
elif any(s == "error" for _, s in _issues):
    _dot, _state = "dot-red", "READY · COMPONENT ERRORS"
elif _issues:
    _dot, _state = "dot-amber", "READY · DEGRADED"
else:
    _dot, _state = "dot-green", "READY"
_sub_ok = sum(1 for v in ac_av.values() if v.get("status") == "ok")
_sub_txt = f" · {_sub_ok}/{len(ac_av)} acoustic sub-models OK" if ac_av else ""
_issue_html = "".join(f'<span class="badge {"b-red" if s == "error" else "b-amber" if s in ("unavailable", "partial") else "b-grey"}">'
                      f'{esc(n)}: {esc(s).upper()}</span>' for n, s in _issues)
st.markdown(f"""
<div class="hdr"><div><div class="hdr-title">🚨 AECI — Adaptive Emergency Call Intelligence</div>
<div class="hdr-sub">Dispatcher decision support · assistive, never autonomous</div></div>
<div class="hdr-right"><span class="dot {_dot}"></span><span class="hdr-state">{_state}</span><br/>
{_n_ok}/{len(_load)} agents loaded{_sub_txt} · {datetime.now().strftime('%H:%M:%S')}
{f'<div class="hdr-issues">{_issue_html}</div>' if _issue_html else ''}</div></div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# CALL INPUT
# ---------------------------------------------------------------------------
sec("Call input")


def _judge_factory():
    """Implicit-help Stage 2 judge on the ALREADY-LOADED Qwen2.5 (no new model), or None when switched off."""
    ex, sa = getattr(pipe, "_extractor", None), getattr(pipe, "_service", None)
    if not use_stage2 or ex is None:
        return None

    def make():
        import torch
        from implicit_help_agent import QwenContextJudge
        return QwenContextJudge(ex.model, ex.tokenizer, torch, peft_model=getattr(sa, "model", None))
    return make


def _ser_agent():
    """SER was replaced by the rule-based distress detector (distress_agent.py); the GUI no longer loads it."""
    return None


def active_incident(create=False):
    """The ongoing call (same incident context until the dispatcher finishes / starts a new call)."""
    inc = st.session_state.incident
    if (inc is None or inc.finished) and create:
        inc = IncidentSession(pipe)
        st.session_state.incident = inc
    if inc is not None and not inc.finished:
        inc.ser_agent, inc.judge_factory = _ser_agent(), _judge_factory()
    return inc if (inc is not None and not inc.finished) else None


def run_with_status(label, fn):
    """Visible progress: every stage announces itself (recording / transcription / analysis / processing)."""
    if hasattr(st, "status"):
        with st.status(label, expanded=True) as status:
            def progress(msg):
                status.update(label=msg)
                st.write("• " + msg)
            out = fn(progress)
            status.update(label="Analysis complete", state="complete", expanded=False)
        return out
    with st.spinner(label):
        return fn(lambda msg: None)


def sync_history(inc):
    res = inc.result
    if res is None:
        return
    h = st.session_state.history
    if h and h[0].get("call_id") == inc.id:
        h[0] = res                       # same incident: refresh in place, never a new independent call
    else:
        h.insert(0, res)
    st.session_state.hide_dashboard = False


def end_call(hide):
    inc = st.session_state.incident
    if inc is not None and not inc.finished:
        inc.dispatcher_events.append({"event": "clarification_decision", "value": inc.clarification})
        res = inc.finish()
        if res is not None:
            sync_history(inc)
    st.session_state.incident = None
    st.session_state.hide_dashboard = hide


def analyse_prepared(prep, label):
    if prep["status"] != "ok":
        st.session_state.last_input_error = prep
        return
    st.session_state.last_input_error = None
    inc = active_incident(create=True)
    out = run_with_status("Analysing caller audio…", lambda pr: inc.add_caller_audio(prep["data"], label, progress=pr))
    if out.get("status") != "ok":
        st.session_state.last_input_error = dict(out.get("stage") or {}, status="error")
    sync_history(inc)


cin1, cin2 = st.columns([3, 2], gap="medium")

with cin1:
    with box():
        _inc = active_incident()
        if _inc is not None:
            st.markdown(f'<div class="card-h">Caller\'s next response — continues incident {esc(_inc.id)} '
                        f'({len(_inc.meta)} turns so far)</div>', unsafe_allow_html=True)
            if wide_button("Start new call (finish this one)", key="new_call_top"):
                end_call(hide=True)
                st.rerun()
        else:
            st.markdown('<div class="card-h">Input source — new call</div>', unsafe_allow_html=True)
        src = st.radio("Input source", ["Browser microphone", "Server microphone (sounddevice)", "PulseAudio (parec)",
                                        "Upload audio file", "Sample call", "Typed transcript"],
                       horizontal=True, label_visibility="collapsed")

        if src == "Browser microphone":
            if not hasattr(st, "audio_input"):
                st.markdown('<div class="err">This Streamlit version has no st.audio_input. '
                            'Upgrade (pip install -U streamlit) or use another source.</div>', unsafe_allow_html=True)
            else:
                try:
                    clip = st.audio_input("Press the mic, speak (English / Hindi / Hinglish), press again to stop",
                                          sample_rate=C.MASTER_SR, key="browser_mic")
                except TypeError:
                    clip = st.audio_input("Press the mic, speak, press again to stop", key="browser_mic")
                if clip is not None and wide_button("Analyse this recording", key="an_browser", primary=True):
                    analyse_prepared(audio_io.prepare_master_from_bytes(clip.getvalue(), "browser.wav"), "browser mic")
                    st.rerun()

        elif src in ("Server microphone (sounddevice)", "PulseAudio (parec)"):
            backend = "sounddevice" if src.startswith("Server") else "parec"
            devs = audio_io.list_audio_devices()["data"]
            if backend == "sounddevice":
                sd_st = devs["sounddevice"]
                if sd_st["status"] != "ok":
                    st.markdown(f'<div class="err">{esc(sd_st.get("message"))}</div>', unsafe_allow_html=True)
                    options = []
                else:
                    options = sd_st["data"]["devices"]
                labels = [f'[{d["index"]}] {d["name"]} ({d["hostapi"]}, {int(d["default_samplerate"])} Hz)'
                          + (" *default" if d["is_default"] else "") for d in options]
                default_i = next((i for i, d in enumerate(options) if d["is_default"]), 0)
                choice = st.selectbox("Input device", labels, index=default_i if labels else None) if labels else None
                device = options[labels.index(choice)]["index"] if choice else None
            else:
                pa = devs["pulse"]
                if pa["status"] != "ok":
                    st.markdown(f'<div class="err">{esc(pa.get("message"))}</div>', unsafe_allow_html=True)
                    srcs = []
                else:
                    srcs = [s["name"] for s in pa["data"]["sources"] if not s["is_monitor"]] or \
                           [s["name"] for s in pa["data"]["sources"]]
                dflt = (pa.get("data") or {}).get("default_source")
                choice = st.selectbox("PulseAudio source", srcs, index=srcs.index(dflt) if dflt in srcs else 0) if srcs else None
                device = choice
            can_use = device is not None or (backend == "sounddevice" and options)
            b1, b2, b3 = st.columns(3)
            with b1:
                if backend == "sounddevice" and wide_button("Test mic (1 s)", key="test_mic", disabled=not can_use):
                    chk = audio_io.check_input_device(device, seconds=1.0)
                    if chk["status"] == "ok":
                        d = chk["data"]
                        msg = (f'Peak {d["peak_dbfs"]} dBFS, RMS {d["rms_dbfs"]} dBFS at {d["samplerate"]} Hz — '
                               + ("signal present ✓" if d["signal_present"] else "NO SIGNAL (muted / wrong device?)"))
                        (st.success if d["signal_present"] else st.warning)(msg)
                    else:
                        st.error(f'{chk.get("message")} — {chk.get("hint", "")}')
            with b2:
                if st.session_state.recorder is None:
                    if wide_button("● Record", key="rec_start", primary=True, disabled=not can_use):
                        rec = audio_io.make_recorder(backend, device)
                        stt = rec.start()
                        if stt["status"] == "ok":
                            st.session_state.recorder, st.session_state.rec_started = rec, time.time()
                            st.rerun()
                        else:
                            st.error(f'Could not open the microphone: {stt.get("message")} {stt.get("hint", "")}')
                else:
                    el = int(time.time() - st.session_state.rec_started)
                    st.markdown(f'<div style="color:var(--red);font-weight:700;text-align:center;padding:8px">'
                                f'🔴 RECORDING {el//60:02d}:{el%60:02d}</div>', unsafe_allow_html=True)
            with b3:
                if st.session_state.recorder is not None and wide_button("■ Stop & analyse", key="rec_stop", primary=True):
                    rec = st.session_state.recorder
                    st.session_state.recorder = None
                    res = rec.stop()
                    if res["status"] != "ok":
                        st.session_state.last_input_error = res
                    else:
                        d = res["data"]
                        analyse_prepared(audio_io.prepare_master_from_array(
                            d["audio"], d["samplerate"], source=f"{backend}:{device}",
                            extra={"stream_warnings": d.get("stream_warnings")}), f"{backend} mic")
                    st.rerun()

        elif src == "Upload audio file":
            up = st.file_uploader("WAV / MP3 / M4A / OGG / WEBM", type=["wav", "mp3", "m4a", "ogg", "webm", "flac"])
            if up is not None and wide_button("Analyse file", key="an_upload", primary=True):
                analyse_prepared(audio_io.prepare_master_from_bytes(up.getvalue(), up.name), f"file {up.name}")
                st.rerun()

        elif src == "Sample call":
            files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.wav")))
            man = {}
            mp = os.path.join(SAMPLE_DIR, "manifest.json")
            if os.path.exists(mp):
                man = {m["file"]: m.get("description", "") for m in json.load(open(mp))}
            names = [os.path.basename(f) for f in files]
            pick = st.selectbox("Sample", names, format_func=lambda n: f"{n} — {man.get(n, '')}") if names else None
            if pick and wide_button("Analyse sample", key="an_sample", primary=True):
                analyse_prepared(audio_io.prepare_master_from_file(os.path.join(SAMPLE_DIR, pick)), f"sample {pick}")
                st.rerun()

        else:
            txt = st.text_area("Transcript (single speaker), or a dialogue with lines starting 'D:' (dispatcher) "
                               "and 'C:' (caller) to enable question-answer analysis", height=120)
            if txt.strip() and wide_button("Analyse text", key="an_text", primary=True):
                inc = active_incident(create=True)
                run_with_status("Running text agents…", lambda pr: inc.add_typed_dialogue(txt, progress=pr))
                sync_history(inc)
                st.rerun()

with cin2:
    err = st.session_state.last_input_error
    if err:
        info = err.get("data") or {}
        st.markdown(f'<div class="err"><b>Recording rejected / failed</b><br/>{esc(err.get("message"))}</div>',
                    unsafe_allow_html=True)
        if info.get("validation"):
            st.json(info["validation"])
    elif st.session_state.history and not st.session_state.hide_dashboard:
        inp = st.session_state.history[0].get("input") or {}
        v = inp.get("validation") or {}
        card_open("Current input")
        row("Source", st.session_state.history[0].get("input_label"))
        if v:
            row("Duration", f'{v.get("duration_s")} s')
            row("Level (peak / RMS)", f'{v.get("peak_dbfs")} / {v.get("rms_dbfs")} dBFS')
            row("Original", f'{inp.get("original_samplerate")} Hz, {inp.get("original_channels")} ch')
            row("Master", "16 kHz mono PCM-16")
            for iss in v.get("issues", []):
                emit(f'<div class="warn">{esc(iss)}</div>')
        card_close()
        if inp.get("master_path") and os.path.exists(inp["master_path"]):
            st.audio(inp["master_path"])
    else:
        st.markdown('<div class="card"><div class="card-h">Current input</div><div class="empty">'
                    '<div class="empty-t">Awaiting call</div>'
                    'Choose an input source and analyse a call.<br/>Results appear below: incident summary, '
                    'confidence score, audio and acoustic evidence, cues, protocols and processing timeline.'
                    '</div></div>', unsafe_allow_html=True)

if st.session_state.recorder is not None:
    time.sleep(1.0)
    st.rerun()   # keep the recording timer ticking

def previous_calls(items):
    if not items:
        return
    sec("Previous calls")
    prev = []
    for i, h in enumerate(items, 1):
        f = h["final"]
        c = h["risk"]["composite"]
        svcs = ", ".join(f.get("recommended_services") or []) or f.get("recommended_service")
        prev.append(f'<div class="row"><span class="lbl">#{i} {esc(h["timestamp"])} · {esc(h.get("input_label"))} · '
                    f'{f.get("turn_count", 1)} turn(s)</span>'
                    f'<span class="val">{esc(f.get("emergency_type"))} · {esc(svcs)} · '
                    f'score {esc(c.get("score"))} (coverage {esc(c.get("evidence_coverage"))}%)</span></div>')
    st.markdown('<div class="card">' + "".join(prev) + "</div>", unsafe_allow_html=True)


if not st.session_state.history or st.session_state.hide_dashboard:
    st.markdown('<div class="card empty" style="margin-top:14px"><div class="empty-t">'
                + ('New call - no conversation yet' if st.session_state.history else 'No call analysed yet')
                + '</div>Choose an input above. The previous call\'s conversation has been cleared from the screen.</div>'
                if st.session_state.history else
                '<div class="card empty" style="margin-top:14px"><div class="empty-t">No call analysed yet</div>'
                'Choose an input above.</div>', unsafe_allow_html=True)
    previous_calls(st.session_state.history if st.session_state.hide_dashboard else [])
    st.stop()

res = st.session_state.history[0]
S = res["stages"]
F = res["final"]
risk = res["risk"]
comps = risk["components"]
comp = risk["composite"]
acoustic = S.get("acoustic") if isinstance(S.get("acoustic"), dict) else {}

# ---------------------------------------------------------------------------
# Errors banner (never silent)
# ---------------------------------------------------------------------------
if res.get("errors"):
    items = "".join(f'<li><b>{esc(e["stage"])}</b> [{esc(e["status"])}] {esc((e.get("message") or "")[:220])}</li>'
                    for e in res["errors"])
    st.markdown(f'<div class="warn"><b>Some evidence is missing for this call</b> — unavailable measurements are '
                f'excluded and neutral (they neither add to nor subtract from the evidence strength).<ul style="margin:4px 0 0 0">{items}</ul></div>',
                unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# INCIDENT SUMMARY
# ---------------------------------------------------------------------------
sec("Incident summary")
sev = F.get("severity", "unknown")
sc = comp.get("score")
_ec = ((comp.get("measurements") or {}).get("extraction_confidence")) or {"band": "n/a", "score": None}
_ec_sc = "—" if _ec.get("score") is None else "%.0f" % _ec["score"]
colour = "var(--red)" if (sc or 0) >= 75 else ("var(--amber)" if (sc or 0) >= 50 else "var(--txt)")
st.markdown('<div class="tiles">'
            + tile("Emergency type", pretty(F.get("emergency_type")))
            + tile("Severity (rule-based)", f'<span class="badge {SEV_CLS.get(sev, "b-grey")}">{esc(sev).upper()}</span>',
                   f'source: {esc(F.get("severity_source"))}')
            + tile("Recommended service" + ("s" if len(F.get("recommended_services") or []) > 1 else ""),
                   (esc(" + ".join(x.replace("_", " ").title() for x in F["recommended_services"]))
                    if F.get("recommended_services") else pretty(F.get("recommended_service"))),
                   ("⚠ adapter indicated more than one service; not all identified" if F.get("multiple_unresolved")
                    else "agents agree" if F.get("agent_agreement") else "⚠ " + (F.get("agent_disagreement_summary") or "agents disagree")))
            + tile("Incident evidence strength", f'{esc(comp.get("band"))}<span style="font-size:13px;color:var(--muted)"> · {"—" if sc is None else f"{sc:.0f}"}/100</span>',
                   "grounded, de-duplicated evidence · heuristic, not a probability", f"color:{colour}")
            + tile("Extraction confidence", f'{esc(_ec.get("band"))}<span style="font-size:13px;color:var(--muted)"> · {_ec_sc}/100</span>',
                   "how reliably facts were extracted and attributed (ASR enters here, per fact)")
            + tile("Measurement coverage", f'{comp["evidence_coverage"]:.0f}%',
                   "LOW COVERAGE" if comp.get("low_coverage") else "applicable channels that could be measured",
                   "color:var(--amber)" if comp.get("low_coverage") else "")
            + "</div>", unsafe_allow_html=True)

s1, s2 = st.columns([3, 2], gap="medium")
with s1:
    asr_d = data(S.get("asr")) or {}
    tx = F.get("transcription") or ""
    st.markdown(f'<div class="card"><div class="card-h">Transcript / caller statement</div>'
                f'<div class="transcript">{esc(tx).replace(chr(10), "<br>") if tx.strip() else "<i>(no transcript)</i>"}</div></div>',
                unsafe_allow_html=True)
    st.caption(f'ASR status: {S.get("asr", {}).get("status")} · language tag: {asr_d.get("language") or "n/a"} · '
               f'{asr_d.get("api", "")}')
    for _h in (asr_d.get("completeness") or {}).get("hints") or []:
        st.warning(f'Transcript may be incomplete ({_h.get("where")}): {_h.get("detail")}')
with s2:
    card_open("Incident details")
    _ec = F.get("emergency_classification") or {}
    if _ec.get("status") == "unestablished":
        emit('<div class="warn"><b>No incident is established by the caller\'s words.</b> Emergency type, severity and service are left '
             'UNKNOWN; the dispatcher clarifies. ' + esc(_ec.get("note") or "") + '</div>')
        _mp = F.get("model_proposal") or {}
        if _mp:
            emit(f'<div class="cue cue-muted">⚠ not used - the extraction model proposed {esc(_mp.get("emergency_type"))} / '
                 f'{esc(_mp.get("severity"))}, but nothing the caller said supports it (audit only).</div>')
    _ha = F.get("help_assessment") or {}
    if _ha.get("classification") not in (None, "none"):
        _aff = (_ha.get("direct_help_affirmation") or {})
        emit('<div class="card-h" style="margin-top:8px">Help-request assessment (dispatcher context - separate from incident evidence)</div>')
        if _ha.get("dispatcher_message"):
            emit(f'<div class="warn"><b>{esc(_ha["dispatcher_message"])}</b></div>')
        row("Direct affirmation of needing help",
            ("YES - caller said: " + "; ".join(f'"{e.get("answer")}"' + (" (urgent)" if e.get("urgent") else "") for e in _aff.get("evidence") or [])
             + " - preserved as conversational evidence; it does not describe an incident") if _aff.get("present") else "none")
        _sa = (_ha.get("direct_service_affirmation") or {})
        if _sa.get("present"):
            row("Caller affirmed a service / weapon",
                "; ".join((("WEAPON confirmed -> " if e.get("kind") == "weapon" else "asked about " + str(e.get("service")).replace("_", " ").upper() + " -> ")
                           + f'"{e.get("answer")}"') for e in _sa.get("evidence") or [])
                + " - shown as a service for the dispatcher to ASSESS; nothing is dispatched automatically")
        _pi = _ha.get("possible_indirect_help") or {}
        row("Possible indirect help-seeking", (f'{str(_pi.get("level")).upper()} (score {_pi.get("score")}/100; '
                                              f'signals: {", ".join(_pi.get("signals") or []) or "none"})') if _pi.get("present") else "none")
        row("Confirmed emergency evidence", "yes" if _ha.get("confirmed_emergency_evidence") else "NO - nothing the caller said establishes an incident")
    _aff_svcs = {t.get("service") for t in (F.get("services_to_assess") or []) if t.get("origin") == "caller_service_affirmation"}
    if F.get("service_suggestion") and F["service_suggestion"].get("service") not in _aff_svcs:
        _ss = F["service_suggestion"]
        emit(f'<div class="cue cue-muted">⚠ SUGGESTION only (not a recommendation): {esc(str(_ss.get("service")).replace("_", " ").upper())} - '
             f'{esc(_ss.get("reason"))}. The service agent / adapter score is a model opinion, not evidence; clarify before any dispatch.</div>')
    row("Location", F.get("location") or "Not reported")
    _mlu = (F.get("location_details") or {}).get("model_location_unverified")
    if _mlu and str(_mlu.get("value") or "").strip().lower() in ("home", "house", "ghar", "my home", "my house"):
        emit(f'<div class="cue cue-muted">⚠ "{esc(_mlu.get("value"))}" was proposed as the location - a bare home is not a verified incident '
             f'location; the dispatcher must confirm the address.</div>')
    row("People involved", F.get("people_involved") or "Not reported")
    row("Injuries", F.get("injuries") or "Not reported")
    if F.get("symptoms"):
        row("Symptoms / observed signs (not injuries)", F.get("symptoms"))
    for _p in F.get("affected_people") or []:
        _lines = [f'<b>{esc(_p.get("id") or "")} {esc(_p.get("description"))}</b>' + ("  (the caller)" if _p.get("is_caller") else "")
                  + (f' · role: {esc(_p.get("role"))}' if _p.get("role") else "")
                  + (f' · medical: {esc(_p.get("medical_condition"))}' if _p.get("medical_condition") else "")
                  + ("" if _p.get("evidence_verified") is not False else "  ⚠ wording not found in transcript")
                  + ("  · carried from an earlier turn" if _p.get("carried_from_earlier_turn") else "")]
        for _c in _p.get("conditions") or []:
            _lines.append("• " + esc(_c.get("condition")) + (f' (turn {esc(_c.get("source_turn"))})' if _c.get("source_turn") else "")
                          + ("  ⚠ unverified" if _c.get("evidence_verified") is False else "")
                          + ("  ⚠ attribution uncertain" if _c.get("attribution") == "uncertain" else "")
                          + ("  · earlier turn" if _c.get("carried_from_earlier_turn") else ""))
        _fields = []
        if _p.get("age_group") or _p.get("sex"):
            _fields.append("age group: " + esc(_p.get("age_group") or "not stated") + (f' · sex: {esc(_p.get("sex"))}' if _p.get("sex") else ""))
        for _s in _p.get("symptoms") or []:
            _fields.append("symptom: " + esc(_s.get("symptom")) + ("  ⚠ uncertain" if _s.get("attribution") == "uncertain" else ""))
        for _s in _p.get("signs") or []:
            _fields.append("observable sign: " + esc(_s.get("sign")) + (f' ({esc(_s.get("location"))})' if _s.get("location") else ""))
        for _k, _lab in (("consciousness", "consciousness"), ("responsiveness", "responsiveness"), ("breathing", "breathing"),
                         ("medical_history", "medical history"), ("visible_injury", "visible injury")):
            if _p.get(_k):
                _fields.append(f'{_lab}: {esc(str(_p[_k].get("status")).replace("_", " "))}')
        if _p.get("position"):
            _fields.append("position: " + esc(_p["position"].get("value")))
        for _e in _p.get("onset_events") or []:
            _fields.append("stated by caller: " + esc(_e.get("event")))
        for _d in _p.get("denied_symptoms") or []:
            _fields.append("caller denies: " + esc(_d.get("symptom")))
        _lines += ["◦ " + f for f in _fields]
        _t = _p.get("possibly_trapped")
        if _t:
            _lines.append("• possibly trapped" + (f' - "{esc(_t.get("evidence"))}"' if _t.get("evidence") else "")
                          + ("  ⚠ unverified" if _t.get("evidence_verified") is False else ""))
        emit('<div class="cue">' + "<br>".join(_lines) + "</div>")
    for _v in F.get("vehicle_details") or []:
        row("Vehicle (not a person)", f'{_v.get("type")}' + (f' · occupants stated: {_v["occupant_count"]}' if _v.get("occupant_count") else "")
            + ("  ⚠ ASR-heard wording" if _v.get("asr_uncertain") else ""))
    _oc = F.get("occupant_count")
    if _oc:
        row("Occupants stated by caller (head-count)", _oc.get("count"))
    _ld = (F.get("location_details") or {})
    for _c in (_ld.get("incident_location") or {}).get("components", []):
        row("Location component", f'{_c.get("label")} (turn {_c.get("source_turn")}, {_c.get("status")})'
            + ("  ⚠ ASR-heard, unverified" if _c.get("asr_uncertain") else ""))
    _il = _ld.get("incident_location") or {}
    for _c in (_il.get("components") or []):
        if _c.get("verify"):
            emit(f'<div class="warn">Verify "{esc(_c.get("label"))}" with the caller: {esc(_c["verify"])}.</div>')
    _mu = _ld.get("model_location_unverified")
    if _mu:
        emit(f'<div class="warn">The extraction model proposed the location "{esc(_mu.get("value"))}", but the caller never said it: '
             f'not used as the location.</div>')
    if _il.get("basis"):
        emit(f'<div class="warn">{esc(_il["basis"])}</div>')
    _cp = _ld.get("caller_position") or {}
    if _cp.get("relation") not in (None, "unknown"):
        row("Caller position (separate from the incident)",
            f'{esc((_cp.get("summary") or _cp.get("relation")))} · {esc(_cp.get("relation"))} (turn {esc(_cp.get("source_turn"))})'
            + (f' · "{esc(_cp.get("evidence"))}"' if _cp.get("evidence") else "")
            + (f' · {esc(_cp["distance_from_incident"]["value"])} {esc(_cp["distance_from_incident"]["unit"])} from the incident'
               if _cp.get("distance_from_incident") else "")
            + ("  ⚠ ASR-heard, unverified" if _cp.get("asr_uncertain") else ""))
    _cr = F.get("caller_role") or {}
    if _cr.get("role") not in (None, "unknown"):
        row("Caller role (from the caller's own words)",
            f'{esc(_cr["role"].replace("_", " "))}' + (f' · {esc(_cr["relationship"].replace("_", " "))}' if _cr.get("relationship") else "")
            + (f' · "{esc(_cr.get("matched") or _cr.get("evidence"))}" (turn {esc(_cr.get("source_turn"))})'))
    for _cf in F.get("confirmed_by_answer") or []:
        row("Confirmed by caller's yes/no", f'{esc(_cf["fact"])} (subject: {esc((_cf.get("subject") or {}).get("descriptor") or "not named")}; {esc(_cf.get("attribution"))}) · answer "{esc(_cf["answer"])}" to dispatcher question "{esc(_cf["question"])}" (turn {esc(_cf["source_turn"])})')
    _hz = F.get("hazard_status") or {}
    if _hz:
        row("Fire / smoke status", f'fire: {esc(_hz.get("fire_status"))}' + (f' ({esc(_hz.get("fire_status_detail"))})' if _hz.get("fire_status_detail") not in (None, _hz.get("fire_status")) else "")
            + f' · smoke: {"yes" if _hz.get("smoke") else "no"} · flames observed: {_hz.get("flame_observed")}')
        _ss = _hz.get("smoke_source") or {}
        if _ss:
            row("Smoke origin / cause", (f'seen at: {esc(_ss.get("emerges_from") or _ss.get("raw_text") or "not stated")}')
                + f' · cause: {esc(_ss.get("source") or _ss.get("cause_status") or "not stated")}'
                + ("  ⚠ ASR-heard wording" if _ss.get("asr_uncertain") else ""))
    row("Hazards / events reported", F.get("additional_information") or "Not reported")
    for _ap in F.get("assessment_prompts") or []:
        emit(f'<div class="warn">To assess: {esc(_ap.get("text"))}</div>')
    for _ta in F.get("services_to_assess") or []:
        row("Service to ASSESS (not recommended)", f'{esc(_ta.get("service").replace("_", " ").upper())} - dispatcher decides'
            + (f' · {esc(_ta.get("reason"))}' if _ta.get("origin") == "caller_service_affirmation" else "")
            + (" · the service agent's model also leaned this way (model opinion, not evidence)"
               if _ta.get("origin") == "caller_service_affirmation" and (F.get("service_suggestion") or {}).get("service") == _ta.get("service") else ""))
    for _u in F.get("unverified_claims") or []:
        emit(f'<div class="cue cue-muted">⚠ not shown as fact - {esc(_u.get("claim") or _u.get("service"))}: {esc(_u.get("reason"))}</div>')
    _svc_names = F.get("recommended_services")
    if _svc_names is not None:
        _det = {d.get("service"): d for d in (F.get("service_details") or [])}
        if not _svc_names:
            row("Recommended services", "None recommended")
        for _n in _svc_names:
            _d = _det.get(_n) or {}
            _why = " · ".join(x for x in (", ".join(_d.get("sources") or []), _d.get("reason"),
                                          f'"{_d["evidence"]}"' if _d.get("evidence") else None) if x)
            _inf = "  ⚠ inferred from adapter scores, not quoted from the transcript" if "service_scores" in (_d.get("sources") or []) else ""
            emit(f'<div class="cue"><b>{esc(_n.replace("_", " ").upper())}</b> - {esc(_why)}{_inf}</div>')
        for _note in F.get("service_notes") or []:
            emit(f'<div class="warn">{esc(_note)}</div>')
    row("Severity (text only / after acoustic rule)", f'{F.get("severity_text_only")} / {F.get("severity_rule_based")}')
    _ad = F.get("agent_agreement_detail") or {}
    row("Agent agreement (overall)", "agree" if F.get("agent_agreement") else "DISAGREE - " + (F.get("agent_disagreement_summary") or ""))
    if _ad:
        _yn = lambda v: "n/a" if v is None else ("consistent" if v else "INCONSISTENT")
        row("  extractor ↔ service agent", _yn(_ad.get("extractor_vs_service_agent")))
        row("  adapter label ↔ its own scores", _yn(_ad.get("adapter_label_vs_scores")))
        row("  service-agent reasoning ↔ caller words", _yn(_ad.get("service_agent_reasoning_consistent")))
    row("Service LoRA used", F.get("service_adapter_used"))
    card_close()
    if S["extraction"]["status"] != "ok":
        st.markdown(f'<div class="warn">Extraction {esc(S["extraction"]["status"])}: '
                    f'{esc(S["extraction"].get("message"))}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# DISPATCHER BRIEFING + CONVERSATION + DISPATCHER RESPONSE / FOLLOW-UP
# ---------------------------------------------------------------------------
NO_TRANSCRIPT_REASON = {
    "no_speech_detected": "the voice-activity detector found no speech - ASR was not run, so it could not invent text",
    "no_speech_signal": "no speech signal in this recording (silence) - ASR was not run; this is not an ASR failure",
    "empty_transcription": "ASR ran but returned an empty transcript",
    "asr_failed": "ASR failed - see component errors",
    "asr_unavailable": "ASR is not loaded",
    "not_run": "no transcript",
}


def briefing_rows(res):
    F_, S_ = res["final"], res["stages"]
    rows = []
    caller_lines = [t for t in (res.get("turns") or []) if t["speaker"] == "caller" and t.get("text")]
    rows.append(("Caller said", (caller_lines[-1]["text"] if caller_lines else F_.get("transcription") or "(no transcript)")))
    rows.append(("Emergency identified", f'{F_.get("emergency_type")} · severity {F_.get("severity")} · location '
                                          f'{F_.get("location") or "not reported"}'))
    rows.append(("Affected / conditions", f'{F_.get("people_involved") or "none reported"} - {F_.get("injuries") or "no conditions reported"}'))
    ev = ((data(S_.get("acoustic", {}).get("events") if isinstance(S_.get("acoustic"), dict) else None) or {}).get("event_groups") or [])
    haz = sorted({g.get("group") for g in ev if g.get("category") == "hazard"})
    rows.append(("Hazards", "; ".join(x for x in [F_.get("additional_information"), ("hazard sounds: " + ", ".join(map(str, haz))) if haz else None] if x) or "none reported"))
    sv = F_.get("recommended_services")
    rows.append(("Services and why", ("; ".join(f'{d["service"]} ({", ".join(d.get("sources") or [])}'
                                               + (f': {d["reason"]}' if d.get("reason") else "") + ")"
                                               for d in (F_.get("service_details") or [])) if sv else
                                      "none recommended" if sv == [] else str(F_.get("recommended_service")))))
    pm = (data(S_.get("protocol")) or {}).get("matches") or []
    rows.append(("Protocols retrieved", ", ".join(m.get("title") or m.get("id") or "?" for m in pm[:4]) or "none"))
    cm = res["risk"]["composite"]
    _m = cm.get("measurements") or {}
    rows.append(("Evidence / extraction / severity",
                 f'evidence strength {cm.get("band")} ({cm.get("score")}/100) · extraction confidence '
                 f'{(_m.get("extraction_confidence") or {}).get("band", "n/a")} · severity {F_.get("severity")} '
                 f'(three separate measurements; heuristic, not probabilities)'))
    cues = [c.get("cue") for c in (data(S_.get("conversation")) or {}).get("implicit_cues", [])]
    ih = F_.get("implicit_help") or {}
    rows.append(("Conversation / distress signals", f'cues: {", ".join(map(str, cues)) or "none"} · contextual implicit-help: '
                                                    f'{ih.get("level", "n/a")} (separate evidence; absence of signals is NOT proof of safety)'))
    unc = []
    if res.get("errors"):
        unc.append(f'{len(res["errors"])} component problem(s)')
    if F_.get("agent_agreement") is False:
        unc.append(F_.get("agent_disagreement_summary") or "extractor and service agent disagree")
    if F_.get("multiple_unresolved"):
        unc.append("adapter indicated more services than the evidence names")
    bad = sum(1 for p in F_.get("affected_people") or [] if p.get("evidence_verified") is False) + \
        sum(1 for p in F_.get("affected_people") or [] for c in p.get("conditions") or [] if c.get("evidence_verified") is False)
    if bad:
        unc.append(f"{bad} extracted claim(s) not found in the transcript")
    if cm.get("low_coverage"):
        unc.append("low evidence coverage")
    if F_.get("_merge_notes"):
        unc.append(f'{len(F_["_merge_notes"])} fact(s) carried over from earlier turns')
    rows.append(("Uncertainty", "; ".join(unc) or "none flagged (this is not a guarantee)"))
    return rows


sec("Dispatcher briefing")
card_open("What the system found (decision support - the dispatcher decides)")
for _lbl, _val in briefing_rows(res):
    row(_lbl, esc(_val))
card_close()

inc = active_incident()
is_live = inc is not None and inc.id == res.get("call_id")

sec(f'Conversation ({len(res.get("turns") or [])} turn(s)) - same incident until the call is finished')
for _t in res.get("turns") or []:
    _who = "DISPATCHER" if _t["speaker"] == "dispatcher" else "CALLER"
    _cls = "b-blue" if _t["speaker"] == "dispatcher" else "b-amber"
    _meta = []
    if _t["speaker"] == "dispatcher":
        _meta.append("marked as asked by the dispatcher" + (" (suggested wording)" if str(_t.get("source", "")).startswith("sugg") else ""))
    else:
        _meta.append(str(_t.get("label", "")))
        _tc = ((((_t.get("asr") or {}).get("data") or {}).get("token_confidence") or {}).get("data") or {})
        if _tc.get("mean_prob") is not None:
            _meta.append(f'ASR mean token confidence {_tc["mean_prob"]:.2f}')
        _ds = (_t.get("distress") or {})
        if _ds.get("status") == "ok":
            _meta.append("distress cues: " + str((_ds.get("data") or {}).get("level", "")).replace("_", " "))
    emit(f'<div class="card"><span class="badge {_cls}">#{_t["n"]} {_who}</span> '
         + (f'<span class="badge">UNVERIFIED ASR - not used as evidence</span> <i>{esc(_t["text"])}</i><div class="warn">{esc(_t.get("asr_unverified_reason") or "")}</div>'
            if _t.get("asr_unverified") else f'{esc(_t["text"])}' if _t.get("text") else f'<i>({esc(NO_TRANSCRIPT_REASON.get(_t.get("asr_state"), "no transcript"))})</i>')
         + (f'<div class="warn">{esc(_t["asr"]["warning"])}</div>' if (_t.get("asr") or {}).get("warning") else "")
         + (f'<div class="warn">ASR decoded via <b>{esc(((_t.get("asr") or {}).get("data") or {}).get("decoding_path"))}</b> - '
            f'{esc(((_t.get("asr") or {}).get("data") or {}).get("decoding_warning"))}</div>'
            if ((_t.get("asr") or {}).get("data") or {}).get("decoding_warning") else "")
         + (f'<div style="font-size:12px;color:var(--muted)">speech check: {esc(((_t.get("asr") or {}).get("data") or {}).get("speech_verification", {}).get("rule"))} '
            f'(pre-ASR VAD {esc(((_t.get("asr") or {}).get("data") or {}).get("speech_verification", {}).get("pre_asr_vad"))}, '
            f'acoustic VAD {esc(((_t.get("asr") or {}).get("data") or {}).get("speech_verification", {}).get("acoustic_vad"))})</div>'
            if ((_t.get("asr") or {}).get("data") or {}).get("speech_verification") else "")
         + "".join(f'<div class="warn">Transcript may be incomplete ({esc(h.get("where"))}): {esc(h.get("detail"))}</div>'
                   for h in ((((_t.get("asr") or {}).get("data") or {}).get("completeness") or {}).get("hints") or []))
         + f'<div style="font-size:12px;color:var(--muted)">{esc(" · ".join(x for x in _meta if x))}</div></div>')
    _ap = (_t.get("audio") or {}).get("master_path")
    if _ap and os.path.exists(_ap):
        st.audio(_ap)                       # original caller audio stays playable per turn

if is_live:
    sec("Dispatcher Response / Follow-up")
    fu = F.get("followup") or {}
    n_turns = len(inc.meta)
    st.radio("1. Review the assessment: is clarification needed?",
             ["Not decided", "Yes - I will ask the caller a question", "No - no clarification needed"],
             key=f"clar_{inc.id}_{n_turns}", horizontal=True)
    _clar = st.session_state.get(f"clar_{inc.id}_{n_turns}") or ""
    inc.clarification = "needed" if _clar.startswith("Yes") else "not_needed" if _clar.startswith("No") else None
    _lvl = fu.get("level", "none")
    _col = {"strong": "var(--red)", "moderate": "var(--amber)", "weak": "var(--blue)"}.get(_lvl, "var(--muted)")
    card_open(f'Suggested Dispatcher Follow-up - detector level: {_lvl.upper()}')
    emit(f'<div style="border-left:3px solid {_col};padding:4px 10px;font-weight:{700 if fu.get("urgent") else 500}">'
         f'{esc(fu.get("headline", ""))}</div>')
    if fu.get("reason"):
        emit(f'<div class="cue cue-muted">{esc(fu["reason"])}</div>')
    for _ev in fu.get("evidence") or []:
        emit(f'<div class="cue">Supporting transcript evidence: {esc(_ev)}</div>')
    for _a in fu.get("actions") or []:
        emit(f'<div class="cue">→ {esc(_a)}</div>')
    for _c in fu.get("caveats") or []:
        emit(f'<div class="warn">Caution: {esc(_c)}</div>')
    card_close()
    _cf = F.get("call_flow") or {}
    if _cf.get("status") == "ok" and _cf.get("stages"):
        card_open("Call stages (modelled on a real 911 call)")
        _mark = {"done": "✔", "next": "▶", "pending": "○"}
        for _s in _cf["stages"]:
            emit(f'<div class="cue{" cue-muted" if _s["status"] == "pending" else ""}"><b>{_mark.get(_s["status"], "○")} {_s["n"]}. {esc(_s["title"])}</b>'
                 + (f'<br>“{esc(_s["suggest"])}”' if _s.get("suggest") and _s["status"] == "next" else "")
                 + (f'<br><span style="font-size:12px;color:var(--muted)">{esc(_s["note"])}</span>' if _s.get("note") and _s["status"] != "done" else "")
                 + "</div>")
        emit(f'<div class="cue cue-muted">{esc(_cf.get("disclaimer", ""))}</div>')
        card_close()
    _nq = F.get("next_questions") or {}
    _opts = fu.get("options") or []
    if _nq.get("status") == "ok" and (_nq.get("next") or _nq.get("notes")):
        card_open("Next questions to ask (planned from what is still unknown)")
        for _n in _nq.get("notes") or []:
            emit(f'<div class="warn">{esc(_n)}</div>')
        for _i, _q in enumerate(_nq.get("next") or [], 1):
            emit(f'<div class="cue"><b>{_i}.</b> “{esc(_q["text"])}”'
                 + (f'<br><span style="font-size:12px;color:var(--muted)">Hinglish: {esc(_q["hinglish"])}</span>' if _q.get("hinglish") else "")
                 + f'<br><span style="font-size:12px;color:var(--muted)">Why: {esc(_q["why"])}</span></div>')
        if _nq.get("later"):
            emit('<div class="cue cue-muted">Still unknown, ask later: ' + esc(", ".join(q["slot"].replace("_", " ") for q in _nq["later"])) + "</div>")
        card_close()
        _opts = [{"text": q["text"], "when": "Planned: " + q["why"], "caution": None} for q in _nq.get("next") or []] + _opts
    _pick = "(none)"
    if _opts:
        for _i, _o in enumerate(_opts, 1):
            emit(f'<div class="cue"><b>Option {_i}:</b> “{esc(_o["text"])}”<br><span style="font-size:12px;color:var(--muted)">'
                 f'{esc(_o.get("when") or "")}</span>'
                 + (f'<br><span style="font-size:12px;color:var(--amber)">Caution: {esc(_o["caution"])}</span>' if _o.get("caution") else "")
                 + "</div>")
        _pick = st.radio("2. Suggested question (optional - you decide whether it is appropriate)",
                         ["(none)"] + [o["text"] for o in _opts], key=f"fu_pick_{inc.id}_{n_turns}")
    _custom = st.text_area("Or enter your own question / response", key=f"fu_custom_{inc.id}_{n_turns}", height=70)
    _chosen, _src = ((_custom.strip(), "custom") if _custom.strip()
                     else (_pick, "suggested") if _pick != "(none)" else ("", None))
    if wide_button("3. Mark this question as ASKED (records it; nothing is spoken or sent)", key=f"fu_asked_{inc.id}_{n_turns}",
                   disabled=not _chosen):
        inc.add_dispatcher_turn(_chosen, source=_src)
        st.rerun()
    if inc.awaiting_caller():
        st.info(f'Question marked as asked: “{inc.last_dispatcher_question()}”. Now record or upload the caller\'s '
                f'response in the **Call input** section above - it joins this same incident.')
    st.caption(FU.FOLLOWUP_REMINDER)
    st.caption(FU.FOLLOWUP_SCRIPT_STATUS + " The absence of distress signals does not mean the caller is safe.")
    e1, e2 = st.columns(2)
    with e1:
        if wide_button("Finish call (save and keep on screen)", key=f"finish_{inc.id}"):
            end_call(hide=False)
            st.rerun()
    with e2:
        if wide_button("Start new call (clears this conversation)", key=f"newcall_{inc.id}"):
            end_call(hide=True)
            st.rerun()
elif res.get("incident"):
    st.markdown('<div class="warn">This call has been finished. Record or upload audio to start a new call.</div>',
                unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SCORE + DISPATCHER SUPPORT
# ---------------------------------------------------------------------------
c2, c3 = st.columns([2, 3], gap="medium")
with c2:
    sec("Composite confidence score")
    st.markdown(f"""<div class="card">
      <div class="score-sub">{esc(comp['name'])} - heuristic, not a probability</div>
      <div class="score-big" style="color:{colour}">{'—' if sc is None else f'{sc:.0f}'}<span style="font-size:18px;color:var(--muted)"> / 100</span></div>
      <div style="margin:6px 0"><span class="badge b-grey">{esc(comp['band'])}</span>
      <span class="badge {'b-amber' if comp.get('low_coverage') else 'b-green'}">EVIDENCE COVERAGE {comp['evidence_coverage']:.0f}%</span></div>
      <div class="bar"><div class="fill" style="width:{sc or 0}%"></div></div>
      <div class="score-sub" style="margin-top:8px">{esc(comp['disclaimer'])}</div></div>""", unsafe_allow_html=True)
    if comp.get("version") == 2:
        st.markdown('<div class="card"><div class="row"><span class="lbl">Extraction confidence</span><span class="val">'
                    f'{esc(_ec.get("band"))} ({_ec_sc}/100)</span></div><div class="row"><span class="lbl">Severity (rule-based, independent)</span>'
                    f'<span class="val">{esc(F.get("severity"))}</span></div>'
                    f'<div class="score-sub">Strongest evidence: {esc("; ".join(x["fact"] for x in comp.get("strongest_evidence", [])) or "none")}'
                    '</div></div>', unsafe_allow_html=True)
    if comp.get("renormalized"):
        st.caption(f'Weights renormalised over available components ({comp["available_weight"]*100:.0f}% of total). '
                   f'Counting missing components as 0 would give {comp["score_if_missing_counted_as_zero"]}.')

with c3:
    sec("Final dispatcher support")
    st.markdown('<div class="card">' + "".join(f'<div class="cue">{esc(l)}</div>' for l in F.get("dispatcher_support", []))
                + '</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# COMPONENT CONTRIBUTIONS
# ---------------------------------------------------------------------------
sec("Component contributions")
if comp.get("version") == 2:
    _m = comp["measurements"]
    st.markdown(
        '<div class="card"><div class="card-h">What each measurement means</div>'
        f'<div class="row"><span class="lbl">Incident evidence strength: <b>{esc(comp["band"])}</b> ({comp["score"]}/100)</span>'
        '<span class="val">how strongly grounded, de-duplicated evidence supports an incident. Missing, unavailable or '
        'non-applicable channels do not lower it.</span></div>'
        f'<div class="row"><span class="lbl">Extraction confidence: <b>{esc(_ec.get("band"))}</b> ({_ec_sc}/100)</span>'
        '<span class="val">how reliably the facts were extracted and attributed. ASR reliability is applied to each fact\'s '
        'own turn; it is not evidence of an emergency.</span></div>'
        f'<div class="row"><span class="lbl">Severity (rule-based): <b>{esc(F.get("severity"))}</b></span>'
        '<span class="val">independent of both numbers above; unchanged severity logic.</span></div></div>', unsafe_allow_html=True)
    lrows = ['<tr><th>ID</th><th style="text-align:left">Grounded fact</th><th>Strength s</th><th>Share of evidence</th><th>Points of '
             'IES</th><th>IES lost if removed</th><th>Turn</th><th style="text-align:left">Caller words / provenance</th></tr>']
    for e in comp["ledger"]:
        lrows.append(f'<tr><td>{esc(e["id"])}</td><td>{esc(e["fact"])}{" (hedged)" if e["hedged"] else ""}</td>'
                     f'<td style="text-align:center">{e["strength"]:.2f}</td>'
                     f'<td style="text-align:center">{e["effective_weight"]*100:.0f}%</td>'
                     f'<td style="text-align:center">{e["attribution_points"]:.1f}</td>'
                     f'<td style="text-align:center">{e.get("leave_one_out_drop", 0):.1f}</td>'
                     f'<td style="text-align:center">{esc(e["turn"])}</td>'
                     f'<td style="font-size:12px;color:var(--muted)">{esc(e["evidence"] or e.get("detail") or "")} · {esc(e["source"])}</td></tr>')
    lrows.append(f'<tr><td></td><td><b>Incident evidence strength</b></td><td></td><td></td><td style="text-align:center">'
                 f'<b>{comp["score"]}</b></td><td></td><td></td><td style="font-size:12px;color:var(--muted)">{esc(comp["formula"])}</td></tr>')
    st.markdown('<div class="card tbl-wrap"><table>' + "".join(lrows) + "</table></div>", unsafe_allow_html=True)
    crow = ['<tr><th style="text-align:left">Channel</th><th>Status</th><th>Effective share</th><th>Points</th>'
            '<th style="text-align:left">Note</th></tr>']
    for r in comp["rows"]:
        crow.append(f'<tr><td>{esc(r["label"])}</td><td>{status_badge(r["status"])}</td>'
                    f'<td style="text-align:center">{r["effective_weight"]*100:.0f}%</td>'
                    f'<td style="text-align:center">{r["contribution"]:.1f}</td>'
                    f'<td style="font-size:12px;color:var(--muted)">{esc(r["explanation"])}{" · " + esc(r["message"]) if r.get("message") else ""}</td></tr>')
    st.markdown('<div class="card tbl-wrap"><table>' + "".join(crow) + "</table></div>", unsafe_allow_html=True)
    for _nc in comp.get("non_evidence_cues") or []:
        st.caption(f'Shown, not counted as evidence: cue "{_nc["cue"]}" - {_nc["reason"]}')
    for _rj in comp.get("rejected_from_ledger") or []:
        st.caption(f'Excluded from IES: {_rj["fact"]} - {_rj["reason"]}')
    _au = comp.get("ies_audit") or {}
    if _au:
        st.caption(f'IES audit: recomputed {_au.get("recomputed_from_evidence_mass")} = displayed {_au.get("ies")}; '
                   f'attribution points sum to {_au.get("sum_of_attribution_points")}. {_au.get("note")}')
    if comp.get("duplicates_removed"):
        st.caption("Counted once (duplicates removed): " + "; ".join(f'{d["dropped"]} = {d["duplicate_of"]} ({d["reason"]})'
                                                                  for d in comp["duplicates_removed"]))
    with st.expander("Extraction confidence: components, per-fact ASR and uncertainty"):
        erows = ['<tr><th style="text-align:left">Component</th><th>Score</th><th>Effective weight</th><th>Points</th>'
                 '<th style="text-align:left">Basis</th></tr>']
        for r in _ec.get("components", []):
            erows.append(f'<tr><td>{esc(r["component"])}</td><td style="text-align:center">{r["score"]}</td>'
                         f'<td style="text-align:center">{r["effective_weight"]*100:.0f}%</td>'
                         f'<td style="text-align:center">{r["contribution"]}</td><td style="font-size:12px">{esc(r["explanation"])}</td></tr>')
        st.markdown('<div class="card tbl-wrap"><table>' + "".join(erows) + "</table></div>", unsafe_allow_html=True)
        for x in _ec.get("excluded_components", []):
            st.caption(f'Excluded: {x["component"]} - {x["reason"]}')
        for x in _ec.get("uncertainty_notes", []):
            st.caption("Uncertainty: " + x)
        for f_ in _ec.get("per_fact", []):
            st.caption(f'{f_["fact"]}: confidence {f_["confidence"]} (ASR {f_["asr_reliability"]} - {f_["asr_basis"]})')
    if comp.get("conflicts_and_unsupported"):
        st.caption("Unsupported / contradictory claims disclosed: " + " | ".join(comp["conflicts_and_unsupported"][:6]))
    st.caption("Excluded (neutral): " + "; ".join(f'{x["component"]} [{x["status"]}] {x["reason"]}' for x in comp["excluded_components"]))
    st.caption(comp["band_basis"])
    st.caption(comp["disclaimer"] + " Previous weighted-mean score (legacy, kept for comparison only): "
               f'{comp.get("legacy_weighted_score")}.')
else:
    rows_html = ['<tr><th style="text-align:left">Component</th><th>Base weight</th><th>Effective weight</th><th>Score</th>'
                 '<th>Contribution</th><th>% of final score</th><th>Coverage</th><th style="text-align:left">Status / how</th></tr>']
    total = comp["score"]
    for r in comp["rows"]:
        sc_txt = "—" if r["score"] is None else f'{r["score"]:.0f}'
        ct_txt = "—" if r["contribution"] is None else f'{r["contribution"]:.1f}'
        ew_txt = "—" if r["contribution"] is None else f'{r["effective_weight"]*100:.1f}%'
        # display-only share of the CRCS; contributions already sum to the CRCS
        pct_txt = "—" if r["contribution"] is None or not total else f'{100 * r["contribution"] / total:.0f}%'
        how = r["explanation"] or r.get("message") or ""
        if r.get("message") and r["explanation"]:
            how += f' · {r["message"]}'
        rows_html.append(f'<tr><td>{esc(r["label"])}</td><td style="text-align:center">{r["weight"]*100:.0f}%</td>'
                         f'<td style="text-align:center">{ew_txt}</td>'
                         f'<td style="text-align:center">{sc_txt}</td><td style="text-align:center">{ct_txt}</td>'
                         f'<td style="text-align:center">{pct_txt}</td>'
                         f'<td style="text-align:center">{r["coverage"]*100:.0f}%</td>'
                         f'<td>{status_badge(r["status"])} <span style="font-size:12px;color:var(--muted)">{esc(how)}</span></td></tr>')
    rows_html.append(f'<tr><td><b>Total</b></td><td style="text-align:center">100%</td>'
                     f'<td style="text-align:center">{"—" if total is None else "100%"}</td><td></td>'
                     f'<td style="text-align:center"><b>{"—" if total is None else total}</b></td>'
                     f'<td style="text-align:center">{"100%" if total else "—"}</td><td></td>'
                     f'<td style="font-size:12px;color:var(--muted)">{esc(comp["formula"])}</td></tr>')
    st.markdown('<div class="card tbl-wrap"><table>' + "".join(rows_html) + "</table></div>",
                unsafe_allow_html=True)
    st.caption("Base weights are expert-defined initial weights and are not statistically calibrated. "
               "Effective weights are renormalized over available components.")

    with st.expander("What-if: change the weights (recomputes the score from the same evidence, no model re-run)"):
        cols = st.columns(6)
        neww = {}
        for i, k in enumerate(risk_scoring.COMPONENT_LABELS):
            neww[k] = cols[i].number_input(risk_scoring.COMPONENT_LABELS[k], 0, 100, int(round(C.RISK_WEIGHTS[k] * 100)),
                                           step=5, key=f"w_{k}") / 100.0
        tot = sum(neww.values())
        if abs(tot - 1.0) > 1e-6:
            st.warning(f"Weights sum to {tot*100:.0f}% — they must sum to 100%.")
        else:
            alt = risk_scoring.composite(comps, neww)
            st.write(f'Score with these weights: **{alt["score"]}** ({alt["band"]}), coverage {alt["evidence_coverage"]}%. '
                     "Edit RISK_WEIGHTS in aeci_config.py to change the default.")



# ---------------------------------------------------------------------------
# AUDIO ANALYSIS (real master WAV + audio_io validation)
# ---------------------------------------------------------------------------
sec("Audio analysis")
inp = res.get("input") or {}
v = inp.get("validation") or {}
mpath = inp.get("master_path")
if not v and not mpath:
    st.markdown('<div class="card"><div class="cue cue-muted">No audio for this call (typed transcript).</div></div>',
                unsafe_allow_html=True)
else:
    if v:
        clip_pct = v.get("clipping_fraction")
        st.markdown('<div class="tiles">'
                    + tile("Duration", f'{v.get("duration_s", 0):.1f} s', f'{v.get("samplerate")} Hz master')
                    + tile("RMS level", f'{v.get("rms_dbfs")} dBFS', "whole recording")
                    + tile("Peak level", f'{v.get("peak_dbfs")} dBFS', "whole recording")
                    + tile("Clipping", "—" if clip_pct is None else f"{clip_pct*100:.2f}%", "share of clipped samples",
                           "color:var(--amber)" if (clip_pct or 0) >= C.CLIPPING_FRACTION_WARN else "")
                    + "</div>", unsafe_allow_html=True)
    if mpath and os.path.exists(mpath):
        try:
            import altair as alt
            import pandas as pd
            env = waveform_envelope(mpath, os.path.getmtime(mpath))
            if env:
                wf = alt.Chart(pd.DataFrame(env)).mark_area(color="#3b82f6", opacity=0.75).encode(
                    x=alt.X("t:Q", title="time (s)"), y=alt.Y("lo:Q", title="amplitude", scale=alt.Scale(domain=[-1, 1])),
                    y2="hi:Q").properties(height=150)
                st.altair_chart(wf, use_container_width=True)
                st.caption("Waveform of the 16 kHz master recording the pipeline analysed (min/max envelope).")
        except Exception as e:  # noqa: BLE001 -- waveform is optional; the tiles above carry the numbers
            st.caption(f"(waveform unavailable: {e})")
    elif mpath:
        st.caption(f"Audio file no longer on disk: {mpath}")

# ---------------------------------------------------------------------------
# ACOUSTIC SIGNALS + EVENTS
# ---------------------------------------------------------------------------
a1, a2 = st.columns([2, 3], gap="medium")
with a1:
    sec("Acoustic signals")
    if not acoustic or acoustic.get("status") in (None, "skipped"):
        st.markdown('<div class="cue cue-muted">Acoustic agent not run.</div>', unsafe_allow_html=True)
    else:
        sil = data(acoustic.get("silence")) or {}
        vol = data(acoustic.get("volume")) or {}
        chg = data(acoustic.get("speech_change")) or {}
        card_open()
        emit(f'{status_badge(acoustic["silence"]["status"])} Silero VAD')
        if sil:
            row("Speech / total", f'{sil["speech_duration_s"]} s / {sil["total_duration_s"]} s ({sil["speech_ratio"]*100:.0f}%)')
            row("Longest pause between speech", f'{sil["longest_pause_s"]} s' + (" ⚠ long" if sil["has_long_pause"] else ""))
            if sil.get("no_speech_detected"):
                emit('<div class="warn">No speech detected — possible silent call.</div>')
        emit(f'<div style="margin-top:8px">{status_badge(acoustic["volume"]["status"])} RMS / dBFS</div>')
        if vol:
            row("Active speech level", f'{vol.get("active_speech_dbfs")} dBFS' if vol.get("active_speech_dbfs") is not None else "n/a")
            row("Whole-file level", f'{vol.get("whole_file_dbfs")} dBFS')
            row("Low volume / possible whisper", f'{vol.get("is_low_volume")} / {vol.get("possible_whisper")}')
        emit(f'<div style="margin-top:8px">{status_badge(acoustic["speech_change"]["status"])} Speech-level change (energy only)</div>')
        if chg:
            row("Largest 1 s level jump", f'{chg.get("max_jump_db")} dB')
        card_close()
        ac_c = comps["acoustic"]
        def _fmt(v):
            return "—" if v is None else f"{v:.0f}"
        st.markdown("".join(f'<div class="cue{" cue-muted" if not s["score"] else ""}">{esc(s["name"])}: '
                            f'<b>{_fmt(s["score"])}</b> · {esc(s["detail"])}</div>'
                            for s in ac_c.get("subscores", [])), unsafe_allow_html=True)

with a2:
    sec("Background / non-verbal events (PANNs)")
    ev_stage = (acoustic or {}).get("events") or {}
    evd = data(ev_stage)
    if not evd:
        st.markdown(f'<div class="warn">{status_badge(ev_stage.get("status", "not run"))} '
                    f'{esc((ev_stage.get("message") or "PANNs not run")[:600])}</div>', unsafe_allow_html=True)
    else:
        st.caption(f'Methods: {", ".join(evd["methods_run"])} · window {evd.get("window_s")} s, hop {evd.get("hop_s")} s · '
                   f'{evd.get("n_windows")} windows. Scores are the model\'s own sigmoid outputs.')
        _bw = evd.get("input_bandwidth") or {}
        if _bw.get("limited_for_hf_events"):
            st.markdown(f'<div class="warn">{esc(_bw.get("note"))}</div>', unsafe_allow_html=True)
        groups = evd.get("event_groups", [])
        if not groups:
            st.markdown('<div class="cue cue-muted">PANNs ran: no emergency-relevant event above threshold.</div>',
                        unsafe_allow_html=True)
        else:
            try:
                import altair as alt
                import pandas as pd
                recs = [{"track": g["group"], "start": g["start_time"], "end": max(g["end_time"], g["start_time"] + 0.2),
                         "label": g["label"], "score": g["score"], "category": g["category"]} for g in groups]
                for s in (data(acoustic.get("silence")) or {}).get("speech_segments", []):
                    recs.append({"track": "caller speech (VAD)", "start": s["start_time"], "end": s["end_time"],
                                 "label": "speech", "score": None, "category": "speech"})
                df = pd.DataFrame(recs)
                order = [g["group"] for g in groups] + ["caller speech (VAD)"]
                order = list(dict.fromkeys(order))
                ch = alt.Chart(df).mark_bar(cornerRadius=2).encode(
                    x=alt.X("start:Q", title="time (s)"), x2="end:Q",
                    y=alt.Y("track:N", title=None, sort=order, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
                    color=alt.Color("category:N", scale=alt.Scale(domain=["hazard", "distress", "context", "speech"],
                                                                 range=["#dc2626", "#f59e0b", "#3b82f6", "#475569"])),
                    tooltip=["label", "score", "start", "end"]).properties(height=34 * df["track"].nunique())
                n_tracks = int(df["track"].nunique())
                try:
                    st.altair_chart(ch, use_container_width=True, height=60 + 34 * n_tracks)
                except TypeError:  # older Streamlit without height=
                    st.altair_chart(ch, use_container_width=True)
            except Exception as e:  # noqa: BLE001 -- chart is optional; the table below carries the data
                st.caption(f"(timeline chart unavailable: {e})")
            detected = evd.get("detected_events", [])
            ev_rows = []
            for g in groups:
                x = event_extra(g, detected)
                ovl = x.get("overlaps_speech_fraction")
                ev_rows.append(
                    f'<tr><td>{esc(g["label"])}</td>'
                    f'<td style="text-align:center"><span class="badge {CAT_CLS.get(g["category"], "b-grey")}" '
                    f'style="font-size:10px;padding:2px 7px">{esc(g["category"]).upper()}</span></td>'
                    f'<td style="text-align:center">{g["score"]:.2f}</td>'
                    f'<td style="text-align:center">{g["start_time"]:.1f}–{g["end_time"]:.1f} s</td>'
                    f'<td style="text-align:center">{g.get("peak_time", "—")} s</td>'
                    f'<td style="text-align:center">{esc(str(x.get("temporal_type") or "—").replace("_", " "))}</td>'
                    f'<td style="text-align:center">{"—" if ovl is None else f"{ovl*100:.0f}%"}</td>'
                    f'<td style="font-size:11px;color:var(--muted)">{esc(", ".join(g["labels"]))}</td></tr>')
            st.markdown('<div class="card tbl-wrap"><table><tr><th style="text-align:left">Event</th><th>Category</th>'
                        '<th>Model score</th><th>Time</th><th>Peak</th><th>Temporal type</th><th>Speech overlap</th>'
                        '<th style="text-align:left">Co-firing labels</th></tr>'
                        + "".join(ev_rows) + "</table></div>", unsafe_allow_html=True)
        if evd.get("clip_level_scores"):
            with st.expander("Windowed vs. original clip-level PANNs scores"):
                tops = {t["label"]: t["max_window_score"] for t in evd.get("top_window_scores", [])}
                st.table([{"label": k, "clip-level (old)": v, "best window (new)": tops.get(k)}
                          for k, v in evd["clip_level_scores"].items()])

# ---------------------------------------------------------------------------
# CONVERSATIONAL + IMPLICIT
# ---------------------------------------------------------------------------
k1, k2 = st.columns(2, gap="medium")
conv_d = data(S.get("conversation")) or {}
det = conv_d.get("deterministic") or {}
llm = conv_d.get("llm") or {}
with k1:
    sec("Conversational cues")
    cues = conv_d.get("conversation_cues", [])
    if cues:
        st.markdown("".join(f'<div class="cue"><b>{esc(c["cue"])}</b> ({c["strength"]}) — '
                            f'{esc(c["evidence"] if isinstance(c["evidence"], str) else json.dumps(c["evidence"], ensure_ascii=False))}'
                            f'{" · " + esc(c["detail"]) if isinstance(c.get("detail"), str) else ""}</div>' for c in cues),
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="cue cue-muted">No conversational cues detected.</div>', unsafe_allow_html=True)
    qa = det.get("question_answer") or {}
    st.caption(f'Question–answer analysis: {qa.get("status", "n/a")} — {qa.get("message") or ""}')
    st.caption(f'Caller words: {det.get("caller_word_count")} · words per speech-second: {det.get("words_per_speech_second")}')
with k2:
    sec("Implicit help-seeking")
    icues = conv_d.get("implicit_cues", [])
    if icues:
        st.markdown("".join(f'<div class="cue"><b>{esc(c["cue"])}</b> ({c["strength"]}) — '
                            f'{esc(c["evidence"] if isinstance(c["evidence"], str) else "; ".join(map(str, c["evidence"])))}'
                            f'{" · " + esc(c["detail"]) if isinstance(c.get("detail"), str) else ""}</div>' for c in icues),
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="cue cue-muted">No implicit help-seeking cues detected.</div>', unsafe_allow_html=True)
    st.markdown(f'LLM cue layer: {status_badge(llm.get("status", "n/a"))} '
                f'<span style="font-size:12px;color:var(--muted)">{esc(llm.get("message") or "quotes verified against transcript")}</span>',
                unsafe_allow_html=True)

sec("Contextual implicit-help and voice distress (detector score is display-only; only its auditable rule cues feed the CRCS implicit-help component)")
q1, q2 = st.columns(2, gap="medium")
with q1:
    _ih = F.get("implicit_help") or {}
    card_open("Contextual implicit-help detector (conversation-aware)")
    if _ih.get("status") == "ok":
        row("Level", f'{str(_ih.get("level")).upper()}  (evidence score {_ih.get("implicit_help_score")}/100, not a probability)')
        row("Direct help cue (reported separately)", _ih.get("direct_help_cue"))
        row("Signals", ", ".join(_ih.get("signals") or []) or "none")
        _rec = (F.get("risk_confidence") or {}).get("implicit_help_reconciliation")
        if _rec:
            row("CRCS implicit-help component vs this score", f'{_rec.get("crcs_component_score")} vs {_rec.get("detector_score")}')
            emit(f'<div class="cue cue-muted">{esc(_rec.get("explanation"))}</div>')
        for _e in _ih.get("evidence") or []:
            emit(f'<div class="cue">{esc(_e)}</div>')
        _s2 = _ih.get("stage2") or {}
        if _s2:
            row("Stage 2 (LLM judge)", _s2.get("judgement", _s2.get("message", "")))
    else:
        emit(f'<div class="warn">Contextual detector unavailable: {esc(_ih.get("message"))}</div>')
    emit('<div class="cue cue-muted">Evidence for the dispatcher only. It cannot confirm danger, and no signal does not mean safe.</div>')
    card_close()
with q2:
    _ds = F.get("distress_evidence") or {}
    card_open("Voice distress indicators (evidence only)")
    row("Status", _ds.get("status", "not run"))
    if _ds.get("status") == "ok":
        _dd = _ds.get("data") or {}
        row("Level", _dd.get("label") or _dd.get("level") or "n/a")
        if _dd.get("peak_turn") is not None:
            row("Strongest in turn", f'#{_dd["peak_turn"]} of {_dd.get("turns_assessed", 1)} assessed')
        for _c in _dd.get("cues", []):
            row(f'{_c["id"].replace("_", " ")} ({_c["strength"]})', _c.get("detail", ""))
        for _c in _dd.get("context_cues", []):
            row(f'{_c["id"].replace("_", " ")} (context)', _c.get("detail", ""))
        if not _dd.get("cues") and not _dd.get("context_cues"):
            emit('<div class="cue cue-muted">No distress cue found in the audio. This does not mean the caller is safe.</div>')
    else:
        emit(f'<div class="cue cue-muted">{esc(_ds.get("message") or "Needs caller audio; typed text has no voice cues.")}</div>')
    emit('<div class="cue cue-muted">Rule-based on the acoustic measurements already made (no extra model). Uncalibrated and not validated '
         'on emergency calls. It never changes CRCS, severity or the service recommendation.</div>')
    card_close()

# ---------------------------------------------------------------------------
# PROTOCOL / RAG
# ---------------------------------------------------------------------------
sec("Protocol / RAG evidence")
pr = data(S.get("protocol")) or {}
matches = pr.get("matches", [])
if not matches:
    st.markdown('<div class="cue cue-muted">No protocol matched.</div>', unsafe_allow_html=True)
for m in matches[:4]:
    with st.expander(f'{m["protocol_id"]} — {m["title"]}  [{m["priority"]}, {m["match_type"]}]'):
        st.write(m.get("summary"))
        if m.get("matched_keywords"):
            st.caption("Matched: " + ", ".join(m["matched_keywords"]))
        for a in m.get("dispatcher_actions", []):
            st.markdown(f"- {a}")
        st.caption(f'{m["n_sources"]} cited sources · {m.get("verification_status") or ""}'[:400])
svc = data(S.get("service")) or {}
if svc:
    import fusion_agent as _fusion_agent
    _reason_txt = _fusion_agent.display_service_reasoning(F, svc.get("reasoning"))
    st.caption(f'Service agent KB note: {svc.get("source_category")} (fallback search: {svc.get("used_fallback_kb_search")}) · '
               f'reasoning: {_reason_txt}')

# ---------------------------------------------------------------------------
# PROCESSING TIMELINE (per-stage elapsed_s from run_stage + pipeline timings)
# ---------------------------------------------------------------------------
sec("Processing timeline")
tm = res.get("timings") or {}
_ac = acoustic or {}
_phases = [
    ("Audio phase — ASR ‖ acoustic run in parallel", tm.get("asr_and_acoustic_parallel_s"),
     [("ASR", S.get("asr")), ("Acoustic · Silero VAD", _ac.get("silence")), ("Acoustic · RMS / dBFS", _ac.get("volume")),
      ("Acoustic · speech-level change", _ac.get("speech_change")), ("Acoustic · PANNs events", _ac.get("events"))]),
    ("Text agents", tm.get("text_agents_s"),
     [("Extraction", S.get("extraction")), ("Service agent", S.get("service")),
      ("Conversation / implicit cues", S.get("conversation")), ("Protocol retrieval", S.get("protocol"))]),
]
_scale = max([tm.get("total_s") or 0] + [(st_ or {}).get("elapsed_s") or 0 for _, _, rs in _phases for _, st_ in rs]) or 1
tl = []
for title, phase_s, stages in _phases:
    tl.append(f'<div class="tl-group"><span>{esc(title)}</span><span>{"—" if phase_s is None else f"{phase_s:.2f} s"}</span></div>')
    for name, stg in stages:
        stg = stg if isinstance(stg, dict) else {}
        el = stg.get("elapsed_s")
        tl.append(f'<div class="tl-row"><span>{esc(name)}</span><span>{status_badge(stg.get("status", "not run"))}</span>'
                  f'<div class="tl-bar"><div class="tl-fill" style="width:{0 if el is None else 100 * el / _scale:.1f}%"></div></div>'
                  f'<span class="tl-t">{"—" if el is None else f"{el:.2f} s"}</span></div>')
_total_s = tm.get("total_s")
tl.append(f'<div class="tl-group" style="color:var(--txt);border-top:1px solid var(--border);padding-top:8px">'
          f'<span>Total</span><span>{"—" if _total_s is None else f"{_total_s:.2f} s"}</span></div>')
st.markdown('<div class="card">' + "".join(tl) + "</div>", unsafe_allow_html=True)
st.caption("Stage times are measured by the pipeline (run_stage elapsed_s). ASR and acoustic stages overlap in time, "
           "so their times do not add up to the phase total.")

# ---------------------------------------------------------------------------
# DEBUG
# ---------------------------------------------------------------------------
sec("Technical details / debug")
with st.expander("Stage status and timings"):
    st.json({"timings": res.get("timings"), "load_status": res.get("load_status"), "errors": res.get("errors"),
             "saved_to": res.get("saved_to"), "input": res.get("input")})
with st.expander("Raw stage outputs"):
    tabs = st.tabs(["ASR", "Extraction", "Service", "Acoustic", "Conversation", "Protocol", "Risk", "Final"])
    for t, key in zip(tabs, ["asr", "extraction", "service", "acoustic", "conversation", "protocol"]):
        with t:
            st.json(S.get(key) or {})
    with tabs[6]:
        st.json(risk)
    with tabs[7]:
        st.json({k: v for k, v in F.items() if k not in ("acoustic_analysis", "risk_components")})

previous_calls(st.session_state.history[1:])
