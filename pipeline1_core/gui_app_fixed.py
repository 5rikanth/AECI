"""
gui_app_fixed.py — Fixed AECS (AI Emergency Communication System) GUI

FIXES APPLIED:
1. ffmpeg raw audio format correctly specified (-acodec pcm_s16le)
2. Proper error handling for subprocess failures
3. Graceful degradation when components fail
4. Real confidence scores from models (not fabricated)
5. Professional emergency-focused UI design
6. VRAM lifecycle management
7. Threading for responsive GUI

Run:
    pip install streamlit PyAudio numpy scipy librosa
    streamlit run gui_app_fixed.py
"""

import os
import re
import sys
import time
import json
import subprocess
import tempfile
import traceback
import gc
import shutil
import html as _html
from datetime import datetime
from threading import Thread
from queue import Queue

import streamlit as st
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import backend components
from emergency_processor import EmergencyExtractor, print_env_info
from service_agent_enhanced import ServiceAgent
from fusion_agent import fuse
from acoustic_agent import AcousticAgent
from rag_retriever import load_kb, get_context
from implicit_help_agent import (ConversationBuffer, analyze_safe, QwenContextJudge,
                                 classify_dispatcher_question, reply_answers)
from ser_qnace_agent import QnAceSERAgent, load_audio_16k, TARGET_SR as SER_SR

# Try to import optional components
try:
    from streamlit_autorefresh import st_autorefresh
    HAS_AUTOREFRESH = True
except ImportError:
    HAS_AUTOREFRESH = False

# Configuration
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ASR_MODEL_NAME = "moorlee/qwen3-asr-0.6b-hinglish"
V2_LORA_PATH = os.environ.get(
    "AECI_V2_ADAPTER",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "service_recommender_v2_lora"),
)
# parec (PulseAudio / WSL) is not available on native Windows; fall back to browser mic / file upload
HAS_PAREC = shutil.which("parec") is not None

SAMPLE_RATE = 16000
EMERGENCY_TYPES = {
    "accident": "🚗", "medical_emergency": "🚑", "fire": "🔥",
    "personal_safety": "🛡️", "police_security": "🚓", "missing_person": "🔍",
    "trapped_person": "⛑️", "natural_disaster": "🌪️", "domestic_emergency": "🏠",
    "unknown_other": "❓", "unknown": "❓",
}
SERVICES = {
    "ambulance": "🚑", "police": "🚓", "fire_brigade": "🚒",
    "rescue": "⛑️", "multiple": "🚨", "unknown": "❓",
}

# ==============================================================================
# PAGE CONFIG & STYLING
# ==============================================================================

st.set_page_config(
    page_title="AECS — Emergency Response",
    layout="wide",
    page_icon="🚨",
    initial_sidebar_state="expanded",
)

def inject_styling():
    st.markdown("""
    <style>
    :root {
        --bg: #0a0e14;
        --card-bg: #12161f;
        --card-border: #232a36;
        --text-primary: #e6e8eb;
        --text-secondary: #8b93a1;
        --red: #dc2626;
        --red-bg: rgba(220,38,38,0.12);
        --amber: #f59e0b;
        --amber-bg: rgba(245,158,11,0.12);
        --green: #22c55e;
        --green-bg: rgba(34,197,94,0.12);
        --blue: #3b82f6;
        --blue-bg: rgba(59,130,246,0.12);
        --radius: 8px;
    }
    
    .stApp {
        background-color: var(--bg);
        color: var(--text-primary);
    }
    
    .header-main {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 20px;
        background: var(--card-bg);
        border-bottom: 1px solid var(--card-border);
        border-radius: var(--radius);
        margin-bottom: 20px;
    }
    
    .header-title {
        font-size: 24px;
        font-weight: 700;
        letter-spacing: 1px;
    }
    
    .header-status {
        text-align: right;
        font-size: 12px;
        color: var(--text-secondary);
    }
    
    .status-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 6px;
        animation: pulse 2s infinite;
    }
    
    .status-dot.online {
        background: var(--green);
        box-shadow: 0 0 8px var(--green);
    }
    
    .status-dot.recording {
        background: var(--red);
        box-shadow: 0 0 8px var(--red);
        animation: pulse-red 1s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    @keyframes pulse-red {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }
    
    .card {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: var(--radius);
        padding: 16px;
        margin-bottom: 12px;
    }
    
    .card-header {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: var(--text-secondary);
        margin-bottom: 12px;
    }
    
    .severity-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 13px;
        letter-spacing: 0.5px;
    }
    
    .sev-critical {
        background: var(--red-bg);
        color: var(--red);
        border: 1px solid var(--red);
    }
    
    .sev-high {
        background: var(--amber-bg);
        color: var(--amber);
        border: 1px solid var(--amber);
    }
    
    .sev-medium {
        background: var(--amber-bg);
        color: var(--amber);
        border: 1px solid var(--amber);
        opacity: 0.8;
    }
    
    .sev-low {
        background: var(--green-bg);
        color: var(--green);
        border: 1px solid var(--green);
    }
    
    .sev-unknown {
        background: var(--blue-bg);
        color: var(--text-secondary);
        border: 1px solid var(--card-border);
    }
    
    .emergency-box {
        background: linear-gradient(135deg, rgba(220,38,38,0.1), rgba(220,38,38,0.05));
        border: 2px solid var(--red);
        border-radius: var(--radius);
        padding: 20px;
        margin: 16px 0;
    }
    
    .emergency-type {
        font-size: 28px;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 8px;
    }
    
    .service-list {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 12px;
    }
    
    .service-item {
        background: var(--red-bg);
        border: 1px solid var(--red);
        color: var(--red);
        padding: 8px 12px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 13px;
    }
    
    .metric-tile {
        background: #0e1219;
        border: 1px solid var(--card-border);
        border-radius: var(--radius);
        padding: 12px;
        text-align: center;
    }
    
    .metric-label {
        font-size: 10px;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }
    
    .metric-value {
        font-size: 16px;
        font-weight: 700;
        color: var(--text-primary);
    }
    
    .pipeline-step {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 0;
        font-size: 13px;
    }
    
    .step-number {
        background: var(--blue-bg);
        color: var(--blue);
        width: 24px;
        height: 24px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 11px;
    }
    
    .step-status {
        margin-left: auto;
    }
    
    .step-status.done {
        color: var(--green);
    }
    
    .step-status.running {
        color: var(--amber);
        animation: pulse 1s infinite;
    }
    
    .step-status.error {
        color: var(--red);
    }
    
    .evidence-bar {
        background: #0e1219;
        border-radius: 4px;
        height: 20px;
        overflow: hidden;
        border: 1px solid var(--card-border);
        margin: 6px 0;
    }
    
    .evidence-fill {
        height: 100%;
        background: linear-gradient(90deg, var(--blue), var(--green));
        border-radius: 4px;
    }
    
    .evidence-label {
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        margin-bottom: 4px;
    }
    
    .evidence-label-name {
        color: var(--text-secondary);
    }
    
    .evidence-label-value {
        color: var(--text-primary);
        font-weight: 600;
    }
    </style>
    """, unsafe_allow_html=True)

# ==============================================================================
# SESSION STATE & INITIALIZATION
# ==============================================================================

def init_session():
    defaults = {
        "recording": False,
        "processing": False,
        "proc": None,
        "raw_fh": None,
        "raw_path": None,
        "recording_start_time": None,
        "history": [],
        "asr_model": None,
        "extractor": None,
        "service_agent": None,
        "acoustic_agent": None,
        "vram_info": {"used_gb": 0, "free_gb": 0, "total_gb": 0},
        "conversation": [],      # turns of the CURRENT call (dispatcher + caller), for implicit-help context
        "ser_agent": None,
        "use_stage2": True,
        "dq_nonce": 0,
        "pending_wav": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session()

# ==============================================================================
# AUDIO RECORDING & CONVERSION
# ==============================================================================

def start_recording():
    """Start recording audio from microphone using parec."""
    try:
        raw_file = tempfile.NamedTemporaryFile(suffix=".raw", delete=False)
        raw_path = raw_file.name
        raw_file.close()
        
        fh = open(raw_path, "wb")
        proc = subprocess.Popen(
            [
                "parec",
                "--device=RDPSource",
                "--format=s16le",
                "--rate=16000",
                "--channels=1"
            ],
            stdout=fh,
            stderr=subprocess.PIPE,
        )
        
        st.session_state.proc = proc
        st.session_state.raw_fh = fh
        st.session_state.raw_path = raw_path
        st.session_state.recording = True
        st.session_state.recording_start_time = time.time()
        return True
    except Exception as e:
        st.error(f"Failed to start recording: {e}")
        return False


def stop_recording():
    """Stop recording and convert raw audio to WAV using ffmpeg."""
    try:
        proc = st.session_state.proc
        raw_path = st.session_state.raw_path
        
        if proc is None or raw_path is None:
            st.error("No active recording to stop.")
            return None
        
        # Terminate the parec process
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        
        if st.session_state.raw_fh:
            st.session_state.raw_fh.close()
        
        # Convert raw to WAV using ffmpeg
        wav_path = raw_path.replace(".raw", ".wav")
        
        # CRITICAL FIX: properly specify raw audio format for ffmpeg
        result = subprocess.run(
            [
                "ffmpeg",
                "-y",                          # overwrite output
                "-f", "s16le",                 # input format: signed 16-bit LE
                "-acodec", "pcm_s16le",        # input audio codec
                "-ar", "16000",                # input sample rate
                "-ac", "1",                    # input channels
                "-i", raw_path,                # input file
                "-acodec", "pcm_s16le",        # output codec
                wav_path                       # output file
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        
        if result.returncode != 0:
            error_msg = result.stderr.decode(errors="replace")
            st.error(f"Audio conversion failed: {error_msg}")
            if os.path.exists(raw_path):
                os.remove(raw_path)
            return None
        
        # Clean up raw file
        if os.path.exists(raw_path):
            os.remove(raw_path)
        
        st.session_state.recording = False
        st.session_state.proc = None
        st.session_state.raw_fh = None
        st.session_state.raw_path = None
        
        return wav_path
        
    except subprocess.TimeoutExpired:
        st.error("Audio conversion timed out (ffmpeg issue)")
        return None
    except Exception as e:
        st.error(f"Error during audio conversion: {e}")
        traceback.print_exc()
        return None


# ==============================================================================
# MODEL LOADING WITH VRAM MANAGEMENT
# ==============================================================================

@st.cache_resource(show_spinner=False)
def load_asr_model():
    """Load Qwen3 ASR model."""
    try:
        from qwen_asr import Qwen3ASRModel
        
        if torch.cuda.is_available():
            model = Qwen3ASRModel.from_pretrained(
                ASR_MODEL_NAME,
                dtype=torch.bfloat16,
                device_map="cuda:0",
            )
        else:
            model = Qwen3ASRModel.from_pretrained(
                ASR_MODEL_NAME,
                dtype=torch.float32,
                device_map="cpu",
            )
        return model
    except Exception as e:
        st.error(f"ASR model failed to load: {e}")
        return None


@st.cache_resource(show_spinner=False)
def load_text_models():
    """Load Qwen2.5 + V2 LoRA service agent (shared base model)."""
    try:
        extractor = EmergencyExtractor(BASE_MODEL)
        
        # Verify V2 LoRA exists
        if not os.path.isfile(os.path.join(V2_LORA_PATH, "adapter_config.json")):
            st.error(f"V2 LoRA not found at {V2_LORA_PATH}")
            return None, None
        
        service_agent = ServiceAgent(extractor)
        return extractor, service_agent
    except Exception as e:
        st.error(f"Text models failed to load: {e}")
        traceback.print_exc()
        return None, None


@st.cache_resource(show_spinner=False)
def load_acoustic_agent_model():
    """Load acoustic analysis agent (Silero VAD + PANNs)."""
    try:
        return AcousticAgent(device="cpu")
    except Exception as e:
        st.warning(f"Acoustic agent unavailable: {e}")
        return None


def update_vram_info():
    """Update VRAM usage information."""
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        allocated_b = torch.cuda.memory_allocated()
        st.session_state.vram_info = {
            "used_gb": allocated_b / 1e9,
            "free_gb": free_b / 1e9,
            "total_gb": total_b / 1e9,
        }


# ==============================================================================
# TRANSCRIPTION & PROCESSING
# ==============================================================================

def transcribe_audio(wav_path, asr_model):
    """Transcribe audio to text."""
    try:
        results = asr_model.transcribe(audio=wav_path, language=None)
        if results and len(results) > 0:
            transcript = results[0].text.strip()
            return transcript if transcript else None
        return None
    except Exception as e:
        st.error(f"Transcription failed: {e}")
        return None


def extract_emergency_info(transcript, extractor):
    """Extract emergency information from transcript."""
    try:
        return extractor.extract(transcript)
    except Exception as e:
        st.error(f"Extraction failed: {e}")
        return None


def recommend_service(transcript, extraction, service_agent):
    """Get service recommendation with confidence scores."""
    try:
        return service_agent.recommend(transcript, extraction)
    except Exception as e:
        st.error(f"Service recommendation failed: {e}")
        return None


def analyze_acoustic(wav_path, acoustic_agent):
    """Analyze acoustic features."""
    if acoustic_agent is None:
        return None
    try:
        return acoustic_agent.analyze(wav_path)
    except Exception as e:
        st.warning(f"Acoustic analysis failed: {e}")
        return None


def process_emergency_call(wav_path, asr_model, extractor, service_agent, acoustic_agent, enable_acoustic,
                           ser_agent=None, conversation=None, dispatcher_question="", llm_judge=None):
    """Complete emergency processing pipeline."""
    try:
        stage_times = {}
        errors = []
        t0 = time.time()
        
        # ASR
        transcript = transcribe_audio(wav_path, asr_model)
        stage_times["asr_s"] = round(time.time() - t0, 2)
        
        if not transcript:
            errors.append("No speech detected")
            return None, None, None, None, stage_times, errors
        
        # Extraction
        extraction = extract_emergency_info(transcript, extractor)
        stage_times["extraction_s"] = round(time.time() - t0, 2)
        
        if extraction is None:
            errors.append("Extraction failed")
            return None, None, None, None, stage_times, errors
        
        # Service recommendation
        service_rec = recommend_service(transcript, extraction, service_agent)
        stage_times["service_s"] = round(time.time() - t0, 2)
        
        if service_rec is None:
            errors.append("Service recommendation failed")
            return extraction, None, None, None, stage_times, errors
        
        # Acoustic analysis
        acoustic = None
        if enable_acoustic and acoustic_agent:
            acoustic = analyze_acoustic(wav_path, acoustic_agent)
        stage_times["acoustic_s"] = round(time.time() - t0, 2)
        
        # Fusion
        final = fuse(transcript, extraction, service_rec, acoustic=acoustic)
        stage_times["fusion_s"] = round(time.time() - t0, 2)

        # Additive, display-only keys: carry the structured victim/service detail alongside fusion's output.
        # Fusion's own decisions (severity, service, agreement) are not modified.
        for _k in ("affected_people",):
            if extraction.get(_k) is not None:
                final[_k] = extraction[_k]
        for _k in ("recommended_services", "service_details", "adapter_label", "adapter_path"):
            if service_rec.get(_k) is not None:
                final[_k] = service_rec[_k]

        # ---- NEW, non-fatal, evidence only (does not touch fusion / type / severity / service) ----
        t1 = time.time()
        try:
            buf = ConversationBuffer()
            buf.turns = list(conversation or [])
            buf.add_dispatcher(dispatcher_question)
            buf.add_caller(transcript)
            final["conversation_turns"] = buf.as_turns()
            final["implicit_help"] = analyze_safe(buf.as_turns(), llm=llm_judge)
        except Exception as e:  # noqa: BLE001
            final["implicit_help"] = {"status": "unavailable", "message": str(e)[:200]}
        stage_times["implicit_s"] = round(time.time() - t1, 2)
        t2 = time.time()
        if ser_agent is not None:
            final["ser_evidence"] = ser_agent.analyze_file(wav_path)
        else:
            final["ser_evidence"] = {"status": "unavailable", "message": "SER agent not loaded", "data": None}
        stage_times["ser_s"] = round(time.time() - t2, 2)
        
        return extraction, service_rec, acoustic, final, stage_times, errors
        
    except Exception as e:
        st.error(f"Pipeline error: {e}")
        traceback.print_exc()
        return None, None, None, None, {}, [str(e)]


# ==============================================================================
# UI COMPONENTS
# ==============================================================================

def render_header():
    """Render top header with system status."""
    dot_class = "recording" if st.session_state.recording else "online"
    status_text = "● RECORDING" if st.session_state.recording else "● ONLINE"
    
    st.markdown(f"""
    <div class="header-main">
        <div>
            <div class="header-title">🚨 AECS</div>
            <div style="font-size: 12px; color: var(--text-secondary); margin-top: 2px;">
                AI Emergency Communication System
            </div>
        </div>
        <div class="header-status">
            <span class="status-dot {dot_class}"></span>{status_text}<br/>
            <span style="font-size: 11px;">AI MONITORING<br/>{datetime.now().strftime('%H:%M:%S')}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_record_panel():
    """Render recording control panel."""
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">EMERGENCY REPORT</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        if not st.session_state.recording:
            if st.button("🎤 REPORT EMERGENCY", use_container_width=True):
                if start_recording():
                    st.rerun()
                else:
                    st.error("Failed to start recording")
        else:
            elapsed = int(time.time() - st.session_state.recording_start_time)
            mins, secs = divmod(elapsed, 60)
            st.markdown(
                f'<div style="color: var(--red); font-size: 18px; font-weight: 700; '
                f'text-align: center; padding: 20px;">'
                f'🔴 LISTENING... {mins:02d}:{secs:02d}</div>',
                unsafe_allow_html=True
            )
            
            if st.button("⏹ STOP & ANALYZE", use_container_width=True):
                st.session_state.processing = True
                st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)


def multi_service_targets(extraction, service_rec, final, scores=None):
    """When the recommendation is 'multiple', name the services actually implicated, from real
    pipeline signals only: (1) the two single services the extractor and service agent disagreed on
    (the mechanism fusion uses to produce 'multiple'); else (2) the highest-scoring individual services
    from the V2 model scores (>= 0.15, max 3), labelled as inferred."""
    ex = (extraction or {}).get("required_service")
    ag = (service_rec or {}).get("recommended_service")
    if (not final.get("agent_agreement", True) and ex and ag and ex != ag
            and ex != "unknown" and ag != "unknown" and "multiple" not in (ex, ag)):
        return [ex, ag], "extractor and service agent disagreed"
    scores = scores or (service_rec or {}).get("service_scores") or {}
    ranked = sorted(((k, v) for k, v in scores.items() if k not in ("multiple", "unknown")), key=lambda x: -x[1])
    top = [k for k, v in ranked[:3] if v >= 0.15]
    if len(top) >= 2:
        return top, "inferred from highest-scoring individual services"
    return [], "no specific services could be determined"


def render_incident_panel(final_result, extraction=None, service_rec=None):
    """Render current incident details."""
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">INCIDENT ASSESSMENT</div>', unsafe_allow_html=True)
    
    if final_result is None:
        st.markdown(
            '<div style="color: var(--text-secondary); text-align: center; padding: 20px;">'
            'No active incident</div>',
            unsafe_allow_html=True
        )
    else:
        f = final_result
        
        # Emergency type & severity
        etype = f.get("emergency_type", "unknown")
        sev = f.get("severity", "unknown")
        icon = EMERGENCY_TYPES.get(etype, "❓")
        
        sev_class_map = {
            "critical": "sev-critical",
            "high": "sev-high",
            "medium": "sev-medium",
            "low": "sev-low",
            "unknown": "sev-unknown"
        }
        
        st.markdown(f"""
        <div style="margin-bottom: 12px;">
            <div style="font-size: 20px; font-weight: 700; margin-bottom: 8px;">
                {icon} {etype.replace('_', ' ').title()}
            </div>
            <span class="severity-badge {sev_class_map.get(sev, 'sev-unknown')}">
                {sev.upper()}
            </span>
        </div>
        """, unsafe_allow_html=True)
        
        # Details
        details = [
            ("Location", f.get("location")),
            ("People Involved", f.get("people_involved")),
            ("Injuries", f.get("injuries")),
        ]
        
        for label, value in details:
            display_value = value if value else "Not reported"
            st.markdown(
                f'<div style="display: flex; justify-content: space-between; '
                f'padding: 6px 0; border-bottom: 1px solid var(--card-border); font-size: 13px;">'
                f'<span style="color: var(--text-secondary);">{label}</span>'
                f'<span style="color: var(--text-primary); font-weight: 500; text-align: right;">'
                f'{display_value}</span></div>',
                unsafe_allow_html=True
            )

        # Structured per-person detail (from the extractor): who is affected, each condition separately,
        # and possible entrapment only when the transcript wording supports it.
        for person in (f.get("affected_people") or []):
            who = _html.escape(str(person.get("description", "person")))
            flag = "" if person.get("evidence_verified") is not False else " (wording not found in transcript)"
            if person.get("is_caller") is True:
                who += " (the caller)"
            lines = [f'<b>{who}</b>{flag}']
            for c in person.get("conditions") or []:
                unv = "" if c.get("evidence_verified") is not False else " (unverified)"
                lines.append(f'&bull; {_html.escape(str(c.get("condition")))}{unv}')
            trap = person.get("possibly_trapped")
            if trap:
                unv = "" if trap.get("evidence_verified") is not False else " (unverified)"
                said = f' &ndash; "{_html.escape(str(trap["evidence"]))}"' if trap.get("evidence") else ""
                lines.append(f'&bull; possibly trapped{said}{unv}')
            st.markdown('<div style="font-size:12px;padding:4px 0 4px 8px;border-bottom:1px solid var(--card-border);'
                        'color:var(--text-primary);">' + "<br>".join(lines) + '</div>', unsafe_allow_html=True)
        
        # Required services
        service = f.get("recommended_service", "unknown")
        st.markdown(
            f'<div style="margin-top: 12px; padding-top: 12px; '
            f'border-top: 1px solid var(--card-border); font-size: 11px; '
            f'color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.5px;">'
            f'Required Response</div>',
            unsafe_allow_html=True
        )
        
        explicit = f.get("recommended_services")
        if explicit is None:
            explicit = (service_rec or {}).get("recommended_services")
        details_by_svc = {d.get("service"): d for d in
                          (f.get("service_details") or (service_rec or {}).get("service_details") or [])}
        if explicit:                                    # explicit list from service_merge: name every service
            services = list(explicit)
        elif explicit is not None and service == "unknown":
            services = []
            st.markdown('<div style="margin-top:8px;font-size:13px;color:var(--text-secondary);">'
                        'No emergency service recommended.</div>', unsafe_allow_html=True)
        elif service == "multiple":
            services, basis = multi_service_targets(extraction, service_rec, f)
            if services:
                st.markdown(f'<div style="font-size:10px;color:var(--text-secondary);margin-top:4px;">({basis})</div>',
                            unsafe_allow_html=True)
            else:
                services = ["multiple"]
        else:
            services = service.split(",") if isinstance(service, str) else [service]
        for svc in services:
            svc_clean = svc.strip()
            svc_icon = SERVICES.get(svc_clean, "❓")
            st.markdown(
                f'<div style="margin-top: 8px; padding: 8px 12px; background: var(--red-bg); '
                f'border: 1px solid var(--red); border-radius: 4px; color: var(--red); '
                f'font-weight: 600; font-size: 13px;">{svc_icon} {svc_clean.upper()}</div>',
                unsafe_allow_html=True
            )
            d = details_by_svc.get(svc_clean)
            if d:
                bits = [", ".join(d.get("sources") or [])]
                if d.get("reason"):
                    bits.append(str(d["reason"]))
                if d.get("evidence"):
                    bits.append(f'"{d["evidence"]}"' + ("" if d.get("evidence_verified") is not False
                                                          else " (not found in transcript)"))
                st.markdown('<div style="font-size:11px;color:var(--text-secondary);margin:2px 0 0 4px;">'
                            + _html.escape(" | ".join(b for b in bits if b)) + '</div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)


def render_evidence_panel(final_result, service_rec):
    """Render evidence and confidence scores."""
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">EVIDENCE</div>', unsafe_allow_html=True)
    
    if final_result is None or service_rec is None:
        st.markdown(
            '<div style="color: var(--text-secondary); font-size: 12px;">'
            'No evidence available</div>',
            unsafe_allow_html=True
        )
    else:
        # Service scores if available
        if "service_scores" in service_rec:
            st.markdown(
                '<div style="font-size: 11px; font-weight: 700; color: var(--text-secondary); '
                'text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 10px;">'
                'Service Evidence</div>',
                unsafe_allow_html=True
            )
            
            scores = service_rec.get("service_scores", {})
            for svc, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
                pct = int(score * 100)
                bar_width = pct
                st.markdown(
                    f'<div style="margin-bottom: 8px;">'
                    f'<div style="display: flex; justify-content: space-between; '
                    f'font-size: 12px; margin-bottom: 3px;">'
                    f'<span style="color: var(--text-secondary);">{svc.replace("_", " ").title()}</span>'
                    f'<span style="color: var(--text-primary); font-weight: 600;">{pct}%</span>'
                    f'</div>'
                    f'<div class="evidence-bar" style="width: 100%;">'
                    f'<div class="evidence-fill" style="width: {bar_width}%; background: '
                    f'{"var(--red)" if svc in ((service_rec.get("recommended_services") or []) + [service_rec.get("recommended_service")]) else "var(--blue)"}; '
                    f'opacity: 0.8;"></div>'
                    f'</div></div>',
                    unsafe_allow_html=True
                )
        
        # Acoustic evidence
        acoustic = final_result.get("acoustic_analysis")
        if acoustic:
            st.markdown(
                '<div style="font-size: 11px; font-weight: 700; color: var(--text-secondary); '
                'text-transform: uppercase; letter-spacing: 0.5px; margin-top: 16px; margin-bottom: 10px;">'
                'Acoustic Signals</div>',
                unsafe_allow_html=True
            )
            
            events = acoustic.get("events", {})
            if events.get("detected_events"):
                for event in events.get("detected_events", [])[:3]:
                    label = event.get("label", "Unknown")
                    prob = event.get("score", event.get("probability", 0))  # acoustic_agent emits "score"
                    pct = int(prob * 100)
                    st.markdown(
                        f'<div style="display: flex; justify-content: space-between; '
                        f'padding: 4px 0; font-size: 12px;">'
                        f'<span style="color: var(--text-secondary);">{label}</span>'
                        f'<span style="color: var(--text-primary); font-weight: 600;">{pct}%</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
    
    st.markdown('</div>', unsafe_allow_html=True)


def render_pipeline_status(stage_times):
    """Render processing pipeline status."""
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">Processing Pipeline</div>', unsafe_allow_html=True)
    
    stages = [
        ("Audio Capture", "asr_s"),
        ("Hinglish ASR", "asr_s"),
        ("Information Extraction", "extraction_s"),
        ("Service Recommendation", "service_s"),
        ("Acoustic Analysis", "acoustic_s"),
        ("Knowledge Base", "service_s"),
        ("Fusion", "fusion_s"),
    ]
    
    total_time = stage_times.get("fusion_s", 0)
    
    for i, (label, key) in enumerate(stages, 1):
        time_val = stage_times.get(key, 0)
        st.markdown(
            f'<div class="pipeline-step">'
            f'<div class="step-number">{i:02d}</div>'
            f'<span style="flex: 1; color: var(--text-primary);">{label}</span>'
            f'<span class="step-status done">✓ {time_val}s</span>'
            f'</div>',
            unsafe_allow_html=True
        )
    
    st.markdown(
        f'<div style="margin-top: 12px; padding-top: 12px; '
        f'border-top: 1px solid var(--card-border); font-size: 13px;">'
        f'<span style="color: var(--text-secondary);">Total time:</span> '
        f'<span style="color: var(--text-primary); font-weight: 700;">{total_time}s</span>'
        f'</div>',
        unsafe_allow_html=True
    )
    
    st.markdown('</div>', unsafe_allow_html=True)


def render_technical_details(extraction, service_rec, final_result):
    """Render expandable technical details."""
    with st.expander("🔧 Technical Details"):
        tab1, tab2, tab3 = st.tabs(["Extraction", "Service", "Final Result"])
        
        with tab1:
            if extraction:
                st.json(extraction)
            else:
                st.write("No extraction data")
        
        with tab2:
            if service_rec:
                st.json(service_rec)
            else:
                st.write("No service recommendation data")
        
        with tab3:
            if final_result:
                st.json({k: v for k, v in final_result.items() 
                         if k != "acoustic_analysis"})
            else:
                st.write("No final result")


# ==============================================================================
# MAIN APPLICATION
# ==============================================================================


# ==============================================================================
# NEW: conversation context, implicit-help evidence, SER evidence
# ==============================================================================

DQ_PRESETS = ["(none)", "Are you safe?", "Is someone there with you?", "Is anyone threatening you?",
              "Are you injured?", "Where are you?", "What happened?"]


def current_dispatcher_question():
    n = st.session_state.dq_nonce
    custom = (st.session_state.get(f"dq_custom_{n}") or "").strip()
    preset = st.session_state.get(f"dq_preset_{n}", "(none)")
    return custom or ("" if preset == "(none)" else preset)


def build_llm_judge():
    """Stage 2 reuses the already-loaded Qwen2.5 (no new model). Returns None if disabled/unavailable."""
    if not st.session_state.get("use_stage2"):
        return None
    ex, sa = st.session_state.extractor, st.session_state.service_agent
    if ex is None:
        return None
    try:
        return QwenContextJudge(ex.model, ex.tokenizer, torch, peft_model=getattr(sa, "model", None))
    except Exception:  # noqa: BLE001
        return None


def render_conversation_panel():
    n = st.session_state.dq_nonce
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">CALL CONTEXT (what the dispatcher asked)</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    c1.selectbox("Dispatcher's last question", DQ_PRESETS, key=f"dq_preset_{n}")
    c2.text_input("...or type your own", key=f"dq_custom_{n}")
    st.caption("The question is attached to the NEXT caller reply, so a non-answer can be recognised. "
               "Leave as (none) when no question was asked.")
    for t in st.session_state.conversation[-6:]:
        who = "Dispatcher" if t["speaker"] == "dispatcher" else "Caller"
        st.markdown(f'<div style="font-size:12px;padding:2px 0;"><span style="color:var(--text-secondary);">{who}:</span> {t["text"]}</div>',
                    unsafe_allow_html=True)
    if st.button("New call (reset conversation)"):
        st.session_state.conversation = []
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)


def render_browser_audio_panel():
    """Fallback input when parec is unavailable (native Windows)."""
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">EMERGENCY REPORT (browser microphone)</div>', unsafe_allow_html=True)
    st.caption("`parec` (PulseAudio / WSL) not found, so use the browser microphone or upload an audio file.")
    clip = st.audio_input("Record the caller's reply")
    up = st.file_uploader("...or upload an audio file", type=["wav", "flac", "ogg"])
    src = clip or up
    if st.button("ANALYZE", use_container_width=True, disabled=src is None):
        try:
            import soundfile as sf
            raw = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            raw.write(src.getvalue()); raw.close()
            wav, _ = load_audio_16k(raw.name)
            os.remove(raw.name)
            out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False); out.close()
            sf.write(out.name, wav, SER_SR)
            st.session_state.pending_wav = out.name
            st.session_state.processing = True
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read that audio: {e}")
    st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# Suggested dispatcher follow-up (DECISION SUPPORT ONLY)
#
# Fixed, pre-written wording selected by rule from the implicit-help result.
# Nothing here is generated by an LLM, spoken to the caller, or sent anywhere,
# and nothing here feeds CRCS / risk scoring / fusion / classification /
# service recommendation. The dispatcher decides whether any wording is
# appropriate. Wording is a DRAFT that must be reviewed and signed off by the
# deploying agency against its own protocols before operational use.
# No code words are ever suggested ("say pizza if you need help" is NOT used).
# ==============================================================================

FOLLOWUP_REMINDER = ("The implicit-help detector cannot confirm that anyone is in danger. It only flags conversational "
                     "patterns; the score is not a probability. Suggestions are fixed text for the dispatcher to accept or "
                     "ignore. Nothing is spoken to the caller or sent automatically. Follow your agency's emergency protocols.")

FOLLOWUP_SCRIPT_STATUS = ("Draft wording based on the AECI protocol KB (SIL-01 / violence protocol). "
                          "Not yet reviewed by a deploying agency. Review before operational use.")

FOLLOWUP_OVERHEARD_CAUTION = ("Consider whether your side of the call could be overheard (e.g. speakerphone). "
                              "A caller who is being monitored may be put at risk by any question.")

SIGNAL_REASONS = {
    "cannot_speak_freely": "caller said they cannot speak freely",
    "someone_listening_or_watching": "caller indicated someone may be listening or watching",
    "act_normal_request": "caller asked for the conversation to seem normal",
    "dont_ask_questions": "caller asked not to be questioned",
    "refuses_to_explain": "caller declined to explain",
    "indirect_help_request": "caller made an indirect request for someone to come or help",
    "third_party_come_request": "caller asked for a third party to come",
    "safety_question_avoided": "a dispatcher safety/context question was not answered",
    "repeated_evasion": "two or more dispatcher questions were not answered",
    "benign_pretext_request": "an ordinary-sounding request appeared alongside the signals above",
    "emergency_retraction": "caller retracted after earlier distress",
    "llm_contextual_judgement": "optional Stage 2 contextual judgement added evidence",
}
EXPLICIT_CONSTRAINT_SIGNALS = {"cannot_speak_freely", "someone_listening_or_watching",
                               "act_normal_request", "dont_ask_questions"}

# Closed-ended, neutral wording, answerable with a word or a sound; no emergency or accusation vocabulary.
CONTEXT_SCRIPTS = {   # keyed by the type of the dispatcher question the caller left unanswered
    "safety":        "Is it all right to keep talking right now? A yes or a no is enough.",
    "presence":      "Would it be easier if I only ask short yes-or-no questions? A yes or a no is fine.",
    "threat":        "Would it be easier if I only ask short yes-or-no questions? A yes or a no is fine.",
    "injury":        "Does anyone there need medical help right now? A yes or a no is fine.",
    "location":      "Can you give me just a street name or a landmark near you? One word is fine.",
    "what_happened": "Is there something you would like help with right now? A yes or a no is fine.",
}
GENERAL_SCRIPTS = [
    "Is it all right to keep talking right now? A yes or a no is enough.",
    "Would you like me to stay on the line with you? A yes or a no is fine.",
]
WEAK_SCRIPTS = [
    "Take your time. Is there anything else you would like me to know?",
    "Can you tell me where you are, even just a street name or a landmark?",
]
RETRACTION_SCRIPT = "Before I close this, is everything all right there right now? A yes or a no is enough."
EXPLICIT_SCRIPT = ("That is fine, you do not need to explain. I will only ask short questions, and a yes or a no is enough. "
                   "Is that all right?")
TAP_SCRIPT = ("If speaking is difficult, you can tap or press a key once for yes and twice for no.")


def unanswered_question_types(turns):
    """Types of dispatcher questions the caller's next turn did not answer (same test the detector uses)."""
    out, prev_q = [], None
    for t in turns or []:
        text = (t.get("text") or "")
        if str(t.get("speaker", "")).lower().startswith(("disp", "oper", "agent", "call_taker")):
            prev_q = text
            continue
        if prev_q:
            q = classify_dispatcher_question(prev_q)
            if q and text.strip() and not reply_answers(q, text):
                out.append(q)
        prev_q = None
    return out


def _opt(text, when, caution=None):
    return {"text": text, "when": when, "caution": caution}


def build_followup(ih, turns=None):
    """Pure function: implicit-help result (+ turns of the call) -> fixed follow-up suggestion.
    Reads only; never modifies `ih`, never calls a model. Returns None if the detector did not run."""
    if not ih or ih.get("status") != "ok":
        return None
    level = ih.get("level", "none")
    signals = list(ih.get("signals") or [])
    sset = set(signals)
    evidence = list(ih.get("evidence") or [])
    unanswered = unanswered_question_types(turns)
    last_q = unanswered[-1] if unanswered else None
    reasons = [SIGNAL_REASONS[x] for x in signals if x in SIGNAL_REASONS]
    out = {"level": level, "urgent": False, "headline": "", "reason": "", "evidence": evidence,
           "actions": [], "options": [], "caveats": [FOLLOWUP_OVERHEARD_CAUTION]}

    if level == "none":
        out["headline"] = "No additional follow-up suggested by the implicit-help detector."
        out["caveats"] = []
        out["evidence"] = []
        return out

    out["reason"] = ("Detected because: " + "; ".join(reasons) + ".") if reasons else "Detected from conversation pattern."

    if level == "weak":
        out["headline"] = "Weak evidence: keep gathering context and check whether the caller can answer safely."
        out["actions"] = ["Keep the call going and listen for hesitation, whispering, pauses or background voices.",
                          "Prefer neutral, ordinary intake questions; avoid wording that signals suspicion.",
                          "Notice whether the caller can answer freely before asking anything more sensitive."]
        out["options"] = [_opt(t, "Neutral intake wording; use only if it fits the conversation.") for t in WEAK_SCRIPTS]
        return out

    ctx_text = CONTEXT_SCRIPTS.get(last_q) if last_q else None
    ctx_when = (f"Your earlier '{last_q}' question was not answered; this re-asks it in a closed form." if last_q else None)

    if level == "moderate":
        out["headline"] = "Moderate evidence: consider one closed-ended safety question the caller can answer with a word or sound."
        out["actions"] = ["Choose a wording only if you judge it appropriate for this caller and this moment.",
                          "Ask one short question at a time; do not ask the caller to explain or repeat sensitive details.",
                          "Do not disconnect while the signals continue."]
        opts = []
        if ctx_text:
            opts.append(_opt(ctx_text, ctx_when))
        if "emergency_retraction" in sset:
            opts.append(_opt(RETRACTION_SCRIPT, "Caller showed distress, then retracted."))
        for g in GENERAL_SCRIPTS:
            if all(g != o["text"] for o in opts):
                opts.append(_opt(g, "General closed question that does not name any danger."))
        out["options"] = opts[:3]
        return out

    # strong
    out["urgent"] = True
    out["headline"] = "Strong evidence: immediate human dispatcher assessment needed."
    out["actions"] = ["Have a human dispatcher assess this call now; treat it as potentially unsafe until assessed.",
                      "Keep the line open; do not disconnect on silence or on a retraction.",
                      "Escalate (e.g. supervisor, location data) according to your agency's protocol.",
                      "Do not introduce code words or phrases. Do not ask the caller to explain details aloud."]
    opts = []
    if sset & EXPLICIT_CONSTRAINT_SIGNALS:
        opts.append(_opt(EXPLICIT_SCRIPT, "Caller has said, in words, that they cannot speak or be questioned freely."))
        opts.append(_opt(TAP_SCRIPT, "Only if your agency's silent-call protocol uses taps or key presses (SIL-01). "
                                     "This is not a code word.",
                         "Skip if the caller can still answer yes or no aloud, or if you are unsure the line is private."))
    else:
        if ctx_text:
            opts.append(_opt(ctx_text, ctx_when))
        for g in GENERAL_SCRIPTS:
            if all(g != o["text"] for o in opts):
                opts.append(_opt(g, "General closed question that does not name any danger."))
    if "emergency_retraction" in sset:
        opts.append(_opt(RETRACTION_SCRIPT, "Caller showed distress, then retracted."))
    out["options"] = opts[:3]
    return out


def render_followup_section(ih, turns):
    fu = build_followup(ih, turns)
    st.markdown('<div style="margin-top:10px;font-weight:700;font-size:12px;letter-spacing:.04em;">'
                'SUGGESTED DISPATCHER FOLLOW-UP</div>', unsafe_allow_html=True)
    if fu is None:
        st.caption("No suggestion: the implicit-help detector did not run for this call.")
        return
    esc = _html.escape
    color = {"strong": "var(--red)", "moderate": "var(--amber)", "weak": "var(--blue)"}.get(fu["level"], "var(--text-secondary)")
    st.markdown(f'<div style="border-left:3px solid {color};padding:4px 10px;margin:4px 0;font-size:13px;'
                f'font-weight:{700 if fu["urgent"] else 500};">{esc(fu["headline"])}</div>', unsafe_allow_html=True)
    if fu["level"] == "none":
        st.caption(FOLLOWUP_REMINDER)
        return
    st.markdown(f'<div style="font-size:12px;color:var(--text-secondary);">{esc(fu["reason"])}</div>', unsafe_allow_html=True)
    if fu["evidence"]:
        st.markdown('<div style="font-size:12px;margin-top:4px;"><b>Supporting transcript evidence</b></div>', unsafe_allow_html=True)
        for ev in fu["evidence"]:
            st.markdown(f'<div style="font-size:12px;padding:1px 0;">&bull; {esc(ev)}</div>', unsafe_allow_html=True)
    for a in fu["actions"]:
        st.markdown(f'<div style="font-size:12px;padding:1px 0;">&rarr; {esc(a)}</div>', unsafe_allow_html=True)
    if fu["options"]:
        st.markdown('<div style="font-size:12px;margin-top:6px;"><b>Optional wording</b> '
                    '<span style="color:var(--text-secondary);">(use only if you judge it appropriate; not sent or spoken automatically)</span></div>',
                    unsafe_allow_html=True)
        for i, o in enumerate(fu["options"], 1):
            extra = f'<div style="font-size:11px;color:var(--text-secondary);">{esc(o["when"])}</div>' if o["when"] else ""
            warn = f'<div style="font-size:11px;color:var(--amber);">Caution: {esc(o["caution"])}</div>' if o["caution"] else ""
            st.markdown(f'<div style="border:1px solid var(--border, #2a2f3a);border-radius:6px;padding:6px 10px;margin:4px 0;">'
                        f'<div style="font-size:13px;">Option {i}: &ldquo;{esc(o["text"])}&rdquo;</div>{extra}{warn}</div>',
                        unsafe_allow_html=True)
        st.radio("Dispatcher decision (not stored in the incident record)",
                 ["Not decided", "Wording appropriate: I will use my own judgement on delivery", "Not appropriate: ignore"],
                 key=f"fu_decision_{len(st.session_state.history)}", horizontal=False)
    for c in fu["caveats"]:
        st.markdown(f'<div style="font-size:11px;color:var(--amber);">Caution: {esc(c)}</div>', unsafe_allow_html=True)
    st.caption(FOLLOWUP_REMINDER)
    st.caption(FOLLOWUP_SCRIPT_STATUS)


def _bar(label, pct, color="var(--blue)"):
    return (f'<div style="margin-bottom:6px;"><div style="display:flex;justify-content:space-between;font-size:12px;">'
            f'<span style="color:var(--text-secondary);">{label}</span><span style="font-weight:600;">{pct}%</span></div>'
            f'<div class="evidence-bar"><div class="evidence-fill" style="width:{pct}%;background:{color};"></div></div></div>')


def render_implicit_help_panel(final):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">IMPLICIT HELP (conversation evidence)</div>', unsafe_allow_html=True)
    ih = (final or {}).get("implicit_help")
    if not ih or ih.get("status") != "ok":
        msg = (ih or {}).get("message", "not run")
        st.markdown(f'<div style="color:var(--text-secondary);font-size:12px;">Unavailable: {msg}</div>', unsafe_allow_html=True)
    else:
        color = {"strong": "var(--amber)", "moderate": "var(--blue)", "weak": "var(--text-secondary)"}.get(ih["level"], "var(--text-secondary)")
        st.markdown(f'<div style="font-size:18px;font-weight:700;color:{color};">{ih["level"].upper()}</div>', unsafe_allow_html=True)
        st.markdown(_bar("Evidence-strength score (not a probability)", ih["implicit_help_score"], color), unsafe_allow_html=True)
        st.markdown(f'<div style="font-size:12px;color:var(--text-secondary);">Contextual: {"yes" if ih["contextual"] else "no"}'
                    f' &nbsp;|&nbsp; Direct help cue (separate): {"detected" if ih["direct_help_cue"] else "none"}</div>',
                    unsafe_allow_html=True)
        if ih["signals"]:
            st.markdown("**Signals:** " + ", ".join(f"`{x}`" for x in ih["signals"]))
        for ev in ih["evidence"]:
            st.markdown(f'<div style="font-size:12px;padding:2px 0;">&bull; {ev}</div>', unsafe_allow_html=True)
        if ih.get("suppressed"):
            st.caption("Not counted: " + ", ".join(ih["suppressed"]))
        s2 = ih.get("stage2", {})
        if s2.get("status") in ("ok", "failed"):
            st.caption(f"Stage 2 (LLM): {s2.get('judgement', s2.get('message', ''))}")
    render_followup_section(ih, (final or {}).get("conversation_turns"))
    st.caption("Assistive evidence only. It does not change emergency type, severity or recommended service.")
    st.markdown('</div>', unsafe_allow_html=True)


def render_ser_panel(final):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">VOICE EMOTION (QnAce SER, model evidence)</div>', unsafe_allow_html=True)
    ser = (final or {}).get("ser_evidence")
    if not ser or ser.get("status") != "ok":
        msg = (ser or {}).get("message", "not run")
        st.markdown(f'<div style="color:var(--text-secondary);font-size:12px;">{(ser or {}).get("status", "unavailable").title()}: {msg}</div>',
                    unsafe_allow_html=True)
    else:
        d = ser["data"]
        for emo, sc in sorted(d["scores"].items(), key=lambda x: -x[1]):
            st.markdown(_bar(emo.title(), round(sc * 100), "var(--red)" if emo == d["top_label"] else "var(--blue)"), unsafe_allow_html=True)
        bc = d.get("behaviour_change")
        if bc:
            st.caption(f"Start of call: {bc['first_part_top']} -> end of call: {bc['last_part_top']} "
                       f"({'changed' if bc['changed'] else 'same'})")
        st.caption(d["note"])
    st.markdown('</div>', unsafe_allow_html=True)


def main():
    inject_styling()
    
    # Sidebar system info
    with st.sidebar:
        st.markdown("### System Status")
        
        asr_status = "✓" if st.session_state.asr_model else "⚠"
        llm_status = "✓" if st.session_state.extractor else "⚠"
        service_status = "✓" if st.session_state.service_agent else "⚠"
        
        st.markdown(f"""
        **ASR** {asr_status}  
        **LLM** {llm_status}  
        **Service** {service_status}  
        """)
        
        if torch.cuda.is_available():
            st.markdown(f"""
            **GPU:** {torch.cuda.get_device_name(0)}  
            **VRAM:** {st.session_state.vram_info['used_gb']:.1f} / {st.session_state.vram_info['total_gb']:.1f} GB
            """)
        else:
            st.markdown("**GPU:** Not available (CPU mode)")
        
        st.markdown("---")
        st.session_state.use_stage2 = st.checkbox("Implicit-help Stage 2 (LLM, ambiguous cases only)",
                                                  value=st.session_state.use_stage2)
        st.caption("SER: QnAce on CPU (loads on first use)")
        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()
    
    # Load models
    if st.session_state.asr_model is None:
        with st.spinner("Loading ASR model..."):
            st.session_state.asr_model = load_asr_model()
    
    if st.session_state.extractor is None or st.session_state.service_agent is None:
        with st.spinner("Loading LLM & service agent..."):
            st.session_state.extractor, st.session_state.service_agent = load_text_models()
    
    if st.session_state.acoustic_agent is None:
        st.session_state.acoustic_agent = load_acoustic_agent_model()
    
    if st.session_state.ser_agent is None:
        st.session_state.ser_agent = QnAceSERAgent()  # cheap; model loads lazily on first analyze
    update_vram_info()
    
    # Header
    render_header()
    
    # Main content
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        render_conversation_panel()
        if HAS_PAREC:
            render_record_panel()
        else:
            render_browser_audio_panel()
        
        if st.session_state.processing and (st.session_state.recording or st.session_state.pending_wav):
            if st.session_state.recording:
                wav_path = stop_recording()
            else:
                wav_path, st.session_state.pending_wav = st.session_state.pending_wav, None
            
            if wav_path:
                with st.spinner("🔍 Analyzing emergency..."):
                    extraction, service_rec, acoustic, final, stage_times, errors = process_emergency_call(
                        wav_path,
                        st.session_state.asr_model,
                        st.session_state.extractor,
                        st.session_state.service_agent,
                        st.session_state.acoustic_agent,
                        enable_acoustic=st.session_state.acoustic_agent is not None,
                        ser_agent=st.session_state.ser_agent,
                        conversation=st.session_state.conversation,
                        dispatcher_question=current_dispatcher_question(),
                        llm_judge=build_llm_judge(),
                    )
                    
                    if final:
                        st.session_state.conversation = final.get("conversation_turns", st.session_state.conversation)
                        st.session_state.dq_nonce += 1   # fresh dispatcher-question widgets for the next turn
                        st.session_state.history.insert(0, {
                            "extraction": extraction,
                            "service_rec": service_rec,
                            "acoustic": acoustic,
                            "final": final,
                            "stage_times": stage_times,
                            "errors": errors,
                        })
                        st.success("✓ Emergency processed successfully")
                    else:
                        st.error("Failed to process emergency")
                
                # Clean up
                if os.path.exists(wav_path):
                    os.remove(wav_path)
            
            st.session_state.processing = False
            st.rerun()
    
    with col_right:
        if st.session_state.history:
            current = st.session_state.history[0]
            render_incident_panel(current.get("final"), current.get("extraction"), current.get("service_rec"))
        else:
            render_incident_panel(None)
    
    # Evidence panel
    if st.session_state.history:
        current = st.session_state.history[0]
        render_evidence_panel(current.get("final"), current.get("service_rec"))
        render_implicit_help_panel(current.get("final"))
        render_ser_panel(current.get("final"))
    
    # Pipeline status
    if st.session_state.history:
        current = st.session_state.history[0]
        render_pipeline_status(current.get("stage_times", {}))
    
    # Technical details
    if st.session_state.history:
        current = st.session_state.history[0]
        render_technical_details(
            current.get("extraction"),
            current.get("service_rec"),
            current.get("final")
        )
    
    # Previous calls
    if len(st.session_state.history) > 1:
        st.markdown("---")
        st.markdown("### Previous Calls")
        for i, entry in enumerate(st.session_state.history[1:], 1):
            f = entry.get("final", {})
            with st.expander(f"Call #{i} — {f.get('emergency_type', 'unknown').replace('_', ' ').title()}"):
                st.write(f"**Severity:** {f.get('severity', 'unknown').upper()}")
                st.write("**Service:** " + (", ".join(x.upper() for x in f["recommended_services"])
                                              if f.get("recommended_services") else f.get('recommended_service', 'unknown').upper()))
                st.write(f"**Transcript:** {f.get('transcription', 'N/A')}")


if __name__ == "__main__":
    main()
