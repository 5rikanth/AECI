"""Emergency intelligence console - presentation only. Every value shown comes from the engine snapshot
(real detector / dialogue / recommender output); nothing here is hardcoded demo data."""
from __future__ import annotations

import html
import time

import altair as alt
import pandas as pd
import streamlit as st

from aeci_agent.dialogue.question_bank import Q
from aeci_agent.voice import combined as voice_combined

# Status palette (reserved status colours; always shown with an icon + label, never colour alone)
STATUS = {"critical": "#d03b3b", "serious": "#ec835a", "warning": "#fab219", "good": "#0ca30c", "neutral": "#8a8985",
          "info": "#2a78d6"}
CATEGORY_COLORS = {"distress": "#2a78d6", "violence": "#eb6834", "hazard": "#1baf7a", "context": "#eda100"}
RISK = {"critical": ("critical", "⛔", "Critical"), "high": ("serious", "🔺", "High"),
        "medium": ("warning", "⚠️", "Medium"), "low": ("good", "🔹", "Low"), "none": ("neutral", "○", "None")}
CONV_STATUS = {"active": ("info", "🟢", "In progress"), "awaiting_completion": ("warning", "⏳", "Awaiting completion"),
               "completed": ("good", "✅", "Completed"), "needs_review": ("serious", "🟠", "Caller silent - review"),
               "interrupted": ("critical", "🔴", "Interrupted")}
CLASS = {"likely_emergency": ("critical", "🚨", "Likely emergency"),
         "possible_emergency": ("warning", "❓", "Possible emergency"),
         "no_emergency_indicated": ("good", "✔", "No emergency indicated"), "unknown": ("neutral", "…", "Assessing")}
TYPE_NAMES = {"gunfire": "Possible gunfire", "violence": "Violence / threat", "break_in": "Possible break-in",
              "coded_distress": "Possible coded call for help", "fire": "Fire", "explosion": "Explosion",
              "accident": "Accident", "medical": "Medical emergency", "gas_leak": "Gas leak",
              "unspecified_emergency": "Unspecified emergency"}
REC_STATUS = {"recommended": ("serious", "📣", "Services recommended - awaiting human confirmation"),
              "clarification_needed": ("warning", "❓", "Clarification needed before a definitive recommendation"),
              "insufficient_information": ("warning", "…", "Not enough information to recommend a service yet"),
              "no_service_indicated": ("good", "✔", "No emergency service indicated"),
              "error": ("critical", "⚠️", "Recommendation engine error")}
ROLE = {"primary": ("Primary", "critical"), "additional": ("Additional", "serious"),
        "conditional": ("Conditional", "warning"), "provisional": ("Provisional - investigate", "warning")}
SERVICE_ICON = {"fire_rescue": "🚒", "ambulance": "🚑", "police": "🚓"}
AUDIO_FAMILIES = [("Shouting / screaming", {"shout", "scream", "aggression", "distressed_voice"}),
                  ("Crying / distress", {"crying"}), ("Glass breaking", {"glass_breaking"}),
                  ("Gunshot", {"gunshot"}), ("Explosion", {"explosion"}),
                  ("Sirens", {"siren"}), ("Alarms", {"alarm", "smoke_fire_alarm"}),
                  ("Impacts", {"impact", "repeated_impacts", "slap_hit"})]

CSS = """
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px;}
.tile {border: 1px solid rgba(128,128,128,.28); border-radius: 10px; padding: 10px 12px; height: 100%;}
.tile .lbl {font-size: .74rem; text-transform: uppercase; letter-spacing: .04em; opacity: .7;}
.tile .val {font-size: 1.05rem; font-weight: 650; margin-top: 2px; line-height: 1.3; word-break: break-word;}
.badge {display:inline-block; padding: 1px 9px; border-radius: 999px; font-size: .78rem; font-weight: 600;
        border: 1px solid currentColor; margin-right: 4px; white-space: nowrap;}
.card {border: 1px solid rgba(128,128,128,.28); border-left-width: 6px; border-radius: 10px; padding: 12px 14px;
       margin-bottom: 10px;}
.card h4 {margin: 0 0 6px 0; font-size: 1.08rem;}
.card .row {font-size: .9rem; margin: 3px 0;}
.card ul {margin: 2px 0 2px 18px; padding: 0; font-size: .86rem;}
.muted {opacity: .7; font-size: .85rem;}
.bar {height: 6px; border-radius: 3px; background: rgba(128,128,128,.25); margin: 4px 0 2px 0;}
.bar > div {height: 6px; border-radius: 3px;}
.banner {border-radius: 8px; padding: 8px 12px; margin: 4px 0 10px 0; border: 1px solid; font-weight: 600;}
.sec {font-size: 1.15rem; font-weight: 700; margin: 6px 0 4px 0;}
</style>
"""


def esc(x) -> str:
    return html.escape(str(x))


def badge(kind: str, icon: str, text: str) -> str:
    return f'<span class="badge" style="color:{STATUS[kind]}">{icon} {esc(text)}</span>'


def banner(kind: str, icon: str, text: str):
    c = STATUS[kind]
    st.markdown(f'<div class="banner" style="border-color:{c}; color:{c}">{icon} {esc(text)}</div>',
                unsafe_allow_html=True)


def tile(label: str, value_html: str):
    st.markdown(f'<div class="tile"><div class="lbl">{esc(label)}</div><div class="val">{value_html}</div></div>',
                unsafe_allow_html=True)


def section(title: str, caption: str | None = None):
    st.markdown(f'<div class="sec">{esc(title)}</div>', unsafe_allow_html=True)
    if caption:
        st.caption(caption)


def fmt(v):
    return {True: "Yes", False: "No"}.get(v, "—" if v in (None, "", "unknown") else str(v))


# ====================================================================== A. Incident overview
def models_banner(snap: dict):
    """Say plainly, at the top, whether the trained models (via the bridge) are answering. When the bridge is down
    the agent silently continues on built-in rules; this makes that impossible to miss."""
    b = snap.get("bridge") or {}
    s = snap.get("summary") or {}
    rec = s.get("service_recommendation") or {}
    asr = snap.get("last_asr") or {}
    status = b.get("status")
    if not b.get("enabled"):
        banner("warning", "⚠️", "Trained models OFF - the bridge is disabled in config (bridge.enabled: false). The "
                               "extractor, V2 LoRA service model and implicit-help model are NOT used; built-in rules only.")
    elif status in ("down", "degraded", "stopped"):
        why = ""
        for ev in reversed(b.get("events") or []):
            if ev.get("kind") == "status":
                why = ev.get("text", "")
                break
        banner("critical", "⛔", f"TRAINED MODELS NOT IN USE - bridge is {status}. Questions and services now come "
                                f"from built-in rules only. Check the 'AECI bridge' window and restart "
                                f"bridge\\run_bridge.bat; the dashboard reconnects by itself. {why}")
    elif status == "connecting":
        banner("info", "⏳", "Connecting to the bridge (trained models). Built-in rules answer until it is up.")
    else:
        dec = rec.get("decided_by") or ""
        if dec.startswith("rules fallback") and s.get("turns"):
            st.markdown(badge("info", "⏳", "Bridge up - waiting for the first trained-model answer (~30 s); rules "
                                            "shown meanwhile"), unsafe_allow_html=True)
        else:
            st.markdown(badge("good", "✅", "Trained models active via bridge: extractor · V2 LoRA services · "
                                           "implicit-help · question planner"), unsafe_allow_html=True)
    eng = str(asr.get("engine") or "")
    if "FALLBACK" in eng:
        banner("critical", "⛔", "Hinglish speech recognition was NOT used for the last turn - English Whisper "
                                "fallback (" + eng.split("FALLBACK:", 1)[-1].strip(" )") + ")")


def transcript_text(snap: dict) -> str:
    """Plain transcript, same format as the saved transcript.txt."""
    return "".join(f"[{time.strftime('%H:%M:%S', time.localtime(t['t']))}] {str(t['speaker']).upper()}: {t['text']}\n"
                   for t in snap.get("transcript") or [])


def transcript_panel(snap: dict):
    """Full call transcript as plain text, copyable and downloadable while the call is running."""
    txt = transcript_text(snap)
    sid = (snap.get("summary") or {}).get("session_id", "call")
    with st.expander(f"📄 Full transcript (text) · {len(snap.get('transcript') or [])} lines", expanded=False):
        st.code(txt or "(no transcript yet)", language=None)
        st.download_button("Download transcript.txt", txt.encode("utf-8"), file_name=f"{sid}_transcript.txt",
                           mime="text/plain", key="dl_transcript", disabled=not txt)


def overview(snap: dict):
    s = snap["summary"]
    rec = s.get("service_recommendation") or {}
    cls = CLASS.get(s["classification"], CLASS["unknown"])
    risk = RISK.get(s.get("risk_level", "none"), RISK["none"])
    conv = CONV_STATUS.get(s["status"], ("neutral", "", s["status"]))
    etype = TYPE_NAMES.get(s["emergency_type"] or "", "Not determined")
    loc = s["location"] if s["location"] not in ("unknown", "") else "Not yet known"
    cols = st.columns([1.15, 1.2, 0.8, 0.8, 1.6, 1.1])
    with cols[0]:
        tile("Incident status", badge(*cls))
    with cols[1]:
        tile("Emergency category", esc(etype))
    with cols[2]:
        tile("Risk level", badge(*risk))
    with cols[3]:
        tile("People affected", esc(fmt(s["people_count"])))
    with cols[4]:
        tile("Location", esc(loc) + f'<div class="muted">{esc(s["location_completeness"])}</div>')
    with cols[5]:
        tile("Conversation", badge(*conv) + f'<div class="muted">turn {s["turns"]}</div>')
    if rec.get("primary_name"):
        st.caption(f"Primary recommended service: **{rec['primary_name']}** - awaiting human confirmation")


# ====================================================================== B. Live audio intelligence
def event_state(e: dict) -> str:
    """Detected = moderate/strong and not dominated by a look-alike; otherwise Suspected."""
    lookalike = any("similar-sounding" in u or "may be the siren" in u for u in e.get("uncertainty", []))
    return "Detected" if e["confidence"] >= 0.5 and not lookalike else "Suspected"


def audio(snap: dict):
    section("B · Live audio intelligence", "Runs continuously, independent of speech recognition.")
    mic = snap["mic"]
    mstate = {"running": ("good", "🎙️", "Microphone live"), "finished": ("info", "📁", "File analysed"),
              "stopped": ("neutral", "⏹", "Stopped"), "error": ("critical", "❌", "Microphone error")}.get(
        mic["status"], ("neutral", "", mic["status"]))
    if snap["summary"].get("human_review_reasons") and any("muted" in r for r in snap["summary"]["human_review_reasons"]):
        mstate = ("critical", "🔇", "Microphone muted / blocked")
    lvl = snap["levels"][-1] if snap["levels"] else -120
    st.markdown(badge(*mstate) + f'<span class="muted"> level {lvl:.0f} dBFS · '
                f'{"caller speaking" if snap["caller_speaking"] else "agent speaking" if snap["agent_speaking"] else "quiet"}'
                f' · monitored {snap["stream_time"]:.0f} s</span>', unsafe_allow_html=True)
    events = snap["events"]
    chips = []
    for name, groups in AUDIO_FAMILIES:
        evs = [e for e in events if e["group"] in groups]
        if not evs:
            chips.append(f'<span class="badge" style="color:{STATUS["neutral"]}">○ {esc(name)}</span>')
            continue
        best = max(evs, key=lambda e: e["confidence"])
        state = event_state(best)
        kind = "critical" if state == "Detected" else "warning"
        chips.append(f'<span class="badge" style="color:{STATUS[kind]}">{"●" if state == "Detected" else "◐"} '
                     f'{esc(name)}: {state} {best["confidence"]:.2f}</span>')
    st.markdown(" ".join(chips), unsafe_allow_html=True)
    st.caption("● Detected = moderate/strong evidence · ◐ Suspected = weak, or a look-alike sound scored higher · "
               "○ not detected. Scores are evidence strength, not proof.")
    if events:
        df = pd.DataFrame([{
            "time": time.strftime("%H:%M:%S", time.localtime(e["wall_time"])) if e.get("wall_time") else "",
            "at (s)": f'{e["t_start"]:.1f}-{e["t_end"]:.1f}', "sound": e["wording"], "status": event_state(e),
            "confidence": e["confidence"], "category": e["category"], "start": e["t_start"], "end": e["t_end"],
            "evidence": "; ".join(e["evidence"][:2]), "uncertainty": "; ".join(e["uncertainty"][:2])}
            for e in sorted(events, key=lambda e: e["t_start"])])
        st.dataframe(df[["time", "at (s)", "sound", "status", "confidence"]], hide_index=True, width="stretch",
                     column_config={"confidence": st.column_config.ProgressColumn(
                         "confidence", min_value=0.0, max_value=1.0, format="%.2f")},
                     height=min(260, 38 + 35 * len(df)))
        tl = alt.Chart(df).mark_bar(cornerRadius=4, height=12).encode(
            x=alt.X("start:Q", title="seconds"), x2="end:Q", y=alt.Y("sound:N", title=None),
            color=alt.Color("category:N", scale=alt.Scale(domain=list(CATEGORY_COLORS),
                                                          range=list(CATEGORY_COLORS.values())),
                            legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["sound", "status", alt.Tooltip("confidence:Q", format=".2f"), "evidence", "uncertainty"]
        ).properties(height=max(70, 24 * df["sound"].nunique()))
        st.altair_chart(tl, width="stretch")
    else:
        st.caption("No acoustic events detected so far.")


# ====================================================================== C. Conversation
def conversation(snap: dict):
    s = snap["summary"]
    conv = CONV_STATUS.get(s["status"], ("neutral", "", s["status"]))
    section("C · Conversation")
    p = snap.get("ptt") or {}
    ptt_badge = ""
    if p.get("enabled"):
        ptt_badge = (badge("serious", "🎙️", f"Recording - release {p.get('key', 'T')} to send") if p.get("recording")
                     else badge("neutral", "⌨️", f"Hold {p.get('key', 'T')} to talk"))
    st.markdown(badge(*conv) + ptt_badge + (badge("info", "🔊", "Agent speaking") if snap["agent_speaking"] else "")
                + (badge("info", "🗣️", "Caller speaking") if snap["caller_speaking"] and not p.get("enabled") else "")
                + f'<span class="muted"> speech recognition: {esc(snap["asr_status"])}</span>', unsafe_allow_html=True)
    box = st.container(height=430)
    with box:
        for t in snap["transcript"]:
            if t["speaker"] == "system":
                st.caption(f"⚙️ {t['text']}")
                continue
            if t["speaker"] == "agent":
                if str(t["kind"]).startswith("older_"):
                    kind = ("Question · older AECI" if t["kind"] in ("older_question", "older_completion")
                            else "Holding line" if t["kind"] == "older_holding" else "Spoken response · older AECI")
                else:
                    kind = "Question" if t["kind"] in Q and t["text"].rstrip().endswith("?") else "Spoken response"
                with st.chat_message("assistant", avatar="🛟"):
                    st.markdown(f"{esc(t['text'])}  \n<span class='muted'>{kind} · "
                                f"{time.strftime('%H:%M:%S', time.localtime(t['t']))}</span>", unsafe_allow_html=True)
            else:
                conf = f" · ASR confidence {t['asr_confidence']:.2f}" if t.get("asr_confidence") is not None else ""
                with st.chat_message("user", avatar="📞"):
                    st.markdown(f"{esc(t['text'])}  \n<span class='muted'>Caller · "
                                f"{time.strftime('%H:%M:%S', time.localtime(t['t']))}{conf}</span>",
                                unsafe_allow_html=True)


# ====================================================================== D. Emergency analysis
def field_status(slot: dict | None, value) -> tuple[str, str]:
    if slot is None:
        return ("Missing", "neutral") if value in (None, "", "unknown") else ("Confirmed", "good")
    if slot.get("resolved_unknown"):
        return "Caller could not answer", "serious"
    if slot.get("value") is None:
        return "Missing", "neutral"
    return ("Confirmed (caller)", "good") if slot.get("source") in ("speech", "answer") else ("Suspected", "warning")


def analysis(snap: dict, state: dict):
    s = snap["summary"]
    section("D · Emergency analysis", "Confirmed = stated by the caller · Suspected = inferred from sound or context "
                                      "· Missing = not yet known")
    etype = TYPE_NAMES.get(s["emergency_type"] or "", "Not determined")
    tstat = ("Confirmed (caller)", "good") if s.get("classification") == "likely_emergency" and \
        snap.get("caller_confirmed_emergency") else (("Suspected", "warning") if s["emergency_type"] else
                                                      ("Missing", "neutral"))
    loc_full = s["location_completeness"] == "full"
    rows = [("Emergency type", etype, tstat),
            ("Address / location", s["location"] if s["location"] != "unknown" else "—",
             ("Confirmed (caller)", "good") if loc_full else
             (("Partial", "warning") if s["location_completeness"] == "partial" else
              field_status(state.get("location_slot"), None)))]
    for label, key in [("Number of people", "people_count"), ("Injuries", "injuries"),
                       ("Immediate danger", "immediate_danger"), ("Threat still nearby", "threat_nearby"),
                       ("Injured person conscious", "victim_conscious"), ("Caller can speak freely",
                                                                           "can_speak_freely")]:
        slot = state.get(key)
        rows.append((label, fmt(s[key]) if not str(s[key]).startswith("unknown") else "—", field_status(slot, None)))
    body = "".join(f"<tr><td>{esc(a)}</td><td><b>{esc(b)}</b></td><td>{badge(c[1], '', c[0])}</td></tr>"
                   for a, b, c in rows)
    st.markdown(f'<table style="width:100%; font-size:.9rem"><tr><th align=left>Field</th><th align=left>Value</th>'
                f'<th align=left>Status</th></tr>{body}</table>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Classification confidence:** {s['confidence']:.2f} *(evidence strength, not a probability)*")
        with st.expander(f"Speech evidence ({len(s['speech_evidence'])})"):
            for e in s["speech_evidence"] or ["—"]:
                st.markdown(f"- {esc(e)}")
    with c2:
        with st.expander(f"Acoustic evidence ({len(s['acoustic_evidence'])})"):
            for e in s["acoustic_evidence"] or ["—"]:
                st.markdown(f"- {esc(e)}")
        with st.expander(f"Uncertainty ({len(s['uncertainty'])})"):
            for u in s["uncertainty"] or ["—"]:
                st.markdown(f"- {esc(u)}")


# ====================================================================== E. Recommended services
def services(snap: dict, on_confirm=None):
    rec = snap["summary"].get("service_recommendation") or {}
    section("E · Recommended emergency services", "Decision support only - nothing is dispatched automatically.")
    if not rec:
        banner("critical", "⚠️", "No recommendation result available - the recommendation engine has not run. "
                                 "Check the technical log.")
        return
    stt = REC_STATUS.get(rec["status"], REC_STATUS["error"])
    banner(*stt)
    st.caption(f"{rec['explanation']}  \nEngine: {rec['engine']}"
               + (f"  \n**Decided by:** {rec['decided_by']}" if rec.get("decided_by") else ""))
    for n in rec.get("notes", []):
        st.warning(n, icon="⚠️")
    recs = rec["recommendations"]
    if not recs and rec["status"] == "no_service_indicated":
        st.info("No service card is shown because no emergency is indicated.", icon="✔")
    cols = st.columns(2) if len(recs) > 1 else [st.container()]
    for i, r in enumerate(recs):
        role_txt, role_kind = ROLE.get(r["role"], (r["role"], "neutral"))
        pk = {"critical": "critical", "high": "serious", "medium": "warning", "low": "good"}[r["priority"]]
        border = STATUS[role_kind if r["role"] in ("provisional", "conditional") else pk]
        human = "Confirmed by human operator (recorded only)" if rec.get("human_confirmed") else r["human_confirmation"]
        ev = "".join(f"<li>{esc(e)}</li>" for e in r["evidence"][:5]) or "<li>—</li>"
        cond = f'<div class="row"><b>Condition:</b> {esc(r["condition"])}</div>' if r.get("condition") else ""
        miss = f'<div class="row muted">Missing: {esc(", ".join(r["missing"]))}</div>' if r.get("missing") else ""
        src_kind = ("good" if ("model agrees" in r["source"] or "LoRA" in r["source"]) else
                    "warning" if r.get("decided_by") == "safety_net" else "info")
        cards_html = f"""
<div class="card" style="border-left-color:{border}">
  <h4>{SERVICE_ICON.get(r['service'], '')} {esc(r['name'])}</h4>
  <div>{badge(role_kind, '', role_txt)}{badge(pk, '', 'Priority: ' + r['priority'])}{badge(src_kind, '', r['source'])}</div>
  <div class="row"><b>Reason:</b> {esc(r['reason'])}</div>{cond}
  <div class="row"><b>Evidence:</b></div><ul>{ev}</ul>
  <div class="row"><b>Confidence:</b> {r['confidence']:.2f} <span class="muted">(evidence strength)</span></div>
  <div class="bar"><div style="width:{int(r['confidence'] * 100)}%; background:{STATUS['info']}"></div></div>
  <div class="row"><b>Model:</b> {esc(r.get('model_agreement') or '—')}</div>{miss}
  <div class="row"><b>Status:</b> {esc(human.capitalize())}</div>
</div>"""
        with cols[i % len(cols)]:
            st.markdown(cards_html, unsafe_allow_html=True)
    model_panel(rec.get("model") or {})
    if recs and not rec.get("human_confirmed") and on_confirm is not None and rec["status"] == "recommended":
        if st.button("✔ Confirm recommended services (records the human decision only - no contact is made)"):
            on_confirm()


def model_panel(m: dict):
    status = m.get("status", "disabled")
    primary = m.get("agreement") == "primary (the model decides)"
    title = ("Trained service model - V2 LoRA DECIDES" + (f" · {m.get('source_name')}" if m.get("source_name") else "")
             if primary else "Model opinion - V2 LoRA service recommender")
    with st.expander(f"{title} ({status})", expanded=status == "unavailable"):
        st.caption(m.get("name", ""))
        if status == "unavailable":
            st.error(f"The service model is unavailable: {m.get('error')}. Showing rule-based recommendations only.")
        elif status == "disabled":
            st.info("Model disabled - recommendations are rule-based only.")
        elif status in ("loading", "not loaded"):
            st.info("Loading the model (about 20 s, ~6 GB RAM)... rule-based recommendations are shown meanwhile.")
        if m.get("label"):
            fresh = "" if m.get("fresh") else " · (re-running on newer information)"
            if primary:
                st.markdown(f"**Model label:** {esc(m['label_name'])} · confidence {m.get('confidence')} · "
                            f"rules alone would choose: **{esc(', '.join(m.get('rules_would_choose') or []) or 'nothing')}**"
                            f"{fresh}")
            else:
                st.markdown(f"**Model label:** {esc(m['label_name'])} · confidence {m.get('confidence')} · "
                            f"agreement with rules: **{esc(m.get('agreement', '—'))}** · {m.get('latency_s')} s{fresh}")
            if m.get("reasoning"):
                st.markdown(f"> {esc(m['reasoning'])}")
                st.caption("⚠️ The model's reasoning text is NOT verified: in testing it sometimes mentioned facts the "
                           "caller never said. Only its service label is compared with the rules.")
            if m.get("scores"):
                st.caption("First-token label probabilities (not calibrated): " +
                           ", ".join(f"{k} {v:.2f}" for k, v in sorted(m["scores"].items(), key=lambda x: -x[1])))
        elif status == "running":
            st.info("Model is running on the latest information (~25 s on CPU).")


# ====================================================================== F. Information collection
def collection(snap: dict):
    s = snap["summary"]
    section("F · Information collection and completion")
    items = [("Location", s["location"]), ("People", s["people_count"]), ("Immediate danger", s["immediate_danger"]),
             ("Injuries", s["injuries"]), ("Threat nearby", s["threat_nearby"]),
             ("Conscious/breathing", s["victim_conscious"]), ("Everyone out", s["everyone_out"]),
             ("What happened", s["situation"])]
    got = [f"{a}: {fmt(b)}" for a, b in items if b not in (None, "unknown", "") and not str(b).startswith("unknown")]
    asked = []
    for t in snap["transcript"]:
        if t["speaker"] == "agent" and t["kind"] in Q and t["kind"] != "completion":
            txt = Q[t["kind"]].text.split("{")[0].strip() or t["text"]
            if txt not in asked:
                asked.append(txt)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Collected**")
        for g in got or ["—"]:
            st.markdown(f"- ✔ {esc(g)}")
    with c2:
        st.markdown("**Missing**")
        for m in s["missing_critical"] or ["none"]:
            st.markdown(f"- ○ {esc(m)}")
    with c3:
        st.markdown(f"**Questions asked ({len(asked)})**")
        for q in asked[-8:] or ["—"]:
            st.markdown(f"- {esc(q)}")
    ans = {"accepted": badge("good", "✅", "Caller accepted"), "rejected": badge("warning", "↩", "Caller rejected")}.get(
        s["completion_answer"], badge("neutral", "", "No answer yet"))
    st.markdown(
        badge("good" if s["sufficient_information"] else "warning", "", "Sufficient information: "
              + ("yes" if s["sufficient_information"] else "not yet"))
        + badge("info" if s["completion_asked"] else "neutral", "", "Completion question asked: "
                + ("yes" if s["completion_asked"] else "no")) + ans, unsafe_allow_html=True)


# ====================================================================== G. Human review
def human_review(snap: dict, on_confirm=None):
    s = snap["summary"]
    rec = s.get("service_recommendation") or {}
    section("G · Human review")
    if s["human_review_required"]:
        banner("serious", "👁", "Human review REQUIRED")
        for r in s["human_review_reasons"]:
            st.markdown(f"- {esc(r)}")
    else:
        banner("good", "✔", "No specific review trigger - a human still confirms any escalation")
    etype = TYPE_NAMES.get(s["emergency_type"] or "", "undetermined situation")
    svc = ", ".join(r["name"] + f" ({r['role']})" for r in rec.get("recommendations", [])) or "none"
    st.markdown(
        f"**Summary:** {esc(CLASS.get(s['classification'], CLASS['unknown'])[2])} - {esc(etype)}; location "
        f"{esc(s['location'])}; people {esc(fmt(s['people_count']))}; injuries {esc(fmt(s['injuries']))}; "
        f"immediate danger {esc(fmt(s['immediate_danger']))}.  \n**Recommended services:** {esc(svc)}  \n"
        f"**Evidence:** {len(s['speech_evidence'])} speech item(s), {len(s['acoustic_evidence'])} acoustic event(s).  \n"
        f"**Uncertainties:** {esc('; '.join(s['uncertainty'][:4]) or 'none')}")
    if rec.get("human_confirmed"):
        st.success("Escalation confirmed by a human operator (recorded only; this prototype contacts no one).")
    st.caption("This prototype never contacts emergency services or dispatches responders.")


BRIDGE_STATUS = {"up": ("good", "🟢", "Connected"), "connecting": ("info", "…", "Connecting"),
                 "degraded": ("warning", "🟠", "Degraded - a turn failed"), "down": ("serious", "🔴", "Down - agent is using its own rules only"),
                 "stopped": ("neutral", "○", "Stopped"), "disabled": ("neutral", "○", "Not enabled")}


LEVEL_UI = {"indicated": ("serious", "🔴", "Distress indicators present"),
            "possible": ("warning", "🟠", "Possible distress indicators"),
            "none_detected": ("neutral", "○", "No distress indicator found (this does not mean the caller is safe)")}
CUE_TITLE = {"distress_sound": "Distress sound (scream / cry / wail)", "sudden_loudness_change": "Sudden loudness change",
             "loud_speech": "Very loud speech", "rapid_speech": "Fast speech", "halting_speech": "Halting speech",
             "loudness_variation": "Loudness swings", "pitch_agitation": "Rapid pitch changes",
             "whispered_or_quiet_speech": "Whispered / very quiet speech (context)"}


def voice_distress(d: dict):
    """Voice distress cues from the older project's acoustic + distress code (rule-based, CPU, display only)."""
    if not d or not d.get("enabled"):
        return
    st.markdown("**Voice distress cues** (fast / whispered speech, loudness jumps, screaming, crying)")
    if d.get("available") is False:
        st.info("The bridge is running without the distress provider (started with --no-distress).", icon="ℹ️")
        return
    if not d.get("clips"):
        st.caption("No caller audio yet.")
        return
    peak, last = d.get("peak"), d.get("latest")
    lv = ((peak or {}).get("data") or {}).get("level")
    if lv:
        kind, icon, text = LEVEL_UI.get(lv, LEVEL_UI["none_detected"])
        pd_ = (peak or {}).get("data") or {}
        st.markdown(badge(kind, icon, "Call so far: " + text) + f'<span class="muted">peak at utterance {pd_.get("peak_turn")} '
                    f'· {pd_.get("turns_assessed")} utterance(s) assessed</span>', unsafe_allow_html=True)
    else:
        st.caption("Nothing assessed yet." if not d.get("analysed") else "No result.")
    if last and last.get("level"):
        kind, icon, text = LEVEL_UI.get(last["level"], LEVEL_UI["none_detected"])
        st.markdown(f'Latest utterance ({last.get("duration_s")}s): ' + badge(kind, icon, text), unsafe_allow_html=True)
        for c in (last.get("cues") or []):
            st.markdown(f'- **{esc(CUE_TITLE.get(c.get("id"), c.get("id")))}** ({esc(c.get("strength"))}): {esc(c.get("detail"))}')
        for c in (last.get("context") or []):
            st.markdown(f'- _{esc(CUE_TITLE.get(c.get("id"), c.get("id")))}_: {esc(c.get("detail"))}')
    elif last and last.get("message"):
        st.caption(esc(last["message"]))
    cav = (last or {}).get("caveats") or []
    if cav:
        st.caption(" ".join(esc(x) for x in cav))
    st.caption(f'clips: {d.get("clips")} · analysed: {d.get("analysed")} · skipped: {d.get("skipped")} · '
               f'rules-only: {d.get("rules_only")} · waiting: {d.get("pending")}')
    rec = d.get("recent") or []
    if rec:
        with st.expander("Voice distress, per utterance", expanded=False):
            st.dataframe(pd.DataFrame([{"#": r.get("seq"), "mode": r.get("mode"), "sec": r.get("duration_s"),
                                        "level": r.get("level"), "points": r.get("points"),
                                        "cues": ", ".join(c.get("id", "") for c in (r.get("cues") or [])),
                                        "context": ", ".join(c.get("id", "") for c in (r.get("context") or [])),
                                        "words": (r.get("text") or "")[:50], "note": r.get("error") or r.get("message")}
                                       for r in rec]), use_container_width=True, hide_index=True)


def older_analysis(snap: dict):
    """Display-only panel: what the OLDER AECI intelligence (language-model extraction, service LoRA, evidence strength,
    implicit-help detector, question planner) made of the same conversation. It never changes the agent's own result."""
    b = snap.get("bridge") or {}
    if not b.get("enabled"):
        return
    drv = snap.get("driver") or {}
    if drv.get("enabled"):
        section("Older AECI analysis (drives this call)",
                "The older, model-based pipeline chooses every spoken question. Panels A, D and E below are the agent's "
                "fast built-in rule view of the same call, for comparison.")
        if drv.get("waiting"):
            st.info(f"Analysing the caller's last turn ({drv.get('waiting_s')} s)... about 30 s on this laptop GPU.",
                    icon="⏳")
        st.caption(f"Questions from the older AECI: {drv.get('old_questions', 0)} · built-in fallbacks: "
                   f"{drv.get('fallbacks', 0)} · superseded turns: {drv.get('stale_skipped', 0)}")
    else:
        section("F · Older AECI analysis (display only)",
                "Second opinion from the older, model-based pipeline, fed with the same caller turns. It does not change the "
                "agent's questions or the recommendation above.")
    kind, icon, label = BRIDGE_STATUS.get(b.get("status"), BRIDGE_STATUS["stopped"])
    st.markdown(badge(kind, icon, label) + f'<span class="muted">turns analysed: {b.get("turns_sent", 0)} · rules-only turns: '
                f'{b.get("turns_rules_only", 0)} · withheld (low ASR confidence): {b.get("turns_withheld", 0)} · waiting: '
                f'{b.get("turns_pending", 0)}' + (f' · last turn took {b["last_latency_s"]}s' if b.get("last_latency_s") is not None else "")
                + "</span>", unsafe_allow_html=True)
    voice_distress(b.get("distress"))
    a = b.get("latest")
    if not a:
        st.info("No older-system result yet. Turns are analysed in the background; the agent does not wait for them.", icon="⏳")
    else:
        mine = (snap.get("summary") or {})
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            tile("Type", esc(fmt(a.get("emergency_type"))))
        with c2:
            tile("Severity", esc(fmt(a.get("severity"))))
        with c3:
            tile("Services", esc(", ".join(a.get("recommended_services") or []) or "—"))
        with c4:
            r = a.get("risk") or {}
            tile("Evidence strength", esc(f'{r.get("score")} ({r.get("band")})' if r.get("score") is not None else "—"))
        st.markdown(f'<div class="row"><b>Location:</b> {esc(fmt(a.get("location")))} &nbsp;·&nbsp; <b>Implicit-help:</b> '
                    f'{esc(fmt((a.get("implicit_help") or {}).get("level")))}</div>', unsafe_allow_html=True)
        for pr in (a.get("protocols") or [])[:2]:
            st.caption(f'Protocol {pr.get("protocol_id")}: {pr.get("title")} ({pr.get("priority")})')
        mine_type = mine.get("emergency_type")
        theirs = a.get("emergency_type")
        mine_services = {x.get("service") for x in (mine.get("service_recommendation") or {}).get("recommendations", []) if isinstance(x, dict)}
        if theirs in (None, "unknown") and a.get("recommended_services") == [] and mine_type:
            st.caption("The older system has not established an emergency type from the words so far.")
        elif a.get("recommended_services") and not mine_services:
            banner("warning", "⚠️", "The older system recommends " + ", ".join(a["recommended_services"])
                   + " but the agent has no service recommendation yet - operator to review.")
        nq = (a.get("next_questions") or {})
        if nq.get("next"):
            st.markdown("**Older planner's next questions** " + ("(the top one is spoken: the older AECI drives this call)"
                        if (snap.get("driver") or {}).get("enabled") else "(not asked; the agent chooses its own):"))
            for qq in nq["next"][:3]:
                st.markdown(f'- {esc(qq.get("text"))}')
        for note in (a.get("dispatcher_support") or [])[:3]:
            st.caption(esc(note))
        if a.get("errors"):
            st.warning("Older-system warnings: " + "; ".join(str(e)[:120] for e in a["errors"][:3]), icon="⚠️")
    rt = b.get("recent_turns") or []
    if rt:
        with st.expander("Bridge turns", expanded=False):
            st.dataframe(pd.DataFrame([{"seq": r.get("seq"), "mode": r.get("mode"), "latency_s": r.get("latency_s"),
                                        "asr_conf": r.get("asr_confidence"), "text": (r.get("text") or "")[:70],
                                        "note": r.get("error")} for r in rt]), use_container_width=True, hide_index=True)
    for e in (b.get("events") or [])[-4:]:
        st.caption(f'{time.strftime("%H:%M:%S", time.localtime(e["t"]))}  {e["kind"]}: {e["text"]}')


def tech_log(snap: dict):
    with st.expander("Technical log (for developers)"):
        st.markdown("**Engine log**")
        st.dataframe(pd.DataFrame([{"time": time.strftime("%H:%M:%S", time.localtime(l["t"])), "kind": l["kind"],
                                    "text": l["text"]} for l in snap["log"]]), hide_index=True, width="stretch")
        if snap["errors"]:
            st.markdown("**Errors**")
            for e in snap["errors"]:
                st.code(e)
        st.markdown("**Rejected acoustic candidates**")
        st.dataframe(pd.DataFrame(snap["rejected"]), hide_index=True, width="stretch")
        st.caption("Top AudioSet labels now: " + ", ".join(f"{l} {s:.2f}" for l, s in snap["top_labels"]))
        m = (snap["summary"].get("service_recommendation") or {}).get("model") or {}
        if m.get("raw_output"):
            st.markdown("**Service model raw output**")
            st.code(m["raw_output"])


# ====================================================================== Agents and models
IH_LABELS = ("none", "possible", "covert")


def _card(title: str, model: str, where: str, status: str | None, lines: list[str]):
    ok = status in ("ok", "ready", "running", "up", None)
    kind = "good" if status in ("ok", "ready") else "neutral" if ok else "warning"
    st.markdown(f'<div class="tile"><div class="lbl">{esc(title)}</div>'
                f'<div class="muted" style="font-size:0.8em">{esc(model)} · {esc(where)}</div>'
                + (badge(kind, "●", status) if status else "") + "</div>", unsafe_allow_html=True)
    for ln in lines:
        st.markdown(ln, unsafe_allow_html=True)


def _pct(x):
    try:
        return f"{100 * float(x):.0f}%"
    except (TypeError, ValueError):
        return "—"


def agents_panel(snap: dict):
    """One card per agent / model: what each one said about the latest caller turn."""
    b = snap.get("bridge") or {}
    a = (b.get("latest") or {}).get("agents") or {}
    section("Agents and models - what each one said",
            "Latest caller turn. Older AECI cards update when its analysis arrives (~30 s); the others update at once.")
    if not b.get("enabled"):
        st.caption("The bridge to the older AECI is off, so only the agent's own components are shown.")
    cards = []

    la = snap.get("last_asr") or {}
    cards.append(("Speech recognition", f"Whisper {la.get('model') or ''}".strip(), la.get("device") or "CPU",
                  ("error" if la.get("error") else "ok") if la else None,
                  [f'"{esc(la.get("text") or "(no words)")}"',
                   f'confidence {la["confidence"]:.2f} · {la.get("seconds")} s for {la.get("audio_s")} s of audio'
                   if la.get("confidence") is not None else ""] if la else ["Nothing transcribed yet."]))

    top = snap.get("top_labels") or []
    evs = snap.get("events") or []
    cards.append(("Sound events (always on)", "PANNs Cnn14 + DSP detectors", "CPU", "running",
                  [("Detected: " + ", ".join(esc(f"{e.get('group')} {e.get('confidence', 0):.2f}") for e in evs[-4:]))
                   if evs else "No alarming sounds detected.",
                   ("Hearing now: " + ", ".join(esc(str(t[0] if isinstance(t, (list, tuple)) else t)) for t in top[:3]))
                   if top else ""]))

    d = (b.get("distress") or {})
    last = d.get("latest") or {}
    cards.append(("Voice distress", "older AcousticAgent + distress_agent (rules)", "CPU",
                  "ok" if last.get("level") else (None if not d.get("clips") else "waiting"),
                  [f'level: **{esc(fmt(last.get("level")))}**' + (f' ({last.get("points")} pts)' if last.get("points") is not None else ""),
                   ", ".join(esc(c.get("id", "")) for c in (last.get("cues") or []) + (last.get("context") or [])) or ""]
                  if last else ["No clip analysed yet."]))

    s = snap.get("summary") or {}
    cards.append(("Built-in rules (agent)", "regex NLU + evidence fusion", "CPU", "ok",
                  [f'type: **{esc(fmt(s.get("emergency_type")))}** ({_pct(s.get("confidence"))}) · {esc(fmt(s.get("classification")))}',
                   f'risk: {esc(fmt(s.get("risk_level")))}']))

    if a:
        e = a.get("extraction") or {}
        people = "; ".join(f'{p.get("role")}: {p.get("description")}' for p in e.get("affected_people") or [])
        cards.append(("Incident extractor", "Qwen2.5-1.5B-Instruct (prompted)", "GPU", e.get("status"),
                      [f'type **{esc(fmt(e.get("emergency_type")))}** · severity **{esc(fmt(e.get("severity")))}**',
                       f'location: {esc(fmt(e.get("location")))}', f'people: {esc(people or fmt(e.get("people_involved")))}',
                       f'injuries: {esc(fmt(e.get("injuries")))} · symptoms: {esc(fmt(e.get("symptoms")))}'
                       + (f' · fire: {esc(e["fire_status"])}' if e.get("fire_status") not in (None, "none") else "")]))
        sv = a.get("service") or {}
        sc = sv.get("scores") or {}
        top_sc = sorted(sc.items(), key=lambda kv: -float(kv[1] or 0))[:3]
        cards.append(("Service recommender", "V2 LoRA on Qwen2.5-1.5B", "GPU", sv.get("status"),
                      [f'label **{esc(fmt(sv.get("label")))}** ({_pct(sv.get("label_score"))})'
                       + ("" if sv.get("consistent") in (None, True) else " · ⚠ inconsistent with scores"),
                       "scores: " + ", ".join(f"{esc(k)} {_pct(v)}" for k, v in top_sc),
                       f'_{esc(sv.get("reasoning") or "")}_',
                       f'services: {esc(", ".join(sv.get("recommended_services") or []) or "—")}']))
        sev = a.get("severity") or {}
        cards.append(("Severity", "rules + optional trained MLP", "CPU", "ok" if sev.get("final") else None,
                      [f'final **{esc(fmt(sev.get("final")))}** (from {esc(fmt(sev.get("source")))})',
                       f'text: {esc(fmt(sev.get("text_only")))} · rules: {esc(fmt(sev.get("rule_based")))} · '
                       f'MLP: {esc(fmt(sev.get("trained_model")))}']))
        ih = a.get("implicit_help") or {}
        cl = ih.get("classifier") or {}
        probs = cl.get("probs") or []
        cards.append(("Implicit-help detector", f'RoBERTa {cl.get("model") or ""} + rules'.strip(), "CPU", ih.get("status"),
                      [f'level **{esc(fmt(ih.get("level")))}** (score {esc(fmt(ih.get("score")))})',
                       "classifier: " + (", ".join(f"{n} {_pct(p)}" for n, p in zip(IH_LABELS, probs)) if probs else "—")
                       + f' → {esc(fmt(cl.get("label")))}',
                       "signals: " + (esc(", ".join(ih.get("signals") or [])) or "none")]))
        cv = a.get("conversation") or {}

        def fl(k, label):
            v = cv.get(k) or {}
            return f'{label}: {"**yes**" if v.get("flagged") and v.get("supported") else "flagged, unsupported" if v.get("flagged") else "no"}'
        cards.append(("Conversation analyser", "Qwen2.5-1.5B + deterministic cues", "GPU", cv.get("status"),
                      [" · ".join([fl("implicit_help_seeking", "hidden help-seeking"), fl("contradiction", "contradiction"),
                                   fl("context_change", "context change")]),
                       "cues: " + (esc(", ".join((cv.get("cues") or []) + (cv.get("implicit_cues") or []))) or "none")]))
        pr = a.get("protocols") or {}
        cards.append(("Protocol retrieval (RAG)", "protocol cards", "CPU", pr.get("status"),
                      [f'{esc(m.get("id"))} - {esc(m.get("title"))} ({esc(m.get("priority"))}, match {m.get("strength")})'
                       for m in pr.get("matches") or []] or ["No protocol matched."]))
        ies = a.get("evidence_strength") or {}
        cards.append(("Incident Evidence Strength", "noisy-OR of evidence (not a probability)", "CPU",
                      "ok" if ies.get("score") is not None else None,
                      [f'**{esc(fmt(ies.get("score")))}/100** · {esc(fmt(ies.get("band")))} · coverage {esc(fmt(ies.get("coverage")))}%']
                      + [f'{esc(r.get("component"))}: +{r.get("contribution")}' for r in ies.get("rows") or []
                         if r.get("contribution")]))
        ag = a.get("agreement") or {}
        cards.append(("Agent agreement check", "cross-checks extractor vs service model", "CPU",
                      "ok" if ag.get("overall") else ("warning" if ag.get("overall") is False else None),
                      ["all agents agree" if ag.get("overall") else esc(ag.get("summary") or "; ".join(map(str, ag.get("problems") or [])) or "—")]))
        q = a.get("questions") or {}
        cards.append(("Question planner + generator", "rules planner · Qwen2.5 generator", "CPU/GPU", "ok",
                      [f'scenario: {esc(fmt(q.get("scenario")))} · mode: {esc(fmt(q.get("mode")))}']
                      + [f"planner: {esc(t)}" for t in (q.get("planner") or [])[:2]]
                      + [f"generator: {esc(t)}" for t in (q.get("generator") or [])[:2]]))
        ser = a.get("ser") or {}
        mc = (b.get("latest") or {}).get("model_calls") or {}
        tm = (b.get("latest") or {}).get("timings") or {}
        cards.append(("Speech emotion (SER) / model calls", "older pipeline bookkeeping", "-", None,
                      [f'SER: {esc(ser.get("message") or fmt(ser.get("status")))}',
                       "model calls so far: " + ", ".join(f"{esc(k)} {v}" for k, v in mc.items() if v),
                       f'last turn: {tm.get("total_s", "—")} s'] if mc or ser else ["—"]))
    elif b.get("enabled"):
        st.info("Older AECI agents appear here after its first analysis (~30 s after the first caller turn).", icon="⏳")

    cols = st.columns(3)
    for i, (title, model, where, status, lines) in enumerate(cards):
        with cols[i % 3]:
            _card(title, model, where, status, [ln for ln in lines if ln])


# ====================================================================== Incident scores (fitted credibility + urgency)
FEATURE_TEXT = {
    "incident": "caller describes an emergency event", "help_request": "caller asks for help", "severe": "severe detail "
    "(bleeding, unconscious, weapon, trapped...)", "urgent_words": "urgency words (hurry, jaldi...)", "address_given":
    "specific address given", "ordinary_request": "ordinary request (order, booking...)", "apology_wrong_number":
    "apology / wrong number", "prank_or_test": "prank or test call", "info_question": "information question",
    "denial_fine": "caller says they are fine", "cant_talk": "caller cannot talk freely / hiding", "relative_pretext":
    "talks as if calling a relative", "probe_concerning_answer": "worrying answer to a safety question", "probe_evaded":
    "safety question not answered", "reassert_after_correction": "repeats request after being told this is emergency",
    "retract_after_incident": "reports an incident then takes it back", "very_short_call": "very short call",
    "alarming_sound": "alarming sound detected (prior, not fitted)", "voice_distress_indicated":
    "voice distress indicated (prior, not fitted)", "voice_distress_possible": "voice distress possible (prior, not fitted)"}


def scores_panel(snap: dict):
    sc = snap.get("scores")
    if not sc:
        return
    if sc.get("error"):
        st.caption(f"Incident scores unavailable: {esc(sc['error'])}")
        return
    section("Incident scores", "Credibility is fitted on labelled data; urgency uses expert points. The older AECI's "
                               "evidence strength is shown unchanged for comparison.")
    c, u = sc["credibility"], sc["urgency"]
    col1, col2, col3 = st.columns([1.2, 1.2, 0.8])
    with col1:
        kind = "critical" if c["percent"] >= 80 else "warning" if c["percent"] >= 50 else "neutral"
        tile("Credibility - genuine emergency?", f'<span style="color:{STATUS[kind]}">{c["percent"]}%</span> '
                                               f'<span class="muted">{esc(c["band"])}</span>')
        st.caption(f'Logistic regression fitted on {esc("synthetic labelled dialogues")}: {esc(c.get("metrics") or "")}. '
                   f'Assumes {round(100 * c["start"]["prior"])}% of calls are genuine before any evidence '
                   f'(a call with none of the features scores {c["start"]["percent"]}%).')
        for x in c["contributions"][:6]:
            arrow = "▲" if x["log_odds"] > 0 else "▼"
            st.markdown(f'{arrow} ×{x["factor"]} &nbsp; {esc(FEATURE_TEXT.get(x["feature"], x["feature"]))}',
                        unsafe_allow_html=True)
    with col2:
        kind = {"immediate": "critical", "urgent": "serious", "routine": "neutral"}[u["level"]]
        tile("Urgency - how fast?", f'<span style="color:{STATUS[kind]}">{u["points"]} pts · {esc(u["level"])}</span>')
        st.caption(f'Expert points, {esc(u["bands"])}. Not fitted: ' + esc(u.get("why_not_fitted") or ""))
        for i in u["items"]:
            st.markdown(f'+{i["points"]} &nbsp; {esc(i["factor"])}' + (" (hedged)" if i.get("hedged") else ""))
    with col3:
        a = ((snap.get("bridge") or {}).get("latest") or {}).get("risk") or {}
        tile("Old evidence strength (IES)", f'{esc(fmt(a.get("score")))} · {esc(fmt(a.get("band")))}')
        st.caption("Older AECI's noisy-OR score, unchanged.")


def memory_line(snap: dict):
    """Memory read-out; a warning when the computer is close to running out (the cause of the earlier crashes)."""
    m = snap.get("memory")
    if not m:
        return
    b = ((snap.get("bridge") or {}).get("health") or {}).get("memory") or {}
    free_gb = m["system_available_mb"] / 1024
    txt = (f'Memory: dashboard {m["process_mb"]:,} MB' + (f' · bridge {b["process_mb"]:,} MB (at start)' if b else "")
           + f' · computer free {free_gb:.1f} of {m["system_total_mb"] / 1024:.1f} GB')
    if free_gb < 1.5:
        st.warning(txt + ". Close other programs (browser tabs, Ollama, Docker/WSL) or set speech recognition back to "
                   "small.en: below about 1 GB free, speech recognition fails.", icon="⚠️")
    else:
        st.caption(txt)


# ====================================================================== AECI v3: voice add-on (Pipeline 2)
DECISION_UI = {"ESCALATE": ("critical", "🔴", "ESCALATE"), "MONITOR": ("warning", "🟠", "MONITOR"),
               "NO_ACTION": ("neutral", "○", "NO ACTION")}


def voice_panel(snap: dict):
    """Pipeline 2 voice add-on: HOW the caller sounds (stress, emotion, screams, whisper, background hazards), and the
    combined call decision = most severe of the older evidence strength (IES), the voice decision and the fused score."""
    b = snap.get("bridge") or {}
    if not b.get("enabled"):
        return
    d = b.get("distress") or {}
    section("Voice analysis (AECI v3 add-on)",
            "How the caller sounds, not what they say: stress model, emotion model, screams / crying, whispering and "
            "dangerous background sounds. Runs on the CPU in the bridge for every caller utterance.")
    if d.get("available") is False:
        st.info("The bridge is running without the distress provider, so the voice add-on is off.", icon="ℹ️")
        return
    vc = d.get("voice_call")
    comb = voice_combined(b.get("latest"), vc)
    dec = comb.get("fused_decision")
    if dec:
        kind, icon, text = DECISION_UI.get(dec, DECISION_UI["NO_ACTION"])
        banner(kind, icon, f"Call decision: {text}")
        st.caption(f"Evidence strength (words, older AECI): {fmt(comb.get('pipeline1_ies'))} → "
                   f"{fmt(comb.get('pipeline1_decision'))} · voice score: {fmt(comb.get('voice_score'))} → "
                   f"{fmt((vc or {}).get('decision'))} · fused score: {fmt(comb.get('fused_score'))}. "
                   "The most severe of the three decides; a calm voice never lowers clear verbal evidence.")
    else:
        st.caption("No voice or evidence result yet.")
    if vc:
        st.markdown("**Why (voice):** " + "; ".join(esc(r) for r in (vc.get("reasons") or [])))
        if vc.get("triggers"):
            st.markdown("**Triggers:** " + "; ".join(esc(t) for t in vc["triggers"]))
        st.caption(f'{(vc.get("action") or "")} Per utterance: {vc.get("per_turn_scores")}')
    last = (d.get("latest") or {}).get("voice") or {}
    if last.get("status") == "ok":
        with st.expander(f'Latest utterance: {last.get("decision")} ({last.get("voice_score")}/100)', expanded=False):
            st.dataframe(pd.DataFrame([{"signal": c.get("label"), "strength": c.get("strength"), "weight": c.get("weight"),
                                        "detail": c.get("detail")} for c in (last.get("cues") or [])]),
                         use_container_width=True, hide_index=True)
            st.caption(f'stress P={last.get("stress_prob")} · emotion: {last.get("emotion_top")} · '
                       f'{last.get("duration_s")} s analysed in {last.get("elapsed_s")} s (CPU)'
                       + (f' · unavailable: {", ".join(last.get("unavailable") or [])}' if last.get("unavailable") else ""))
    elif last.get("status") == "error":
        st.warning(f'Voice add-on error: {esc(last.get("message"))}', icon="⚠️")
    st.caption("Hand-set weights and thresholds, not calibrated; a decision aid for the dispatcher.")


# ====================================================================== AECI v4: dispatcher layout (14 Nov 2026)
# Same data as the panels above, laid out decision-first. Presentation only: every value comes from the snapshot.
V4_CSS = """
<style>
.v4-chips {display:flex; flex-wrap:wrap; gap:8px; justify-content:flex-end;}
.v4-chip {display:inline-flex; align-items:center; gap:6px; padding:5px 10px; border-radius:999px; font-size:.78rem;
          font-weight:600; background:#1b2230; color:#c2cdd8;}
.v4-chip.ok {background:#12261a; color:#7ee2a1;} .v4-chip.bad {background:#3a1416; color:#ffb4b4;}
.v4-chip.warn {background:#3a2a10; color:#ffd27a;}
.v4-banner {display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:16px;
            padding:16px 22px; border-radius:12px; margin:6px 0 12px 0;}
.v4-banner .k {font-size:.75rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; opacity:.9;}
.v4-banner .big {font-size:1.9rem; font-weight:700; line-height:1.1;}
.v4-banner .line {font-size:.92rem; max-width:760px;}
.v4-scores {display:flex; gap:22px; flex-wrap:wrap;}
.v4-scores div {display:flex; flex-direction:column; gap:2px;}
.v4-scores .n {font-family: ui-monospace, Consolas, monospace; font-size:1.25rem; font-weight:600;}
.v4-scores .s {font-size:.75rem;}
.v4-tile {background:#161c24; border:1px solid #263040; border-radius:10px; padding:12px 14px; min-height:118px;}
.v4-tile .lbl {color:#9aa7b4; font-size:.74rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em;}
.v4-tile .val {font-size:1.02rem; font-weight:600; margin:4px 0; word-break:break-word;}
.v4-tile .sub {color:#9aa7b4; font-size:.8rem;}
.v4-panel {background:#161c24; border:1px solid #263040; border-radius:10px; padding:14px 16px;}
.v4-line {display:flex; gap:10px; margin:0 0 8px 0; font-size:.92rem; line-height:1.45;}
.v4-line .t {flex:0 0 62px; color:#9aa7b4; font-family: ui-monospace, Consolas, monospace; font-size:.75rem; padding-top:2px;}
.v4-sig {margin:0 0 10px 0;}
.v4-sig .row {display:flex; justify-content:space-between; gap:8px; font-size:.85rem;}
.v4-sig .row span:last-child {font-family: ui-monospace, Consolas, monospace; color:#c2cdd8;}
.v4-sig .track {height:8px; border-radius:4px; background:#263040; margin:4px 0 2px 0;}
.v4-sig .track div {height:8px; border-radius:4px;}
.v4-sig .d {color:#9aa7b4; font-size:.76rem;}
.v4-bars {display:flex; align-items:flex-end; gap:6px; height:76px; margin-top:6px;}
.v4-bars div {flex:1 1 0; display:flex; flex-direction:column; align-items:center; gap:3px;}
.v4-bars i {display:block; width:100%; border-radius:3px;}
.v4-bars span {font-family: ui-monospace, Consolas, monospace; font-size:.7rem; color:#9aa7b4;}
.v4-meter {display:flex; align-items:flex-end; gap:2px; height:26px;}
.v4-meter i {flex:1 1 0; background:#3fb96a; border-radius:2px; display:block;}
</style>
"""
V4_DECISION = {"ESCALATE": ("#b3261e", "#ffffff", "ESCALATE",
                            "Treat as a likely emergency: confirm the service and send help to the confirmed location."),
               "MONITOR": ("#8a4b00", "#ffffff", "MONITOR",
                           "Keep the caller on the line and re-assess on the next turn; prepare to dispatch."),
               "NO_ACTION": ("#2a3240", "#e6edf3", "NO ACTION",
                             "No emergency evidence in the words or the voice so far: continue normal call handling.")}


def _num(v):
    return "—" if v is None else (f"{v:.0f}" if isinstance(v, (int, float)) else esc(v))


def v4_header(snap: dict):
    b = snap.get("bridge") or {}
    mic = (snap.get("mic") or {}).get("status")
    chips = [("ok" if mic in ("running", "live", "ok", "open") else "warn", f"Microphone: {mic or '—'}")]
    if b.get("enabled"):
        up = b.get("status") == "up"
        chips.append(("ok" if up else "bad", "Trained models in use (bridge, GPU)" if up
                      else f"Trained models NOT in use (bridge {b.get('status')})"))
        d = b.get("distress") or {}
        chips.append(("", "Voice add-on · CPU" if d.get("available") is not False else "Voice add-on off"))
    else:
        chips.append(("warn", "Bridge off: built-in rules only"))
    st.markdown('<div class="v4-chips">' + "".join(f'<span class="v4-chip {k}">{esc(t)}</span>' for k, t in chips)
                + "</div>", unsafe_allow_html=True)


def v4_banner(snap: dict):
    b = snap.get("bridge") or {}
    vc = (b.get("distress") or {}).get("voice_call")
    comb = voice_combined(b.get("latest"), vc)
    dec = comb.get("fused_decision")
    if not dec:
        st.markdown('<div class="v4-banner" style="background:#1b2230;color:#c2cdd8"><div><div class="k">Call decision'
                    '</div><div class="big">Assessing…</div><div class="line">Waiting for the first caller turn to be '
                    'analysed.</div></div></div>', unsafe_allow_html=True)
        return
    bg, fg, label, line = V4_DECISION.get(dec, V4_DECISION["NO_ACTION"])
    sc = (f'<div><span class="s">Words (older AECI)</span><span class="n">{_num(comb.get("pipeline1_ies"))}</span>'
          f'<span class="s">{esc(comb.get("pipeline1_decision") or "—")}</span></div>'
          f'<div><span class="s">Voice</span><span class="n">{_num(comb.get("voice_score"))}</span>'
          f'<span class="s">{esc((vc or {}).get("decision") or "—")}</span></div>'
          f'<div><span class="s">Fused</span><span class="n">{_num(comb.get("fused_score"))}</span>'
          f'<span class="s">{esc(comb.get("fused_score_decision") or "—")}</span></div>')
    st.markdown(f'<div class="v4-banner" style="background:{bg};color:{fg}"><div><div class="k">Call decision</div>'
                f'<div class="big">{label}</div><div class="line">{esc(line)} The most severe of words, voice and fused '
                f'score decides.</div></div><div class="v4-scores">{sc}</div></div>', unsafe_allow_html=True)


def _tile(label, value, sub=""):
    st.markdown(f'<div class="v4-tile"><div class="lbl">{esc(label)}</div><div class="val">{value}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def v4_tiles(snap: dict, on_confirm=None):
    s = snap.get("summary") or {}
    b = snap.get("bridge") or {}
    a = b.get("latest") or {}
    rec = s.get("service_recommendation") or {}
    c = st.columns(4, gap="small")
    loc = s.get("location")
    known = loc not in (None, "", "unknown") and not str(loc).startswith("unknown")
    with c[0]:
        _tile("Location", esc(loc) if known else "Not yet known",
              esc(f'completeness: {s.get("location_completeness") or "—"}') if known else "asked at most twice")
    with c[1]:
        name = rec.get("primary_name")
        sub = esc(rec.get("decided_by") or rec.get("engine") or "")
        if name:
            sub += " · " + ("confirmed by operator" if rec.get("human_confirmed") else "awaiting your confirmation")
        _tile("Recommended service", esc(name) if name else "None yet", sub)
        if name and not rec.get("human_confirmed") and on_confirm is not None and rec.get("status") == "recommended":
            st.button(f"✔ Confirm {name}", key="v4_confirm", on_click=on_confirm, width="stretch")
    with c[2]:
        ih = (a.get("implicit_help") or {}).get("level")
        coded = (a.get("next_questions") or {}).get("mode") == "closed_only" or ih == "strong"
        col = {"strong": "#ffb366", "moderate": "#ffd27a"}.get(ih, "#e6edf3")
        _tile("Implicit help (words)", f'<span style="color:{col}">{esc((ih or "—").capitalize())}</span>',
              "Coded call: yes/no questions only, at most 3, then close" if coded else
              "Older AECI's implicit-help detector")
    with c[3]:
        _tile("Caller situation",
              f'In danger: <b>{esc(fmt(s.get("immediate_danger")))}</b><br>Threat nearby: '
              f'<b>{esc(fmt(s.get("threat_nearby")))}</b><br>Can talk freely: <b>{esc(fmt(s.get("can_speak_freely")))}</b>',
              f'injuries: {esc(fmt(s.get("injuries")))}')


def v4_transcript(snap: dict):
    lines = []
    for t in (snap.get("transcript") or [])[-40:]:
        ts = time.strftime("%H:%M:%S", time.localtime(t["t"]))
        if t["speaker"] == "system":
            lines.append(f'<div class="v4-line"><span class="t">{ts}</span><span style="color:#9aa7b4">{esc(t["text"])}'
                         f'</span></div>')
            continue
        who = ('<b style="color:#7cb7ff">Agent</b>' if t["speaker"] == "agent" else '<b style="color:#ffd27a">Caller</b>')
        lines.append(f'<div class="v4-line"><span class="t">{ts}</span><span>{who} {esc(t["text"])}</span></div>')
    drv = snap.get("driver") or {}
    if drv.get("waiting"):
        lines.append(f'<div class="v4-line"><span class="t"></span><span style="color:#9aa7b4">Waiting for the older AECI '
                     f'({drv.get("waiting_s", "…")} s)…</span></div>')
    p = snap.get("ptt") or {}
    talk = ""
    if p.get("enabled"):
        talk = (f'<span class="v4-chip bad">● Recording: release {esc(p.get("key", "T"))} to send</span>'
                if p.get("recording") else f'<span class="v4-chip">Hold {esc(p.get("key", "T"))} to talk</span>')
    lv = list(snap.get("levels") or [])[-40:]
    meter = "".join(f'<i style="height:{max(2, min(26, int((v + 70) / 60 * 26)))}px"></i>' for v in lv)
    with st.container(height=460):
        st.markdown('<div class="v4-panel"><b>Live transcript</b><div style="margin-top:10px">'
                    + ("".join(lines) or '<span style="color:#9aa7b4">No conversation yet.</span>') + "</div></div>",
                    unsafe_allow_html=True)
    st.markdown(f'<div style="display:flex;gap:12px;align-items:center;margin-top:6px">{talk}'
                f'<div class="v4-meter" style="flex:1" aria-hidden="true">{meter}</div>'
                f'<span style="color:#9aa7b4;font-size:.75rem">input level</span></div>', unsafe_allow_html=True)


def v4_voice(snap: dict):
    b = snap.get("bridge") or {}
    d = b.get("distress") or {}
    vc = d.get("voice_call") or {}
    last = (d.get("latest") or {}).get("voice") or {}
    out = ['<div class="v4-panel"><b>Voice analysis</b> <span style="color:#9aa7b4;font-size:.78rem">how the caller '
           'sounds, not what they say</span><div style="margin-top:12px">']
    if not b.get("enabled") or d.get("available") is False:
        out.append('<span style="color:#9aa7b4">Voice add-on is off (bridge not running).</span>')
    elif last.get("status") != "ok":
        out.append('<span style="color:#9aa7b4">' + (f'Voice add-on error: {esc(last.get("message"))}'
                   if last.get("status") == "error" else "No caller utterance analysed yet.") + "</span>")
    else:
        for c in last.get("cues") or []:
            s = c.get("strength")
            w = c.get("weight") or 0
            val = "n/a" if s is None else f"{s:.2f} × w {w:.2f}"
            col = "#f0a03c" if (s or 0) >= 0.5 else "#7cb7ff"
            out.append(f'<div class="v4-sig"><div class="row"><span>{esc(c.get("label"))}</span><span>{val}</span></div>'
                       f'<div class="track"><div style="width:{int((s or 0) * 100)}%;background:{col}"></div></div>'
                       f'<div class="d">{esc(c.get("detail"))}</div></div>')
        out.append(f'<div class="d" style="color:#9aa7b4;font-size:.76rem">latest utterance: {esc(last.get("decision"))} '
                   f'({_num(last.get("voice_score"))}) · {last.get("duration_s")} s analysed in {last.get("elapsed_s")} s'
                   f' on the CPU</div>')
    scores = vc.get("per_turn_scores") or []
    if scores:
        bars = "".join(f'<div><i style="height:{max(3, int(v * 0.6))}px;background:'
                       f'{"#e5484d" if v >= 60 else "#f0a03c" if v >= 30 else "#5b6b80"}"></i><span>{int(round(v))}'
                       f'</span></div>' for v in scores[-14:])
        out.append('<div style="border-top:1px solid #263040;margin-top:12px;padding-top:10px">'
                   '<span style="color:#9aa7b4;font-size:.74rem;font-weight:600;text-transform:uppercase;'
                   f'letter-spacing:.05em">Voice score per utterance</span><div class="v4-bars">{bars}</div>'
                   '<div style="color:#9aa7b4;font-size:.74rem;margin-top:6px">MONITOR at 30, ESCALATE at 60. '
                   'Hand-set weights, not calibrated: a decision aid, not a diagnosis.</div></div>')
    out.append("</div></div>")
    st.markdown("".join(out), unsafe_allow_html=True)
