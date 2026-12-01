"""AECI dispatcher dashboard — interactive demonstration prototype.

Run with: streamlit run aeci_dashboard.py
All calls and analysis shown here are fictional demonstration data.
"""
import streamlit as st

st.set_page_config(page_title="AECI | Emergency Intelligence", page_icon="◈", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#0b1018;--panel:#111925;--panel2:#151f2c;--line:#263344;--text:#e9eff7;--muted:#8d9caf;--blue:#6da9ff;--cyan:#75d4d0;--amber:#e9bd67;--red:#f07474;--green:#67c9a0}
.stApp{background:var(--bg);color:var(--text);font-family:'DM Sans',sans-serif}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#0d141e;border-right:1px solid var(--line)}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]{color:var(--text)}
.block-container{padding:1.35rem 2rem 2rem;max-width:1800px}
h1,h2,h3{font-family:'Manrope',sans-serif!important;color:var(--text)!important;letter-spacing:-.03em}
h1{font-size:27px!important;font-weight:700!important;margin:0 0 2px!important}
h2{font-size:18px!important;font-weight:700!important}
p,li{color:#c4cfdd}.muted{color:var(--muted);font-size:12px}.eyebrow{color:#91a3b8;text-transform:uppercase;letter-spacing:.14em;font-size:10px;font-weight:700}
.brand{display:flex;align-items:center;gap:11px;padding:8px 4px 25px}.brandmark{height:38px;width:38px;border-radius:11px;background:#1a3150;border:1px solid #31517a;color:#9bc5ff;display:grid;place-items:center;font-size:19px;font-weight:800}.brandname{font:800 18px Manrope;color:#f0f5fc}.brandsub{font-size:10px;color:#8999ac;letter-spacing:.1em}
.topline{display:flex;align-items:center;justify-content:space-between;gap:20px;padding:1px 0 17px;border-bottom:1px solid var(--line);margin-bottom:20px}.topright{display:flex;align-items:center;gap:17px;color:#aab8c8;font-size:12px}.pill{display:inline-flex;align-items:center;gap:7px;background:#17291f;border:1px solid #294e3d;color:#8cdbb5;padding:6px 10px;border-radius:20px;font-size:11px;font-weight:600}.dot{width:7px;height:7px;border-radius:50%;background:#69c99a;display:inline-block}.modelpill{display:inline-flex;align-items:center;gap:6px;color:#9caec1;font-size:11px}.modeldot{width:6px;height:6px;border-radius:50%;background:#73cba4;display:inline-block}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:15px 16px;margin-bottom:12px}.cardhead{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px}.cardtitle{font:700 13px Manrope;color:#e5edf6}.cardhint{font-size:10px;color:#8393a7}.tag{display:inline-block;border:1px solid #34445a;border-radius:20px;padding:3px 8px;color:#b9c8d9;font-size:10px;margin:2px}.tagblue{color:#9ec8ff;border-color:#365a86;background:#16253a}.tagamber{color:#f0ca7c;border-color:#655231;background:#282316}.taggreen{color:#8bd9b5;border-color:#2f614c;background:#15271f}.tagred{color:#f39191;border-color:#693b40;background:#2a191d}.kv{display:flex;justify-content:space-between;gap:8px;padding:7px 0;border-bottom:1px solid #202c3a;font-size:12px}.kv:last-child{border:0}.k{color:#8fa0b4}.v{color:#dde6f0;text-align:right;font-weight:500}.metric{background:#121c29;border:1px solid #28374a;border-radius:10px;padding:12px}.metriclabel{font-size:10px;color:#91a2b6;text-transform:uppercase;letter-spacing:.09em}.metricvalue{font:700 20px Manrope;color:#ebf2fa;margin-top:5px}.metricnote{font-size:10px;color:#8393a7;margin-top:2px}.msg{padding:11px 12px;border-radius:9px;background:#141f2c;border:1px solid #273649;margin:8px 0}.msg.dispatch{background:#142338;border-color:#29476a}.msgmeta{display:flex;justify-content:space-between;font-size:10px;color:#8ea2ba;margin-bottom:5px}.msgbody{font-size:12px;line-height:1.55;color:#e2eaf3}.quote{border-left:2px solid #6da9ff;padding:5px 9px;color:#dbe8f7;font-size:11px;background:#101b28;border-radius:0 5px 5px 0;margin-top:8px}.subtle{font-size:11px;color:#91a2b5;line-height:1.45}.section{margin:15px 0 8px}.sectionline{height:1px;background:#253243;margin:7px 0 11px}.incidentrow{padding:10px 11px;border:1px solid #263445;background:#121b27;border-radius:9px;margin:7px 0}.incactive{border-color:#4777a9;background:#152438}.timeline{border-left:1px solid #364b63;margin:4px 0 2px 5px;padding-left:15px}.timeitem{position:relative;padding:0 0 14px}.timeitem:before{content:'';position:absolute;width:7px;height:7px;border-radius:50%;background:#72aefe;left:-19px;top:4px}.timeitem:last-child{padding-bottom:1px}.score{font:800 24px Manrope;color:#8cc0ff}.notice{padding:9px 11px;border-radius:8px;background:#172437;border:1px solid #2b4665;color:#afc9e6;font-size:11px;line-height:1.45}.reviewbox{padding:12px;background:#101923;border:1px solid #314357;border-radius:9px}.stButton>button{border-radius:8px;border:1px solid #30445c;background:#172536;color:#d7e5f4;font-size:12px;font-weight:600;min-height:35px}.stButton>button:hover{border-color:#6da9ff;color:white;background:#1b3048}.stButton>button[kind="primary"]{background:#28558a;border-color:#3b72ad;color:white}
[data-testid="stRadio"] label{font-size:12px}
@media(max-width:1100px){.block-container{padding:1rem}.topright{gap:8px;flex-wrap:wrap}}
</style>
""", unsafe_allow_html=True)

if "page" not in st.session_state: st.session_state.page = "Dashboard"
if "selected_incident" not in st.session_state: st.session_state.selected_incident = "INC-240831"
if "reviewed" not in st.session_state: st.session_state.reviewed = False

incidents = [
    {"id":"INC-240831","time":"14:32:08","place":"Connaught Place, New Delhi","type":"Medical emergency","sev":"High","lang":"Hindi · Hinglish","summary":"Caller reports a person collapsed near Gate 3. Breathing status unclear.","service":"Ambulance","status":"In review","crcs":72},
    {"id":"INC-240830","time":"14:18:41","place":"Sector 18, Noida","type":"Road traffic collision","sev":"Moderate","lang":"English","summary":"Two vehicles involved; one person reports arm pain. No entrapment reported.","service":"Ambulance · Police","status":"Reviewed","crcs":64},
    {"id":"INC-240829","time":"13:56:12","place":"Lajpat Nagar, New Delhi","type":"Fire / smoke","sev":"High","lang":"Hindi","summary":"Smoke visible from a residential kitchen. Caller is outside the building.","service":"Fire service","status":"Reviewed","crcs":81},
    {"id":"INC-240828","time":"13:21:05","place":"Indirapuram, Ghaziabad","type":"Welfare concern","sev":"Unclear","lang":"Hinglish","summary":"Caller requests a welfare check for an elderly neighbour; details incomplete.","service":"Police","status":"Needs review","crcs":48},
]
selected = next((x for x in incidents if x["id"] == st.session_state.selected_incident), incidents[0])
sample_lines = {
    "INC-240831": ("यहाँ एक आदमी अचानक गिर गया है… वो होश में नहीं लग रहा।", "I can’t tell if he is breathing."),
    "INC-240830": ("Two cars have collided near Sector 18. One person says their arm hurts.", "I don’t see anyone trapped."),
    "INC-240829": ("रसोई से धुआँ आ रहा है। मैं अभी बिल्डिंग के बाहर हूँ।", "I can see smoke from the kitchen window."),
    "INC-240828": ("मेरे बुज़ुर्ग पड़ोसी ने दरवाज़ा नहीं खोला है।", "I haven’t been able to reach them today."),
}
caller_line, caller_evidence = sample_lines[selected["id"]]

with st.sidebar:
    st.markdown('<div class="brand"><div class="brandmark">A</div><div><div class="brandname">AECI</div><div class="brandsub">EMERGENCY INTELLIGENCE</div></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Workspace</div>', unsafe_allow_html=True)
    options = ["Dashboard", "Live Call Monitoring", "Incident History", "Analytics", "Knowledge Base", "Settings"]
    nav = st.radio("Navigation", options, index=options.index(st.session_state.page), label_visibility="collapsed", key="nav")
    if nav != st.session_state.page: st.session_state.page = nav
    st.markdown('<div style="height:25px"></div><div class="card"><div class="eyebrow">Dispatch centre</div><div style="font-weight:700;margin:6px 0">Delhi NCR · Sector 04</div><div class="muted">Demonstration environment</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="muted" style="padding:5px">◉ &nbsp;Human review required<br><br>◈ &nbsp;Support suggestions only</div>', unsafe_allow_html=True)

st.markdown(f'''<div class="topline"><div><div class="eyebrow">AECI / {st.session_state.page}</div><div style="font:700 18px Manrope;color:#e9eff7;margin-top:4px">{st.session_state.page}</div></div><div class="topright"><span class="pill"><i class="dot"></i> System ready</span><span class="modelpill"><i class="modeldot"></i> Speech · available</span><span class="modelpill"><i class="modeldot"></i> Analysis · available</span><span style="font-size:16px">♧</span><span>AK &nbsp;|&nbsp; Operator</span></div></div>''', unsafe_allow_html=True)
st.caption("DEMONSTRATION DATA · Fictional sample call and analysis · No live emergency connection")

def card(title, content, hint=""):
    st.markdown(f'<div class="card"><div class="cardhead"><span class="cardtitle">{title}</span><span class="cardhint">{hint}</span></div>{content}</div>', unsafe_allow_html=True)

def kv(label, value): return f'<div class="kv"><span class="k">{label}</span><span class="v">{value}</span></div>'

def demo_review():
    st.markdown('<div class="section"><span class="eyebrow">Human dispatcher review</span></div>', unsafe_allow_html=True)
    l,r=st.columns([2,1])
    with l: st.text_area("Review note", value="", placeholder="Add a dispatcher note…", height=72, key="review_note")
    with r:
        st.markdown('<div class="subtle" style="padding:8px 0">AI suggestions require operator confirmation. No service is dispatched from this screen.</div>',unsafe_allow_html=True)
        if st.button("Confirm review", type="primary", use_container_width=True, key="confirm_review"):
            st.session_state.reviewed=True; st.success("Review recorded in this demonstration session.")

if st.session_state.page in ("Dashboard", "Live Call Monitoring"):
    title, action = st.columns([4,1])
    with title:
        st.markdown("# Active call overview")
        st.markdown('<div class="muted">Dispatcher support · Session DEMO-0831 · fictional call</div>',unsafe_allow_html=True)
    with action:
        st.markdown("<div style='height:8px'></div>",unsafe_allow_html=True)
        st.button("●  Recording · 02:41", use_container_width=True, disabled=True)
    m=st.columns(4)
    for col,label,value,note in zip(m,["Call reference","Call elapsed","Language detected","Review status"],[incidents[0]["id"],"02:41","Hindi · Hinglish","Awaiting operator"],["Demonstration session","Audio captured · sample","Indic + English mix","Human decision pending"]):
        with col: st.markdown(f'<div class="metric"><div class="metriclabel">{label}</div><div class="metricvalue">{value}</div><div class="metricnote">{note}</div></div>',unsafe_allow_html=True)
    left,center,right=st.columns([1.12,1.12,1.02],gap="small")
    with left:
        card("Call & transcript",'<span class="tag tagblue">● DEMONSTRATION AUDIO</span><span class="tag">Hindi · Hinglish</span><div style="height:9px"></div><div class="msg"><div class="msgmeta"><b>CALLER</b><span>00:18</span></div><div class="msgbody">यहाँ एक आदमी अचानक गिर गया है… वो होश में नहीं लग रहा।</div></div><div class="msg dispatch"><div class="msgmeta"><b>DISPATCHER</b><span>00:31</span></div><div class="msgbody">आप अभी कहाँ हैं? क्या आप Gate 3 के पास हैं?</div></div><div class="msg"><div class="msgmeta"><b>CALLER</b><span>00:45</span></div><div class="msgbody">हाँ, Connaught Place Gate 3. I can’t tell if he is breathing.</div></div><div class="msg dispatch"><div class="msgmeta"><b>DISPATCHER</b><span>01:02</span></div><div class="msgbody">कृपया उनके पास रहें और बताइए, क्या कोई और मदद कर सकता है?</div></div><div style="margin-top:10px;padding-top:9px;border-top:1px solid #263344">🔊 &nbsp;<span class="subtle">Sample audio playback</span><div class="subtle" style="margin-top:5px">▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬　 00:45 / 02:41</div></div>',"Live transcript · ASR draft")
        with st.expander("Transcript evidence & recognition notes"):
            st.markdown('<div class="subtle">Quoted words are machine-recognised and need verification against audio. Language label is a model output.</div><div class="quote">“I can’t tell if he is breathing.” · Caller · 00:45</div>',unsafe_allow_html=True)
        tab=st.radio("Call view",["Transcript","Call details"],horizontal=True,label_visibility="collapsed",key="call_view")
        if tab=="Call details": card("Call details",kv("Received","14:32:08 IST")+kv("Line","Demo line 04")+kv("Recording","Sample audio · 16 kHz")+kv("Language","Hindi / Hinglish / English"))
    with center:
        card("AI assessment",'<span class="eyebrow">Emergency type</span><div style="font:700 17px Manrope;margin:5px 0 10px">Medical emergency</div>'+kv("Severity","<span class='tag tagamber'>HIGH · provisional</span>")+kv("Location","Connaught Place · Gate 3")+kv("Injuries","Not confirmed")+kv("People involved","1 person reported collapsed")+kv("Additional information","Breathing status unclear")+'<div class="sectionline"></div><div class="subtle">Extracted information · verify each item</div>',"Machine extracted · review required")
        with st.expander("Evidence for extracted information"):
            st.markdown('<div class="quote">“यहाँ एक आदमी अचानक गिर गया है”<br><span class="muted">Collapse · Caller · 00:18</span></div><div class="quote">“I can’t tell if he is breathing.”<br><span class="muted">Breathing status unclear · Caller · 00:45</span></div>',unsafe_allow_html=True)
        card("Acoustic observations",'<span class="tag tagblue">Speech activity · detected</span><span class="tag">Silence · 1.8 s</span><span class="tag tagamber">Background alarm · 0.62</span><div class="subtle" style="margin-top:8px">Model observations only · event and timing require audio verification.</div>',"Audio analysis · demo sample")
        with st.expander("Acoustic event evidence"):
            st.markdown('<div class="subtle">Alarm-like sound · 00:52–00:55 · model score 0.62</div><div class="subtle">No siren or glass-break event above the example threshold.</div>',unsafe_allow_html=True)
    with right:
        card("Dispatcher support",'<div class="eyebrow">Suggested service · not dispatched</div><div style="font:700 17px Manrope;margin:6px 0"><span class="tag tagblue">AMBULANCE</span></div><div class="subtle">Suggested due to caller report of collapse and uncertain breathing.</div><div class="quote">Evidence: “suddenly fallen” · “can’t tell if he is breathing”</div><div style="margin-top:12px">'+kv("Recommendation","AI suggestion · unverified")+kv("CRCS evidence strength","<span class='score'>72</span> <span class='muted'>/ 100</span>")+'</div><div class="subtle">Evidence coverage indicator, not probability or severity.</div>',"Requires human decision")
        with st.expander("Retrieved protocol · medical initial assessment"):
            st.markdown('<div class="subtle">Demonstration protocol excerpt</div><p style="font-size:12px">Establish the caller’s exact location. Clarify responsiveness and breathing. Follow local dispatcher guidance.</p><div class="muted">Knowledge base reference · medical_emergency</div>',unsafe_allow_html=True)
        card("Suggested follow-up",'<div class="subtle">Operator may adapt, ask or ignore these prompts.</div><div class="quote">“Can you see the person’s chest moving? Are they responding when you speak?”</div><div class="quote">“Is there someone nearby who can guide responders to Gate 3?”</div>')
        with st.expander("Recommendation evidence"):
            st.markdown('<div class="subtle">Basis: transcript extraction + retrieved medical protocol. The recommendation is advisory and unverified.</div>',unsafe_allow_html=True)
    demo_review()

elif st.session_state.page == "Incident History":
    st.markdown("# Incident history")
    st.markdown('<div class="muted">Demonstration records · Select an incident to review its timeline and evidence.</div>',unsafe_allow_html=True)
    l,r=st.columns([1.02,2.1],gap="medium")
    with l:
        st.markdown('<div class="eyebrow" style="margin:8px 0">Recent incidents · 4</div>',unsafe_allow_html=True)
        for item in incidents:
            active="incactive" if item["id"]==selected["id"] else ""
            st.markdown(f'<div class="incidentrow {active}"><div style="display:flex;justify-content:space-between"><b style="font-size:12px">{item["id"]}</b><span class="tag tagamber">{item["sev"]}</span></div><div style="font-size:12px;margin:5px 0">{item["type"]}</div><div class="muted">{item["time"]} · {item["place"]}</div><div class="muted" style="margin-top:4px">{item["status"]} · {item["lang"]}</div></div>',unsafe_allow_html=True)
            if st.button(f"Review {item['id']}",key=f"select_{item['id']}",use_container_width=True):
                st.session_state.selected_incident=item["id"]; st.session_state.reviewed=False; st.rerun()
    with r:
        st.markdown(f"## {selected['id']}  ·  {selected['type']}")
        st.markdown(f'<div class="muted">{selected["time"]} IST · {selected["place"]} · {selected["lang"]} · {selected["status"]}</div>',unsafe_allow_html=True)
        st.markdown("<div style='height:12px'></div>",unsafe_allow_html=True)
        t1,t2,t3=st.tabs(["Incident details","Transcript","Dispatcher notes"])
        with t1:
            a,b=st.columns([1.1,1])
            with a:
                card("Incident summary",f'<div style="font-size:13px;line-height:1.6">{selected["summary"]}</div>'+kv("Emergency type",selected["type"])+kv("Severity",f'<span class="tag tagamber">{selected["sev"]} · provisional</span>')+kv("Location",selected["place"])+kv("People / injuries","Not fully verified"))
                with st.expander("Extracted information evidence"):
                    st.markdown(f'<div class="quote">“{caller_evidence}” · caller transcript · 00:45</div><div class="subtle">Example evidence excerpt; verify against source audio.</div>',unsafe_allow_html=True)
            with b:
                card("Recommendation history",f'<span class="tag tagblue">{selected["service"]}</span><div class="subtle" style="margin:8px 0">AI suggested · not dispatched · dispatcher decision required</div>'+kv("Reason","Based on extracted call information")+kv("CRCS","<span class='score'>"+str(selected["crcs"])+"</span> / 100 · evidence strength")+kv("Review status", "Reviewed by operator" if st.session_state.reviewed else selected["status"]))
                card("Acoustic analysis",'<span class="tag tagblue">Speech activity</span><span class="tag">Background event · sample</span><div class="subtle" style="margin-top:8px">Model output requires human verification. Threat detection is not part of this application.</div>')
            st.markdown(f'<div class="card"><div class="cardhead"><span class="cardtitle">Incident timeline</span><span class="cardhint">Local time · demonstration</span></div><div class="timeline"><div class="timeitem"><b style="font-size:11px">{selected["time"]}</b><div class="subtle">Sample call received</div></div><div class="timeitem"><b style="font-size:11px">14:32:26</b><div class="subtle">Caller: {selected["summary"]}</div></div><div class="timeitem"><b style="font-size:11px">14:32:53</b><div class="subtle">Location noted · {selected["place"]}</div></div><div class="timeitem"><b style="font-size:11px">14:33:01</b><div class="subtle">Example analysis generated · dispatcher review pending</div></div></div></div>',unsafe_allow_html=True)
        with t2:
            card("Transcript",f'<div class="msg"><div class="msgmeta"><b>CALLER</b><span>00:18</span></div><div class="msgbody">{caller_line}</div></div><div class="msg dispatch"><div class="msgmeta"><b>DISPATCHER</b><span>00:31</span></div><div class="msgbody">Can you tell me your exact location and whether anyone needs immediate help?</div></div><div class="msg"><div class="msgmeta"><b>CALLER</b><span>00:45</span></div><div class="msgbody">{caller_evidence}</div></div><div class="subtle">ASR draft · fictional sample. Verify against audio.</div>')
        with t3:
            card("Dispatcher review notes",'<div class="subtle">No dispatcher note entered in this sample record.</div>'+kv("Recommendation decision","Pending in demo")+kv("Reviewed by","—"))
        demo_review()

elif st.session_state.page == "Analytics":
    st.markdown("# Operational analytics")
    st.markdown('<div class="muted">Illustrative dashboard values · fictional demonstration data</div>',unsafe_allow_html=True)
    cols=st.columns(4)
    for c,l,v,n in zip(cols,["Calls in sample","Awaiting review","Median call length","Evidence coverage"],["24","3","03:18","68%"],["Demonstration period","Human review queue","Fictional sample","Example only"]):
        with c: st.markdown(f'<div class="metric"><div class="metriclabel">{l}</div><div class="metricvalue">{v}</div><div class="metricnote">{n}</div></div>',unsafe_allow_html=True)
    card("Review workload",'<div class="subtle">Sample incident statuses</div>'+''.join(kv(i["status"],i["id"]+" · "+i["type"]) for i in incidents))
elif st.session_state.page == "Knowledge Base":
    st.markdown("# Knowledge base")
    st.markdown('<div class="muted">Example protocol retrieval · confirm local guidance before use.</div>',unsafe_allow_html=True)
    for title,txt in [("Medical emergency · initial assessment","Establish exact location, responsiveness and breathing. Follow approved local dispatcher guidance."),("Fire / smoke · caller safety","Confirm caller location and immediate safety. Do not ask callers to enter a hazardous area."),("Road traffic collision · scene details","Establish location, hazards and reported injuries. Recommendations require dispatcher review.")]:
        with st.expander(title): st.write(txt); st.caption("Demonstration excerpt · protocol source should be verified locally")
elif st.session_state.page == "Settings":
    st.markdown("# System settings")
    card("Runtime status",kv("Environment","Demonstration prototype")+kv("Speech recognition","Illustrative status · available")+kv("AI analysis","Illustrative status · available")+kv("Dispatch integration","Not connected"))
    st.markdown('<div class="notice">This prototype contains no live call ingestion, dispatch integration or production model connection. AI results shown elsewhere are fictional examples.</div>',unsafe_allow_html=True)
