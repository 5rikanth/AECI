# 🚨 AECI — Adaptive Emergency Call Intelligence

<div align="center">

**A conversational emergency-call assistant that hears both *what* the caller says and *how* they say it — including callers who cannot ask for help openly.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HF-Transformers-FFD21E?style=for-the-badge)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

B.Tech final-year project (Phase 1), Amrita School of Engineering, Bengaluru · Batch B049
Srikanth Dinesh · Prajukta Behera · Makineni Sai Anupama · Guide: Dr. Susmitha Vekkot

</div>

---

## 🧭 Overview

Some callers in danger cannot say so — an abuser is in the room, an intruder is listening — so they place a fake "pizza order" to the emergency line. Others cry, whisper or scream, and dispatchers often miss distress in the voice.

AECI runs alongside the call and, for every caller turn, combines two independent pipelines:

| | Pipeline 1 — **what is said** | Pipeline 2 — **how it is said** |
|---|---|---|
| Input | Whisper transcript + conversation history | Raw audio only (no ASR) |
| Detects | Explicit incident facts, **implicit (covert) help-seeking**, required service | Vocal stress, fear/anger, screams & cries, hazard sounds (fire, glass, siren, alarm), whispering, loudness jumps |
| Score | Incident Evidence Strength (IES, 0–100) | Voice score V (0–100) |

The scores are fused with an explainable **noisy-OR** rule, and the decision is the most severe of the two pipelines and the fused score, so **no channel can cancel another's alarm**. When implicit help is strong, the agent switches to a **coded mode**: at most three yes/no questions that sound like part of the cover story, and a closing that does not give the caller away.

> ⚠️ Academic research prototype. Not a replacement for official dispatch systems or trained operators.

<p align="center"><img src="docs/figures/architecture.png" width="850" alt="AECI architecture"></p>

---

## ⚙️ How one caller turn is processed

<p align="center"><img src="docs/figures/callflow.png" width="850" alt="Call flow"></p>

1. **Turn capture** — Silero VAD ends the turn after 0.9 s of silence (or push-to-talk). PANNs listens to all audio, not just speech.
2. **Speech-to-text** — faster-whisper `medium.en` (int8, CPU).
3. **Pipeline 1**
   - Rule cue families (e.g. "can't talk" 0.75, "someone listening" 0.70, yes-to-danger-but-keeps-ordering 0.65, food order to an emergency line 0.25)
   - **RoBERTa v5** covert-help classifier (adds up to +0.70; very confident "none" vetoes)
   - **Qwen2.5-1.5B LLM judge** (4-bit), only on partial evidence, add-only
   - Grounded incident ledger → **IES = 100 × [1 − ∏(1 − d·sᵢ)]**; ≥ 65 ⇒ coded mode
   - **Qwen2.5-1.5B + LoRA** service recommender (police / ambulance / fire / multiple)
4. **Pipeline 2** — WavLM-layer-6 stress classifier (0.85), QnAce emotion (0.60), PANNs CNN14 original + fine-tuned scream/hazard (1.0), whisper (0.25), loudness jump (0.30) → **V = 100 × [1 − ∏(1 − wᵢ·sᵢ)]**
5. **Fusion** — **F = 100 × [1 − (1 − IES/100)(1 − 0.6·V/100)]**; decision = most severe of P1, P2, F; a scream or hazard ≥ 0.5 escalates on its own.

| Score | ESCALATE | MONITOR |
|---|---|---|
| Voice V | ≥ 60 | ≥ 30 |
| IES / fused F | ≥ 50 | ≥ 25 |

6. **Agent + dashboard** — next question by text-to-speech; the Streamlit dispatcher dashboard shows the decision, every score, the cues that fired and the recommended service for confirmation.

---

## 📊 Key results (Phase 1)

| Component | Result |
|---|---|
| Implicit help (rules → rules + RoBERTa v5), 3 independent test sets | recall 87 / 50 / 50 % → **96 / 91 / 90 %**; false alarms 6 → **0 of 69** normal conversations |
| Vocal stress (WavLM L6 + LR), unseen sets | AUC **0.93** CREMA-D · 0.85 ASVP-ESD · 0.86 RAVDESS · 0.91 screams |
| Comparative study, same 100 RAVDESS clips | AUC text 0.29 · **voice 0.96** · fused 0.82; distressed flagged 2 / 46 / **47 of 50** |
| PANNs CNN14 fine-tuning (speech-masked hazards) | test mAP 0.762 → **0.905**; fire 29 → 100 %, glass 56 → 100 % (≤ 3 % false alarms) |
| Service recommender (Qwen2.5-1.5B + LoRA), 600 independent calls | accuracy 58.3 → **80.0 %**, macro-F1 0.54 → 0.80 |

<p align="center">
<img src="docs/figures/implicit_results.png" width="420"> <img src="docs/figures/cmp_roc.png" width="300">
</p>
<p align="center">
<img src="docs/figures/panns_results.png" width="420"> <img src="docs/figures/lora_results.png" width="360">
</p>

**Honest limits:** help-seeking results are on generated and hand-written conversations; stress results are mainly on acted speech; thresholds and fusion weights are design priors checked on validation data, not calibrated on real calls.

---

## 📁 Repository layout

```text
AECS/
├── aeci_v4/                 ← the integrated system (run this)
│   ├── start_aeci.bat       one-click start: bridge + dashboard
│   ├── bridge/              local HTTP bridge to Pipeline 1 (aeci_bridge.py) + Pipeline-2 voice add-on
│   │   └── voice_addon/     stress, emotion, PANNs (orig + fine-tuned), voice score, fusion
│   ├── conversational_agent/ live engine, VAD, Whisper ASR, dialogue/coded mode, TTS, Streamlit dashboard, tests
│   └── tests_integration/   end-to-end tests over real HTTP
├── pipeline1_core/          Pipeline 1: incident session, IES, implicit-help agent (rules + RoBERTa + LLM judge),
│                            threat/caller-state agents, protocol RAG, acoustic & distress agents, eval sets, tests
│   └── tools/train_implicit_clf.py   RoBERTa implicit-help classifier training
├── pipeline2/               Pipeline 2 research code: datasets, WavLM features, stress model, scoring, comparison
│   └── train/               train_stress.py, finetune_panns.py
├── training/service_recommender/   LoRA training/evaluation for the service recommender
├── docs/figures/            figures used in this README
└── legacy_hinglish/         earlier Hindi/English/Hinglish prototype (Qwen3-ASR, extractor, RAG, fusion)
```

---

## 🖥️ Running it

Tested on Windows 11, NVIDIA RTX 3050 (6 GB), 16 GB RAM.

1. **Environments** — `pipeline1_core/requirements.txt` (bridge / older environment) and `aeci_v4/conversational_agent/requirements.txt` (agent + dashboard, see `setup_conda.bat`).
2. **Model weights** are *not* in the repo (size and licences). Train them with the scripts above or place them at:
   - `pipeline1_core/models/implicit_clf_v5/` — RoBERTa implicit-help classifier
   - `aeci_v4/bridge/voice_addon/models/` — stress classifier, `panns_ft.pt`
   - service LoRA folder → set `AECI_SERVICE_LORA`
   - QnAce emotion model folder → set `QNACE_MODEL_DIR`
   - PANNs CNN14, WavLM-base-plus, QnAce, Whisper and Qwen2.5-1.5B-Instruct download from their public sources on first use.
3. **Point the bridge at Pipeline 1:**
   ```bat
   set AECI_OLD_DIR=<repo>\pipeline1_core
   set AECI_SERVICE_LORA=<path>\service_recommender_v2_lora
   ```
4. Copy `aeci_v4/conversational_agent/config/local.yaml.example` → `local.yaml` (bridge on, push-to-talk on).
5. From an Anaconda Prompt: `aeci_v4\start_aeci.bat` → dashboard at `http://localhost:8501`, bridge at `http://127.0.0.1:8765/health`.

**Fitting in 6 GB:** the LLM runs 4-bit NF4 on the GPU; Whisper (int8), VAD, PANNs and the voice models run on the CPU; GPU memory is freed after every turn; on CUDA out-of-memory the bridge rebuilds the call from its transcript (replay) instead of crashing, and WavLM falls back to the CPU if it was placed on the GPU.

**Tests:** `aeci_v4/conversational_agent/run_tests.ps1`, `pytest aeci_v4/bridge/tests`, `pytest aeci_v4/tests_integration`, `pipeline2/run_tests.bat`.

---

## 🗺️ Future Work (Phase 2)

**Data & evaluation**
- 📞 Evaluate on realistic call audio: role-played calls with Indian-accented English and telephone-band (8 kHz) audio
- 🧪 Validate the stress model on **real, measured stress** (VerBIO public-speaking corpus, with physiological ground truth) and recalibrate its thresholds
- 📏 Larger test sets to narrow the confidence intervals (e.g. 8/8 hazard clips → Wilson 95 % CI 68–100 %)
- 👩‍💼 User study with dispatch staff to test whether the explanations actually help decisions

**Models**
- ⚖️ Learn the fusion weights and cut-offs from labelled calls instead of design priors; calibrate scores to probabilities
- 🔫 Add **gunshot** and more scream/cry training data to the fine-tuned sound detector
- 🎧 Analyse audio **between caller turns** (background sounds while the agent speaks are currently not scored)
- 🌐 Extend the implicit-help detector to **Hindi and code-switched Hinglish**, and to more covert-call patterns
- 📍 Better location extraction (landmarks, partial addresses) and integration with caller-location services

**System**
- ⚡ Streaming ASR and smaller models to cut turn latency (service LoRA on CPU takes ~25 s today)
- 🖥️ Deployment on a larger GPU / server with multiple concurrent calls
- 🔒 Privacy-preserving, fully on-premise deployment and audit logging for dispatch centres
- 🔌 Integration with dispatch-centre software (CAD) so recommendations reach the dispatcher's existing screen

---

## 📚 Datasets used

CREMA-D, RAVDESS, ASVP-ESD (emotional / stressed speech) · ESC-50, AudioSet (environmental sounds) · generated and hand-written dispatcher–caller conversations (in `pipeline1_core/eval_data/`). Third-party datasets are **not** redistributed here; download them from their official sources under their own licences.

## 🙏 Acknowledgements

Dr. Susmitha Vekkot (guide) and the Department of Electronics and Communication Engineering, Amrita School of Engineering, Bengaluru.
