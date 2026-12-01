"""
tests/fakes.py

Stand-ins for the three large models so the pipeline plumbing, scoring and
GUI can be tested on a machine without them (the build sandbox could not
download Qwen2.5 / Qwen3-ASR / PANNs checkpoints).

These fakes are NOT evaluations of model quality. They return fixed,
clearly-labelled outputs so that the deterministic code around the models
can be exercised. tests/run_model_checks.py runs the REAL models.
"""

import json

import numpy as np


class FakeASR:
    """Returns a fixed transcript per file name (or a default)."""

    def __init__(self, transcripts=None, default="", token_confidence=None, fail=False):
        self.transcripts = transcripts or {}
        self.default = default
        self.token_conf = token_confidence
        self.fail = fail

    def load(self):
        return {"status": "ok", "data": {"model": "FAKE-ASR"}}

    def unload(self):
        """Same interface as the real ASR agent (which frees VRAM but stays reloadable). Without this the pipeline's
        sequential-VRAM unload deleted the injected fake, so a SECOND clip could not be transcribed in fake mode."""

    def transcribe(self, wav_path=None, wav16=None):
        if self.fail:
            raise RuntimeError("simulated ASR crash")
        text = self.default
        for key, t in self.transcripts.items():
            if wav_path and key in wav_path:
                text = t
        tc = ({"status": "ok", "data": self.token_conf} if self.token_conf else
              {"status": "unavailable", "message": "FakeASR exposes no token scores"})
        return {"status": "ok", "data": {"text": text, "language": "Hindi,English", "token_confidence": tc,
                                         "api": "fake", "model": "FAKE-ASR"}}


class FakeExtractor:
    """Mimics EmergencyExtractor: extract() + generate_chat()."""

    def __init__(self, extraction=None, cue_json=None, parse_error=False):
        self.extraction = extraction or {"emergency_type": "personal_safety", "severity": "high",
                                         "required_service": "police", "location": None, "injuries": None,
                                         "people_involved": "caller", "additional_information": None}
        self.cue_json = cue_json
        self.parse_error = parse_error
        self.calls = []
        self._adapter_host = None

    def extract(self, transcript):
        self.calls.append(("extract", transcript))
        if self.parse_error:
            return dict({k: None for k in self.extraction}, emergency_type="unknown", severity="unknown",
                        required_service="unknown", _parse_error=True, _raw_model_output="garbage")
        return dict(self.extraction)

    def generate_chat(self, messages, max_new_tokens=300):
        self.calls.append(("chat", messages[-1]["content"][:80]))
        if self.cue_json is None:
            return json.dumps({"implicit_help_seeking": False, "implicit_quotes": [], "contradiction": False,
                               "contradiction_quotes": [], "context_change": False, "context_change_quotes": []})
        return self.cue_json if isinstance(self.cue_json, str) else json.dumps(self.cue_json)


class FakeService:
    adapter_used = False
    adapter_note = "fake"

    def __init__(self, service="police", sev_adj=None):
        self.service, self.sev_adj = service, sev_adj

    def recommend(self, transcript, extraction):
        return {"recommended_service": self.service, "severity_adjustment": self.sev_adj,
                "reasoning": "FAKE service agent", "source_category": extraction.get("emergency_type"),
                "used_fallback_kb_search": False, "adapter_used": False}


def oracle_tagging_model(labels, schedule, sr=32000):
    """A PANNs stand-in that 'hears' label L with probability p inside the
    given time ranges: schedule = [(label, t0, t1, p), ...].
    Output for a window = p * min(1, overlap / min(event length, window length)),
    i.e. full score when the event fills the window or lies wholly inside
    it. Used ONLY to test the temporal windowing / merging / timestamp code
    against known ground truth -- it says nothing about PANNs accuracy."""
    idx = {l: i for i, l in enumerate(labels)}

    def run(batch, starts_s=None):
        starts_s = starts_s or [0.0] * batch.shape[0]
        out = np.full((batch.shape[0], len(labels)), 0.01, np.float32)
        for b in range(batch.shape[0]):
            t0 = starts_s[b]
            t1 = t0 + batch.shape[1] / sr
            for lab, a, z, p in schedule:
                ov = max(0.0, min(z, t1) - max(a, t0))
                cov = ov / max(1e-9, min(z - a, t1 - t0))
                out[b, idx[lab]] = max(out[b, idx[lab]], p * min(1.0, cov))
        return out
    return run
