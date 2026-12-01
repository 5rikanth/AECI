"""Persist sessions: incident summary, full state, transcript, acoustic events and the audio recording."""
from __future__ import annotations

import json
import os
import time

import numpy as np

from ..audio.io import save_wav
from ..config import PROJECT_ROOT


class SessionStore:
    def __init__(self, root: str = "sessions"):
        self.root = root if os.path.isabs(root) else os.path.join(PROJECT_ROOT, root)
        os.makedirs(self.root, exist_ok=True)

    def dir_for(self, session_id: str) -> str:
        d = os.path.join(self.root, session_id)
        os.makedirs(d, exist_ok=True)
        return d

    def save(self, state, audio: np.ndarray | None = None, sr: int = 32000, extra: dict | None = None) -> str:
        d = self.dir_for(state.session_id)
        with open(os.path.join(d, "incident_summary.json"), "w", encoding="utf-8") as f:
            json.dump(state.summary(), f, indent=2, ensure_ascii=False, default=str)
        with open(os.path.join(d, "incident_state.json"), "w", encoding="utf-8") as f:
            json.dump(state.to_dict(), f, indent=2, ensure_ascii=False, default=str)
        with open(os.path.join(d, "transcript.txt"), "w", encoding="utf-8") as f:
            for t in state.transcript:
                f.write(f"[{time.strftime('%H:%M:%S', time.localtime(t.t))}] {t.speaker.upper()}: {t.text}\n")
        if extra:
            with open(os.path.join(d, "extra.json"), "w", encoding="utf-8") as f:
                json.dump(extra, f, indent=2, ensure_ascii=False, default=str)
        if audio is not None and len(audio):
            save_wav(os.path.join(d, "recording_32k.wav"), audio, sr)
        return d

    def list_sessions(self) -> list[dict]:
        out = []
        for name in sorted(os.listdir(self.root), reverse=True):
            p = os.path.join(self.root, name, "incident_summary.json")
            if os.path.exists(p):
                try:
                    with open(p, encoding="utf-8") as f:
                        out.append(json.load(f))
                except Exception:
                    pass
        return out
