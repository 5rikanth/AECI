"""HTTP client for aeci_bridge.py (standard library only). Every failure is a BridgeError with a `kind`."""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request


class BridgeError(Exception):
    """kind: down | timeout | bad_response | http_error | conflict"""

    def __init__(self, kind: str, message: str, status: int | None = None, error: str | None = None):
        super().__init__(f"{kind}: {message}")
        self.kind, self.message, self.status, self.error = kind, message, status, error


class BridgeClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8765", connect_timeout_s: float = 2.0, turn_timeout_s: float = 90.0):
        self.base = base_url.rstrip("/")
        self.connect_timeout = connect_timeout_s
        self.turn_timeout = turn_timeout_s

    def _call(self, method: str, path: str, body: dict | None, timeout: float) -> dict:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            try:
                d = json.loads(e.read().decode("utf-8"))
            except Exception:
                d = {}
            kind = "conflict" if e.code == 409 else "http_error"
            raise BridgeError(kind, d.get("message") or f"HTTP {e.code}", e.code, d.get("error")) from e
        except (socket.timeout, TimeoutError) as e:
            raise BridgeError("timeout", f"no answer within {timeout:.0f}s") from e
        except urllib.error.URLError as e:
            if isinstance(getattr(e, "reason", None), (socket.timeout, TimeoutError)):
                raise BridgeError("timeout", f"no answer within {timeout:.0f}s") from e
            raise BridgeError("down", str(getattr(e, "reason", e))) from e
        except (ConnectionError, OSError) as e:
            raise BridgeError("down", str(e)) from e
        try:
            d = json.loads(raw.decode("utf-8"))
        except Exception as e:
            raise BridgeError("bad_response", f"not JSON: {e}") from e
        if not isinstance(d, dict) or d.get("ok") is not True:
            raise BridgeError("bad_response", "unexpected reply shape")
        return d

    def health(self) -> dict:
        return self._call("GET", "/health", None, self.connect_timeout)

    def create_session(self, session_id: str, replay: list[dict] | None = None) -> dict:
        body = {"session_id": session_id}
        if replay:
            body["replay"] = replay
        return self._call("POST", "/session", body, self.turn_timeout)

    def turn(self, session_id: str, seq: int, caller_text: str, agent_texts: list[str], asr_confidence: float | None) -> dict:
        return self._call("POST", "/turn", {"session_id": session_id, "seq": seq, "caller_text": caller_text,
                                            "agent_texts": agent_texts, "asr_confidence": asr_confidence}, self.turn_timeout)

    def finish(self, session_id: str) -> dict:
        return self._call("POST", "/finish", {"session_id": session_id}, self.turn_timeout)

    def distress(self, session_id: str, seq: int, wav_b64: str, transcript: str | None) -> dict:
        """Voice distress cues for one caller utterance (older acoustic + distress code, CPU)."""
        return self._call("POST", "/distress", {"session_id": session_id, "seq": seq, "wav_b64": wav_b64,
                                                "transcript": transcript}, self.turn_timeout)
