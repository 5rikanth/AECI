"""Push-to-talk (hold a key to talk) for the live dashboard.

The browser page listens for the key (default T) and tells this process over a tiny local HTTP endpoint:
    POST http://127.0.0.1:<port>/ptt   body "down" | "up"     (sent as text/plain, so the browser needs no preflight)
    GET  http://127.0.0.1:<port>/ptt   -> {"down": bool}
While the key is held the page re-sends "down" every ~0.4 s; if those stop (tab closed, page reloaded, focus lost
without a key-up) the state releases itself after `stale_s`, so the microphone can never stay stuck "on".
Local only (127.0.0.1). Standard library only.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log = logging.getLogger(__name__)


class PushToTalk:
    def __init__(self, stale_s: float = 1.5, clock=time.monotonic):
        self.stale_s = float(stale_s)
        self.clock = clock
        self._lock = threading.Lock()
        self._down = False
        self._last = 0.0
        self.presses = 0

    def press(self):
        with self._lock:
            if not self._down:
                self.presses += 1
            self._down = True
            self._last = self.clock()

    def release(self):
        with self._lock:
            self._down = False

    def reset(self):
        with self._lock:
            self._down, self._last, self.presses = False, 0.0, 0

    def is_down(self) -> bool:
        """True while held; auto-releases when the page stopped re-sending "down" for `stale_s`."""
        with self._lock:
            if self._down and self.clock() - self._last > self.stale_s:
                self._down = False
                log.info("push-to-talk auto-released (no key signal for %.1fs)", self.stale_s)
            return self._down


STATE = PushToTalk()
_server: ThreadingHTTPServer | None = None
_server_port: int | None = None
_server_lock = threading.Lock()


def _handler(state: PushToTalk):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass

        def do_OPTIONS(self):  # noqa: N802
            try:
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.end_headers()
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass

        def do_GET(self):  # noqa: N802
            if self.path.split("?")[0].rstrip("/") != "/ptt":
                return self._send(404, {"ok": False})
            self._send(200, {"ok": True, "down": state.is_down()})

        def do_POST(self):  # noqa: N802
            if self.path.split("?")[0].rstrip("/") != "/ptt":
                return self._send(404, {"ok": False})
            n = min(int(self.headers.get("Content-Length") or 0), 64)
            cmd = (self.rfile.read(n) if n else b"").decode("utf-8", "replace").strip().strip('"').lower()
            if cmd == "down":
                state.press()
            elif cmd == "up":
                state.release()
            else:
                return self._send(400, {"ok": False, "error": "body must be 'down' or 'up'"})
            self._send(200, {"ok": True, "down": state.is_down()})
    return H


def ensure_server(port: int = 8766, state: PushToTalk = STATE) -> tuple[bool, str]:
    """Start the local endpoint once per process (Streamlit reruns and new calls reuse it)."""
    global _server, _server_port
    with _server_lock:
        if _server is not None:
            return (True, f"listening on 127.0.0.1:{_server_port}") if _server_port == port else \
                (False, f"already listening on port {_server_port}, not {port}")
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", int(port)), _handler(state))
        except OSError as e:
            return False, f"cannot listen on 127.0.0.1:{port}: {e}"
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True, name="aeci-ptt").start()
        _server, _server_port = srv, srv.server_address[1]
        return True, f"listening on 127.0.0.1:{_server_port}"


def page_script(port: int = 8766, key: str = "t") -> str:
    """JavaScript for st.components.v1.html: listens on the dashboard page (not inside text boxes) for the key."""
    return """<script>
(function () {
  var P = window.parent, D = P.document, KEY = %s, URL = "http://127.0.0.1:%d/ptt";
  var held = false, timer = null;
  if (P.__aeciPTT) { held = P.__aeciPTT.held(); P.__aeciPTT.detach(); }   // hand over across Streamlit reruns
  function send(s) { try { P.fetch(URL, {method: "POST", body: s, mode: "no-cors", keepalive: true}); } catch (e) {} }
  function typing(e) { var t = e.target || {}, g = (t.tagName || "").toLowerCase();
    return g === "input" || g === "textarea" || g === "select" || t.isContentEditable; }
  function isKey(e) { return (e.key || "").toLowerCase() === KEY && !e.ctrlKey && !e.altKey && !e.metaKey; }
  function start() { held = true; send("down"); clearInterval(timer); timer = setInterval(function () { send("down"); }, 400); }
  function stop() { if (held) { held = false; clearInterval(timer); send("up"); } }
  function onDown(e) { if (!isKey(e) || typing(e)) return; e.preventDefault(); if (!held) start(); }
  function onUp(e) { if ((e.key || "").toLowerCase() === KEY) stop(); }
  function onLost() { stop(); }
  function onVis() { if (D.hidden) stop(); }
  D.addEventListener("keydown", onDown, true); D.addEventListener("keyup", onUp, true);
  P.addEventListener("blur", onLost); D.addEventListener("visibilitychange", onVis);
  if (held) { clearInterval(timer); timer = setInterval(function () { send("down"); }, 400); }
  P.__aeciPTT = { held: function () { return held; }, detach: function () {
    clearInterval(timer); D.removeEventListener("keydown", onDown, true); D.removeEventListener("keyup", onUp, true);
    P.removeEventListener("blur", onLost); D.removeEventListener("visibilitychange", onVis); } };
})();
</script>""" % (json.dumps(key.lower()[:1] or "t"), int(port))
