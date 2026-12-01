"""Console + file logging, and keeping Windows awake during long runs."""
import datetime
import os
import sys


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"{stamp} {msg}"
        try:
            print(line, flush=True)
        except UnicodeEncodeError:
            print(line.encode("ascii", "replace").decode(), flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def keep_awake(on=True):
    """Windows only: stop the PC sleeping while this process runs (no settings are changed)."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
        return True
    except Exception:  # noqa: BLE001
        return False


def gpu_line():
    try:
        import torch
        if not torch.cuda.is_available():
            return "GPU: not available (CPU only)"
        free, total = torch.cuda.mem_get_info()
        return f"GPU: {torch.cuda.get_device_name(0)}  free {free / 1e9:.2f} / {total / 1e9:.2f} GB"
    except Exception as e:  # noqa: BLE001
        return f"GPU: unknown ({e})"
