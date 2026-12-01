"""
aeci_status.py

Tiny helpers so every pipeline stage returns the same structured status
instead of None / free text / swallowed exceptions.

Status vocabulary (used everywhere, including the risk scorer):

  ok           the stage ran and produced a result (which may legitimately
               be "nothing detected")
  unavailable  the stage could not run because a dependency/model/input is
               missing -- this is NOT evidence of low risk
  error        the stage was attempted and raised; message + type kept
  skipped      disabled by configuration / user toggle
  not_applicable  the stage does not apply to this input (e.g. question-
               answer analysis on a single-speaker recording)
"""

import time
import traceback

OK = "ok"
UNAVAILABLE = "unavailable"
ERROR = "error"
SKIPPED = "skipped"
NOT_APPLICABLE = "not_applicable"


def ok(data=None, **extra):
    out = {"status": OK, "data": data}
    out.update(extra)
    return out


def unavailable(message, **extra):
    out = {"status": UNAVAILABLE, "message": message, "data": None}
    out.update(extra)
    return out


def error(exc_or_msg, error_type=None, **extra):
    if isinstance(exc_or_msg, BaseException):
        msg = str(exc_or_msg) or repr(exc_or_msg)
        etype = error_type or type(exc_or_msg).__name__
        tb = "".join(traceback.format_exception(type(exc_or_msg), exc_or_msg, exc_or_msg.__traceback__))
    else:
        msg = str(exc_or_msg)
        etype = error_type or "Error"
        tb = None
    out = {"status": ERROR, "error_type": etype, "message": msg, "data": None}
    if tb:
        out["traceback"] = tb[-4000:]
    out.update(extra)
    return out


def skipped(message="disabled", **extra):
    out = {"status": SKIPPED, "message": message, "data": None}
    out.update(extra)
    return out


def not_applicable(message, **extra):
    out = {"status": NOT_APPLICABLE, "message": message, "data": None}
    out.update(extra)
    return out


def is_ok(stage):
    return isinstance(stage, dict) and stage.get("status") == OK


def run_stage(name, fn, *args, log=print, **kwargs):
    """Run fn, time it, and convert any exception into a structured error.

    fn may itself return a status dict (then it is passed through) or a
    plain value (then it is wrapped with ok()).
    """
    t0 = time.time()
    try:
        result = fn(*args, **kwargs)
        if not (isinstance(result, dict) and "status" in result):
            result = ok(result)
    except Exception as e:  # noqa: BLE001 -- converted to structured error, not swallowed
        result = error(e)
        if log:
            log(f"[{name}] FAILED: {type(e).__name__}: {e}")
    result["elapsed_s"] = round(time.time() - t0, 3)
    result["stage"] = name
    return result
