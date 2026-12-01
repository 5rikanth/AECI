"""Safe module stubbing for tests.

WHY THIS EXISTS: several test modules replaced entries in sys.modules (torch, qwen_asr, acoustic_agent,
emergency_processor, fusion_agent, ...) with fakes and, at teardown, simply `pop`ped them. If the REAL module had
already been imported by an earlier test, it was destroyed for the rest of the run; the next `import torch` then
re-executed PyTorch's initialisation and failed with
    "Only a single TORCH_LIBRARY can be used to register the namespace triton".
This helper remembers the original module the FIRST time a name is stubbed and puts exactly that object back.
"""
import sys
import types

_MISSING = object()
_ORIGINALS = {}                      # name -> module that was in sys.modules before the first stub (or _MISSING)


def stub_module(name, **attrs):
    _ORIGINALS.setdefault(name, sys.modules.get(name, _MISSING))
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__aeci_stub__ = True
    sys.modules[name] = m
    return m


def is_stub(name):
    return getattr(sys.modules.get(name), "__aeci_stub__", False)


def restore_modules(names):
    """Put back the original module object for every stubbed name (or remove the name if there was none)."""
    for n in list(names):
        if n not in _ORIGINALS:
            continue
        orig = _ORIGINALS.pop(n)
        if orig is _MISSING:
            sys.modules.pop(n, None)
        else:
            sys.modules[n] = orig


def drop_stub(name):
    """If `name` currently holds one of OUR stubs, restore the original; never touch a real module."""
    if is_stub(name):
        restore_modules([name])
        if is_stub(name):
            sys.modules.pop(name, None)


def forget_import(name):
    """Remove a module we imported fresh during a test (one that did not exist before). Real, pre-existing modules
    are left alone."""
    if name in sys.modules and not is_stub(name):
        sys.modules.pop(name, None)
