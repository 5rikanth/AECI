"""Regression for the full-suite failure "Only a single TORCH_LIBRARY can be used to register the namespace triton".

Cause: tests replaced sys.modules entries (torch, ...) with fakes and then deleted them, destroying the REAL module
that an earlier test had imported; the next `import torch` re-ran PyTorch's initialisation. These tests prove that
stubbing now round-trips the exact original objects. They need no GPU and no real torch (a probe module stands in)."""
import sys
import types
import pytest

import stubbing
import test_gui_smoke as G


def _plant(monkeypatch, name):
    probe = types.ModuleType(name)
    probe.__dict__["marker"] = object()
    monkeypatch.setitem(sys.modules, name, probe)
    return probe


def test_stub_then_restore_returns_the_exact_original_object(monkeypatch):
    real = _plant(monkeypatch, "probe_real_lib")
    fake = stubbing.stub_module("probe_real_lib", x=1)
    assert sys.modules["probe_real_lib"] is fake and stubbing.is_stub("probe_real_lib")
    stubbing.restore_modules(["probe_real_lib"])
    assert sys.modules["probe_real_lib"] is real and not stubbing.is_stub("probe_real_lib")


def test_nested_stubbing_remembers_the_first_original_not_an_earlier_stub(monkeypatch):
    real = _plant(monkeypatch, "probe_nested")
    stubbing.stub_module("probe_nested"); stubbing.stub_module("probe_nested", y=2)
    stubbing.restore_modules(["probe_nested"])
    assert sys.modules["probe_nested"] is real


def test_names_that_did_not_exist_are_removed_again(monkeypatch):
    monkeypatch.delitem(sys.modules, "probe_absent", raising=False)
    stubbing.stub_module("probe_absent")
    stubbing.restore_modules(["probe_absent"])
    assert "probe_absent" not in sys.modules


def test_drop_stub_never_touches_a_real_module(monkeypatch):
    real = _plant(monkeypatch, "probe_keep")
    stubbing.drop_stub("probe_keep")                       # not a stub: must be left exactly as it is
    assert sys.modules["probe_keep"] is real
    stubbing.stub_module("probe_keep")
    stubbing.drop_stub("probe_keep")                       # a stub: replaced by the original
    assert sys.modules["probe_keep"] is real and not stubbing.is_stub("probe_keep")


def test_forget_import_removes_only_fresh_non_stub_imports(monkeypatch):
    _plant(monkeypatch, "probe_fresh")
    stubbing.forget_import("probe_fresh")
    assert "probe_fresh" not in sys.modules
    stubbing.stub_module("probe_stubbed")
    stubbing.forget_import("probe_stubbed")                # a stub is restored via restore_modules, not forgotten
    assert "probe_stubbed" in sys.modules
    stubbing.restore_modules(["probe_stubbed"])
    assert "probe_stubbed" not in sys.modules


def test_gui_smoke_stubs_round_trip_real_torch_and_other_real_modules(monkeypatch):
    """The exact scenario behind the failure: a real torch is already imported, the GUI smoke stubs replace it, the
    module teardown runs. The SAME torch object must be back afterwards, so the next import cannot re-execute it."""
    real_torch = _plant(monkeypatch, "torch")
    real_acoustic = _plant(monkeypatch, "acoustic_agent")
    real_fusion = _plant(monkeypatch, "fusion_agent")
    G.install_stubs()
    assert stubbing.is_stub("torch") and stubbing.is_stub("acoustic_agent") and stubbing.is_stub("fusion_agent")
    G.uninstall_stubs()
    assert sys.modules["torch"] is real_torch
    assert sys.modules["acoustic_agent"] is real_acoustic
    assert sys.modules["fusion_agent"] is real_fusion
    assert G.STUBBED == []
    for n in ("qwen_asr", "emergency_processor", "service_agent_enhanced", "rag_retriever"):
        assert not stubbing.is_stub(n)


def test_repeated_install_and_uninstall_is_stable(monkeypatch):
    real_torch = _plant(monkeypatch, "torch")
    for _ in range(3):
        G.install_stubs(); G.uninstall_stubs()
    assert sys.modules["torch"] is real_torch
