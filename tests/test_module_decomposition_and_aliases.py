"""Regression tests for module decomposition, hidden deprecated aliases, and domain facade redirects."""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import numpy as np
import pytest

import vibewhl
import vibewhl.core
import vibewhl.core.session
import vibewhl.fx
import vibewhl.fx.chain
from vibewhl.core import LFO, AudioBuffer, Session
from vibewhl.fx import FXChain

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src" / "vibewhl"

_ALLOWED_DEPRECATED_TARGETS = frozenset(
    {
        "vibewhl.core",
        "vibewhl.fx",
        "vibewhl.instruments",
        "vibewhl.theory",
        "vibewhl.analysis",
        "vibewhl.genres",
        "vibewhl.foley",
        "vibewhl.assets",
    }
)

_DEPRECATED_FXCHAIN_ALIASES: dict[str, str] = {
    "reorder_stage": "move_stage",
    "bypass_stage": "set_enabled",
    "set_stage_enabled": "set_enabled",
    "set_stage_mix": "set_mix",
    "configure_stage": "set_stage",
    "modulate": "modulate_param",
    "add_param_modulation": "modulate_param",
    "automate_param": "modulate_param",
}

_CANONICAL_FXCHAIN_METHODS = frozenset(
    {
        "move_stage",
        "set_enabled",
        "set_mix",
        "set_stage",
        "set_stage_param",
        "modulate_param",
    }
)


def _sine_buf(freq_hz: float = 220.0, duration_sec: float = 0.25) -> AudioBuffer:
    n = round(duration_sec * 48000)
    t = np.arange(n, dtype=np.float64) / 48000.0
    wave = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


def test_decomposed_module_line_limits() -> None:
    session_lines = len((_SRC_ROOT / "core" / "session.py").read_text(encoding="utf-8").splitlines())
    chain_lines = len((_SRC_ROOT / "fx" / "chain.py").read_text(encoding="utf-8").splitlines())
    assert session_lines < 900, f"session.py has {session_lines} lines (limit < 900)"
    assert chain_lines < 600, f"chain.py has {chain_lines} lines (limit < 600)"

    extracted = sorted((_SRC_ROOT / "core").glob("_session_*.py")) + sorted(
        (_SRC_ROOT / "fx").glob("_*.py")
    )
    assert extracted, "Expected extracted internal modules under core/ and fx/"
    for path in extracted:
        if path.name == "__init__.py":
            continue
        lines = len(path.read_text(encoding="utf-8").splitlines())
        assert lines < 800, f"{path.relative_to(_REPO_ROOT)} has {lines} lines (limit < 800)"


def test_fxchain_dir_hides_deprecated_aliases_and_keeps_canonical_methods() -> None:
    cls_dir = set(dir(FXChain))
    inst_dir = set(dir(FXChain()))

    assert _CANONICAL_FXCHAIN_METHODS.issubset(cls_dir)
    assert _CANONICAL_FXCHAIN_METHODS.issubset(inst_dir)

    for alias in _DEPRECATED_FXCHAIN_ALIASES:
        assert alias not in cls_dir, f"{alias} leaked into dir(FXChain)"
        assert alias not in inst_dir, f"{alias} leaked into dir(FXChain())"


def test_fxchain_deprecated_aliases_warn_and_match_canonical_behavior() -> None:
    buf = _sine_buf()
    lfo = LFO("sine", rate_hz=2.0)

    # reorder_stage -> move_stage
    c_alias = FXChain().highpass(80.0).lowpass(4000.0).gain(3.0)
    c_canon = FXChain().highpass(80.0).lowpass(4000.0).gain(3.0)
    with pytest.warns(DeprecationWarning, match="move_stage"):
        ret = c_alias.reorder_stage(2, 0)
    assert ret is c_alias
    c_canon.move_stage(2, 0)
    assert [s.name for s in c_alias.stages] == [s.name for s in c_canon.stages]
    assert np.array_equal(c_alias.process(buf).data, c_canon.process(buf).data)

    # bypass_stage -> set_enabled
    with pytest.warns(DeprecationWarning, match="set_enabled"):
        ret = c_alias.bypass_stage(0, True)
    assert ret is c_alias
    c_canon.set_enabled(0, False)
    assert c_alias.get_stage(0).enabled is False
    assert np.array_equal(c_alias.process(buf).data, c_canon.process(buf).data)

    with pytest.warns(DeprecationWarning, match="set_enabled"):
        c_alias.bypass_stage(0, False)
    c_canon.set_enabled(0, True)
    assert c_alias.get_stage(0).enabled is True

    # set_stage_enabled -> set_enabled
    with pytest.warns(DeprecationWarning, match="set_enabled"):
        c_alias.set_stage_enabled(1, False)
    c_canon.set_enabled(1, False)
    assert c_alias.get_stage(1).enabled == c_canon.get_stage(1).enabled

    # set_stage_mix -> set_mix
    with pytest.warns(DeprecationWarning, match="set_mix"):
        c_alias.set_stage_mix(0, 0.4)
    c_canon.set_mix(0, 0.4)
    assert c_alias.get_stage(0).mix == pytest.approx(c_canon.get_stage(0).mix)

    # configure_stage -> set_stage
    with pytest.warns(DeprecationWarning, match="set_stage"):
        c_alias.configure_stage(1, enabled=True, mix=0.75, params={"cutoff_hz": 120.0})
    c_canon.set_stage(1, enabled=True, mix=0.75, params={"cutoff_hz": 120.0})
    assert np.array_equal(c_alias.process(buf).data, c_canon.process(buf).data)

    # modulate / add_param_modulation / automate_param -> modulate_param
    for alias in ("modulate", "add_param_modulation", "automate_param"):
        ca = FXChain().gain(0.0)
        cc = FXChain().gain(0.0)
        with pytest.warns(DeprecationWarning, match="modulate_param"):
            getattr(ca, alias)(0, "gain_db", lfo, depth=3.0)
        cc.modulate_param(0, "gain_db", lfo, depth=3.0)
        assert np.array_equal(ca.process(buf).data, cc.process(buf).data)

    # Unknown attributes still raise AttributeError
    with pytest.raises(AttributeError):
        _ = FXChain().definitely_missing_fx_method


def test_session_dir_hides_modulate_and_alias_warns_and_delegates() -> None:
    assert "add_modulation" in dir(Session)
    assert "add_modulation" in dir(Session())
    assert "modulate" not in dir(Session)
    assert "modulate" not in dir(Session())

    lfo = LFO("sine", rate_hz=1.0)
    s_alias = Session(bpm=120.0, bars=1.0)
    s_alias.add_track("bass", _sine_buf())
    s_canon = Session(bpm=120.0, bars=1.0)
    s_canon.add_track("bass", _sine_buf())

    with pytest.warns(DeprecationWarning, match="add_modulation"):
        r_alias = s_alias.modulate("bass.pan", lfo, depth=0.4)
    r_canon = s_canon.add_modulation("bass.pan", lfo, depth=0.4)

    assert r_alias.target == r_canon.target == "bass.pan"
    assert r_alias.depth == pytest.approx(r_canon.depth)

    with pytest.raises(AttributeError):
        _ = s_alias.definitely_missing_session_method


def test_all_262_deprecated_exports_redirect_to_domain_facades() -> None:
    assert len(vibewhl._DEPRECATED_EXPORTS) == 262
    for name, target_module in vibewhl._DEPRECATED_EXPORTS.items():
        assert target_module in _ALLOWED_DEPRECATED_TARGETS, (
            f"{name!r} points to leaf module {target_module!r} instead of a domain facade"
        )
        facade_mod = importlib.import_module(target_module)
        assert hasattr(facade_mod, name), f"{name!r} missing from facade {target_module!r}"
        with pytest.warns(DeprecationWarning, match=target_module.replace(".", r"\.")):
            resolved = getattr(vibewhl, name)
        assert resolved is getattr(facade_mod, name)


def test_backward_compatible_public_imports_without_warnings() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        assert vibewhl.Session is vibewhl.core.Session is vibewhl.core.session.Session
        assert vibewhl.FXChain is vibewhl.fx.FXChain is vibewhl.fx.chain.FXChain
        assert vibewhl.core.PreviewResult is vibewhl.core.session.PreviewResult
        assert vibewhl.core.ValidationIssue is vibewhl.core.session.ValidationIssue
        assert vibewhl.core.ValidationReport is vibewhl.core.session.ValidationReport
        assert vibewhl.fx.SUPPORTED_FX_STAGES is vibewhl.fx.chain.SUPPORTED_FX_STAGES
    assert caught == []
