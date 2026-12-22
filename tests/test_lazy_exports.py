"""Tests for PEP 562 lazy exports, deferred CLI imports, and ADR 0005 LLVM ordering."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest
from typer.testing import CliRunner

PACKAGE_NAMES = (
    "vibewhl",
    "vibewhl.core",
    "vibewhl.fx",
    "vibewhl.instruments",
    "vibewhl.theory",
)


@pytest.mark.parametrize("package_name", PACKAGE_NAMES)
def test_all_exports_resolve_cache_and_appear_in_dir(package_name: str) -> None:
    """Every symbol in __all__ resolves, caches on module globals, and appears in dir()."""
    pkg = importlib.import_module(package_name)
    all_names = list(pkg.__all__)
    assert all_names, f"{package_name}.__all__ must not be empty"

    expected_lazy = set(all_names) - ({"__version__"} if package_name == "vibewhl" else set())
    assert set(pkg._LAZY_IMPORTS) == expected_lazy

    pkg_dir = set(dir(pkg))
    for name in all_names:
        assert name in pkg_dir, f"{name} missing from dir({package_name})"
        first = getattr(pkg, name)
        assert name in pkg.__dict__, f"{package_name}.{name} was not cached on module"
        second = getattr(pkg, name)
        assert first is second


@pytest.mark.parametrize("package_name", PACKAGE_NAMES)
def test_unknown_attribute_raises_attribute_error(package_name: str) -> None:
    pkg = importlib.import_module(package_name)
    with pytest.raises(AttributeError):
        _ = pkg._definitely_nonexistent_vibewhl_symbol_


def test_import_vibewhl_does_not_eagerly_load_heavy_libraries() -> None:
    """Fresh `import vibewhl` must not pull in scipy, dawdreamer, librosa, pedalboard, or numpy."""
    code = """
import sys
import vibewhl

forbidden = ("scipy", "dawdreamer", "librosa", "pedalboard", "numpy")
loaded = [name for name in forbidden if name in sys.modules]
assert not loaded, f"Unexpected eager imports: {loaded}"
assert isinstance(vibewhl.__version__, str) and vibewhl.__version__
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_import_cli_defers_heavy_dsp_and_genre_imports() -> None:
    """Importing vibewhl.cli must not eagerly pull in DSP wheels or genres."""
    code = """
import sys
import vibewhl.cli

forbidden = (
    "scipy",
    "dawdreamer",
    "librosa",
    "pedalboard",
    "numpy",
    "vibewhl.instruments.genres",
)
loaded = [name for name in forbidden if name in sys.modules]
assert not loaded, f"Unexpected eager CLI imports: {loaded}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_sampler_before_faust_subprocess_adr_0005() -> None:
    """ADR 0005: Importing sampler first and then compiling Faust must not crash on Linux."""
    code = """
import sys
import vibewhl.instruments.sampler as sampler

assert "dawdreamer" in sys.modules, "sampler must load dawdreamer before librosa"
assert "librosa" in sys.modules

import dawdreamer as daw

engine = daw.RenderEngine(48000, 512)
proc = engine.make_faust_processor("adr0005_check")
proc.set_dsp_string('import("stdfaust.lib"); process = os.osc(440.0) * 0.1 <: _, _;')
proc.compile()
assert sampler.reverse_buffer is not None
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_lightweight_cli_commands_succeed() -> None:
    """Smoke-test --help, banks, and genres CLI commands."""
    from vibewhl.cli import app

    runner = CliRunner()
    for args, expected in (
        (["--help"], "vibewhl"),
        (["banks"], "generaluser-gs"),
        (["genres"], "orchestral"),
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, f"{args} failed: {result.output}"
        assert expected in result.output.lower()
