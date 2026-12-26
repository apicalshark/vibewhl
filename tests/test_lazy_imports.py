"""Regression tests for PEP 562 lazy imports, CLI startup isolation, and ADR 0005."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

HEAVY_MODULES = ("dawdreamer", "scipy", "librosa", "pedalboard", "httpx")
LAZY_PACKAGES = (
    "vibewhl",
    "vibewhl.assembly",
    "vibewhl.core",
    "vibewhl.fx",
    "vibewhl.instruments",
    "vibewhl.theory",
)


@pytest.mark.parametrize("package_name", LAZY_PACKAGES)
def test_all_exports_resolve_and_cache(package_name: str) -> None:
    """Every symbol in __all__ resolves via getattr, caches in module globals, and appears in dir()."""
    pkg = importlib.import_module(package_name)
    exported = list(pkg.__all__)
    assert exported, f"{package_name}.__all__ should not be empty"

    dir_names = set(dir(pkg))
    for name in exported:
        assert name in dir_names, f"{name!r} missing from dir({package_name})"
        value = getattr(pkg, name)
        assert value is not None or name == "__version__"
        assert name in pkg.__dict__, (
            f"{name!r} was not cached in {package_name}.__dict__"
        )
        assert getattr(pkg, name) is value

    with pytest.raises(AttributeError):
        _ = pkg._definitely_not_a_real_vibewhl_symbol_


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import vibewhl",
        "import vibewhl.assets",
        "import vibewhl.theory",
    ],
)
def test_lightweight_imports_do_not_load_heavy_stacks(import_stmt: str) -> None:
    """Lightweight package imports must not place scipy, librosa, pedalboard, or httpx in sys.modules."""
    code = (
        f"{import_stmt}\n"
        "import sys\n"
        f"loaded = [m for m in {HEAVY_MODULES!r} if m in sys.modules]\n"
        "assert not loaded, f'Unexpected heavy modules loaded: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{import_stmt} failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


def test_cli_readonly_commands_do_not_load_heavy_stacks() -> None:
    """Read-only CLI commands (help, banks, genres) must not load heavy DSP stacks."""
    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from vibewhl.cli import app\n"
        "runner = CliRunner()\n"
        "for args in (['--help'], ['banks'], ['genres']):\n"
        "    res = runner.invoke(app, args)\n"
        "    assert res.exit_code == 0, f'{args} failed: {res.output}'\n"
        "forbidden = ('scipy', 'librosa', 'pedalboard', 'httpx', 'vibewhl.instruments._vendor.meltysynth')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Unexpected heavy modules loaded by CLI: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"CLI isolation check failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


def test_adr0005_dawdreamer_loaded_before_sampler_librosa() -> None:
    """ADR 0005: dawdreamer must already be in sys.modules before sampler loads librosa."""
    code = (
        "import sys\n"
        "import importlib.abc\n"
        "events = []\n"
        "class OrderTracker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname in ('dawdreamer', 'librosa', 'numba'):\n"
        "            events.append((fullname, 'dawdreamer' in sys.modules))\n"
        "        return None\n"
        "sys.meta_path.insert(0, OrderTracker())\n"
        "import vibewhl.instruments.sampler\n"
        "assert 'librosa' not in sys.modules, 'vibewhl.instruments.sampler must not eagerly import librosa'\n"
        "import librosa\n"
        "assert 'dawdreamer' in sys.modules, 'dawdreamer must be loaded before librosa'\n"
        "assert 'librosa' in sys.modules\n"
        "librosa_events = [e for e in events if e[0] == 'librosa']\n"
        "assert librosa_events and librosa_events[0][1] is True, (\n"
        "    f'dawdreamer was not loaded before librosa: {events}'\n"
        ")\n"
        "import vibewhl.instruments.faust_synths\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"ADR 0005 check failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


def test_version_lookup_deferred_until_accessed() -> None:
    """import vibewhl must defer importlib.metadata until __version__ is accessed."""
    code = (
        "import sys\n"
        "import vibewhl\n"
        "assert 'importlib.metadata' not in sys.modules, 'importlib.metadata loaded eagerly'\n"
        "assert '__version__' not in vibewhl.__dict__, '__version__ populated eagerly'\n"
        "ver = vibewhl.__version__\n"
        "assert isinstance(ver, str) and len(ver) > 0\n"
        "assert vibewhl.__dict__['__version__'] == ver\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Deferred __version__ check failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


def test_drum_presets_and_metadata_cli_do_not_load_scipy() -> None:
    """DRUM_PRESETS, vibewhl --help/banks/genres, sounds, and catalog must respect lazy boundaries."""
    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from vibewhl.cli import app\n"
        "runner = CliRunner()\n"
        "res = runner.invoke(app, ['--help'])\n"
        "assert res.exit_code == 0, res.output\n"
        "help_forbidden = ('dawdreamer', 'numpy', 'pydantic', 'scipy', 'importlib.metadata')\n"
        "loaded = [m for m in help_forbidden if m in sys.modules]\n"
        "assert not loaded, f'--help loaded forbidden modules: {loaded}'\n"
        "for args in (['banks'], ['genres']):\n"
        "    res = runner.invoke(app, args)\n"
        "    assert res.exit_code == 0, f'{args} failed: {res.output}'\n"
        "basic_forbidden = ('dawdreamer', 'numpy', 'scipy')\n"
        "loaded = [m for m in basic_forbidden if m in sys.modules]\n"
        "assert not loaded, f'banks/genres loaded forbidden modules: {loaded}'\n"
        "from vibewhl.instruments.drum_kit import DRUM_PRESETS\n"
        "assert len(DRUM_PRESETS) > 0\n"
        "assert 'scipy' not in sys.modules, 'DRUM_PRESETS eagerly imported scipy'\n"
        "for args in (['sounds'], ['catalog']):\n"
        "    res = runner.invoke(app, args)\n"
        "    assert res.exit_code == 0, f'{args} failed: {res.output}'\n"
        "    assert 'scipy' not in sys.modules, f'{args} unexpectedly imported scipy'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Metadata CLI isolation failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


@pytest.mark.parametrize("target_module", ["numba", "llvmlite"])
def test_adr0005_llvm_guard_loads_dawdreamer_before_llvm_consumers(
    target_module: str,
) -> None:
    """Importing numba or llvmlite after vibewhl loads dawdreamer first without recursion or duplicate guards."""
    code = (
        "import importlib\n"
        "import importlib.abc\n"
        "import sys\n"
        "import vibewhl\n"
        "assert 'dawdreamer' not in sys.modules\n"
        "importlib.reload(vibewhl)\n"
        "guards = [f for f in sys.meta_path if getattr(f, '_vibewhl_llvm_guard', False)]\n"
        "assert len(guards) == 1, f'Expected 1 LLVM guard, got {len(guards)}'\n"
        "events = []\n"
        "class OrderTracker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        f"        if fullname in ('dawdreamer', {target_module!r}):\n"
        "            events.append((fullname, 'dawdreamer' in sys.modules))\n"
        "        return None\n"
        "sys.meta_path.insert(1, OrderTracker())\n"
        f"importlib.import_module({target_module!r})\n"
        "assert 'dawdreamer' in sys.modules\n"
        f"target_events = [e for e in events if e[0] == {target_module!r}]\n"
        "assert target_events and target_events[0][1] is True, f'Guard did not load dawdreamer first: {events}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"LLVM guard check for {target_module} failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


def test_cli_error_dataclass_serialization() -> None:
    """CLIError dataclass preserves compact JSON and plain-text serialization without pydantic."""
    import json

    from vibewhl.cli import CLIError

    err = CLIError(
        error_code="INVALID_ARGUMENT",
        category="invalid_argument",
        message="Unknown genre 'polka'.",
        hint="Run 'vibewhl genres'.",
        valid_values=["lofi", "synthwave"],
    )
    payload = json.loads(err.to_json())
    assert payload == {
        "ok": False,
        "error_code": "INVALID_ARGUMENT",
        "category": "invalid_argument",
        "message": "Unknown genre 'polka'.",
        "hint": "Run 'vibewhl genres'.",
        "valid_values": ["lofi", "synthwave"],
        "exception_type": None,
        "file": None,
        "line": None,
    }
    assert ": " not in err.to_json()
    assert (
        err.to_plain_text()
        == "Error [INVALID_ARGUMENT]: Unknown genre 'polka'. | Valid values: lofi, synthwave | Hint: Run 'vibewhl genres'."
    )

    minimal = CLIError(
        error_code="RUNTIME_ERROR",
        category="runtime_error",
        message="Boom.",
    )
    assert json.loads(minimal.to_json()) == {
        "ok": False,
        "error_code": "RUNTIME_ERROR",
        "category": "runtime_error",
        "message": "Boom.",
        "hint": "",
        "valid_values": None,
        "exception_type": None,
        "file": None,
        "line": None,
    }
    assert minimal.to_plain_text() == "Error [RUNTIME_ERROR]: Boom."
