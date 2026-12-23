"""Regression tests for PEP 562 lazy imports, CLI startup isolation, and ADR 0005."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

HEAVY_MODULES = ("scipy", "librosa", "pedalboard", "httpx")
LAZY_PACKAGES = (
    "vibewhl",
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
        assert name in pkg.__dict__, f"{name!r} was not cached in {package_name}.__dict__"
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
    assert proc.returncode == 0, f"{import_stmt} failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"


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
    assert proc.returncode == 0, f"CLI isolation check failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"


def test_adr0005_dawdreamer_loaded_before_sampler_librosa() -> None:
    """ADR 0005: sampler import loads dawdreamer first and keeps librosa lazy until invoked."""
    code = (
        "import sys\n"
        "import importlib.abc\n"
        "import numpy as np\n"
        "events = []\n"
        "class OrderTracker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname in ('dawdreamer', 'librosa', 'numba'):\n"
        "            events.append((fullname, 'dawdreamer' in sys.modules))\n"
        "        return None\n"
        "sys.meta_path.insert(0, OrderTracker())\n"
        "import vibewhl.instruments.sampler as sampler_mod\n"
        "assert 'dawdreamer' in sys.modules, 'dawdreamer must be loaded by vibewhl.__init__'\n"
        "assert 'librosa' not in sys.modules, 'vibewhl.instruments.sampler must not eagerly import librosa'\n"
        "from vibewhl.core import AudioBuffer\n"
        "buf = AudioBuffer(np.zeros((2, 4800), dtype=np.float32))\n"
        "sampler_mod.time_stretch(buf, 1.25)\n"
        "assert 'librosa' in sys.modules, 'time_stretch should lazily import librosa'\n"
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
    assert proc.returncode == 0, f"ADR 0005 check failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
