"""Pytest configuration for vibewhl."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Isolate Numba's on-disk JIT cache per pytest-xdist worker before any test
# module imports librosa or numba. Numba's .nbi/.nbc disk cache is not
# multiprocess-safe when multiple workers concurrently compile cached
# @guvectorize/@njit kernels (e.g. librosa.util.utils.__peak_pick) into the
# same __pycache__ directory, which can corrupt cached object code and trigger
# SIGSEGV on Linux.
#
# Persist the per-worker caches across runs and seed empty worker caches from a
# one-time pre-warmed seed directory so parallel workers do not redundantly
# recompile librosa's Numba kernels from scratch on every test run.
_PY_TAG = f"py{sys.version_info.major}{sys.version_info.minor}"
_NUMBA_BASE_DIR = Path(
    os.environ.get("VIBEWHL_NUMBA_CACHE_DIR")
    or str(Path(tempfile.gettempdir()) / f"vibewhl-numba-{_PY_TAG}")
)
_NUMBA_SEED_DIR = _NUMBA_BASE_DIR / "seed"
_NUMBA_SEED_READY = _NUMBA_SEED_DIR / ".ready"
_XDIST_WORKER = os.environ.get("PYTEST_XDIST_WORKER")

if _XDIST_WORKER:
    _worker_numba_cache = _NUMBA_BASE_DIR / _XDIST_WORKER
    _worker_numba_cache.mkdir(parents=True, exist_ok=True)
    if _NUMBA_SEED_READY.is_file() and not any(_worker_numba_cache.rglob("*.nbi")):
        shutil.copytree(_NUMBA_SEED_DIR, _worker_numba_cache, dirs_exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(_worker_numba_cache)
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
else:
    _NUMBA_SEED_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_SEED_DIR))
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")


def _should_prewarm_numba(config: Any) -> bool:
    if _XDIST_WORKER or _NUMBA_SEED_READY.is_file():
        return False
    numprocesses = getattr(config.option, "numprocesses", None)
    if not numprocesses:
        return False
    if importlib.util.find_spec("librosa") is None:
        return False
    args = getattr(config, "args", None) or []
    return not args or any(str(a).rstrip("/") in {".", "tests"} for a in args)


def pytest_configure(config: Any) -> None:
    """Pre-warm librosa's Numba JIT cache once on the xdist controller if cold."""
    if not _should_prewarm_numba(config):
        return
    env = os.environ.copy()
    env["NUMBA_CACHE_DIR"] = str(_NUMBA_SEED_DIR)
    env["NUMBA_NUM_THREADS"] = "1"
    prewarm_code = (
        "import librosa, librosa.beat, librosa.onset, librosa.core.pitch, "
        "librosa.sequence, librosa.effects, librosa.feature"
    )
    proc = subprocess.run(
        [sys.executable, "-c", prewarm_code],
        env=env,
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0:
        _NUMBA_SEED_READY.write_text("ok\n", encoding="utf-8")
