"""Pytest configuration for vibewhl."""

from __future__ import annotations

import atexit
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TextIO

import pytest

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

# Isolate Numba's on-disk JIT cache per pytest-xdist worker before any test
# module imports librosa or numba. Numba's .nbi/.nbc disk cache is not
# multiprocess-safe when multiple workers concurrently compile cached
# @guvectorize/@njit kernels (e.g. librosa.util.utils.__peak_pick) into the
# same __pycache__ directory, which can corrupt cached object code and trigger
# SIGSEGV on Linux.
#
# Use a lock-protected persistent cache directory per (uid, python, venv, worker)
# under tempfile.gettempdir() so repeat runs avoid cold Numba recompilation while
# concurrent pytest invocations safely fall back to a private ephemeral tempdir.
_XDIST_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
_NUMBA_LOCK_FILE: TextIO | None = None


def _configure_worker_numba_cache(worker_id: str) -> None:
    global _NUMBA_LOCK_FILE
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    preset_cache_dir = os.environ.get("NUMBA_CACHE_DIR")
    if preset_cache_dir:
        worker_dir = Path(preset_cache_dir) / worker_id
        worker_dir.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(worker_dir)
        return

    if fcntl is not None:
        uid = getattr(os, "getuid", lambda: 0)()
        py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
        env_hash = hashlib.sha256(sys.prefix.encode("utf-8")).hexdigest()[:10]
        base_dir = Path(tempfile.gettempdir()) / (
            f"vibewhl-numba-{uid}-{py_tag}-{env_hash}-{worker_id}"
        )
        base_dir.mkdir(parents=True, exist_ok=True)
        lock_fp = (base_dir / ".lock").open("w", encoding="utf-8")
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock_fp.close()
        else:
            _NUMBA_LOCK_FILE = lock_fp

            def _release_lock() -> None:
                try:
                    fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_fp.close()

            atexit.register(_release_lock)
            os.environ["NUMBA_CACHE_DIR"] = str(base_dir)
            return

    _worker_numba_cache = tempfile.mkdtemp(prefix=f"vibewhl-numba-{worker_id}-")
    os.environ["NUMBA_CACHE_DIR"] = _worker_numba_cache
    atexit.register(shutil.rmtree, _worker_numba_cache, True)


if _XDIST_WORKER:
    _configure_worker_numba_cache(_XDIST_WORKER)


# Group librosa/Numba-heavy test modules onto a single xdist worker (with
# --dist=loadgroup) so cold-cache runs compile Numba JIT kernels once instead
# of redundantly across every worker.
_LIBROSA_XDIST_MODULES = frozenset(
    {
        "test_beat_warping.py",
        "test_elastic_audio_warp.py",
        "test_musical_analysis.py",
        "test_reverse_engineer.py",
        "test_sampler_and_slicer.py",
        "test_studio_diagnostics.py",
        "test_transcription_and_audio_groove.py",
    }
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    librosa_mark = pytest.mark.xdist_group("librosa")
    soundfont_mark = pytest.mark.xdist_group("soundfont")
    for item in items:
        filename = item.path.name
        if filename in _LIBROSA_XDIST_MODULES or (
            filename == "test_amp_vocal_character_fx.py"
            and (
                "pitch_correct" in item.nodeid
                or "test_fxchain_user_scenarios_and_catalog_exports" in item.nodeid
            )
        ):
            item.add_marker(librosa_mark)
        elif filename == "test_instruments.py" or "soundfont" in item.nodeid.lower():
            item.add_marker(soundfont_mark)
