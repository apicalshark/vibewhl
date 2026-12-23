"""Pytest configuration for vibewhl."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile

# Isolate Numba's on-disk JIT cache per pytest-xdist worker before any test
# module imports librosa or numba. Numba's .nbi/.nbc disk cache is not
# multiprocess-safe when multiple workers concurrently compile cached
# @guvectorize/@njit kernels (e.g. librosa.util.utils.__peak_pick) into the
# same __pycache__ directory, which can corrupt cached object code and trigger
# SIGSEGV on Linux.
_XDIST_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
if _XDIST_WORKER:
    _worker_numba_cache = tempfile.mkdtemp(prefix=f"vibewhl-numba-{_XDIST_WORKER}-")
    os.environ["NUMBA_CACHE_DIR"] = _worker_numba_cache
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    atexit.register(shutil.rmtree, _worker_numba_cache, True)
