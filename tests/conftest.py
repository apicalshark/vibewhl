"""Pytest configuration for safe parallel execution with pytest-xdist.

Isolates per-worker Numba cache directories and sets single-thread BLAS/Numba
defaults before any test module imports ``numba`` or ``librosa``.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile

# Prevent BLAS/OpenMP/Numba thread oversubscription across parallel workers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

# Isolate Numba on-disk JIT caches per xdist worker to avoid concurrent
# .nbc/.nbi corruption on Linux when multiple workers compile librosa kernels.
_xdist_worker = os.environ.get("PYTEST_XDIST_WORKER")
if _xdist_worker and "NUMBA_CACHE_DIR" not in os.environ:
    _numba_cache_dir = tempfile.mkdtemp(prefix=f"vibewhl-numba-cache-{_xdist_worker}-")
    os.environ["NUMBA_CACHE_DIR"] = _numba_cache_dir
    atexit.register(shutil.rmtree, _numba_cache_dir, ignore_errors=True)
