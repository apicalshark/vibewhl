"""Backward-compatible module alias for ``vibewhl.assembly.session``.

Canonical Session orchestration lives in Layer 3 (``vibewhl.assembly.session``)
per ADR 0010. This shim preserves legacy ``vibewhl.core.session`` imports and
attribute monkeypatching without introducing static upward imports in ``core``.
"""

from __future__ import annotations

import importlib
import sys
import warnings

from vibewhl.core.errors import VibewhlDeprecationWarning

warnings.warn(
    "Importing 'vibewhl.core.session' is deprecated and will be removed in v0.4.0; "
    "import from 'vibewhl.assembly.session' or 'vibewhl.assembly' instead.",
    VibewhlDeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = importlib.import_module("vibewhl.assembly.session")
