"""Backward-compatible module alias for ``vibewhl.assembly.session``.

Canonical Session orchestration lives in Layer 3 (``vibewhl.assembly.session``)
per ADR 0010. This shim preserves legacy ``vibewhl.core.session`` imports and
attribute monkeypatching without introducing static upward imports in ``core``.
"""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("vibewhl.assembly.session")
