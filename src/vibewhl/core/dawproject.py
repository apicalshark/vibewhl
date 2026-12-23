"""Backward-compatible module alias for ``vibewhl.assembly.dawproject``.

Canonical ``.dawproject`` interchange lives in Layer 3
(``vibewhl.assembly.dawproject``) per ADR 0010. This shim preserves legacy
``vibewhl.core.dawproject`` imports and attribute monkeypatching without
introducing static upward imports in ``core``.
"""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("vibewhl.assembly.dawproject")
