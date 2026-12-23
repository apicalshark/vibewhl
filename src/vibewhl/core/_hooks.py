"""Lazy dependency-inversion hooks for Layer 1 (`vibewhl.core`) modules.

Allows leaf modules in ``vibewhl.core`` to delegate to sibling or higher-layer
implementations (export, streaming, transcription, sample library, genre
palettes) without forming runtime circular or upward static import edges.
"""

from __future__ import annotations

import importlib
from typing import Any


def load_attr(module_path: str, attr: str) -> Any:
    """Lazily resolve ``attr`` from ``module_path`` via ``importlib``."""
    return getattr(importlib.import_module(module_path), attr)
