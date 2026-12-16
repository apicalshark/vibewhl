"""Utilities for DawDreamer Faust processor creation without stderr `which: no faust` spam."""

from __future__ import annotations

import os
from typing import Any


def make_faust_processor_quiet(engine: Any, name: str) -> Any:
    """Create a DawDreamer FaustProcessor while silencing C-level `which: no faust` stderr spam."""
    try:
        saved_fd = os.dup(2)
    except OSError:
        return engine.make_faust_processor(name)

    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), 2)
            return engine.make_faust_processor(name)
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
