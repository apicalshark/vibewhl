"""Utilities for DawDreamer Faust processor creation with opt-in stderr suppression."""

from __future__ import annotations

import os
import threading
from typing import Any

_SILENCE_FAUST_STDERR_ENV = "VIBEWHL_SILENCE_FAUST_STDERR"
_STDERR_REDIRECT_LOCK = threading.RLock()


def make_faust_processor_quiet(engine: Any, name: str) -> Any:
    """Create a DawDreamer FaustProcessor.

    Calls ``engine.make_faust_processor(name)`` directly by default without
    mutating process-global file descriptor 2. Set
    ``VIBEWHL_SILENCE_FAUST_STDERR=1`` to opt in to lock-protected fd 2
    redirection for noisy legacy environments.
    """
    if os.environ.get(_SILENCE_FAUST_STDERR_ENV) != "1":
        return engine.make_faust_processor(name)

    with _STDERR_REDIRECT_LOCK:
        try:
            saved_fd = os.dup(2)
        except OSError:
            return engine.make_faust_processor(name)

        try:
            with open(os.devnull, "w", encoding="utf-8") as devnull:
                os.dup2(devnull.fileno(), 2)
                return engine.make_faust_processor(name)
        finally:
            try:
                os.dup2(saved_fd, 2)
            finally:
                os.close(saved_fd)
