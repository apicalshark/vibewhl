"""Downward compatibility re-export of suggestion helpers from ``vibewhl.theory._suggestions``."""

from __future__ import annotations

from vibewhl.theory._suggestions import close_matches, format_unknown_name_error

__all__ = [
    "close_matches",
    "format_unknown_name_error",
]
