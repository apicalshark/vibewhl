"""Leaf catalog primitives (`Param`, `parse_faust_hsliders`) and lazy compatibility shims.

``Param`` is canonically defined in ``vibewhl.core.params`` and re-exported here.
Backend-aggregating catalog builders (``instrument_catalog``, ``effect_catalog``,
``soundbank_catalog``) live in Layer 3 (``vibewhl.assembly.catalog``) and are
resolved lazily here for backward compatibility.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Collection
from typing import Any

from vibewhl.core.params import Param

_FAUST_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_FAUST_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_FAUST_META_RE = re.compile(r"\[[^\]]*\]")
_FAUST_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_FAUST_HSLIDER_RE = re.compile(
    rf"\bhslider\(\s*\"([^\"]+)\"\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*\)"
)

__all__ = [
    "Param",
    "parse_faust_hsliders",
]


def parse_faust_hsliders(
    dsp_code: str,
    *,
    exclude: Collection[str] = (),
) -> dict[str, dict[str, float]]:
    """Statically parse Faust ``hslider`` declarations without compiling via DawDreamer."""
    cleaned = _FAUST_BLOCK_COMMENT_RE.sub("", dsp_code)
    cleaned = _FAUST_LINE_COMMENT_RE.sub("", cleaned)
    excluded = set(exclude)
    out: dict[str, dict[str, float]] = {}
    for m in _FAUST_HSLIDER_RE.finditer(cleaned):
        raw_label = m.group(1)
        short_name = _FAUST_META_RE.sub("", raw_label).strip().rsplit("/", 1)[-1]
        if not short_name or short_name in excluded:
            continue
        out[short_name] = {
            "default": float(m.group(2)),
            "min": float(m.group(3)),
            "max": float(m.group(4)),
            "step": float(m.group(5)),
        }
    return out


_COMPAT_ASSEMBLY_EXPORTS: frozenset[str] = frozenset(
    {
        "effect_catalog",
        "instrument_catalog",
        "soundbank_catalog",
    }
)


def __getattr__(name: str) -> Any:
    if name in _COMPAT_ASSEMBLY_EXPORTS:
        mod = importlib.import_module("vibewhl.assembly.catalog")
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
