"""Leaf registry metadata helpers (`param_meta`) and lazy compatibility shims.

``InstrumentRegistry`` and ``get_instrument_registry`` live in Layer 3
(``vibewhl.assembly.registry``) and are resolved lazily here for backward
compatibility.
"""

from __future__ import annotations

import importlib
import inspect
import re
import warnings
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.core.params import ParameterSpec

_LITERAL_RE = re.compile(r"Literal\[(.+)\]")

__all__ = [
    "param_meta",
]


def _extract_param_meta_base(fn: Any) -> tuple[dict[str, Any], ...]:
    items: list[dict[str, Any]] = []
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return ()
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        ann = (
            "" if param.annotation is inspect.Parameter.empty else str(param.annotation)
        )
        choices: tuple[str, ...] | None = None
        m = _LITERAL_RE.search(ann)
        if m:
            choices = tuple(c.strip().strip("'\"") for c in m.group(1).split(","))
        required = param.default is inspect.Parameter.empty
        default: Any = None if required else param.default
        if callable(default) and not isinstance(
            default, (str, int, float, bool, type(None))
        ):
            default = f"<{getattr(default, '__name__', type(default).__name__)}>"
        items.append(
            {
                "name": name,
                "annotation": ann or None,
                "default": default,
                "required": required,
                "choices": choices,
            }
        )
    return tuple(items)


@lru_cache(maxsize=512)
def _param_meta_base_cached(fn: Any) -> tuple[dict[str, Any], ...]:
    return _extract_param_meta_base(fn)


def param_meta(
    fn: Any,
    *,
    specs: Mapping[str, ParameterSpec] | None = None,
    extra_ranges: Mapping[str, tuple[float | None, float | None]] | None = None,
) -> list[dict[str, Any]]:
    """Deprecated compatibility shim delegating to :func:`vibewhl.core.catalog.param_meta`."""
    warnings.warn(
        "Importing or calling 'vibewhl.core.registry.param_meta' is deprecated and will be "
        "removed in v0.4.0; use 'vibewhl.core.catalog.param_meta' instead.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    from vibewhl.core.catalog import param_meta as _canonical_param_meta

    return _canonical_param_meta(fn, specs=specs, extra_ranges=extra_ranges)


_COMPAT_ASSEMBLY_EXPORTS: frozenset[str] = frozenset(
    {
        "InstrumentRegistry",
        "get_instrument_registry",
    }
)


def __getattr__(name: str) -> Any:
    if name in _COMPAT_ASSEMBLY_EXPORTS:
        warnings.warn(
            f"Importing {name!r} from 'vibewhl.core.registry' is deprecated and will be removed in v0.4.0; "
            "import it from 'vibewhl.assembly.registry' instead.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
        mod = importlib.import_module("vibewhl.assembly.registry")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
