"""Leaf catalog primitives (`Param`, `parse_faust_hsliders`) and lazy compatibility shims.

``Param`` is canonically defined in ``vibewhl.core.params`` and re-exported here.
Backend-aggregating catalog builders (``instrument_catalog``, ``effect_catalog``,
``soundbank_catalog``) live in Layer 3 (``vibewhl.assembly.catalog``) and are
resolved lazily here for backward compatibility.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import re
import types
import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import is_dataclass
from enum import Enum
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints

from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.core.params import Param, infer_param_metadata

_LITERAL_RE = re.compile(r"Literal\[(.+)\]")
_POLY_VOICE_PARAMS = frozenset({"freq", "gain", "gate"})
_INTERNAL_FAUST_PARAMS = frozenset({"poly_headroom"})

_FAUST_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_FAUST_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_FAUST_META_RE = re.compile(r"\[[^\]]*\]")
_FAUST_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_FAUST_HSLIDER_RE = re.compile(
    rf"\bhslider\(\s*\"([^\"]+)\"\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*\)"
)

__all__ = [
    "_INTERNAL_FAUST_PARAMS",
    "_POLY_VOICE_PARAMS",
    "Param",
    "_derive_capabilities",
    "param_meta",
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
    excluded = set(exclude) | _INTERNAL_FAUST_PARAMS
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


def _format_type(tp: Any) -> str:
    if tp is type(None):
        return "None"
    origin = get_origin(tp)
    if origin is Annotated:
        return _format_type(get_args(tp)[0])
    if origin in (Union, types.UnionType):
        return " | ".join(_format_type(arg) for arg in get_args(tp))
    if origin is Literal:
        return f"Literal[{', '.join(repr(arg) for arg in get_args(tp))}]"
    if isinstance(tp, type):
        return tp.__name__
    text = str(tp)
    return text.replace("typing.", "")


def _extract_literal_choices(tp: Any) -> list[Any] | None:
    origin = get_origin(tp)
    if origin is Annotated:
        return _extract_literal_choices(get_args(tp)[0])
    if origin is Literal:
        return list(get_args(tp))
    if isinstance(tp, type) and issubclass(tp, Enum):
        return [member.value for member in tp]
    if origin in (Union, types.UnionType):
        found: list[Any] = []
        for arg in get_args(tp):
            sub = _extract_literal_choices(arg)
            if sub:
                found.extend(sub)
        return found or None
    return None


_SIG_CACHE: dict[Any, inspect.Signature | None] = {}
_HINTS_CACHE: dict[Any, dict[str, Any]] = {}


def _cached_signature(fn: Any) -> inspect.Signature | None:
    try:
        if fn in _SIG_CACHE:
            return _SIG_CACHE[fn]
    except TypeError:
        try:
            return inspect.signature(fn)
        except (TypeError, ValueError):
            return None
    try:
        sig: inspect.Signature | None = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None
    _SIG_CACHE[fn] = sig
    return sig


def _resolve_hints(fn: Any, sig: inspect.Signature) -> dict[str, Any]:
    try:
        if fn in _HINTS_CACHE:
            return _HINTS_CACHE[fn]
    except TypeError:
        cacheable = False
    else:
        cacheable = True
    unwrapped = inspect.unwrap(fn)
    if inspect.isclass(unwrapped) and not is_dataclass(unwrapped):
        unwrapped = inspect.unwrap(unwrapped.__init__)
    target = unwrapped
    with contextlib.suppress(NameError, TypeError, AttributeError, ValueError):
        resolved = get_type_hints(target, include_extras=True)
        if cacheable:
            _HINTS_CACHE[fn] = resolved
        return resolved
    # Fallback: resolve individual parameter annotations so one unresolvable
    # TYPE_CHECKING forward ref does not drop Param metadata on sibling params.
    hints: dict[str, Any] = {}
    globs: dict[str, Any] = {}
    if inspect.isclass(unwrapped):
        mod = inspect.getmodule(unwrapped)
        if mod is not None:
            globs = dict(vars(mod))
        raw_anns = getattr(unwrapped, "__annotations__", {}) or {}
    else:
        globs = dict(getattr(unwrapped, "__globals__", {}) or {})
        raw_anns = {
            name: p.annotation
            for name, p in sig.parameters.items()
            if p.annotation is not inspect.Parameter.empty
        }
    localns: dict[str, Any] = {
        "Annotated": Annotated,
        "Literal": Literal,
        "Param": Param,
        "Any": Any,
    }
    for name, raw in raw_anns.items():
        if not isinstance(raw, str):
            hints[name] = raw
            continue
        with contextlib.suppress(
            NameError, TypeError, AttributeError, SyntaxError, ValueError
        ):
            hints[name] = eval(raw, globs, localns)
    if cacheable:
        _HINTS_CACHE[fn] = hints
    return hints


def param_meta(
    fn: Any,
    *,
    specs: Mapping[str, Any] | None = None,
    extra_ranges: Mapping[str, tuple[float | None, float | None]] | None = None,
    extra_choices: Mapping[str, Sequence[Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract structured parameter metadata from signatures, ``Param`` annotations, and ``ParameterSpec`` maps."""
    out: list[dict[str, Any]] = []
    sig = _cached_signature(fn)
    if sig is None:
        return out
    hints = _resolve_hints(fn, sig)
    spec_map = dict(specs or {})
    range_map = dict(extra_ranges or {})
    choice_map = dict(extra_choices or {})
    for name, param in sig.parameters.items():
        if name in ("self", "cls") or name.startswith("_"):
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        hint = hints.get(name)
        param_spec: Param | None = None
        if hint is not None and get_origin(hint) is Annotated:
            args = get_args(hint)
            base_type = args[0]
            for meta in args[1:]:
                if isinstance(meta, Param):
                    param_spec = meta
                    break
            ann = _format_type(base_type)
            choices = _extract_literal_choices(base_type)
        elif hint is not None:
            ann = _format_type(hint)
            choices = _extract_literal_choices(hint)
        else:
            ann = (
                ""
                if param.annotation is inspect.Parameter.empty
                else str(param.annotation)
            )
            choices = None
            m = _LITERAL_RE.search(ann)
            if m:
                choices = [c.strip().strip("'\"") for c in m.group(1).split(",")]
        if param_spec is not None and param_spec.choices is not None:
            choices = list(param_spec.choices)
        required = param.default is inspect.Parameter.empty
        default: Any = None if required else param.default
        if (
            type(default).__name__ in ("_UnsetType", "_HAS_DEFAULT_FACTORY_CLASS")
            or type(default) is object
        ):
            default = None
        elif isinstance(default, Enum):
            default = default.value
        elif callable(default) and not isinstance(
            default, (str, int, float, bool, type(None))
        ):
            default = f"<{getattr(default, '__name__', type(default).__name__)}>"
        elif isinstance(default, tuple):
            default = list(default)

        param_range: list[float | None] | None = (
            param_spec.range if param_spec is not None else None
        )
        unit: str | None = param_spec.unit if param_spec is not None else None
        step: float | None = param_spec.step if param_spec is not None else None
        description: str | None = (
            param_spec.description if param_spec is not None else None
        )
        scale: str | None = param_spec.scale if param_spec is not None else None
        value_type: str | None = (
            param_spec.value_type if param_spec is not None else None
        )
        deprecated: bool = (
            bool(param_spec.deprecated) if param_spec is not None else False
        )

        if name in spec_map:
            pspec = spec_map[name]
            spec_range = pspec.range if hasattr(pspec, "range") else pspec.get("range")
            spec_unit = pspec.unit if hasattr(pspec, "unit") else pspec.get("unit")
            spec_step = pspec.step if hasattr(pspec, "step") else pspec.get("step")
            spec_desc = (
                pspec.description
                if hasattr(pspec, "description")
                else pspec.get("description")
            )
            spec_scale = pspec.scale if hasattr(pspec, "scale") else pspec.get("scale")
            spec_vtype = (
                pspec.value_type
                if hasattr(pspec, "value_type")
                else pspec.get("value_type")
            )
            spec_choices = (
                pspec.choices if hasattr(pspec, "choices") else pspec.get("choices")
            )
            if param_range is None and spec_range is not None:
                param_range = list(spec_range)
            if unit is None and spec_unit is not None:
                unit = spec_unit
            if step is None and spec_step is not None:
                step = spec_step
            if description is None and spec_desc is not None:
                description = spec_desc
            if scale is None and spec_scale is not None:
                scale = spec_scale
            if value_type is None and spec_vtype is not None:
                value_type = spec_vtype
            if choices is None and spec_choices is not None:
                choices = list(spec_choices)

        if param_range is None and name in range_map:
            lo, hi = range_map[name]
            param_range = None if (lo is None and hi is None) else [lo, hi]
        if choices is None and name in choice_map:
            choices = list(choice_map[name])

        resolved_unit, resolved_scale, resolved_vtype, resolved_desc = (
            infer_param_metadata(
                name,
                annotation=ann or None,
                default=default,
                param_range=param_range,
                unit=unit,
                scale=scale,
                value_type=value_type,
                choices=choices,
                description=description,
            )
        )

        param_entry: dict[str, Any] = {
            "name": name,
            "annotation": ann or None,
            "default": default,
            "required": required,
            "range": param_range,
            "unit": resolved_unit,
            "scale": resolved_scale,
            "value_type": resolved_vtype,
            "step": step,
            "description": resolved_desc,
            "choices": choices,
        }
        if deprecated:
            param_entry["deprecated"] = True
        out.append(param_entry)
    return out


_param_meta = param_meta


def _derive_capabilities(render_fn: Any | None) -> dict[str, bool]:
    params: set[str] = set()
    if render_fn is not None:
        sig = _cached_signature(render_fn)
        if sig is not None:
            params = set(sig.parameters)
    return {
        "cc_events": "cc_events" in params,
        "pitch_bends": "pitch_bends" in params,
        "tuning": "tuning" in params,
        "param_automation": "param_automation" in params,
        "timeline": "timeline" in params,
    }


_QUERY_TOKEN_SPLIT_RE = re.compile(r"[\s\-_]+")


def tokenize_query(query: str) -> list[str]:
    """Split a catalog search query into lowercase tokens on whitespace, hyphens, and underscores."""
    return [tok for tok in _QUERY_TOKEN_SPLIT_RE.split(query.strip().lower()) if tok]


def matches_tokenized_query(haystack: str, query: str) -> bool:
    """Return True if every token in ``query`` appears in ``haystack`` (AND semantics)."""
    tokens = tokenize_query(query)
    if not tokens:
        return True
    hay_norm = _QUERY_TOKEN_SPLIT_RE.sub(" ", haystack.lower())
    hay_raw = haystack.lower()
    return all(tok in hay_norm or tok in hay_raw for tok in tokens)


_COMPAT_ASSEMBLY_EXPORTS: frozenset[str] = frozenset(
    {
        "CATALOG_EFFECT_KINDS",
        "effect_catalog",
        "export_catalog",
        "instrument_catalog",
        "midi_fx_catalog",
        "soundbank_catalog",
    }
)


def __getattr__(name: str) -> Any:
    if name in _COMPAT_ASSEMBLY_EXPORTS:
        warnings.warn(
            f"Importing {name!r} from 'vibewhl.core.catalog' is deprecated and will be removed in v0.4.0; "
            "import it from 'vibewhl.assembly.catalog' instead.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
        mod = importlib.import_module("vibewhl.assembly.catalog")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
