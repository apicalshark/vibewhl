"""Validation, inspection, and sidecar serialization helpers for Session render matrix."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vibewhl.assembly._session_models import MixVariant
from vibewhl.core.delivery import DELIVERY_PRESETS, DeliveryPreset
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.presets import Preset
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import MasterLook
from vibewhl.fx.presets import build_fx_chain_from_preset, preset_from_fx_chain


def _validate_safe_matrix_name(
    raw_name: Any,
    *,
    kind: str,
    parameter: str,
    allow_wildcard: bool = False,
) -> str:
    """Validate a variant or region name against path traversal and empty values."""
    name = str(raw_name).strip()
    if not name:
        raise ParameterValidationError(
            f"{kind} name must be a non-empty string.",
            parameter=parameter,
        )
    if allow_wildcard and name == "*":
        return name
    if (
        name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or ".." in name
        or Path(name).is_absolute()
        or (len(name) >= 2 and name[1] == ":" and name[0].isalpha())
    ):
        raise ParameterValidationError(
            f"Unsafe {kind} name {name!r}: must not contain path separators, '..', or absolute paths.",
            parameter=parameter,
            value=name,
        )
    return name


def _serialize_fx_chain_field(chain: Any, *, label: str) -> dict[str, Any] | None:
    if chain is None or not hasattr(chain, "stages") or len(chain.stages) == 0:
        return None
    try:
        return preset_from_fx_chain(chain, name=label).model_dump(mode="json")
    except (ValueError, TypeError, KeyError, RuntimeError):
        return None


def _deserialize_fx_chain_field(raw: Any) -> FXChain | None:
    if raw is None or not isinstance(raw, Mapping):
        return None
    return build_fx_chain_from_preset(Preset.model_validate(dict(raw)))


def _serialize_delivery_preset_field(preset: Any) -> dict[str, Any] | str | None:
    if preset is None or isinstance(preset, str):
        return preset
    if isinstance(preset, DeliveryPreset):
        if preset.name in DELIVERY_PRESETS and DELIVERY_PRESETS[preset.name] == preset:
            return str(preset.name)
        return dataclasses.asdict(preset)
    return str(preset)


def _deserialize_delivery_preset_field(raw: Any) -> Any:
    if raw is None or isinstance(raw, str):
        return raw
    if isinstance(raw, Mapping):
        fields = {
            f.name: raw[f.name]
            for f in dataclasses.fields(DeliveryPreset)
            if f.name in raw
        }
        return DeliveryPreset(**fields)
    return raw


def _serialize_master_look_field(
    value: Any,
    *,
    label: str,
) -> Any:
    """Serialize ``MixVariant.master_look`` (str, MasterLook, or FXChain) to JSON-safe data."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, MasterLook):
        return {"__type__": "MasterLook", **dataclasses.asdict(value)}
    if isinstance(value, FXChain):
        preset_data = _serialize_fx_chain_field(value, label=label)
        return {"__type__": "FXChain", "preset": preset_data}
    return str(value)


def _deserialize_master_look_field(raw: Any) -> Any:
    """Restore ``MixVariant.master_look`` from JSON-safe sidecar data."""
    if raw is None or isinstance(raw, str):
        return raw
    if isinstance(raw, Mapping):
        kind = raw.get("__type__")
        if kind == "MasterLook":
            fields = {
                f.name: raw[f.name]
                for f in dataclasses.fields(MasterLook)
                if f.name in raw
            }
            return MasterLook(**fields)
        if kind == "FXChain":
            preset_raw = raw.get("preset")
            if preset_raw is None:
                return FXChain()
            return _deserialize_fx_chain_field(preset_raw)
    return raw


def _serialize_mix_variant_fields(name: str, mv: MixVariant) -> dict[str, Any]:
    """Serialize all fields of a ``MixVariant`` (including non-string objects) to JSON-safe dicts."""
    return {
        "name": mv.name,
        "include_tracks": list(mv.include_tracks)
        if mv.include_tracks is not None
        else None,
        "exclude_tracks": list(mv.exclude_tracks)
        if mv.exclude_tracks is not None
        else None,
        "mute_buses": list(mv.mute_buses) if mv.mute_buses is not None else None,
        "master_look": _serialize_master_look_field(
            mv.master_look, label=f"mix_variant:{name}:master_look"
        ),
        "delivery_preset": _serialize_delivery_preset_field(mv.delivery_preset),
        "master_chain": (
            _serialize_fx_chain_field(
                mv.master_chain,
                label=f"mix_variant:{name}:master_chain",
            )
            if mv.master_chain is not None
            else None
        ),
        "post_master_fx": (
            _serialize_fx_chain_field(
                mv.post_master_fx,
                label=f"mix_variant:{name}:post_master_fx",
            )
            if mv.post_master_fx is not None
            else None
        ),
        "target_lufs": mv.target_lufs,
        "ceiling_dbtp": mv.ceiling_dbtp,
        "bypass_mastering": mv.bypass_mastering,
        "filename_template": mv.filename_template,
    }


def inspect_render_matrix_view(session: Any) -> dict[str, Any]:
    """Return compact inspection payload for ``Session.mix_variants`` and ``Session.render_matrix``."""
    variants = getattr(session, "mix_variants", {}) or {}
    matrix = getattr(session, "render_matrix", {}) or {}
    return {
        "mix_variants": {
            name: _serialize_mix_variant_fields(name, mv)
            for name, mv in variants.items()
        },
        "render_matrix": {region: list(vlist) for region, vlist in matrix.items()},
        "render_matrix_cell_count": sum(len(vlist) for vlist in matrix.values()),
    }


def serialize_render_matrix_sidecar(session: Any) -> dict[str, Any]:
    """Serialize persisted ``mix_variants`` and ``render_matrix`` for DAWproject sidecar v5."""
    variants = getattr(session, "mix_variants", {}) or {}
    matrix = getattr(session, "render_matrix", {}) or {}
    out: dict[str, Any] = {}
    if variants:
        out["mix_variants"] = {
            name: _serialize_mix_variant_fields(name, mv)
            for name, mv in variants.items()
        }
    if matrix:
        out["render_matrix"] = {
            str(r): [str(v) for v in vs] for r, vs in matrix.items()
        }
    return out


def deserialize_render_matrix_sidecar(payload: Mapping[str, Any], session: Any) -> None:
    """Restore persisted ``mix_variants`` and ``render_matrix`` from DAWproject sidecar v5."""
    raw_variants = payload.get("mix_variants")
    if isinstance(raw_variants, Mapping):
        for key, item in raw_variants.items():
            if not isinstance(item, Mapping):
                continue
            raw_inc = item.get("include_tracks")
            raw_exc = item.get("exclude_tracks")
            raw_mb = item.get("mute_buses")
            dp_val = _deserialize_delivery_preset_field(item.get("delivery_preset"))
            mc_val = _deserialize_fx_chain_field(item.get("master_chain"))
            pm_val = _deserialize_fx_chain_field(item.get("post_master_fx"))
            mv = MixVariant(
                name=str(item.get("name", key)),
                include_tracks=tuple(str(x) for x in raw_inc)
                if raw_inc is not None
                else None,
                exclude_tracks=tuple(str(x) for x in raw_exc)
                if raw_exc is not None
                else None,
                mute_buses=tuple(str(x) for x in raw_mb)
                if raw_mb is not None
                else None,
                master_look=_deserialize_master_look_field(item.get("master_look")),
                delivery_preset=dp_val,
                master_chain=mc_val,
                post_master_fx=pm_val,
                target_lufs=item.get("target_lufs"),
                ceiling_dbtp=item.get("ceiling_dbtp"),
                bypass_mastering=item.get("bypass_mastering"),
                filename_template=item.get("filename_template"),
            )
            session.mix_variants[mv.name] = mv
    raw_matrix = payload.get("render_matrix")
    if isinstance(raw_matrix, Mapping):
        session.render_matrix = {
            str(region): [str(v) for v in vlist]
            for region, vlist in raw_matrix.items()
            if isinstance(vlist, Sequence) and not isinstance(vlist, (str, bytes))
        }
