"""Persisted named MixVariants and region x variant render matrix helpers for Session."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.assembly._render_plan import (
    _UNSET_MIX_SUBTYPE,
    resolve_mix_subtype_alias,
    resolve_render_plan,
)
from vibewhl.assembly._session_models import (
    _DEFAULT_MASTER_BUS,
    MixVariant,
    RenderBundle,
)
from vibewhl.assembly._session_render_export import _stage_and_publish_render_outputs
from vibewhl.assembly._session_sections import _slice_audio_buffer, _slice_curve
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.delivery import DELIVERY_PRESETS, DeliveryPreset
from vibewhl.core.dsp import MAX_AUTO_TAIL_SEC
from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.core.export import ExportConfig, ExportMetadata
from vibewhl.core.presets import Preset
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import MasterLook, MasterPipeline, master_bus
from vibewhl.fx.presets import build_fx_chain_from_preset, preset_from_fx_chain

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session

FULL_TIMELINE_REGION = "full"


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


def add_session_mix_variant(session: Session, variant: MixVariant) -> MixVariant:
    """Persist a named :class:`MixVariant` on ``session.mix_variants``."""
    if not isinstance(variant, MixVariant):
        raise ParameterValidationError(
            f"variant must be a MixVariant, got {type(variant).__name__}",
            parameter="variant",
        )
    name = _validate_safe_matrix_name(variant.name, kind="MixVariant", parameter="name")
    session.mix_variants[name] = variant
    return variant


def remove_session_mix_variant(session: Session, name: str) -> MixVariant:
    """Remove a persisted :class:`MixVariant` and scrub it from ``session.render_matrix``."""
    key = str(name).strip()
    if key not in session.mix_variants:
        raise LookupValidationError(
            f"Unknown mix variant {name!r}. Registered: {sorted(session.mix_variants)}",
            key=name,
            valid_values=sorted(session.mix_variants),
        )
    removed = session.mix_variants.pop(key)
    for region in list(session.render_matrix):
        remaining = [v for v in session.render_matrix[region] if v != key]
        if remaining:
            session.render_matrix[region] = remaining
        else:
            session.render_matrix.pop(region, None)
    return removed


def set_session_render_matrix(
    session: Session,
    selections: Mapping[str, Sequence[str]] | Sequence[tuple[str, str]],
    *,
    replace: bool = True,
) -> dict[str, list[str]]:
    """Persist region x variant render matrix selections on ``session.render_matrix``."""
    normalized: dict[str, list[str]] = (
        {} if replace else {k: list(v) for k, v in session.render_matrix.items()}
    )
    if isinstance(selections, Mapping):
        for raw_region, raw_variants in selections.items():
            region = _validate_safe_matrix_name(
                raw_region,
                kind="Render matrix region",
                parameter="selections",
                allow_wildcard=True,
            )
            if isinstance(raw_variants, (str, bytes)):
                v_list = [
                    _validate_safe_matrix_name(
                        raw_variants,
                        kind="Render matrix variant",
                        parameter="selections",
                    )
                ]
            else:
                v_list = [
                    _validate_safe_matrix_name(
                        v, kind="Render matrix variant", parameter="selections"
                    )
                    for v in raw_variants
                    if str(v).strip()
                ]
            existing = normalized.get(region, [])
            for v_name in v_list:
                if v_name not in existing:
                    existing.append(v_name)
            if existing:
                normalized[region] = existing
    elif isinstance(selections, Sequence) and not isinstance(selections, (str, bytes)):
        for pair in selections:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ParameterValidationError(
                    "Each render matrix pair must be a (region, variant) 2-tuple.",
                    parameter="selections",
                )
            region = _validate_safe_matrix_name(
                pair[0],
                kind="Render matrix region",
                parameter="selections",
                allow_wildcard=True,
            )
            v_name = _validate_safe_matrix_name(
                pair[1], kind="Render matrix variant", parameter="selections"
            )
            existing = normalized.setdefault(region, [])
            if v_name not in existing:
                existing.append(v_name)
    else:
        raise ParameterValidationError(
            "selections must be a mapping {region: [variants]} or sequence of (region, variant) pairs.",
            parameter="selections",
        )
    session.render_matrix = normalized
    return {k: list(v) for k, v in session.render_matrix.items()}


def validate_session_render_matrix(session: Any, report: Any) -> None:
    """Validate persisted ``mix_variants`` and ``render_matrix`` on ``Session``."""
    variants = getattr(session, "mix_variants", {}) or {}
    matrix = getattr(session, "render_matrix", {}) or {}

    for v_name, mv in variants.items():
        if not isinstance(mv, MixVariant):
            report.add_error(
                code="invalid_mix_variant",
                location=f"mix_variants[{v_name!r}]",
                message=f"Expected MixVariant, got {type(mv).__name__}.",
            )
            continue
        inc = list(mv.include_tracks or ())
        exc = list(mv.exclude_tracks or ())
        for t_name in inc + exc:
            if t_name not in session.tracks:
                report.add_warning(
                    code="mix_variant_unknown_track",
                    location=f"mix_variants[{v_name!r}]",
                    message=f"MixVariant '{v_name}' references unknown track '{t_name}'.",
                )
        for b_name in list(mv.mute_buses or ()):
            if b_name not in session.buses:
                report.add_warning(
                    code="mix_variant_unknown_bus",
                    location=f"mix_variants[{v_name!r}]",
                    message=f"MixVariant '{v_name}' references unknown bus '{b_name}'.",
                )

    raw_sections = getattr(session, "sections", None)
    if not raw_sections:
        playlist = getattr(session, "playlist", None)
        raw_sections = (
            getattr(playlist, "sections", None) if playlist is not None else None
        )
    section_names = {str(getattr(sec, "name", "")) for sec in (raw_sections or ())}
    valid_regions = section_names | {FULL_TIMELINE_REGION, "*"}

    for region, v_names in matrix.items():
        if region not in valid_regions:
            report.add_error(
                code="render_matrix_unknown_region",
                location=f"render_matrix[{region!r}]",
                message=(
                    f"Render matrix region '{region}' is not 'full'/'*' or a defined Session section "
                    f"(known sections: {sorted(section_names)})."
                ),
                hint="Define the section via session.add_section(...) or use 'full'.",
            )
        for v_name in v_names:
            if v_name not in variants:
                report.add_error(
                    code="render_matrix_unknown_variant",
                    location=f"render_matrix[{region!r}]",
                    message=(
                        f"Render matrix cell ({region!r}, {v_name!r}) references unregistered "
                        f"MixVariant '{v_name}'."
                    ),
                    hint=f"Register it via session.add_mix_variant(MixVariant(name={v_name!r}, ...)).",
                )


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


def resolve_render_matrix_cells(
    session: Session,
    *,
    regions: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Resolve and validate ``(region, variant)`` cells and section map without side effects."""
    cells: list[tuple[str, str]] = []
    if session.render_matrix:
        region_filter = set(regions) if regions is not None else None
        variant_filter = set(variants) if variants is not None else None
        for region, v_names in session.render_matrix.items():
            if region_filter is not None and region not in region_filter:
                continue
            for v_name in v_names:
                if variant_filter is not None and v_name not in variant_filter:
                    continue
                cells.append((region, v_name))
    else:
        reg_list = list(regions) if regions else [FULL_TIMELINE_REGION]
        var_list = list(variants) if variants else list(session.mix_variants.keys())
        for region in reg_list:
            for v_name in var_list:
                cells.append((region, v_name))

    if not cells:
        raise ParameterValidationError(
            "No region x variant cells selected to render. Configure session.render_matrix "
            "or pass explicit regions/variants.",
            parameter="render_matrix",
        )

    raw_sections = getattr(session, "sections", None)
    if not raw_sections:
        playlist = getattr(session, "playlist", None)
        raw_sections = (
            getattr(playlist, "sections", None) if playlist is not None else None
        )
    section_map = {str(sec.name): sec for sec in (raw_sections or ())}

    validated_cells: list[tuple[str, str]] = []
    for raw_region, raw_v_name in cells:
        region = _validate_safe_matrix_name(
            raw_region,
            kind="Render matrix region",
            parameter="regions",
            allow_wildcard=True,
        )
        v_name = _validate_safe_matrix_name(
            raw_v_name,
            kind="Render matrix variant",
            parameter="variants",
        )
        if v_name not in session.mix_variants:
            raise LookupValidationError(
                f"Unknown MixVariant {v_name!r} in render matrix.",
                key=v_name,
                valid_values=sorted(session.mix_variants),
            )
        if region not in (FULL_TIMELINE_REGION, "*") and region not in section_map:
            raise LookupValidationError(
                f"Unknown section/region {region!r} in render matrix.",
                key=region,
                valid_values=sorted(section_map),
            )
        validated_cells.append((region, v_name))

    return validated_cells, section_map


def _safe_cell_dir(base_dir: Path, region: str, v_name: str) -> Path:
    """Build and verify a contained ``base_dir / f'{region}__{v_name}'`` path."""
    dir_region = FULL_TIMELINE_REGION if region == "*" else region
    base_resolved = base_dir.resolve()
    cell_dir = (base_dir / f"{dir_region}__{v_name}").resolve()
    if not cell_dir.is_relative_to(base_resolved) or cell_dir == base_resolved:
        raise ParameterValidationError(
            f"Render matrix output directory {cell_dir!r} escapes base_dir {base_resolved!r}.",
            parameter="render_matrix",
        )
    return base_dir / f"{dir_region}__{v_name}"


def render_session_matrix(
    session: Session,
    out_dir: str | Path,
    *,
    regions: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
    **render_kwargs: Any,
) -> dict[str, RenderBundle]:
    """Execute persisted region x variant render matrix cells and return bundles keyed by ``region:variant``.

    Renders each unique variant's mix graph once (sharing ``MixGraphCacheState`` across
    variants without cloning the session), then masters full-timeline or sliced section
    buffers for every requested region cell.
    """
    from vibewhl.assembly._session_render import (
        _estimate_chain_tail_sec,
        _fold_tail_wrap,
        _trim_tail_silence,
    )

    base_dir = Path(out_dir)
    cells, section_map = resolve_render_matrix_cells(
        session, regions=regions, variants=variants
    )

    # Validate output directory containment for every cell before creating directories or rendering
    for region, v_name in cells:
        _safe_cell_dir(base_dir, region, v_name)

    dry_run = bool(render_kwargs.get("dry_run", False))
    kw = dict(render_kwargs)
    kw.pop("variants", None)
    kw.pop("sections", None)
    kw.pop("start_beat", None)
    kw.pop("end_beat", None)
    kw.pop("dry_run", None)

    mix_subtype = resolve_mix_subtype_alias(
        kw.get("mix_subtype", _UNSET_MIX_SUBTYPE), kw.get("wav_subtype")
    )
    stem_subtype = str(kw.get("stem_subtype", "PCM_24"))
    dither = kw.get("dither", "auto")
    dither_seed = kw.get("dither_seed", 0)
    clip_guard = kw.get("clip_guard", "warn")
    target_lufs = kw.get("target_lufs")
    ceiling_dbtp = kw.get("ceiling_dbtp")
    delivery_preset = kw.get("delivery_preset")
    master_look = kw.get("master_look")
    master_chain = kw.get("master_chain")
    bypass_mastering = bool(kw.get("bypass_mastering", False))
    post_master_fx = kw.get("post_master_fx")
    effective_post = (
        post_master_fx if post_master_fx is not None else session.post_master_fx
    )
    save_bus_stems = kw.get("save_bus_stems", False)
    write_report = bool(kw.get("write_report", False))
    write_stem_diagnostics = bool(kw.get("write_stem_diagnostics", False))
    report_curve_mode = kw.get("report_curve_mode", "full")
    export_m4a = bool(kw.get("export_m4a", False))
    m4a_bitrate = str(kw.get("m4a_bitrate", "320k"))
    m4a_codec = str(kw.get("m4a_codec", "aac"))
    m4a_max_peak_dbfs = kw.get("m4a_max_peak_dbfs")
    exports = kw.get("exports")
    metadata = kw.get("metadata")
    include_metadata = bool(kw.get("include_metadata", True))
    preserve_tail = bool(kw.get("preserve_tail", False))
    tail_mode = kw.get("tail_mode")
    tail_sec = kw.get("tail_sec")
    limiter_backend = kw.get("limiter_backend", "brickwall")
    maximizer_character = kw.get("maximizer_character", "transparent")
    stem_template = kw.get("stem_template")
    bus_stem_template = kw.get("bus_stem_template")
    export_date = kw.get("export_date")

    validated_fps: Any = {}
    prev_validated_fps: Any = getattr(
        session, "_last_validated_freeze_fingerprints", None
    )
    session._last_validated_freeze_fingerprints = validated_fps
    try:
        validation = session.validate(
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            delivery_preset=delivery_preset,
            master_look=master_look,
            master_chain=master_chain,
            post_master_fx=effective_post,
            save_bus_stems=save_bus_stems,
            report_curve_mode=report_curve_mode,
            export_m4a=export_m4a,
            m4a_bitrate=m4a_bitrate,
            m4a_codec=m4a_codec,
            m4a_max_peak_dbfs=m4a_max_peak_dbfs,
            mix_subtype=mix_subtype,
            stem_subtype=stem_subtype,
            dither=dither,
            clip_guard=clip_guard,
            exports=exports,
            metadata=metadata,
            include_metadata=include_metadata,
            preserve_tail=preserve_tail,
            tail_mode=tail_mode,
            tail_sec=tail_sec,
        )
    finally:
        session._last_validated_freeze_fingerprints = prev_validated_fps

    if dry_run:
        return {}

    validation.raise_for_errors()
    base_dir.mkdir(parents=True, exist_ok=True)

    # Group requested cells by unique variant so each variant's mix graph is rendered once
    variant_regions: dict[str, list[str]] = {}
    for region, v_name in cells:
        variant_regions.setdefault(v_name, []).append(region)

    tl = session.timeline
    session._ensure_frozen_tracks_fresh()
    total = session.total_samples
    base_track_mutes = {k: t.mute for k, t in session.tracks.items()}
    base_bus_mutes = {k: b.mute for k, b in session.buses.items()}
    custom_master_bus = master_bus if master_bus is not _DEFAULT_MASTER_BUS else None

    use_multi_export = exports is not None or metadata is not None
    shared_graph_cache: dict[str, Any] = {}
    bundles: dict[str, RenderBundle] = {}

    for v_name, reg_list in variant_regions.items():
        mv = session.mix_variants[v_name]
        var_track_mutes = dict(base_track_mutes)
        var_bus_mutes = dict(base_bus_mutes)
        if mv.include_tracks is not None:
            inc = set(mv.include_tracks)
            for k in var_track_mutes:
                if k not in inc:
                    var_track_mutes[k] = True
        if mv.exclude_tracks is not None:
            for k in mv.exclude_tracks:
                if k in var_track_mutes:
                    var_track_mutes[k] = True
        if mv.mute_buses is not None:
            for b in mv.mute_buses:
                if b in var_bus_mutes:
                    var_bus_mutes[b] = True

        var_look = mv.master_look if mv.master_look is not None else master_look
        var_chain = mv.master_chain if mv.master_chain is not None else master_chain
        if mv.master_chain is not None and mv.master_look is None:
            var_look = None
        elif mv.master_look is not None and mv.master_chain is None:
            var_chain = None

        var_post_arg = (
            mv.post_master_fx if mv.post_master_fx is not None else effective_post
        )
        var_plan = resolve_render_plan(
            session,
            target_lufs=(mv.target_lufs if mv.target_lufs is not None else target_lufs),
            ceiling_dbtp=(
                mv.ceiling_dbtp if mv.ceiling_dbtp is not None else ceiling_dbtp
            ),
            delivery_preset=(
                mv.delivery_preset
                if mv.delivery_preset is not None
                else delivery_preset
            ),
            master_look=var_look,
            master_chain=var_chain,
            bypass_mastering=(
                mv.bypass_mastering
                if mv.bypass_mastering is not None
                else bypass_mastering
            ),
            post_master_fx=var_post_arg,
            save_bus_stems=save_bus_stems,
            mix_subtype=mix_subtype,
            stem_subtype=stem_subtype,
            dither=dither,
            clip_guard=clip_guard,
            preserve_tail=preserve_tail,
            tail_mode=tail_mode,
            tail_sec=tail_sec,
            variants=None,
        )
        var_effective_post = var_plan.effective_post_master_fx

        if var_plan.tail_mode == "cut":
            var_tail_sec = 0.0
        elif var_plan.tail_sec is not None:
            var_tail_sec = float(var_plan.tail_sec)
        elif var_plan.tail_mode in ("leave", "wrap") or var_plan.preserve_tail:
            v_track_tail = max(
                (_estimate_chain_tail_sec(t.fx) for t in session.tracks.values()),
                default=0.0,
            )
            v_bus_tail = max(
                (_estimate_chain_tail_sec(b.fx) for b in session.buses.values()),
                default=0.0,
            )
            v_master_tail = _estimate_chain_tail_sec(
                session.master_fx
            ) + _estimate_chain_tail_sec(var_effective_post)
            var_tail_sec = min(
                MAX_AUTO_TAIL_SEC, max(v_track_tail, v_bus_tail) + v_master_tail
            )
        else:
            var_tail_sec = 0.0
        var_tail_samples = (
            math.ceil(var_tail_sec * SAMPLE_RATE) if var_tail_sec > 0.0 else 0
        )
        var_render_total = total + var_tail_samples

        var_mod_entries = session._collect_modulation_entries(
            tl, post_master_fx=var_effective_post
        )
        var_bus_order = session._bus_order(tl, entries=var_mod_entries)
        var_mute_overrides: dict[tuple[str, str], bool] = {
            **{("track", k): m for k, m in var_track_mutes.items()},
            **{("bus", k): m for k, m in var_bus_mutes.items()},
        }
        var_captured: dict[str, Any] = {}
        can_reuse = (
            bool(shared_graph_cache)
            and shared_graph_cache.get("total") == var_render_total
        )
        populate_cache = shared_graph_cache if not shared_graph_cache else None
        var_mix_raw, var_stems, var_buses = session._render_mix_graph(
            tl,
            var_render_total,
            bus_order=var_bus_order,
            mod_entries=var_mod_entries,
            post_master_fx=var_effective_post,
            out_curves=var_captured,
            validated_fingerprints=validated_fps or None,
            mute_overrides=var_mute_overrides,
            base_cache=(shared_graph_cache if can_reuse else None),
            out_cache=populate_cache,
        )
        var_param_curves: dict[tuple[Any, ...], np.ndarray] = var_captured.get(
            "param", {}
        )
        var_fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = (
            var_captured.get("fx", {})
        )

        mix_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []
        stem_export_plan: list[
            tuple[str, str, ExportConfig, ExportMetadata | None]
        ] = []
        bus_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []
        if use_multi_export:
            mix_export_plan, stem_export_plan, bus_export_plan = (
                session._resolve_export_plan(
                    exports=exports,
                    export_m4a=export_m4a,
                    m4a_bitrate=m4a_bitrate,
                    m4a_codec=m4a_codec,
                    m4a_max_peak_dbfs=m4a_max_peak_dbfs,
                    mix_subtype=var_plan.effective_mix_subtype,
                    stem_subtype=stem_subtype,
                    clip_guard=clip_guard,
                    dither=var_plan.norm_dither,
                    dither_seed=dither_seed,
                    metadata=metadata,
                    include_metadata=include_metadata,
                    export_date=export_date,
                )
            )

        var_pipeline = MasterPipeline(
            target_lufs=var_plan.target_lufs,
            ceiling_dbtp=var_plan.ceiling_dbtp,
            master_look=var_plan.resolved_look,
            master_chain=var_plan.effective_master_chain,
            master_width=session.master_width,
            master_gain_db=session.master_gain_db,
            post_master_fx=var_effective_post,
            bypass_mastering=var_plan.bypass_mastering,
            limiter_backend=limiter_backend,
            maximizer_character=maximizer_character,
        )

        for region in reg_list:
            cell_key = f"{region}:{v_name}"
            cell_dir = _safe_cell_dir(base_dir, region, v_name)
            cell_stems_dir = cell_dir / "stems"

            if region in (FULL_TIMELINE_REGION, "*"):
                cell_mix_raw = var_mix_raw
                cell_stems = dict(var_stems)
                cell_buses = dict(var_buses)
                cell_param_curves = var_param_curves
                cell_fx_curves = var_fx_curves
                if var_plan.tail_mode == "wrap" and var_tail_samples > 0:
                    cell_mix_raw = _fold_tail_wrap(cell_mix_raw, total)
                    cell_stems = {
                        k: _fold_tail_wrap(v, total) for k, v in cell_stems.items()
                    }
                    cell_buses = {
                        k: _fold_tail_wrap(v, total) for k, v in cell_buses.items()
                    }
                    cell_param_curves = {
                        k: arr[:total] for k, arr in cell_param_curves.items()
                    }
                    cell_fx_curves = {
                        k: {pk: arr[:total] for pk, arr in pmap.items()}
                        for k, pmap in cell_fx_curves.items()
                    }
                lufs_samples: int | None = (
                    total
                    if (var_tail_samples > 0 and var_plan.tail_mode != "wrap")
                    else None
                )
            else:
                sec = section_map[region]
                req_start = int(tl.beats_to_samples(float(sec.start_beat)))
                req_end = int(tl.beats_to_samples(float(sec.end_beat)))
                cell_mix_raw = _slice_audio_buffer(var_mix_raw, req_start, req_end)
                cell_stems = {
                    k: _slice_audio_buffer(v, req_start, req_end)
                    for k, v in var_stems.items()
                }
                cell_buses = {
                    k: _slice_audio_buffer(v, req_start, req_end)
                    for k, v in var_buses.items()
                }
                cell_param_curves = {
                    k: _slice_curve(arr, req_start, req_end)
                    for k, arr in var_param_curves.items()
                }
                cell_fx_curves = {
                    k: {
                        pk: _slice_curve(arr, req_start, req_end)
                        for pk, arr in pmap.items()
                    }
                    for k, pmap in var_fx_curves.items()
                }
                lufs_samples = None

            cell_mix_mastered, cell_true_peak = var_pipeline.process_with_true_peak(
                cell_mix_raw,
                width_curve=cell_param_curves.get(("master", "master", "width", None)),
                gain_db_curve=cell_param_curves.get(
                    ("master", "master", "gain_db", None)
                ),
                post_fx_curves=session._fx_curves_for(
                    cell_fx_curves, "post_master", "post_master"
                ),
                timeline=tl,
                master_bus_fn=custom_master_bus,
                warning_stacklevel=4,
                lufs_measure_samples=lufs_samples,
            )

            if (
                region in (FULL_TIMELINE_REGION, "*")
                and var_plan.tail_mode == "leave"
                and var_plan.tail_sec is None
                and var_tail_samples > 0
            ):
                trimmed_len = _trim_tail_silence(
                    cell_mix_mastered, total, threshold_db=-80.0
                )
                if trimmed_len < cell_mix_mastered.num_samples:
                    cell_mix_mastered = cell_mix_mastered.pad_or_trim(trimmed_len)
                    cell_stems = {
                        k: v.pad_or_trim(trimmed_len) for k, v in cell_stems.items()
                    }
                    cell_buses = {
                        k: v.pad_or_trim(trimmed_len) for k, v in cell_buses.items()
                    }

            cell_mix_override: str | None = None
            if getattr(mv, "filename_template", None):
                from vibewhl.core._wildcards import (
                    WildcardContext,
                    format_bitdepth,
                    resolve_wildcard_template,
                )

                cell_mix_override = resolve_wildcard_template(
                    str(mv.filename_template),
                    WildcardContext(
                        project=session.title or "mix",
                        variant=mv.name,
                        tempo=session.bpm,
                        date=export_date or "",
                        format="wav",
                        samplerate=cell_mix_mastered.sample_rate,
                        bitdepth=format_bitdepth(var_plan.effective_mix_subtype),
                    ),
                    root_dir=cell_dir,
                    default_ext=".wav",
                )

            cell_mix_export_plan = (
                [
                    (
                        cell_mix_override if idx == 0 else k,
                        cell_mix_override if idx == 0 else fn,
                        cfg,
                        meta,
                    )
                    for idx, (k, fn, cfg, meta) in enumerate(mix_export_plan)
                ]
                if (use_multi_export and cell_mix_override is not None)
                else mix_export_plan
            )

            published = _stage_and_publish_render_outputs(
                out_root=cell_dir,
                stems_dir=cell_stems_dir,
                export_date=export_date,
                mix_mastered=cell_mix_mastered,
                rendered_stems=cell_stems,
                rendered_buses=cell_buses,
                save_bus_stems=save_bus_stems,
                write_report=write_report,
                write_stem_diagnostics=write_stem_diagnostics,
                report_curve_mode=report_curve_mode,
                master_true_peak=cell_true_peak,
                export_m4a=export_m4a,
                m4a_bitrate=m4a_bitrate,
                m4a_codec=m4a_codec,
                m4a_max_peak_dbfs=m4a_max_peak_dbfs,
                effective_mix_subtype=var_plan.effective_mix_subtype,
                stem_subtype=stem_subtype,
                norm_dither=var_plan.norm_dither,
                dither_seed=dither_seed,
                clip_guard=clip_guard,
                use_multi_export=use_multi_export,
                mix_export_plan=cell_mix_export_plan,
                stem_export_plan=stem_export_plan,
                bus_export_plan=bus_export_plan,
                stem_template=stem_template,
                bus_stem_template=bus_stem_template,
                mix_filename_override=cell_mix_override,
                wildcard_project=session.title or "mix",
                wildcard_tempo=session.bpm,
                wildcard_variant=mv.name,
            )

            bundles[cell_key] = RenderBundle(
                mix=published.mix_mastered,
                stems=cell_stems,
                mix_path=published.mix_path,
                stems_dir=cell_stems_dir,
                bus_stems=cell_buses,
                bus_stems_dir=published.bus_stems_dir,
                report=published.report,
                report_path=published.report_path,
                mix_m4a_path=published.mix_m4a_path,
                report_diff=published.report_diff,
                report_diff_path=published.report_diff_path,
                exports=published.exports,
                stem_exports=published.stem_exports,
                stem_reports=published.stem_reports,
                masking_matrix=published.masking_matrix,
                stem_diagnostics_path=published.stem_diagnostics_path,
                variants={},
            )

    return {
        f"{region}:{v_name}": bundles[f"{region}:{v_name}"] for region, v_name in cells
    }


__all__ = [
    "FULL_TIMELINE_REGION",
    "add_session_mix_variant",
    "deserialize_render_matrix_sidecar",
    "inspect_render_matrix_view",
    "remove_session_mix_variant",
    "render_session_matrix",
    "resolve_render_matrix_cells",
    "serialize_render_matrix_sidecar",
    "set_session_render_matrix",
    "validate_session_render_matrix",
]
