"""Persisted named MixVariants and region x variant render matrix helpers for Session."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vibewhl.assembly._session_models import MixVariant, RenderBundle
from vibewhl.core.errors import LookupValidationError, ParameterValidationError

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session

FULL_TIMELINE_REGION = "full"


def add_session_mix_variant(session: Session, variant: MixVariant) -> MixVariant:
    """Persist a named :class:`MixVariant` on ``session.mix_variants``."""
    if not isinstance(variant, MixVariant):
        raise ParameterValidationError(
            f"variant must be a MixVariant, got {type(variant).__name__}",
            parameter="variant",
        )
    name = str(variant.name).strip()
    if not name:
        raise ParameterValidationError(
            "MixVariant.name must be a non-empty string.",
            parameter="name",
        )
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
            region = str(raw_region).strip()
            if not region:
                raise ParameterValidationError(
                    "Render matrix region name must be non-empty.",
                    parameter="selections",
                )
            if isinstance(raw_variants, (str, bytes)):
                v_list = [str(raw_variants).strip()]
            else:
                v_list = [str(v).strip() for v in raw_variants if str(v).strip()]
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
            region = str(pair[0]).strip()
            v_name = str(pair[1]).strip()
            if not region or not v_name:
                raise ParameterValidationError(
                    "Render matrix (region, variant) names must be non-empty.",
                    parameter="selections",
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
            name: {
                "name": mv.name,
                "include_tracks": list(mv.include_tracks)
                if mv.include_tracks is not None
                else None,
                "exclude_tracks": list(mv.exclude_tracks)
                if mv.exclude_tracks is not None
                else None,
                "mute_buses": list(mv.mute_buses)
                if mv.mute_buses is not None
                else None,
                "master_look": mv.master_look
                if isinstance(mv.master_look, str)
                else None,
                "delivery_preset": (
                    mv.delivery_preset if isinstance(mv.delivery_preset, str) else None
                ),
                "target_lufs": mv.target_lufs,
                "ceiling_dbtp": mv.ceiling_dbtp,
                "bypass_mastering": mv.bypass_mastering,
                "filename_template": mv.filename_template,
            }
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
            name: {
                "name": mv.name,
                "include_tracks": list(mv.include_tracks)
                if mv.include_tracks is not None
                else None,
                "exclude_tracks": list(mv.exclude_tracks)
                if mv.exclude_tracks is not None
                else None,
                "mute_buses": list(mv.mute_buses)
                if mv.mute_buses is not None
                else None,
                "master_look": mv.master_look
                if isinstance(mv.master_look, str)
                else None,
                "delivery_preset": (
                    mv.delivery_preset if isinstance(mv.delivery_preset, str) else None
                ),
                "target_lufs": mv.target_lufs,
                "ceiling_dbtp": mv.ceiling_dbtp,
                "bypass_mastering": mv.bypass_mastering,
                "filename_template": mv.filename_template,
            }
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
                master_look=item.get("master_look"),
                delivery_preset=item.get("delivery_preset"),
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


def render_session_matrix(
    session: Session,
    out_dir: str | Path,
    *,
    regions: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
    **render_kwargs: Any,
) -> dict[str, RenderBundle]:
    """Execute persisted region x variant render matrix cells and return bundles keyed by ``region:variant``."""
    base_dir = Path(out_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    # Determine cells to render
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
        # Fallback: Cartesian product of requested regions x requested/persisted variants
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
    bundles: dict[str, RenderBundle] = {}

    for region, v_name in cells:
        if v_name not in session.mix_variants:
            raise LookupValidationError(
                f"Unknown MixVariant {v_name!r} in render matrix.",
                key=v_name,
                valid_values=sorted(session.mix_variants),
            )
        mv = session.mix_variants[v_name]
        cell_key = f"{region}:{v_name}"
        cell_dir = base_dir / f"{region}__{v_name}"
        kw = dict(render_kwargs)
        kw.pop("variants", None)
        kw.pop("sections", None)
        kw.pop("start_beat", None)
        kw.pop("end_beat", None)

        if region in (FULL_TIMELINE_REGION, "*"):
            bundle = session.render(cell_dir, variants=[mv], **kw)
            bundles[cell_key] = bundle.variants.get(mv.name, bundle)
        else:
            if region not in section_map:
                raise LookupValidationError(
                    f"Unknown section/region {region!r} in render matrix.",
                    key=region,
                    valid_values=sorted(section_map),
                )
            sec = section_map[region]
            sub = session.clone()
            if mv.include_tracks is not None:
                inc_set = set(mv.include_tracks)
                for t_name, trk in sub.tracks.items():
                    if t_name not in inc_set:
                        trk.mute = True
            for t_name in mv.exclude_tracks or ():
                if t_name in sub.tracks:
                    sub.tracks[t_name].mute = True
            for b_name in mv.mute_buses or ():
                if b_name in sub.buses:
                    sub.buses[b_name].mute = True
            if mv.master_look is not None:
                kw["master_look"] = mv.master_look
            if mv.delivery_preset is not None:
                kw["delivery_preset"] = mv.delivery_preset
            if mv.target_lufs is not None:
                kw["target_lufs"] = mv.target_lufs
            if mv.ceiling_dbtp is not None:
                kw["ceiling_dbtp"] = mv.ceiling_dbtp
            if mv.bypass_mastering is not None:
                kw["bypass_mastering"] = mv.bypass_mastering

            kw.pop("dry_run", None)
            sec_bundle = sub.render(cell_dir, sections=[sec.name], dry_run=False, **kw)
            bundles[cell_key] = sec_bundle

    return bundles


__all__ = [
    "FULL_TIMELINE_REGION",
    "add_session_mix_variant",
    "deserialize_render_matrix_sidecar",
    "inspect_render_matrix_view",
    "remove_session_mix_variant",
    "render_session_matrix",
    "serialize_render_matrix_sidecar",
    "set_session_render_matrix",
    "validate_session_render_matrix",
]
