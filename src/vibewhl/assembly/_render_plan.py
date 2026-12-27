"""Shared RenderPlan and preflight validation resolver across Session and CLI (#20)."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import soundfile as sf

from vibewhl.assembly._session_models import MixVariant
from vibewhl.core.buffer import ClipGuard
from vibewhl.core.dither import DitherMode, normalize_dither_mode
from vibewhl.core.dsp import validate_tail_sec
from vibewhl.core.errors import ParameterValidationError, VibewhlDeprecationWarning
from vibewhl.core.validation import ValidationReport
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    DeliveryPreset,
    MasterLook,
    resolve_delivery_preset,
    resolve_master_look,
)

_SAFE_VARIANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
TailMode = Literal["cut", "leave", "wrap"]
_VALID_TAIL_MODES: tuple[str, ...] = ("cut", "leave", "wrap")


@dataclass(frozen=True)
class RenderPlan:
    """Resolved, preflight-validated render parameters shared across Session and CLI."""

    target_lufs: float
    ceiling_dbtp: float
    tolerance_lufs: float
    delivery_preset: DeliveryPreset | None
    resolved_look: MasterLook | None
    effective_master_chain: FXChain | None
    effective_post_master_fx: FXChain | None
    bypass_mastering: bool
    effective_mix_subtype: str
    stem_subtype: str
    norm_dither: DitherMode
    clip_guard: ClipGuard
    save_bus_stems: bool | tuple[str, ...]
    preserve_tail: bool
    tail_sec: float | None
    variants: tuple[MixVariant, ...]
    tail_mode: TailMode = "cut"
    sections: tuple[str, ...] | None = None
    section_preroll_beats: float = 0.0


_UNSET_MIX_SUBTYPE: Any = object()


def resolve_mix_subtype_alias(
    mix_subtype: Any,
    wav_subtype: str | None,
    *,
    default: str = "PCM_24",
    stacklevel: int = 3,
) -> str:
    """Resolve ``mix_subtype`` vs deprecated ``wav_subtype`` alias."""
    if wav_subtype is None:
        return default if mix_subtype is _UNSET_MIX_SUBTYPE else str(mix_subtype)
    warnings.warn(
        "wav_subtype is deprecated and will be removed in v0.4.0; "
        "use mix_subtype instead.",
        VibewhlDeprecationWarning,
        stacklevel=stacklevel,
    )
    if (
        mix_subtype is not _UNSET_MIX_SUBTYPE
        and str(mix_subtype).upper() != str(wav_subtype).upper()
    ):
        raise ParameterValidationError(
            f"Conflicting mix_subtype={mix_subtype!r} and deprecated "
            f"wav_subtype={wav_subtype!r}; pass only mix_subtype.",
            parameter="wav_subtype",
            value=wav_subtype,
        )
    return str(wav_subtype)


def validate_session_preflight_fields(
    session: Any,
    report: ValidationReport,
    *,
    target_lufs: float | None = None,
    ceiling_dbtp: float | None = None,
    delivery_preset: str | DeliveryPreset | None = None,
    mix_subtype: str = "PCM_24",
    stem_subtype: str = "PCM_24",
    save_bus_stems: bool | Sequence[str] = False,
    preserve_tail: bool = False,
    tail_mode: TailMode | None = None,
    tail_sec: float | None = None,
    variants: Sequence[MixVariant] | None = None,
    sections: bool | Sequence[str] | None = None,
    section_preroll_beats: float = 0.0,
) -> tuple[DeliveryPreset | None, float, float]:
    """Run shared preflight checks and append structured issues to ``report``.

    Returns ``(resolved_delivery_preset, resolved_target_lufs, resolved_ceiling_dbtp)``.
    """
    # 1. Session.bars
    try:
        bars_val = float(session.bars)
    except (TypeError, ValueError):
        bars_val = float("nan")
    if not math.isfinite(bars_val) or bars_val <= 0.0:
        report.add_error(
            code="invalid_bars",
            location="session.bars",
            message=f"Session.bars must be finite and > 0, got {session.bars!r}.",
            hint="Set Session(bars=...) to a positive finite number of bars.",
        )

    # 2. Track & Bus mixer gains
    for tname, track in session.tracks.items():
        for attr in ("trim_db", "fader_db", "pan", "width"):
            val = getattr(track, attr, 0.0)
            try:
                fval = float(val)
            except (TypeError, ValueError):
                fval = float("nan")
            if not math.isfinite(fval):
                report.add_error(
                    code="invalid_mixer_value",
                    location=f"track:{tname}.{attr}",
                    message=f"Track '{tname}'.{attr} must be finite, got {val!r}.",
                    hint=f"Set Track.{attr} to a finite number.",
                )

    for bname, bus in session.buses.items():
        for attr in ("fader_db", "pan", "width"):
            val = getattr(bus, attr, 0.0)
            try:
                fval = float(val)
            except (TypeError, ValueError):
                fval = float("nan")
            if not math.isfinite(fval):
                report.add_error(
                    code="invalid_mixer_value",
                    location=f"bus:{bname}.{attr}",
                    message=f"Bus '{bname}'.{attr} must be finite, got {val!r}.",
                    hint=f"Set Bus.{attr} to a finite number.",
                )

    # 3. VCA groups
    for vname, vca in session.vca_groups.items():
        try:
            v_fader = float(vca.fader_db)
        except (TypeError, ValueError):
            v_fader = float("nan")
        if not math.isfinite(v_fader):
            report.add_error(
                code="invalid_vca_fader",
                location=f"vca:{vname}.fader_db",
                message=f"VCA group '{vname}'.fader_db must be finite, got {vca.fader_db!r}.",
                hint="Set VCAGroup.fader_db to a finite dB value.",
            )
        for member in getattr(vca, "members", ()):
            if member not in session.tracks and member not in session.buses:
                report.add_error(
                    code="unknown_vca_member",
                    location=f"vca:{vname}",
                    message=f"VCA group '{vname}' references unknown member '{member}'.",
                    hint="Ensure every VCA member is an existing Track or Bus name.",
                )

    # 4. WAV subtypes
    for label, sub in (
        ("mix_subtype", mix_subtype),
        ("stem_subtype", stem_subtype),
    ):
        if (
            not isinstance(sub, str)
            or not sub.strip()
            or not sf.check_format("WAV", sub.upper())
        ):
            report.add_error(
                code=f"invalid_{label}",
                location=f"export.{label}",
                message=f"Unsupported WAV {label} {sub!r}.",
                hint="Use a valid WAV subtype such as 'PCM_24', 'PCM_16', or 'FLOAT'.",
            )

    # 5. save_bus_stems
    if isinstance(save_bus_stems, str):
        if save_bus_stems not in session.buses:
            report.add_error(
                code="unknown_bus_stem",
                location="render.save_bus_stems",
                message=f"save_bus_stems references unknown bus '{save_bus_stems}'.",
                hint="Pass True, False, or existing bus names from Session.buses.",
            )
    elif isinstance(save_bus_stems, Sequence) and not isinstance(save_bus_stems, bytes):
        for b in save_bus_stems:
            if str(b) not in session.buses:
                report.add_error(
                    code="unknown_bus_stem",
                    location="render.save_bus_stems",
                    message=f"save_bus_stems references unknown bus '{b}'.",
                    hint="Pass True, False, or existing bus names from Session.buses.",
                )

    # 6. delivery_preset, target_lufs, ceiling_dbtp
    resolved_preset: DeliveryPreset | None = None
    if delivery_preset is not None:
        try:
            resolved_preset = resolve_delivery_preset(delivery_preset)
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_delivery_preset",
                location="render.delivery_preset",
                message=str(exc),
                hint="Use one of DELIVERY_PRESETS or a DeliveryPreset instance.",
            )

    eff_lufs = (
        target_lufs
        if target_lufs is not None
        else (resolved_preset.target_lufs if resolved_preset is not None else -10.5)
    )
    eff_ceil = (
        ceiling_dbtp
        if ceiling_dbtp is not None
        else (resolved_preset.ceiling_dbtp if resolved_preset is not None else -1.0)
    )
    try:
        eff_lufs_f = float(eff_lufs)
    except (TypeError, ValueError):
        eff_lufs_f = float("nan")
    if not math.isfinite(eff_lufs_f):
        report.add_error(
            code="invalid_target_lufs",
            location="render.target_lufs",
            message=f"target_lufs must be finite, got {eff_lufs!r}.",
            hint="Pass a finite target loudness in LUFS (e.g. -14.0).",
        )
    try:
        eff_ceil_f = float(eff_ceil)
    except (TypeError, ValueError):
        eff_ceil_f = float("nan")
    if not math.isfinite(eff_ceil_f):
        report.add_error(
            code="invalid_ceiling_dbtp",
            location="render.ceiling_dbtp",
            message=f"ceiling_dbtp must be finite, got {eff_ceil!r}.",
            hint="Pass a finite ceiling in dBTP (e.g. -1.0).",
        )

    # 7. tail_sec & tail_mode
    if tail_sec is not None:
        try:
            validate_tail_sec(tail_sec)
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_tail_sec",
                location="render.tail_sec",
                message=str(exc),
                hint="Pass a non-negative finite tail duration in seconds.",
            )
    if tail_mode is not None:
        if not isinstance(tail_mode, str) or tail_mode not in _VALID_TAIL_MODES:
            report.add_error(
                code="invalid_tail_mode",
                location="render.tail_mode",
                message=f"Unsupported tail_mode {tail_mode!r}; expected one of {_VALID_TAIL_MODES}.",
                hint="Use 'cut', 'leave', or 'wrap'.",
            )
        elif preserve_tail and tail_mode == "cut":
            report.add_error(
                code="conflicting_tail_mode",
                location="render.tail_mode",
                message="Conflicting options: preserve_tail=True cannot be combined with tail_mode='cut'.",
                hint="Set tail_mode='leave' or 'wrap', or omit preserve_tail=True.",
            )

    # 7b. sections & section_preroll_beats
    try:
        preroll_f = float(section_preroll_beats)
    except (TypeError, ValueError):
        preroll_f = float("nan")
    if not math.isfinite(preroll_f) or preroll_f < 0.0:
        report.add_error(
            code="invalid_section_preroll_beats",
            location="render.section_preroll_beats",
            message=f"section_preroll_beats must be finite and >= 0, got {section_preroll_beats!r}.",
            hint="Pass a non-negative finite preroll duration in beats (e.g. 0.0 or 4.0).",
        )
    if sections is not None and sections is not False:
        defined_sections = [
            s.name for s in getattr(session.playlist.sections, "sections", ())
        ]
        defined_set = set(defined_sections)
        if sections is True:
            if not defined_sections:
                report.add_error(
                    code="no_sections_defined",
                    location="render.sections",
                    message="sections=True requested, but the session has no playlist sections defined.",
                    hint="Add sections via session.add_section(...) or omit sections=True.",
                )
        elif isinstance(sections, str):
            if sections not in defined_set:
                report.add_error(
                    code="unknown_section",
                    location="render.sections",
                    message=f"Unknown section '{sections}'. Defined sections: {defined_sections}.",
                    hint="Pass section names registered on session.playlist.sections.",
                )
        elif isinstance(sections, Sequence) and not isinstance(sections, bytes):
            for sec_name in sections:
                if str(sec_name) not in defined_set:
                    report.add_error(
                        code="unknown_section",
                        location="render.sections",
                        message=f"Unknown section '{sec_name}'. Defined sections: {defined_sections}.",
                        hint="Pass section names registered on session.playlist.sections.",
                    )
        else:
            report.add_error(
                code="invalid_sections",
                location="render.sections",
                message=f"sections must be bool, sequence of section names, or None; got {type(sections).__name__}.",
                hint="Pass True, False, None, or a sequence of section names.",
            )

    # 8. variants
    if variants is not None:
        seen_names: set[str] = set()
        for idx, var in enumerate(variants):
            loc = f"render.variants[{idx}]"
            if not isinstance(var, MixVariant):
                report.add_error(
                    code="invalid_variant",
                    location=loc,
                    message=f"Variant at index {idx} must be a MixVariant, got {type(var).__name__}.",
                    hint="Pass MixVariant(...) instances in variants=[...].",
                )
                continue
            vname = str(var.name).strip()
            if not vname or not _SAFE_VARIANT_RE.match(vname) or ".." in vname:
                report.add_error(
                    code="invalid_variant_name",
                    location=loc,
                    message=f"Invalid variant name {var.name!r}; must be a safe non-empty filename token.",
                    hint="Use alphanumeric/underscore/hyphen names such as 'instrumental' or 'tv_mix'.",
                )
            elif vname in seen_names:
                report.add_error(
                    code="duplicate_variant_name",
                    location=loc,
                    message=f"Duplicate variant name '{vname}'.",
                    hint="Ensure every MixVariant has a unique name.",
                )
            else:
                seen_names.add(vname)

            if var.include_tracks is not None:
                for t in var.include_tracks:
                    if t not in session.tracks:
                        report.add_error(
                            code="unknown_variant_track",
                            location=f"{loc}.include_tracks",
                            message=f"Variant '{vname}' include_tracks references unknown track '{t}'.",
                            hint="Reference track names registered on the Session.",
                        )
            if var.exclude_tracks is not None:
                for t in var.exclude_tracks:
                    if t not in session.tracks:
                        report.add_error(
                            code="unknown_variant_track",
                            location=f"{loc}.exclude_tracks",
                            message=f"Variant '{vname}' exclude_tracks references unknown track '{t}'.",
                            hint="Reference track names registered on the Session.",
                        )
            if var.mute_buses is not None:
                for b in var.mute_buses:
                    if b not in session.buses:
                        report.add_error(
                            code="unknown_variant_bus",
                            location=f"{loc}.mute_buses",
                            message=f"Variant '{vname}' mute_buses references unknown bus '{b}'.",
                            hint="Reference bus names registered on the Session.",
                        )
            if var.delivery_preset is not None:
                try:
                    resolve_delivery_preset(var.delivery_preset)
                except (ValueError, TypeError) as exc:
                    report.add_error(
                        code="invalid_variant_delivery_preset",
                        location=f"{loc}.delivery_preset",
                        message=str(exc),
                        hint="Use a valid DELIVERY_PRESETS name or DeliveryPreset.",
                    )
            if var.target_lufs is not None and not math.isfinite(
                float(var.target_lufs)
            ):
                report.add_error(
                    code="invalid_variant_target_lufs",
                    location=f"{loc}.target_lufs",
                    message=f"Variant '{vname}' target_lufs must be finite, got {var.target_lufs!r}.",
                    hint="Use a finite LUFS target.",
                )
            if var.ceiling_dbtp is not None and not math.isfinite(
                float(var.ceiling_dbtp)
            ):
                report.add_error(
                    code="invalid_variant_ceiling_dbtp",
                    location=f"{loc}.ceiling_dbtp",
                    message=f"Variant '{vname}' ceiling_dbtp must be finite, got {var.ceiling_dbtp!r}.",
                    hint="Use a finite dBTP ceiling.",
                )
            if var.master_look is not None and not isinstance(var.master_look, FXChain):
                try:
                    resolve_master_look(var.master_look)
                except (ValueError, TypeError) as exc:
                    report.add_error(
                        code="invalid_variant_master_look",
                        location=f"{loc}.master_look",
                        message=str(exc),
                        hint="Use a valid MASTER_LOOKS name, MasterLook, or FXChain.",
                    )
            if getattr(var, "filename_template", None) is not None:
                from vibewhl.assembly._session_validation_helpers import (
                    validate_wildcard_template_helper,
                )

                validate_wildcard_template_helper(
                    var.filename_template,
                    location=f"{loc}.filename_template",
                    report=report,
                )

    return resolved_preset, eff_lufs_f, eff_ceil_f


def resolve_render_plan(
    session: Any,
    *,
    target_lufs: float | None = None,
    ceiling_dbtp: float | None = None,
    delivery_preset: str | DeliveryPreset | None = None,
    master_look: str | MasterLook | FXChain | None = None,
    master_chain: FXChain | None = None,
    bypass_mastering: bool = False,
    post_master_fx: FXChain | None = None,
    save_bus_stems: bool | Sequence[str] = False,
    mix_subtype: str = "PCM_24",
    stem_subtype: str = "PCM_24",
    dither: DitherMode = "auto",
    clip_guard: ClipGuard = "warn",
    preserve_tail: bool = False,
    tail_mode: TailMode | None = None,
    tail_sec: float | None = None,
    variants: Sequence[MixVariant] | None = None,
    sections: bool | Sequence[str] | None = None,
    section_preroll_beats: float = 0.0,
) -> RenderPlan:
    """Resolve validated render options into an immutable :class:`RenderPlan`."""
    resolved_preset = (
        resolve_delivery_preset(delivery_preset)
        if delivery_preset is not None
        else None
    )
    eff_lufs = (
        float(target_lufs)
        if target_lufs is not None
        else (resolved_preset.target_lufs if resolved_preset is not None else -10.5)
    )
    eff_ceil = (
        float(ceiling_dbtp)
        if ceiling_dbtp is not None
        else (resolved_preset.ceiling_dbtp if resolved_preset is not None else -1.0)
    )
    eff_tol = (
        resolved_preset.tolerance_lufs
        if (resolved_preset is not None and target_lufs is None)
        else 0.15
    )
    resolved_look, effective_master_chain = session._resolve_master_options(
        master_look, master_chain
    )
    effective_post = (
        post_master_fx if post_master_fx is not None else session.post_master_fx
    )
    eff_mix_subtype = mix_subtype
    norm_dither = normalize_dither_mode(dither)
    norm_bus_stems: bool | tuple[str, ...]
    if isinstance(save_bus_stems, str):
        norm_bus_stems = (save_bus_stems,)
    elif isinstance(save_bus_stems, Sequence):
        norm_bus_stems = tuple(str(b) for b in save_bus_stems)
    else:
        norm_bus_stems = bool(save_bus_stems)
    val_tail = validate_tail_sec(tail_sec)
    resolved_tail_mode: TailMode
    if tail_mode is not None:
        if tail_mode not in _VALID_TAIL_MODES:
            raise ParameterValidationError(
                f"Unsupported tail_mode {tail_mode!r}; expected one of {_VALID_TAIL_MODES}.",
                parameter="tail_mode",
                value=tail_mode,
            )
        if preserve_tail and tail_mode == "cut":
            raise ParameterValidationError(
                "Conflicting options: preserve_tail=True cannot be combined with tail_mode='cut'.",
                parameter="tail_mode",
                value=tail_mode,
            )
        resolved_tail_mode = tail_mode
    elif preserve_tail or (val_tail is not None and val_tail > 0.0):
        resolved_tail_mode = "leave"
    else:
        resolved_tail_mode = "cut"

    resolved_sections: tuple[str, ...] | None
    if sections is None or sections is False:
        resolved_sections = None
    elif sections is True:
        resolved_sections = tuple(
            s.name for s in getattr(session.playlist.sections, "sections", ())
        )
    elif isinstance(sections, str):
        resolved_sections = (sections,)
    else:
        resolved_sections = tuple(str(s) for s in sections)

    return RenderPlan(
        target_lufs=eff_lufs,
        ceiling_dbtp=eff_ceil,
        tolerance_lufs=eff_tol,
        delivery_preset=resolved_preset,
        resolved_look=resolved_look,
        effective_master_chain=effective_master_chain,
        effective_post_master_fx=effective_post,
        bypass_mastering=bool(bypass_mastering),
        effective_mix_subtype=eff_mix_subtype,
        stem_subtype=stem_subtype,
        norm_dither=norm_dither,
        clip_guard=clip_guard,
        save_bus_stems=norm_bus_stems,
        preserve_tail=bool(preserve_tail or resolved_tail_mode == "leave"),
        tail_sec=val_tail,
        variants=tuple(variants) if variants is not None else (),
        tail_mode=resolved_tail_mode,
        sections=resolved_sections,
        section_preroll_beats=float(section_preroll_beats),
    )


def validate_session_exports(
    session: Any,
    report: ValidationReport,
    *,
    export_m4a: bool,
    m4a_bitrate: str,
    m4a_codec: str,
    m4a_max_peak_dbfs: float | None,
    exports: Any,
    metadata: Any,
    include_metadata: bool,
) -> None:
    """Validate M4A export options, ExportMetadata, and multi-export plans."""
    from vibewhl.core.buffer import validate_m4a_export
    from vibewhl.core.export import ExportConfig, ExportFormat, ExportMetadata

    checked_m4a: set[tuple[str, str, float | None]] = set()

    def _check_m4a(
        *,
        bitrate: str,
        codec: str,
        max_peak_dbfs: float | None,
        location: str,
    ) -> None:
        key = (str(bitrate), str(codec), max_peak_dbfs)
        if key in checked_m4a:
            return
        checked_m4a.add(key)
        try:
            validate_m4a_export(
                bitrate=bitrate,
                codec=codec,
                max_peak_dbfs=max_peak_dbfs,
            )
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_m4a_export_option",
                location=location,
                message=str(exc),
                hint=(
                    "Pass a valid bitrate (e.g. '320k'), codec (e.g. 'aac'), "
                    "and finite max_peak_dbfs or None."
                ),
            )
        except RuntimeError as exc:
            report.add_error(
                code="missing_ffmpeg",
                location=location,
                message=str(exc),
                hint=(
                    "Provide an optional host 'ffmpeg' binary on PATH for opt-in M4A export, "
                    "or set export_m4a=False to use zero-dependency WAV/FLAC/AIFF/OGG/MP3 export."
                ),
            )

    if export_m4a:
        _check_m4a(
            bitrate=m4a_bitrate,
            codec=m4a_codec,
            max_peak_dbfs=m4a_max_peak_dbfs,
            location="export.m4a",
        )

    if exports is not None or metadata is not None:
        metadata_ok = True
        if metadata is not None:
            try:
                ExportMetadata.coerce(metadata)
            except (ValueError, TypeError) as exc:
                metadata_ok = False
                report.add_error(
                    code="invalid_export_metadata",
                    location="export.metadata",
                    message=str(exc),
                    hint=(
                        "Pass an ExportMetadata, a mapping with supported keys "
                        "(album, artist, bpm, comment, title), or None."
                    ),
                )

        from vibewhl.assembly._session_validation_helpers import (
            validate_wildcard_template_helper,
        )
        from vibewhl.core._wildcards import has_wildcards

        raw_export_cfgs = (
            [exports]
            if isinstance(exports, ExportConfig)
            else (
                [c for c in exports if isinstance(c, ExportConfig)]
                if isinstance(exports, Sequence)
                and not isinstance(exports, (str, bytes))
                else []
            )
        )
        for idx, cfg in enumerate(raw_export_cfgs):
            if cfg.filename is not None and has_wildcards(str(cfg.filename)):
                validate_wildcard_template_helper(
                    cfg.filename,
                    location=f"export.exports[{idx}].filename",
                    report=report,
                )

        try:
            mix_plan, stem_plan, bus_plan = session._resolve_export_plan(
                exports=exports,
                export_m4a=export_m4a,
                m4a_bitrate=m4a_bitrate,
                metadata=metadata if metadata_ok else None,
                include_metadata=include_metadata,
            )
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_export_plan",
                location="export.exports",
                message=str(exc),
                hint=(
                    "Pass an ExportConfig or non-empty sequence of ExportConfig "
                    "with unique non-reserved filenames."
                ),
            )
            raw_cfgs = (
                [exports]
                if isinstance(exports, ExportConfig)
                else (
                    [c for c in exports if isinstance(c, ExportConfig)]
                    if isinstance(exports, Sequence)
                    and not isinstance(exports, (str, bytes))
                    else []
                )
            )
            for idx, cfg in enumerate(raw_cfgs):
                if cfg.format == ExportFormat.M4A:
                    _check_m4a(
                        bitrate=str(cfg.resolved_quality or m4a_bitrate),
                        codec=m4a_codec,
                        max_peak_dbfs=m4a_max_peak_dbfs,
                        location=f"export.exports[{idx}]",
                    )
        else:
            for _, filename, cfg, _ in (*mix_plan, *stem_plan, *bus_plan):
                if cfg.format == ExportFormat.M4A:
                    _check_m4a(
                        bitrate=str(cfg.resolved_quality or m4a_bitrate),
                        codec=m4a_codec,
                        max_peak_dbfs=m4a_max_peak_dbfs,
                        location=f"export.m4a({filename})",
                    )


__all__ = [
    "RenderPlan",
    "resolve_render_plan",
    "validate_session_exports",
    "validate_session_preflight_fields",
]
