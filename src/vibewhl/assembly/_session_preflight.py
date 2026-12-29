"""Unified pre-flight mix check combining session hygiene, mono-sum loss, masking, tonal balance, and delivery compliance."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from vibewhl.assembly._session_models import _normalize_sends
from vibewhl.core.analysis import (
    AudioAnalysisReport,
    ReferenceComparison,
    StemMaskingEntry,
    analyze_audio,
    analyze_stems,
    compare_to_reference,
)
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.delivery import (
    ComplianceReport,
    DeliveryPreset,
    resolve_delivery_preset,
    validate_delivery,
)
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    VibewhlError,
    validate_finite_float,
)
from vibewhl.core.validation import ValidationReport

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session

PreflightStatus = Literal["pass", "warn", "fail"]


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


@dataclass(frozen=True)
class PreflightCheckItem:
    """Single check entry in a :class:`PreflightMixReport`."""

    category: Literal[
        "session_hygiene",
        "mono_collapse",
        "stem_masking",
        "tonal_balance",
        "delivery_compliance",
    ]
    name: str
    status: PreflightStatus
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(
            {
                "category": self.category,
                "name": self.name,
                "status": self.status,
                "message": self.message,
                "details": dict(self.details),
            }
        )


@dataclass
class PreflightMixReport:
    """Unified pre-flight mix diagnostic report across hygiene, mono, masking, tonal balance, and delivery."""

    ok: bool
    validation: ValidationReport
    audio_report: AudioAnalysisReport | None = None
    mono_sum_loss_db: float = 0.0
    band_mono_sum_loss_db: dict[str, float] = field(default_factory=dict)
    stem_masking: list[StemMaskingEntry] = field(default_factory=list)
    tonal_balance: ReferenceComparison | None = None
    delivery_compliance: ComplianceReport | None = None
    checks: list[PreflightCheckItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.ok

    def to_dict(self, *, compact: bool = False) -> dict[str, Any]:
        curve_mode: Literal["none", "full"] = "none" if compact else "full"
        return _sanitize_json(
            {
                "ok": self.ok,
                "validation": self.validation.to_dict(),
                "audio_report": (
                    self.audio_report.to_dict(curve_mode=curve_mode)
                    if self.audio_report is not None
                    else None
                ),
                "mono_sum_loss_db": self.mono_sum_loss_db,
                "band_mono_sum_loss_db": dict(self.band_mono_sum_loss_db),
                "stem_masking": [m.to_dict() for m in self.stem_masking],
                "tonal_balance": (
                    self.tonal_balance.to_dict()
                    if self.tonal_balance is not None
                    else None
                ),
                "delivery_compliance": (
                    self.delivery_compliance.to_dict()
                    if self.delivery_compliance is not None
                    else None
                ),
                "checks": [c.to_dict() for c in self.checks],
                "warnings": list(self.warnings),
                "errors": list(self.errors),
            }
        )

    def to_json(self, *, compact: bool = False) -> str:
        payload = self.to_dict(compact=compact)
        if compact:
            return json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return json.dumps(payload, indent=2, allow_nan=False)

    def summary(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [
            (
                f"Pre-flight Mix Check: {status} "
                f"({len(self.errors)} errors, {len(self.warnings)} warnings, "
                f"mono_loss={self.mono_sum_loss_db:.2f} dB)"
            )
        ]
        for item in self.checks:
            lines.append(
                f"  [{item.status.upper():4s}] {item.category}/{item.name}: {item.message}"
            )
        return "\n".join(lines)


def run_session_preflight(
    session: Session,
    *,
    audio: AudioBuffer | AudioAnalysisReport | str | Path | None = None,
    stem_buffers: Mapping[str, AudioBuffer] | None = None,
    delivery_preset: str | DeliveryPreset | None = None,
    genre: str | None = None,
    reference: AudioBuffer | AudioAnalysisReport | str | Path | None = None,
    mono_loss_warn_db: float = 3.0,
    mono_loss_fail_db: float = 6.0,
    sub_mono_loss_warn_db: float = 1.5,
    masking_warn_threshold: float = 0.5,
    render_if_needed: bool = False,
    render_stems_if_needed: bool = False,
    include_dialogue_lkfs: bool = False,
) -> PreflightMixReport:
    """Run unified pre-flight mix diagnostics for a :class:`Session`.

    Combines:
    1. **Session hygiene** (``Session.validate()``, including empty tracks and orphan buses).
    2. **Mono-sum collapse loss** (broadband and 6-band stereo-to-mono RMS level loss).
    3. **Stem masking** (pairwise 1/3-octave spectral overlap across stems when available).
    4. **Tonal balance** (comparison against ``genre`` palette or ``reference`` audio/report).
    5. **Delivery compliance** (loudness/true-peak/LRA rules for ``delivery_preset``).
    """
    warn_db = validate_finite_float(
        "mono_loss_warn_db", mono_loss_warn_db, min_value=0.0
    )
    fail_db = validate_finite_float(
        "mono_loss_fail_db", mono_loss_fail_db, min_value=warn_db
    )
    sub_warn_db = validate_finite_float(
        "sub_mono_loss_warn_db", sub_mono_loss_warn_db, min_value=0.0
    )
    mask_thresh = validate_finite_float(
        "masking_warn_threshold", masking_warn_threshold, min_value=0.0, max_value=1.0
    )
    if genre is not None and reference is not None:
        raise ParameterValidationError(
            "Provide either 'genre' or 'reference', not both.",
            parameter="genre",
        )
    if stem_buffers is not None:
        if not isinstance(stem_buffers, Mapping):
            raise TypeValidationError(
                f"stem_buffers must be a mapping of stem name -> AudioBuffer, got {type(stem_buffers).__name__}",
                parameter="stem_buffers",
                expected_type="Mapping[str, AudioBuffer] | None",
                actual_type=type(stem_buffers).__name__,
            )
        for s_key, s_buf in stem_buffers.items():
            if not isinstance(s_key, str) or not s_key.strip():
                raise ParameterValidationError(
                    f"stem_buffers keys must be non-empty strings, got {s_key!r}",
                    parameter="stem_buffers",
                    value=s_key,
                )
            if not isinstance(s_buf, AudioBuffer):
                raise TypeValidationError(
                    f"stem_buffers[{s_key!r}] must be an AudioBuffer, got {type(s_buf).__name__}",
                    parameter=f"stem_buffers[{s_key!r}]",
                    expected_type="AudioBuffer",
                    actual_type=type(s_buf).__name__,
                )
    if genre is not None:
        if not isinstance(genre, str) or not genre.strip():
            raise TypeValidationError(
                f"genre must be a non-empty string or None, got {genre!r}",
                parameter="genre",
                expected_type="str | None",
                actual_type=type(genre).__name__,
            )
        from vibewhl.core._hooks import get_genre_palette_resolver

        try:
            get_genre_palette_resolver()(genre)
        except VibewhlError:
            raise
        except KeyError as exc:
            raise LookupValidationError(
                f"Unknown genre palette {genre!r}: {exc}",
                key=genre,
            ) from exc
        except ValueError as exc:
            raise ParameterValidationError(
                f"Invalid genre palette {genre!r}: {exc}",
                parameter="genre",
                value=genre,
            ) from exc
    resolved_delivery_preset: DeliveryPreset | None = None
    if delivery_preset is not None:
        if not isinstance(delivery_preset, (str, DeliveryPreset)):
            raise TypeValidationError(
                f"delivery_preset must be a preset name (str), DeliveryPreset, or None, got {type(delivery_preset).__name__}",
                parameter="delivery_preset",
                expected_type="str | DeliveryPreset | None",
                actual_type=type(delivery_preset).__name__,
            )
        try:
            resolved_delivery_preset = resolve_delivery_preset(delivery_preset)
        except VibewhlError:
            raise
        except KeyError as exc:
            raise LookupValidationError(
                f"Unknown delivery preset {delivery_preset!r}: {exc}",
                key=delivery_preset,
            ) from exc
        except ValueError as exc:
            raise ParameterValidationError(
                f"Invalid delivery preset {delivery_preset!r}: {exc}",
                parameter="delivery_preset",
                value=delivery_preset,
            ) from exc

    checks: list[PreflightCheckItem] = []
    warnings_list: list[str] = []
    errors_list: list[str] = []

    # 1. Session hygiene & structural validation
    val_report = session.validate(delivery_preset=resolved_delivery_preset)
    if val_report.errors:
        hyg_status: PreflightStatus = "fail"
        hyg_msg = f"{len(val_report.errors)} validation error(s), {len(val_report.warnings)} warning(s)."
        for err in val_report.errors:
            errors_list.append(f"[{err.code}] {err.location}: {err.message}")
    elif val_report.warnings:
        hyg_status = "warn"
        hyg_msg = f"0 errors, {len(val_report.warnings)} hygiene/validation warning(s)."
    else:
        hyg_status = "pass"
        hyg_msg = "Session routing, tracks, buses, and parameters passed validation."
    for w in val_report.warnings:
        warnings_list.append(f"[{w.code}] {w.location}: {w.message}")
    checks.append(
        PreflightCheckItem(
            category="session_hygiene",
            name="session_validate",
            status=hyg_status,
            message=hyg_msg,
            details={
                "error_count": len(val_report.errors),
                "warning_count": len(val_report.warnings),
                "warning_codes": sorted({w.code for w in val_report.warnings}),
                "error_codes": sorted({e.code for e in val_report.errors}),
            },
        )
    )

    # Resolve audio analysis report (either supplied or rendered on demand)
    audio_report: AudioAnalysisReport | None = None
    if isinstance(audio, AudioAnalysisReport):
        audio_report = audio
    elif isinstance(audio, (AudioBuffer, str, Path)):
        audio_report = analyze_audio(audio, include_dialogue_lkfs=include_dialogue_lkfs)
    elif audio is not None:
        raise TypeValidationError(
            f"audio must be AudioBuffer, AudioAnalysisReport, Path, str, or None, got {type(audio).__name__}"
        )
    elif render_if_needed and not val_report.errors:
        preview_res = session.render_preview()
        audio_report = analyze_audio(
            preview_res.audio, include_dialogue_lkfs=include_dialogue_lkfs
        )

    # 2. Mono-sum collapse check
    mono_loss_db = 0.0
    band_mono_loss: dict[str, float] = {}
    if audio_report is not None:
        mono_loss_db = float(audio_report.mono_sum_loss_db)
        band_mono_loss = dict(audio_report.band_mono_sum_loss_db)
        sub_loss = float(band_mono_loss.get("sub", 0.0))
        if mono_loss_db >= fail_db:
            m_status: PreflightStatus = "fail"
            m_msg = (
                f"Severe broadband mono-sum level loss: {mono_loss_db:.2f} dB "
                f"(fail threshold {fail_db:.1f} dB)."
            )
            errors_list.append(m_msg)
        elif mono_loss_db >= warn_db or sub_loss >= sub_warn_db:
            m_status = "warn"
            m_msg = (
                f"Mono-sum level loss detected: broadband={mono_loss_db:.2f} dB, "
                f"sub={sub_loss:.2f} dB."
            )
            warnings_list.append(m_msg)
        else:
            m_status = "pass"
            m_msg = (
                f"Mono-sum compatibility healthy (broadband loss {mono_loss_db:.2f} dB, "
                f"sub loss {sub_loss:.2f} dB)."
            )
        checks.append(
            PreflightCheckItem(
                category="mono_collapse",
                name="mono_sum_level_loss",
                status=m_status,
                message=m_msg,
                details={
                    "mono_sum_loss_db": mono_loss_db,
                    "band_mono_sum_loss_db": band_mono_loss,
                    "phase_correlation": audio_report.phase_correlation,
                    "phase_hotspot_count": len(audio_report.phase_hotspots),
                },
            )
        )

    # 3. Stem masking check
    resolved_stems: Mapping[str, AudioBuffer] | None = stem_buffers
    if resolved_stems is None and render_stems_if_needed and not val_report.errors:
        resolved_stems = session.render_stems()
    masking_entries: list[StemMaskingEntry] = []
    if resolved_stems and len(resolved_stems) >= 2:
        _, masking_entries = analyze_stems(resolved_stems)
        clashing = [m for m in masking_entries if m.overlap_score >= mask_thresh]
        if clashing:
            top = clashing[0]
            mk_msg = (
                f"{len(clashing)} stem pair(s) exceed masking threshold {mask_thresh:.2f} "
                f"(worst: {top.stem_a} vs {top.stem_b}, overlap={top.overlap_score:.2f})."
            )
            warnings_list.append(mk_msg)
            mk_status: PreflightStatus = "warn"
        else:
            mk_msg = (
                f"No severe stem spectral masking across {len(resolved_stems)} stems."
            )
            mk_status = "pass"
        checks.append(
            PreflightCheckItem(
                category="stem_masking",
                name="pairwise_spectral_masking",
                status=mk_status,
                message=mk_msg,
                details={
                    "stem_count": len(resolved_stems),
                    "clashing_pair_count": len(clashing),
                    "threshold": mask_thresh,
                },
            )
        )

    # 4. Tonal balance check
    tonal_comp: ReferenceComparison | None = None
    if audio_report is not None and (genre is not None or reference is not None):
        tonal_comp = compare_to_reference(
            audio_report, genre=genre, reference=reference
        )
        tb_flag = tonal_comp.checks.get("tonal_balance", "pass")
        tb_status: PreflightStatus = "warn" if tb_flag != "pass" else "pass"
        tb_msg = (
            f"Tonal balance vs {tonal_comp.target_label}: {tb_flag} "
            f"(tilt delta {tonal_comp.spectral_tilt_delta:+.2f} dB/oct)."
        )
        if tb_status == "warn":
            warnings_list.append(tb_msg)
        checks.append(
            PreflightCheckItem(
                category="tonal_balance",
                name="reference_tonal_balance",
                status=tb_status,
                message=tb_msg,
                details={
                    "target": tonal_comp.target_label,
                    "band_deltas_db": dict(tonal_comp.band_deltas_db),
                    "checks": dict(tonal_comp.checks),
                },
            )
        )

    # 5. Delivery compliance check
    compliance: ComplianceReport | None = None
    if audio_report is not None and resolved_delivery_preset is not None:
        compliance = validate_delivery(audio_report, resolved_delivery_preset)
        if not compliance.passed:
            dl_status: PreflightStatus = "fail"
            failed_names = [c.metric for c in compliance.checks if not c.passed]
            dl_msg = (
                f"Delivery compliance failed for '{compliance.preset.name}': "
                f"{', '.join(failed_names)}."
            )
            errors_list.append(dl_msg)
        else:
            dl_status = "pass"
            dl_msg = f"Delivery compliance passed for '{compliance.preset.name}'."
        checks.append(
            PreflightCheckItem(
                category="delivery_compliance",
                name=f"delivery_{compliance.preset.name}",
                status=dl_status,
                message=dl_msg,
                details={"preset": compliance.preset.name, "passed": compliance.passed},
            )
        )

    ok = not errors_list and all(c.status != "fail" for c in checks)
    return PreflightMixReport(
        ok=ok,
        validation=val_report,
        audio_report=audio_report,
        mono_sum_loss_db=mono_loss_db,
        band_mono_sum_loss_db=band_mono_loss,
        stem_masking=masking_entries,
        tonal_balance=tonal_comp,
        delivery_compliance=compliance,
        checks=checks,
        warnings=warnings_list,
        errors=errors_list,
    )


def validate_session_hygiene_helper(session: Any, report: Any) -> None:
    """Emit non-breaking warnings for unused/empty tracks and orphan buses."""
    playlist = getattr(session, "playlist", None)
    take_lanes = getattr(playlist, "take_lanes", None)
    take_lane_names = (
        set(take_lanes.keys()) if isinstance(take_lanes, Mapping) else set()
    )
    clips_by_track = getattr(playlist, "clips_by_track", None)
    merged_clips_fn = getattr(session, "_merged_track_clips", None)

    # 1. Unused / empty tracks
    for t_name, track in session.tracks.items():
        has_audio = getattr(track, "audio", None) is not None
        has_clips = bool(getattr(track, "clips", None))
        if not has_clips and callable(merged_clips_fn):
            try:
                has_clips = bool(merged_clips_fn(track))
            except (AttributeError, TypeError, ValueError):
                has_clips = False
        if not has_clips and isinstance(clips_by_track, Mapping):
            has_clips = bool(clips_by_track.get(t_name))
        has_freeze = getattr(track, "freeze_state", None) is not None
        has_take_lane = t_name in take_lane_names
        if not (has_audio or has_clips or has_freeze or has_take_lane):
            report.add_warning(
                code="empty_track",
                location=f"track:{t_name}",
                message=(
                    f"Track '{t_name}' has no audio buffer, clips, take lane, or frozen audio."
                ),
                hint=(
                    f"Add audio/clips to track '{t_name}' or remove it via "
                    f"session.remove_track({t_name!r})."
                ),
            )

    # 2. Orphan buses (buses with zero incoming track/bus/send/multi-out/folder-child routes)
    if not session.buses:
        return
    used_buses: set[str] = set()
    for track in session.tracks.values():
        t_bus = getattr(track, "bus", "master")
        if t_bus in session.buses:
            used_buses.add(t_bus)
        for send_target in _normalize_sends(getattr(track, "sends", None)):
            if send_target in session.buses:
                used_buses.add(send_target)
        inst = getattr(track, "instrument", None)
        if inst is not None:
            targets_fn = getattr(inst, "multiout_targets", None)
            if callable(targets_fn):
                for tgt in targets_fn() or ():
                    if tgt in session.buses:
                        used_buses.add(tgt)
            sends_fn = getattr(inst, "multiout_sends", None)
            if callable(sends_fn):
                for s_tgt in sends_fn() or ():
                    if s_tgt in session.buses:
                        used_buses.add(s_tgt)
    for bus in session.buses.values():
        out_bus = getattr(bus, "output_bus", "master")
        if out_bus in session.buses:
            used_buses.add(out_bus)
        for send_target in _normalize_sends(getattr(bus, "sends", None)):
            if send_target in session.buses:
                used_buses.add(send_target)
    for folder in getattr(session, "folders", {}).values():
        f_bus = getattr(folder, "bus", None)
        if (
            isinstance(f_bus, str)
            and f_bus in session.buses
            and getattr(folder, "children", None)
        ):
            used_buses.add(f_bus)

    for b_name in session.buses:
        if b_name not in used_buses:
            report.add_warning(
                code="orphan_bus",
                location=f"bus:{b_name}",
                message=(
                    f"Bus '{b_name}' has no tracks, buses, or sends routed into it."
                ),
                hint=(
                    f"Route a track or send to bus '{b_name}' or remove it via "
                    f"session.remove_bus({b_name!r})."
                ),
            )

    from vibewhl.assembly._session_render_matrix import validate_session_render_matrix

    validate_session_render_matrix(session, report)


__all__ = [
    "PreflightCheckItem",
    "PreflightMixReport",
    "PreflightStatus",
    "run_session_preflight",
    "validate_session_hygiene_helper",
]
