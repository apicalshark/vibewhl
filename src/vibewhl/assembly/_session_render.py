"""Session mixin: _SessionRenderMixin."""

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from vibewhl.assembly._render_plan import resolve_render_plan
from vibewhl.assembly._session_models import (
    _DEFAULT_MASTER_BUS,
    MixVariant,
    RenderBundle,
    RenderProgressEvent,
)
from vibewhl.assembly._session_render_export import _stage_and_publish_render_outputs
from vibewhl.core.analysis import CurveMode
from vibewhl.core.buffer import (
    SAMPLE_RATE,
    AudioBuffer,
    ClipGuard,
    validate_m4a_export,
)
from vibewhl.core.dither import DitherMode
from vibewhl.core.export import ExportConfig, ExportFormat, ExportMetadata
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    DeliveryPreset,
    MasterLook,
    MasterPipeline,
    master_bus,
)
from vibewhl.fx.reverb import (
    _MAX_AUTO_TAIL_SEC,
    REVERB_PRESETS,
    _estimate_delay_tail_sec,
)

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


def _estimate_chain_tail_sec(chain: FXChain | None) -> float:
    """Estimate bounded tail duration in seconds for an FXChain."""
    if chain is None or not isinstance(chain, FXChain):
        return 0.0
    total_tail = 0.0
    for stage in getattr(chain, "_stages", ()):
        if not getattr(stage, "enabled", True):
            continue
        mname = str(getattr(stage, "method_name", "") or "").lower()
        params = getattr(stage, "params", {}) or {}
        explicit = params.get("tail_sec")
        if explicit is not None:
            try:
                total_tail += max(0.0, float(explicit))
                continue
            except (TypeError, ValueError):
                pass
        if mname in ("reverb",):
            room = float(params.get("room_size", 0.5))
            total_tail += max(0.5, min(10.0, 0.5 + room * 5.0))
        elif mname in ("convolution_reverb",):
            rt60 = params.get("rt60_sec")
            if rt60 is not None:
                total_tail += max(0.5, float(rt60) * 1.1)
            else:
                preset = str(params.get("preset", "concert_hall")).lower()
                rt60_p = REVERB_PRESETS.get(preset, (2.6,))[0]
                total_tail += max(0.5, float(rt60_p) * 1.1)
        elif mname in ("shimmer_reverb", "supermassive_reverb"):
            default_rt60 = 8.0 if mname == "supermassive_reverb" else 5.0
            rt60 = float(params.get("rt60_sec") or default_rt60)
            total_tail += max(1.0, rt60 * 1.15)
        elif mname in ("delay", "ping_pong_delay", "tape_delay"):
            d_sec = float(
                params.get(
                    "delay_seconds", float(params.get("delay_ms", 250.0)) / 1000.0
                )
            )
            fb = float(params.get("feedback", 0.4))
            total_tail += _estimate_delay_tail_sec(d_sec, fb)
        elif mname == "multitap_echo":
            taps_ms = params.get("taps_ms")
            if isinstance(taps_ms, Sequence) and taps_ms:
                max_ms = max(float(t) for t in taps_ms)
                total_tail += max_ms / 1000.0
            else:
                total_tail += 1.0
    return min(_MAX_AUTO_TAIL_SEC, total_tail)


def _trim_tail_silence(
    buf: AudioBuffer, min_samples: int, threshold_db: float = -80.0
) -> int:
    """Return final sample count >= ``min_samples`` trimming silence below ``threshold_db``."""
    n = int(buf.num_samples)
    if n <= min_samples:
        return n
    thresh = 10.0 ** (threshold_db / 20.0)
    tail = np.max(np.abs(buf.data[:, min_samples:]), axis=0)
    active = np.flatnonzero(tail > thresh)
    if active.size == 0:
        return min_samples
    return min(n, min_samples + int(active[-1]) + 1)


class _SessionRenderMixin(_SessionMixinHost):
    """Internal Session mixin."""

    @overload
    def render(
        self,
        out_dir: str | Path,
        *,
        target_lufs: float | None = None,
        ceiling_dbtp: float | None = None,
        delivery_preset: str | DeliveryPreset | None = None,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        bypass_mastering: bool = False,
        post_master_fx: FXChain | None = None,
        save_bus_stems: bool | Sequence[str] = False,
        write_report: bool = False,
        write_stem_diagnostics: bool = False,
        report_curve_mode: CurveMode = "full",
        export_m4a: bool = False,
        m4a_bitrate: str = "320k",
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        mix_subtype: str = "PCM_24",
        stem_subtype: str = "PCM_24",
        wav_subtype: str | None = None,
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
        clip_guard: ClipGuard = "warn",
        exports: ExportConfig | Sequence[ExportConfig] | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        include_metadata: bool = True,
        preserve_tail: bool = False,
        tail_sec: float | None = None,
        variants: Sequence[MixVariant] | None = None,
        on_progress: Callable[[RenderProgressEvent], Any] | None = None,
        dry_run: Literal[False] = False,
    ) -> RenderBundle: ...

    @overload
    def render(
        self,
        out_dir: str | Path | None = None,
        *,
        target_lufs: float | None = None,
        ceiling_dbtp: float | None = None,
        delivery_preset: str | DeliveryPreset | None = None,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        bypass_mastering: bool = False,
        post_master_fx: FXChain | None = None,
        save_bus_stems: bool | Sequence[str] = False,
        write_report: bool = False,
        write_stem_diagnostics: bool = False,
        report_curve_mode: CurveMode = "full",
        export_m4a: bool = False,
        m4a_bitrate: str = "320k",
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        mix_subtype: str = "PCM_24",
        stem_subtype: str = "PCM_24",
        wav_subtype: str | None = None,
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
        clip_guard: ClipGuard = "warn",
        exports: ExportConfig | Sequence[ExportConfig] | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        include_metadata: bool = True,
        preserve_tail: bool = False,
        tail_sec: float | None = None,
        variants: Sequence[MixVariant] | None = None,
        on_progress: Callable[[RenderProgressEvent], Any] | None = None,
        dry_run: Literal[True],
    ) -> ValidationReport: ...

    def render(
        self,
        out_dir: str | Path | None = None,
        *,
        target_lufs: float | None = None,
        ceiling_dbtp: float | None = None,
        delivery_preset: str | DeliveryPreset | None = None,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        bypass_mastering: bool = False,
        post_master_fx: FXChain | None = None,
        save_bus_stems: bool | Sequence[str] = False,
        write_report: bool = False,
        write_stem_diagnostics: bool = False,
        report_curve_mode: CurveMode = "full",
        export_m4a: bool = False,
        m4a_bitrate: str = "320k",
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        mix_subtype: str = "PCM_24",
        stem_subtype: str = "PCM_24",
        wav_subtype: str | None = None,
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
        clip_guard: ClipGuard = "warn",
        exports: ExportConfig | Sequence[ExportConfig] | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        include_metadata: bool = True,
        preserve_tail: bool = False,
        tail_sec: float | None = None,
        variants: Sequence[MixVariant] | None = None,
        on_progress: Callable[[RenderProgressEvent], Any] | None = None,
        dry_run: bool = False,
    ) -> RenderBundle | ValidationReport:
        """Render all tracks, buses, aux returns, automation, sidechains, and master bus.

        Runs ``self.validate(...)`` before any DSP, Faust compilation, or file staging.
        When ``dry_run=True``, returns the :class:`ValidationReport` immediately without
        rendering audio or touching ``out_dir``.

        ``master_chain`` (or passing an ``FXChain`` via ``master_look``) supplies a
        custom pre-limiter mastering chain (e.g. from ``build_master_look_chain`` or
        ``build_master_chain``). ``bypass_mastering=True`` skips ``master_bus``
        completely while keeping ``master_fx``, stems, reports, and atomic staging.
        ``post_master_fx`` (kwarg overrides the ``Session.post_master_fx`` field) runs
        *after* LUFS/true-peak mastering -- e.g. ``FXChain().hard_cut(...)`` to gate
        reverb/limiter tails to exact digital silence. The final mix is checked again
        and attenuated if a post-master stage or master strip modulation raises the
        true peak above the ceiling (unless ``bypass_mastering=True``).
        ``mix_subtype`` (or legacy alias ``wav_subtype``) and ``stem_subtype`` control
        the WAV encoding subtype, while ``dither``, ``dither_seed``, and ``clip_guard``
        control integer PCM dithering and clip handling.
        ``exports`` and ``metadata`` enable multi-format export (WAV, FLAC, OGG, MP3,
        M4A) with embedded tags.
        ``save_bus_stems`` writes submix/aux returns to ``<out_dir>/bus_stems/``.
        Outputs are staged in a temporary directory and atomically ``os.replace``-d
        into place with rollback on failure.
        """
        progress_lock = threading.Lock()
        total_stages = 5 if variants else 4

        def _emit(
            stage: str,
            completed: int,
            total_steps: int,
            message: str,
            detail: str | None = None,
        ) -> None:
            if on_progress is None:
                return
            evt = RenderProgressEvent(
                stage=stage,
                completed=completed,
                total=total_steps,
                message=message,
                item=detail,
            )
            with progress_lock:
                on_progress(evt)

        _emit("validate", 0, total_stages, "Validating session")
        effective_post = (
            post_master_fx if post_master_fx is not None else self.post_master_fx
        )

        validation = self.validate(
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
            wav_subtype=wav_subtype,
            dither=dither,
            clip_guard=clip_guard,
            exports=exports,
            metadata=metadata,
            include_metadata=include_metadata,
            tail_sec=tail_sec,
            variants=variants,
        )
        if dry_run:
            return validation
        validation.raise_for_errors()
        if out_dir is None:
            raise ValueError("out_dir is required when dry_run=False")

        plan = resolve_render_plan(
            self,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            delivery_preset=delivery_preset,
            master_look=master_look,
            master_chain=master_chain,
            bypass_mastering=bypass_mastering,
            post_master_fx=effective_post,
            save_bus_stems=save_bus_stems,
            mix_subtype=mix_subtype,
            stem_subtype=stem_subtype,
            wav_subtype=wav_subtype,
            dither=dither,
            clip_guard=clip_guard,
            preserve_tail=preserve_tail,
            tail_sec=tail_sec,
            variants=variants,
        )
        effective_mix_subtype = plan.effective_mix_subtype
        norm_dither = plan.norm_dither
        resolved_look = plan.resolved_look
        effective_master_chain = plan.effective_master_chain
        effective_post = plan.effective_post_master_fx

        use_multi_export = exports is not None or metadata is not None
        mix_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []
        stem_export_plan: list[
            tuple[str, str, ExportConfig, ExportMetadata | None]
        ] = []
        bus_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []
        if use_multi_export:
            mix_export_plan, stem_export_plan, bus_export_plan = (
                self._resolve_export_plan(
                    exports=exports,
                    export_m4a=export_m4a,
                    m4a_bitrate=m4a_bitrate,
                    m4a_codec=m4a_codec,
                    m4a_max_peak_dbfs=m4a_max_peak_dbfs,
                    mix_subtype=effective_mix_subtype,
                    stem_subtype=stem_subtype,
                    clip_guard=clip_guard,
                    dither=norm_dither,
                    dither_seed=dither_seed,
                    metadata=metadata,
                    include_metadata=include_metadata,
                )
            )
            for _, _, cfg, _ in (*mix_export_plan, *stem_export_plan, *bus_export_plan):
                if cfg.format == ExportFormat.M4A:
                    validate_m4a_export(
                        bitrate=str(cfg.resolved_quality or m4a_bitrate),
                        codec=cfg.m4a_codec,
                        max_peak_dbfs=cfg.m4a_max_peak_dbfs,
                    )

        tl = self.timeline
        mod_entries = self._collect_modulation_entries(
            tl, post_master_fx=effective_post
        )
        bus_order = self._bus_order(tl, entries=mod_entries)

        out_root = Path(out_dir)
        stems_dir = out_root / "stems"
        self._ensure_frozen_tracks_fresh()
        total = self.total_samples

        # Compute optional tail duration (#7)
        if plan.tail_sec is not None:
            resolved_tail_sec = float(plan.tail_sec)
        elif plan.preserve_tail:
            track_tail = max(
                (_estimate_chain_tail_sec(t.fx) for t in self.tracks.values()),
                default=0.0,
            )
            bus_tail = max(
                (_estimate_chain_tail_sec(b.fx) for b in self.buses.values()),
                default=0.0,
            )
            master_tail = _estimate_chain_tail_sec(
                self.master_fx
            ) + _estimate_chain_tail_sec(effective_post)
            resolved_tail_sec = min(
                _MAX_AUTO_TAIL_SEC, max(track_tail, bus_tail) + master_tail
            )
        else:
            resolved_tail_sec = 0.0
        tail_samples = (
            math.ceil(resolved_tail_sec * SAMPLE_RATE) if resolved_tail_sec > 0.0 else 0
        )
        render_total = total + tail_samples

        _emit("mix_graph", 1, total_stages, "Rendering mix graph")
        captured_curves: dict[str, Any] = {}
        mix_raw, rendered_stems, rendered_buses = self._render_mix_graph(
            tl,
            render_total,
            bus_order=bus_order,
            mod_entries=mod_entries,
            post_master_fx=effective_post,
            out_curves=captured_curves,
        )
        param_curves: dict[tuple[Any, ...], np.ndarray] = captured_curves.get(
            "param", {}
        )
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = (
            captured_curves.get("fx", {})
        )

        # 5b. Iterative LUFS & 8x True-Peak Mastering + Master Strip + Post-Master FX
        _emit("mastering", 2, total_stages, "Mastering mix")
        pipeline = MasterPipeline(
            target_lufs=plan.target_lufs,
            ceiling_dbtp=plan.ceiling_dbtp,
            master_look=resolved_look,
            master_chain=effective_master_chain,
            master_width=self.master_width,
            master_gain_db=self.master_gain_db,
            post_master_fx=effective_post,
            bypass_mastering=plan.bypass_mastering,
        )
        custom_master_bus = (
            master_bus if master_bus is not _DEFAULT_MASTER_BUS else None
        )
        mix_mastered, master_true_peak = pipeline.process_with_true_peak(
            mix_raw,
            width_curve=param_curves.get(("master", "master", "width", None)),
            gain_db_curve=param_curves.get(("master", "master", "gain_db", None)),
            post_fx_curves=self._fx_curves_for(fx_curves, "post_master", "post_master"),
            timeline=tl,
            master_bus_fn=custom_master_bus,
            warning_stacklevel=4,
            lufs_measure_samples=total if tail_samples > 0 else None,
        )

        # Trim trailing digital silence below -80 dBFS when preserve_tail=True without explicit tail_sec
        if plan.preserve_tail and plan.tail_sec is None and tail_samples > 0:
            trimmed_len = _trim_tail_silence(mix_mastered, total, threshold_db=-80.0)
            if trimmed_len < mix_mastered.num_samples:
                mix_mastered = mix_mastered.pad_or_trim(trimmed_len)
                rendered_stems = {
                    k: v.pad_or_trim(trimmed_len) for k, v in rendered_stems.items()
                }
                rendered_buses = {
                    k: v.pad_or_trim(trimmed_len) for k, v in rendered_buses.items()
                }

        _emit("export", 3, total_stages, "Exporting audio and reports")

        published = _stage_and_publish_render_outputs(
            out_root=out_root,
            stems_dir=stems_dir,
            mix_mastered=mix_mastered,
            rendered_stems=rendered_stems,
            rendered_buses=rendered_buses,
            save_bus_stems=save_bus_stems,
            write_report=write_report,
            write_stem_diagnostics=write_stem_diagnostics,
            report_curve_mode=report_curve_mode,
            master_true_peak=master_true_peak,
            export_m4a=export_m4a,
            m4a_bitrate=m4a_bitrate,
            m4a_codec=m4a_codec,
            m4a_max_peak_dbfs=m4a_max_peak_dbfs,
            effective_mix_subtype=effective_mix_subtype,
            stem_subtype=stem_subtype,
            norm_dither=norm_dither,
            dither_seed=dither_seed,
            clip_guard=clip_guard,
            use_multi_export=use_multi_export,
            mix_export_plan=mix_export_plan,
            stem_export_plan=stem_export_plan,
            bus_export_plan=bus_export_plan,
        )
        mix_mastered = published.mix_mastered
        mix_path = published.mix_path
        bus_stems_dir = published.bus_stems_dir
        report_obj = published.report
        final_report_path = published.report_path
        final_m4a_path = published.mix_m4a_path
        report_diff_obj = published.report_diff
        final_report_diff_path = published.report_diff_path
        final_exports = published.exports
        final_stem_exports = published.stem_exports
        stem_reports_obj = published.stem_reports
        masking_matrix_obj = published.masking_matrix
        final_stem_diag_path = published.stem_diagnostics_path

        variant_bundles: dict[str, RenderBundle] = {}
        if plan.variants:
            _emit(
                "variants",
                4,
                total_stages,
                f"Rendering {len(plan.variants)} mix variant(s)",
            )
            variants_root = out_root / "variants"
            for var in plan.variants:
                orig_track_mutes = {k: t.mute for k, t in self.tracks.items()}
                orig_bus_mutes = {k: b.mute for k, b in self.buses.items()}
                try:
                    if var.include_tracks is not None:
                        inc = set(var.include_tracks)
                        for k, t in self.tracks.items():
                            if k not in inc:
                                t.mute = True
                    if var.exclude_tracks is not None:
                        for k in var.exclude_tracks:
                            if k in self.tracks:
                                self.tracks[k].mute = True
                    if var.mute_buses is not None:
                        for b in var.mute_buses:
                            if b in self.buses:
                                self.buses[b].mute = True
                    var_look = (
                        var.master_look if var.master_look is not None else master_look
                    )
                    var_chain = (
                        var.master_chain
                        if var.master_chain is not None
                        else master_chain
                    )
                    if var.master_chain is not None and var.master_look is None:
                        var_look = None
                    elif var.master_look is not None and var.master_chain is None:
                        var_chain = None
                    var_bundle = self.render(
                        variants_root / var.name,
                        target_lufs=var.target_lufs
                        if var.target_lufs is not None
                        else target_lufs,
                        ceiling_dbtp=var.ceiling_dbtp
                        if var.ceiling_dbtp is not None
                        else ceiling_dbtp,
                        delivery_preset=(
                            var.delivery_preset
                            if var.delivery_preset is not None
                            else delivery_preset
                        ),
                        master_look=var_look,
                        master_chain=var_chain,
                        bypass_mastering=(
                            var.bypass_mastering
                            if var.bypass_mastering is not None
                            else bypass_mastering
                        ),
                        post_master_fx=(
                            var.post_master_fx
                            if var.post_master_fx is not None
                            else effective_post
                        ),
                        save_bus_stems=save_bus_stems,
                        write_report=write_report,
                        write_stem_diagnostics=write_stem_diagnostics,
                        report_curve_mode=report_curve_mode,
                        export_m4a=export_m4a,
                        m4a_bitrate=m4a_bitrate,
                        m4a_codec=m4a_codec,
                        m4a_max_peak_dbfs=m4a_max_peak_dbfs,
                        mix_subtype=mix_subtype,
                        stem_subtype=stem_subtype,
                        wav_subtype=wav_subtype,
                        dither=dither,
                        dither_seed=dither_seed,
                        clip_guard=clip_guard,
                        exports=exports,
                        metadata=metadata,
                        include_metadata=include_metadata,
                        preserve_tail=preserve_tail,
                        tail_sec=tail_sec,
                        variants=None,
                        on_progress=None,
                        dry_run=False,
                    )
                    variant_bundles[var.name] = var_bundle
                finally:
                    for k, m in orig_track_mutes.items():
                        self.tracks[k].mute = m
                    for k, m in orig_bus_mutes.items():
                        self.buses[k].mute = m

        _emit("complete", total_stages, total_stages, "Render complete")

        return RenderBundle(
            mix=mix_mastered,
            stems=rendered_stems,
            mix_path=mix_path,
            stems_dir=stems_dir,
            bus_stems=rendered_buses,
            bus_stems_dir=bus_stems_dir,
            report=report_obj,
            report_path=final_report_path,
            mix_m4a_path=final_m4a_path,
            report_diff=report_diff_obj,
            report_diff_path=final_report_diff_path,
            exports=final_exports,
            stem_exports=final_stem_exports,
            stem_reports=stem_reports_obj,
            masking_matrix=masking_matrix_obj,
            stem_diagnostics_path=final_stem_diag_path,
            variants=variant_bundles,
        )
