"""Session mixin: _SessionRenderMixin."""

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np

from vibewhl.assembly._render_plan import TailMode, resolve_render_plan
from vibewhl.assembly._session_models import (
    _DEFAULT_MASTER_BUS,
    MixVariant,
    RenderBundle,
    RenderProgressEvent,
)
from vibewhl.assembly._session_render_export import (
    _embed_auto_wav_metadata_and_cues,
    _stage_and_publish_render_outputs,
)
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
    from vibewhl.assembly.session import Session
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


def _fold_tail_wrap(buf: AudioBuffer, total: int) -> AudioBuffer:
    """Fold samples beyond ``total`` modulo ``total`` back into ``[0, total)``."""
    if total <= 0 or buf.num_samples <= total:
        return buf.pad_or_trim(max(0, total))
    base = np.array(buf.data[:, :total], dtype=np.float32, copy=True)
    tail = buf.data[:, total:]
    tail_len = int(tail.shape[1])
    pos = 0
    while pos < tail_len:
        chunk = min(total, tail_len - pos)
        base[:, :chunk] += tail[:, pos : pos + chunk]
        pos += chunk
    return AudioBuffer(base, sample_rate=buf.sample_rate)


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
        limiter_backend: Literal["brickwall", "maximizer"] = "brickwall",
        maximizer_character: Literal["transparent", "punchy", "modern"] = "transparent",
        click_track: bool = False,
        click_gain_db: float = -6.0,
        count_in_bars: int = 0,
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
        tail_mode: TailMode | None = None,
        tail_sec: float | None = None,
        variants: Sequence[MixVariant] | None = None,
        sections: bool | Sequence[str] | None = None,
        section_preroll_beats: float = 0.0,
        stem_template: str | None = None,
        bus_stem_template: str | None = None,
        export_date: str | None = None,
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
        limiter_backend: Literal["brickwall", "maximizer"] = "brickwall",
        maximizer_character: Literal["transparent", "punchy", "modern"] = "transparent",
        click_track: bool = False,
        click_gain_db: float = -6.0,
        count_in_bars: int = 0,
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
        tail_mode: TailMode | None = None,
        tail_sec: float | None = None,
        variants: Sequence[MixVariant] | None = None,
        sections: bool | Sequence[str] | None = None,
        section_preroll_beats: float = 0.0,
        stem_template: str | None = None,
        bus_stem_template: str | None = None,
        export_date: str | None = None,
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
        limiter_backend: Literal["brickwall", "maximizer"] = "brickwall",
        maximizer_character: Literal["transparent", "punchy", "modern"] = "transparent",
        click_track: bool = False,
        click_gain_db: float = -6.0,
        count_in_bars: int = 0,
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
        tail_mode: TailMode | None = None,
        tail_sec: float | None = None,
        variants: Sequence[MixVariant] | None = None,
        sections: bool | Sequence[str] | None = None,
        section_preroll_beats: float = 0.0,
        stem_template: str | None = None,
        bus_stem_template: str | None = None,
        export_date: str | None = None,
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

        validated_fps: dict[str, tuple[int, str]] = {}
        prev_validated_fps: Any = getattr(
            self, "_last_validated_freeze_fingerprints", None
        )
        self._last_validated_freeze_fingerprints: Any = validated_fps
        try:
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
                preserve_tail=preserve_tail,
                tail_mode=tail_mode,
                tail_sec=tail_sec,
                variants=variants,
                sections=sections,
                section_preroll_beats=section_preroll_beats,
            )
        finally:
            self._last_validated_freeze_fingerprints = prev_validated_fps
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
            tail_mode=tail_mode,
            tail_sec=tail_sec,
            variants=variants,
            sections=sections,
            section_preroll_beats=section_preroll_beats,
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
                    export_date=export_date,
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

        # Compute optional tail duration (#7, #42)
        if plan.tail_mode == "cut":
            resolved_tail_sec = 0.0
        elif plan.tail_sec is not None:
            resolved_tail_sec = float(plan.tail_sec)
        elif plan.tail_mode in ("leave", "wrap") or plan.preserve_tail:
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
        base_graph_cache: dict[str, Any] | None = {} if plan.variants else None
        mix_raw, rendered_stems, rendered_buses = self._render_mix_graph(
            tl,
            render_total,
            bus_order=bus_order,
            mod_entries=mod_entries,
            post_master_fx=effective_post,
            out_curves=captured_curves,
            validated_fingerprints=validated_fps or None,
            out_cache=base_graph_cache,
        )
        # Preserve untrimmed references for variant reuse before silence trimming.
        base_mix_raw_untrimmed = mix_raw
        base_stems_untrimmed = rendered_stems
        base_buses_untrimmed = rendered_buses
        param_curves: dict[tuple[Any, ...], np.ndarray] = captured_curves.get(
            "param", {}
        )
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = (
            captured_curves.get("fx", {})
        )
        base_param_curves_untrimmed = param_curves
        base_fx_curves_untrimmed = fx_curves

        # Optional leading preroll trim for windowed section renders (#42)
        trim_lead = int(getattr(self, "_render_trim_leading_samples", 0) or 0)
        if trim_lead > 0 and trim_lead < total:
            active_total = total - trim_lead
            mix_raw = AudioBuffer(
                mix_raw.data[:, trim_lead:].copy(), sample_rate=mix_raw.sample_rate
            )
            rendered_stems = {
                k: AudioBuffer(v.data[:, trim_lead:].copy(), sample_rate=v.sample_rate)
                for k, v in rendered_stems.items()
            }
            rendered_buses = {
                k: AudioBuffer(v.data[:, trim_lead:].copy(), sample_rate=v.sample_rate)
                for k, v in rendered_buses.items()
            }
            param_curves = {k: arr[trim_lead:] for k, arr in param_curves.items()}
            fx_curves = {
                k: {pk: arr[trim_lead:] for pk, arr in pmap.items()}
                for k, pmap in fx_curves.items()
            }
        else:
            active_total = total

        # Pre-master modulo tail folding for loop-ready tail_mode='wrap' (#42)
        if plan.tail_mode == "wrap" and tail_samples > 0:
            mix_raw = _fold_tail_wrap(mix_raw, active_total)
            rendered_stems = {
                k: _fold_tail_wrap(v, active_total) for k, v in rendered_stems.items()
            }
            rendered_buses = {
                k: _fold_tail_wrap(v, active_total) for k, v in rendered_buses.items()
            }
            param_curves = {k: arr[:active_total] for k, arr in param_curves.items()}
            fx_curves = {
                k: {pk: arr[:active_total] for pk, arr in pmap.items()}
                for k, pmap in fx_curves.items()
            }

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
            limiter_backend=limiter_backend,
            maximizer_character=maximizer_character,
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
            lufs_measure_samples=(
                active_total
                if (tail_samples > 0 and plan.tail_mode != "wrap")
                else None
            ),
        )

        # Trim trailing digital silence below -80 dBFS when tail_mode='leave' without explicit tail_sec
        if plan.tail_mode == "leave" and plan.tail_sec is None and tail_samples > 0:
            trimmed_len = _trim_tail_silence(
                mix_mastered, active_total, threshold_db=-80.0
            )
            if trimmed_len < mix_mastered.num_samples:
                mix_mastered = mix_mastered.pad_or_trim(trimmed_len)
                rendered_stems = {
                    k: v.pad_or_trim(trimmed_len) for k, v in rendered_stems.items()
                }
                rendered_buses = {
                    k: v.pad_or_trim(trimmed_len) for k, v in rendered_buses.items()
                }

        ci_samples = 0
        if click_track or int(count_in_bars) > 0:
            from vibewhl.assembly._session_render_export import (
                _apply_post_click_ceiling_guard,
            )
            from vibewhl.core.metronome import (
                mix_click_track_into_audio,
                prepend_count_in,
            )

            mix_mastered, ci_samples = mix_click_track_into_audio(
                mix_mastered,
                tl,
                float(self.bars) * float(self.beats_per_bar),
                meter_map=self.meter_map,
                click_track=bool(click_track),
                click_gain_db=float(click_gain_db),
                count_in_bars=int(count_in_bars),
            )
            if not plan.bypass_mastering:
                mix_mastered, master_true_peak = _apply_post_click_ceiling_guard(
                    mix_mastered, float(plan.ceiling_dbtp)
                )
            else:
                master_true_peak = None
            if ci_samples > 0:
                rendered_stems = {
                    k: prepend_count_in(v, ci_samples)
                    for k, v in rendered_stems.items()
                }
                rendered_buses = {
                    k: prepend_count_in(v, ci_samples)
                    for k, v in rendered_buses.items()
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
            stem_template=stem_template,
            bus_stem_template=bus_stem_template,
            wildcard_project=self.title or "mix",
            wildcard_tempo=self.bpm,
            export_date=export_date,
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

        # Auto-embed key tag and section cue markers onto default mix.wav (#46)
        if not use_multi_export and include_metadata:
            _embed_auto_wav_metadata_and_cues(
                mix_path,
                self.playlist,
                tl,
                count_in_samples=ci_samples,
            )

        variant_bundles: dict[str, RenderBundle] = {}
        if plan.variants:
            from vibewhl.assembly._session_variants import render_session_variants

            _emit(
                "variants",
                4,
                total_stages,
                f"Rendering {len(plan.variants)} mix variant(s)",
            )
            variant_bundles = render_session_variants(
                cast("Session", self),
                plan=plan,
                tl=tl,
                total=total,
                render_total=render_total,
                out_root=out_root,
                mod_entries=mod_entries,
                bus_order=bus_order,
                effective_post=effective_post,
                base_mix_raw_untrimmed=base_mix_raw_untrimmed,
                base_stems_untrimmed=base_stems_untrimmed,
                base_buses_untrimmed=base_buses_untrimmed,
                base_graph_cache=base_graph_cache,
                param_curves=param_curves,
                fx_curves=fx_curves,
                validated_fps=validated_fps,
                custom_master_bus=custom_master_bus,
                target_lufs=target_lufs,
                ceiling_dbtp=ceiling_dbtp,
                delivery_preset=delivery_preset,
                master_look=master_look,
                master_chain=master_chain,
                bypass_mastering=bypass_mastering,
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
                preserve_tail=preserve_tail,
                tail_sec=tail_sec,
                use_multi_export=use_multi_export,
                mix_export_plan=mix_export_plan,
                stem_export_plan=stem_export_plan,
                bus_export_plan=bus_export_plan,
                estimate_chain_tail_sec=_estimate_chain_tail_sec,
                trim_tail_silence=_trim_tail_silence,
                export_date=export_date,
            )

        section_bundles: dict[str, RenderBundle] = {}
        if plan.sections:
            from vibewhl.assembly._session_sections import render_session_sections

            section_bundles = render_session_sections(
                self,  # type: ignore[arg-type]
                sections=plan.sections,
                section_preroll_beats=plan.section_preroll_beats,
                out_root=out_root,
                tl=tl,
                effective_master_chain=effective_master_chain,
                resolved_look=resolved_look,
                effective_post=effective_post,
                base_mix_raw_untrimmed=base_mix_raw_untrimmed,
                base_stems_untrimmed=base_stems_untrimmed,
                base_buses_untrimmed=base_buses_untrimmed,
                base_param_curves_untrimmed=base_param_curves_untrimmed,
                base_fx_curves_untrimmed=base_fx_curves_untrimmed,
                custom_master_bus=custom_master_bus,
                target_lufs=target_lufs,
                ceiling_dbtp=ceiling_dbtp,
                resolved_target_lufs=plan.target_lufs,
                resolved_ceiling_dbtp=plan.ceiling_dbtp,
                delivery_preset=delivery_preset,
                master_look=master_look,
                master_chain=master_chain,
                bypass_mastering=bypass_mastering,
                resolved_bypass_mastering=plan.bypass_mastering,
                save_bus_stems=save_bus_stems,
                write_report=write_report,
                write_stem_diagnostics=write_stem_diagnostics,
                report_curve_mode=report_curve_mode,
                export_m4a=export_m4a,
                m4a_bitrate=m4a_bitrate,
                m4a_codec=m4a_codec,
                m4a_max_peak_dbfs=m4a_max_peak_dbfs,
                mix_subtype=mix_subtype,
                effective_mix_subtype=effective_mix_subtype,
                stem_subtype=stem_subtype,
                wav_subtype=wav_subtype,
                dither=dither,
                norm_dither=norm_dither,
                dither_seed=dither_seed,
                clip_guard=clip_guard,
                exports=exports,
                metadata=metadata,
                include_metadata=include_metadata,
                preserve_tail=preserve_tail,
                tail_mode=tail_mode,
                resolved_tail_mode=plan.tail_mode,
                tail_sec=tail_sec,
                use_multi_export=use_multi_export,
                mix_export_plan=mix_export_plan,
                stem_export_plan=stem_export_plan,
                bus_export_plan=bus_export_plan,
                stem_template=stem_template,
                bus_stem_template=bus_stem_template,
                export_date=export_date,
            )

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
            sections=section_bundles,
        )
