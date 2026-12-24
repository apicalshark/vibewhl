"""Dedicated section export helper for ``Session.render(..., sections=True)``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.assembly._session_models import RenderBundle, _safe_stem_filename_map
from vibewhl.assembly._session_render_export import _stage_and_publish_render_outputs
from vibewhl.core.analysis import CurveMode
from vibewhl.core.buffer import AudioBuffer, ClipGuard
from vibewhl.core.dither import DitherMode
from vibewhl.core.export import ExportConfig, ExportMetadata
from vibewhl.core.timeline import Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import DeliveryPreset, MasterLook, MasterPipeline

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session


def _slice_audio_buffer(
    buf: AudioBuffer,
    start_sample: int,
    end_sample: int,
) -> AudioBuffer:
    """Slice ``buf`` over ``[start_sample, end_sample)`` with zero-padding if out of bounds."""
    target_len = max(1, int(end_sample) - int(start_sample))
    s0 = int(start_sample)
    s1 = s0 + target_len
    n = buf.num_samples
    if 0 <= s0 and s1 <= n:
        return AudioBuffer(buf.data[:, s0:s1].copy(), sample_rate=buf.sample_rate)

    out = np.zeros((2, target_len), dtype=np.float32)
    src_lo = max(0, s0)
    src_hi = min(n, s1)
    if src_hi > src_lo:
        dst_lo = src_lo - s0
        dst_hi = dst_lo + (src_hi - src_lo)
        out[:, dst_lo:dst_hi] = buf.data[:, src_lo:src_hi]
    return AudioBuffer(out, sample_rate=buf.sample_rate)


def _slice_curve(
    arr: np.ndarray,
    start_sample: int,
    end_sample: int,
) -> np.ndarray:
    """Slice a 1-D modulation curve over ``[start_sample, end_sample)``."""
    target_len = max(1, int(end_sample) - int(start_sample))
    s0 = int(start_sample)
    s1 = s0 + target_len
    n = int(arr.shape[0])
    if 0 <= s0 and s1 <= n:
        return np.ascontiguousarray(arr[s0:s1])

    fill_val = float(arr[-1]) if n > 0 else 0.0
    out = np.full(target_len, fill_val, dtype=arr.dtype)
    src_lo = max(0, s0)
    src_hi = min(n, s1)
    if src_hi > src_lo:
        dst_lo = src_lo - s0
        dst_hi = dst_lo + (src_hi - src_lo)
        out[dst_lo:dst_hi] = arr[src_lo:src_hi]
    return out


def _needs_isolated_section_tails(
    *,
    tail_mode: str | None,
    preserve_tail: bool,
    tail_sec: float | None,
) -> bool:
    """Return True when section exports require isolated post-section tail rendering."""
    if tail_mode in ("leave", "wrap"):
        return True
    if preserve_tail:
        return True
    return tail_sec is not None and float(tail_sec) > 0.0


def render_session_sections(
    session: Session,
    *,
    sections: Sequence[str],
    section_preroll_beats: float,
    out_root: Path,
    tl: Timeline,
    effective_master_chain: FXChain | None,
    resolved_look: MasterLook | None,
    effective_post: FXChain | None,
    base_mix_raw_untrimmed: AudioBuffer,
    base_stems_untrimmed: dict[str, AudioBuffer],
    base_buses_untrimmed: dict[str, AudioBuffer],
    base_param_curves_untrimmed: dict[tuple[Any, ...], np.ndarray],
    base_fx_curves_untrimmed: dict[tuple[str, str, int], dict[str, np.ndarray]],
    custom_master_bus: Callable[..., AudioBuffer] | None,
    target_lufs: float | None,
    ceiling_dbtp: float | None,
    resolved_target_lufs: float,
    resolved_ceiling_dbtp: float,
    delivery_preset: DeliveryPreset | str | None,
    master_look: MasterLook | str | FXChain | None,
    master_chain: FXChain | None,
    bypass_mastering: bool,
    resolved_bypass_mastering: bool,
    save_bus_stems: bool | Sequence[str],
    write_report: bool,
    write_stem_diagnostics: bool,
    report_curve_mode: CurveMode,
    export_m4a: bool,
    m4a_bitrate: str,
    m4a_codec: str,
    m4a_max_peak_dbfs: float | None,
    mix_subtype: str | None,
    effective_mix_subtype: str,
    stem_subtype: str,
    wav_subtype: str | None,
    dither: DitherMode | bool,
    norm_dither: DitherMode,
    dither_seed: Any,
    clip_guard: ClipGuard,
    exports: Any,
    metadata: ExportMetadata | Mapping[str, Any] | None,
    include_metadata: bool,
    preserve_tail: bool,
    tail_mode: Any,
    resolved_tail_mode: str | None,
    tail_sec: float | None,
    use_multi_export: bool,
    mix_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    stem_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    bus_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    stem_template: str | None = None,
    bus_stem_template: str | None = None,
    mix_filename_override: str | None = None,
    export_date: str | None = None,
) -> dict[str, RenderBundle]:
    """Export playlist sections by slicing pre-master full-song buffers when possible.

    For standard continuous ``sections=True`` exports (no isolated post-section tails),
    slices the already-rendered full-song pre-master mix, stem, bus, and modulation
    curve buffers, then runs per-section mastering and atomic staging without
    re-rendering the mix graph. Falls back to windowed preview rendering only when
    isolated post-section tails (``tail_mode`` in ``("leave", "wrap")``,
    ``preserve_tail=True``, or positive ``tail_sec``) are requested.
    """
    sec_by_name = {
        s.name: s for s in getattr(session.playlist.sections, "sections", ())
    }
    safe_sec_names = _safe_stem_filename_map(list(sections), "section-")
    sections_root = out_root / "sections"
    sections_root.mkdir(parents=True, exist_ok=True)

    isolated_tails = _needs_isolated_section_tails(
        tail_mode=resolved_tail_mode,
        preserve_tail=preserve_tail,
        tail_sec=tail_sec,
    )

    section_bundles: dict[str, RenderBundle] = {}
    for sec_name in sections:
        sec_obj = sec_by_name[sec_name]
        sec_start_beat = float(sec_obj.start_beat)
        sec_end_beat = float(sec_obj.end_beat)
        req_start_sample = int(tl.beats_to_samples(sec_start_beat))
        req_end_sample = int(tl.beats_to_samples(sec_end_beat))
        safe_dir_name = Path(safe_sec_names[sec_name]).stem
        sec_out_dir = sections_root / safe_dir_name

        if isolated_tails:
            preroll = min(float(section_preroll_beats), sec_start_beat)
            render_start_beat = sec_start_beat - preroll
            render_start_sample = int(tl.beats_to_samples(render_start_beat))
            window_total_samples = max(1, req_end_sample - render_start_sample)
            win_sess = session._build_preview_session(  # type: ignore[attr-defined]
                tl_orig=tl,
                render_start_beat=render_start_beat,
                render_end_beat=sec_end_beat,
                render_start_sample=render_start_sample,
                req_end_sample=req_end_sample,
                window_total_samples=window_total_samples,
                needed_tracks=set(session.tracks),
                needed_buses=set(session.buses),
                clear_solo=False,
                post_master_fx=effective_post,
            )
            preroll_samples = max(0, req_start_sample - render_start_sample)
            if preroll_samples > 0:
                win_sess._render_trim_leading_samples = preroll_samples
            section_bundles[sec_name] = win_sess.render(
                sec_out_dir,
                target_lufs=target_lufs,
                ceiling_dbtp=ceiling_dbtp,
                delivery_preset=delivery_preset,
                master_look=master_look,
                master_chain=master_chain,
                bypass_mastering=bypass_mastering,
                post_master_fx=effective_post,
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
                tail_mode=tail_mode,
                tail_sec=tail_sec,
                variants=None,
                sections=None,
                on_progress=None,
                dry_run=False,
            )
            continue

        # Fast continuous path: slice pre-master full-song buffers and curves.
        sec_mix_raw = _slice_audio_buffer(
            base_mix_raw_untrimmed, req_start_sample, req_end_sample
        )
        sec_stems = {
            k: _slice_audio_buffer(v, req_start_sample, req_end_sample)
            for k, v in base_stems_untrimmed.items()
        }
        sec_buses = {
            k: _slice_audio_buffer(v, req_start_sample, req_end_sample)
            for k, v in base_buses_untrimmed.items()
        }
        sec_param_curves = {
            k: _slice_curve(arr, req_start_sample, req_end_sample)
            for k, arr in base_param_curves_untrimmed.items()
        }
        sec_fx_curves = {
            k: {
                pk: _slice_curve(arr, req_start_sample, req_end_sample)
                for pk, arr in pmap.items()
            }
            for k, pmap in base_fx_curves_untrimmed.items()
        }

        sec_pipeline = MasterPipeline(
            target_lufs=resolved_target_lufs,
            ceiling_dbtp=resolved_ceiling_dbtp,
            master_look=resolved_look,
            master_chain=effective_master_chain,
            master_width=session.master_width,
            master_gain_db=session.master_gain_db,
            post_master_fx=effective_post,
            bypass_mastering=resolved_bypass_mastering,
        )
        sec_mix_mastered, sec_true_peak = sec_pipeline.process_with_true_peak(
            sec_mix_raw,
            width_curve=sec_param_curves.get(("master", "master", "width", None)),
            gain_db_curve=sec_param_curves.get(("master", "master", "gain_db", None)),
            post_fx_curves=session._fx_curves_for(
                sec_fx_curves, "post_master", "post_master"
            ),
            timeline=tl,
            master_bus_fn=custom_master_bus,
            warning_stacklevel=4,
            lufs_measure_samples=None,
        )

        sec_stems_dir = sec_out_dir / "stems"
        sec_published = _stage_and_publish_render_outputs(
            out_root=sec_out_dir,
            stems_dir=sec_stems_dir,
            mix_mastered=sec_mix_mastered,
            rendered_stems=sec_stems,
            rendered_buses=sec_buses,
            save_bus_stems=save_bus_stems,
            write_report=write_report,
            write_stem_diagnostics=write_stem_diagnostics,
            report_curve_mode=report_curve_mode,
            master_true_peak=sec_true_peak,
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
            mix_filename_override=mix_filename_override,
            wildcard_project=session.title or "mix",
            wildcard_tempo=session.bpm,
            export_date=export_date,
        )
        section_bundles[sec_name] = RenderBundle(
            mix=sec_published.mix_mastered,
            stems=sec_stems,
            mix_path=sec_published.mix_path,
            stems_dir=sec_stems_dir,
            bus_stems=sec_buses,
            bus_stems_dir=sec_published.bus_stems_dir,
            report=sec_published.report,
            report_path=sec_published.report_path,
            mix_m4a_path=sec_published.mix_m4a_path,
            report_diff=sec_published.report_diff,
            report_diff_path=sec_published.report_diff_path,
            exports=sec_published.exports,
            stem_exports=sec_published.stem_exports,
            stem_reports=sec_published.stem_reports,
            masking_matrix=sec_published.masking_matrix,
            stem_diagnostics_path=sec_published.stem_diagnostics_path,
            variants={},
            sections={},
        )

    return section_bundles
