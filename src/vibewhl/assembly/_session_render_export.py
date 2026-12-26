"""Internal atomic staging and publishing helpers for Session.render."""

from __future__ import annotations

import functools
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from vibewhl.assembly._session_models import (
    _resolve_contained_stem_path,
    _safe_stem_filename_map,
)
from vibewhl.core.analysis import (
    ISO_THIRD_OCTAVE_CENTERS_HZ,
    AudioAnalysisReport,
    CurveMode,
    ReportDiff,
    StemDiagnostics,
    StemMaskingEntry,
    _compute_single_stem_diagnostics,
    _compute_stem_masking_matrix,
    analyze_audio,
    compare_reports,
)
from vibewhl.core.buffer import (
    AudioBuffer,
    ClipGuard,
    compute_m4a_peak_trim_db,
)
from vibewhl.core.dither import DitherMode
from vibewhl.core.export import (
    ExportBatchItem,
    ExportConfig,
    ExportFormat,
    ExportMetadata,
    export_buffer_batch,
)


@dataclass(frozen=True)
class _PublishedRenderOutputs:
    """Published file paths and analysis artifacts from atomic render staging."""

    mix_mastered: AudioBuffer
    mix_path: Path
    bus_stems_dir: Path | None
    report: AudioAnalysisReport | None
    report_path: Path | None
    mix_m4a_path: Path | None
    report_diff: ReportDiff | None
    report_diff_path: Path | None
    exports: dict[str, Path]
    stem_exports: dict[str, dict[str, Path]]
    stem_reports: dict[str, StemDiagnostics]
    masking_matrix: list[StemMaskingEntry]
    stem_diagnostics_path: Path | None


def _stage_and_publish_render_outputs(
    *,
    out_root: Path,
    stems_dir: Path,
    mix_mastered: AudioBuffer,
    rendered_stems: dict[str, AudioBuffer],
    rendered_buses: dict[str, AudioBuffer],
    save_bus_stems: bool | Sequence[str],
    write_report: bool,
    write_stem_diagnostics: bool,
    report_curve_mode: CurveMode,
    master_true_peak: float | None,
    export_m4a: bool,
    m4a_bitrate: str,
    m4a_codec: str,
    m4a_max_peak_dbfs: float | None,
    effective_mix_subtype: str,
    stem_subtype: str,
    norm_dither: DitherMode,
    dither_seed: Any,
    clip_guard: ClipGuard,
    use_multi_export: bool,
    mix_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    stem_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    bus_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    stem_template: str | None = None,
    bus_stem_template: str | None = None,
    mix_filename_override: str | None = None,
    wildcard_project: str = "mix",
    wildcard_tempo: float = 120.0,
    wildcard_variant: str = "",
    export_date: str | None = None,
) -> _PublishedRenderOutputs:
    """Stage stems, mix outputs, and reports concurrently and publish atomically."""
    out_root.mkdir(parents=True, exist_ok=True)
    bus_stems_dir: Path | None = out_root / "bus_stems" if save_bus_stems else None
    final_report_path: Path | None = out_root / "report.json" if write_report else None
    prev_report_data: dict[str, Any] | None = None
    if final_report_path is not None and final_report_path.exists():
        try:
            loaded_prev = json.loads(final_report_path.read_text(encoding="utf-8"))
            if isinstance(loaded_prev, dict):
                prev_report_data = loaded_prev
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            prev_report_data = None

    # Mark mix_mastered read-only (zero-copy) so concurrent exporters share
    # any cached (N, 2) transpose safely.
    mix_mastered = mix_mastered.as_readonly()

    primary_m4a_cfg: ExportConfig | None = None
    if use_multi_export:
        final_exports: dict[str, Path] = {
            key: out_root / filename for key, filename, _, _ in mix_export_plan
        }
        wav_paths = [
            out_root / filename
            for _, filename, cfg, _ in mix_export_plan
            if cfg.format == ExportFormat.WAV
        ]
        m4a_entries = [
            (out_root / filename, cfg)
            for _, filename, cfg, _ in mix_export_plan
            if cfg.format == ExportFormat.M4A
        ]
        final_mix_path = (
            wav_paths[0] if wav_paths else (out_root / mix_export_plan[0][1])
        )
        final_m4a_path: Path | None = m4a_entries[0][0] if m4a_entries else None
        primary_m4a_cfg = m4a_entries[0][1] if m4a_entries else None
    else:
        final_mix_path = out_root / (mix_filename_override or "mix.wav")
        final_m4a_path = out_root / "mix.m4a" if export_m4a else None
        final_exports = {"wav": final_mix_path}
        if final_m4a_path is not None:
            final_exports["m4a"] = final_m4a_path

    if final_m4a_path is not None:
        resolved_m4a_max_peak = (
            primary_m4a_cfg.m4a_max_peak_dbfs
            if primary_m4a_cfg is not None
            else m4a_max_peak_dbfs
        )
        resolved_m4a_sr = (
            primary_m4a_cfg.sample_rate
            if primary_m4a_cfg is not None
            else mix_mastered.sample_rate
        )
        m4a_trim_db: float | None = compute_m4a_peak_trim_db(
            mix_mastered,
            resolved_m4a_max_peak,
            sample_rate=resolved_m4a_sr,
        )
    else:
        m4a_trim_db = None

    report_obj: AudioAnalysisReport | None = None
    report_diff_obj: ReportDiff | None = None
    final_report_diff_path: Path | None = None
    final_stem_exports: dict[str, dict[str, Path]] = {}
    stem_reports_obj: dict[str, StemDiagnostics] = {}
    masking_matrix_obj: list[StemMaskingEntry] = []
    final_stem_diag_path: Path | None = (
        out_root / "stem_diagnostics.json" if write_stem_diagnostics else None
    )

    with tempfile.TemporaryDirectory(
        prefix=".render-stage-", dir=out_root
    ) as staging_root:
        stage_path = Path(staging_root)
        staged_stems_dir = stage_path / "stems"
        staged_stems_dir.mkdir()
        if stem_template:
            from vibewhl.core._wildcards import (
                WildcardContext,
                format_bitdepth,
                resolve_wildcard_template,
            )

            stem_filenames = {
                s_name: resolve_wildcard_template(
                    stem_template,
                    WildcardContext(
                        project=wildcard_project,
                        track=s_name,
                        variant=wildcard_variant,
                        tempo=wildcard_tempo,
                        date=export_date or "",
                        format="wav",
                        samplerate=mix_mastered.sample_rate,
                        bitdepth=format_bitdepth(stem_subtype),
                    ),
                    root_dir=staged_stems_dir,
                    default_ext=".wav",
                )
                for s_name in rendered_stems
            }
        else:
            stem_filenames = _safe_stem_filename_map(list(rendered_stems), "stem-")

        staged_bus_dir: Path | None = None
        selected_bus_names: list[str] = []
        bus_filenames: dict[str, str] = {}
        if save_bus_stems and bus_stems_dir is not None:
            if isinstance(save_bus_stems, str):
                selected = {save_bus_stems}
            elif isinstance(save_bus_stems, Sequence):
                selected = {str(n) for n in save_bus_stems}
            else:
                selected = set(rendered_buses)
            staged_bus_dir = stage_path / "bus_stems"
            staged_bus_dir.mkdir()
            selected_bus_names = [
                b_name for b_name in rendered_buses if b_name in selected
            ]
            if bus_stem_template:
                from vibewhl.core._wildcards import (
                    WildcardContext,
                    format_bitdepth,
                    resolve_wildcard_template,
                )

                bus_filenames = {
                    b_name: resolve_wildcard_template(
                        bus_stem_template,
                        WildcardContext(
                            project=wildcard_project,
                            bus=b_name,
                            variant=wildcard_variant,
                            tempo=wildcard_tempo,
                            date=export_date or "",
                            format="wav",
                            samplerate=mix_mastered.sample_rate,
                            bitdepth=format_bitdepth(stem_subtype),
                        ),
                        root_dir=staged_bus_dir,
                        default_ext=".wav",
                    )
                    for b_name in selected_bus_names
                }
            else:
                bus_filenames = _safe_stem_filename_map(selected_bus_names, "bus-")

        staged_report: Path | None = (
            stage_path / "report.json" if final_report_path is not None else None
        )
        staged_report_diff: Path | None = None
        staged_stem_diag: Path | None = (
            stage_path / "stem_diagnostics.json"
            if final_stem_diag_path is not None
            else None
        )

        export_tasks: list[Callable[[], Any]] = []
        # Mix files to publish: list of (staged_path, final_path)
        staged_mix_files: list[tuple[Path, Path]] = []
        tmp_mix_path: Path | None = None

        if not use_multi_export:
            use_default_wav_opts = (
                clip_guard == "warn" and norm_dither == "auto" and dither_seed == 0
            )
            for s_name, stem in rendered_stems.items():
                fname = stem_filenames[s_name]
                stem_path = _resolve_contained_stem_path(staged_stems_dir, fname)
                final_stem_exports[s_name] = {"wav": stems_dir / fname}
                if use_default_wav_opts and stem_subtype == "PCM_24":
                    export_tasks.append(functools.partial(stem.save_wav, stem_path))
                else:
                    export_tasks.append(
                        functools.partial(
                            stem.save_wav,
                            stem_path,
                            subtype=stem_subtype,
                            clip_guard=clip_guard,
                            dither=norm_dither,
                            dither_seed=dither_seed,
                        )
                    )
            if staged_bus_dir is not None:
                for b_name in selected_bus_names:
                    b_buf = rendered_buses[b_name]
                    bus_path = _resolve_contained_stem_path(
                        staged_bus_dir, bus_filenames[b_name]
                    )
                    if use_default_wav_opts and stem_subtype == "PCM_24":
                        export_tasks.append(functools.partial(b_buf.save_wav, bus_path))
                    else:
                        export_tasks.append(
                            functools.partial(
                                b_buf.save_wav,
                                bus_path,
                                subtype=stem_subtype,
                                clip_guard=clip_guard,
                                dither=norm_dither,
                                dither_seed=dither_seed,
                            )
                        )
            tmp_fd, tmp_name = tempfile.mkstemp(
                prefix=".mix-", suffix=".wav", dir=str(out_root)
            )
            os.close(tmp_fd)
            tmp_mix_path = Path(tmp_name)
            staged_mix_files.append((tmp_mix_path, final_mix_path))
            if use_default_wav_opts and effective_mix_subtype == "PCM_24":
                export_tasks.append(
                    functools.partial(mix_mastered.save_wav, tmp_mix_path)
                )
            else:
                export_tasks.append(
                    functools.partial(
                        mix_mastered.save_wav,
                        tmp_mix_path,
                        subtype=effective_mix_subtype,
                        clip_guard=clip_guard,
                        dither=norm_dither,
                        dither_seed=dither_seed,
                    )
                )
            if final_m4a_path is not None:
                staged_m4a = stage_path / "mix.m4a"
                staged_mix_files.append((staged_m4a, final_m4a_path))
                export_tasks.append(
                    functools.partial(
                        mix_mastered.save_m4a,
                        staged_m4a,
                        bitrate=m4a_bitrate,
                        codec=m4a_codec,
                        max_peak_dbfs=m4a_max_peak_dbfs,
                    )
                )
        else:
            for s_name, stem in rendered_stems.items():
                base_stem = Path(stem_filenames[s_name]).stem
                per_stem: dict[str, Path] = {}
                stem_batch_items: list[ExportBatchItem] = []
                for fmt_key, suffix, cfg, eff_meta in stem_export_plan:
                    fname = f"{base_stem}{suffix}"
                    stem_path = _resolve_contained_stem_path(staged_stems_dir, fname)
                    per_stem[fmt_key] = stems_dir / fname
                    stem_batch_items.append(
                        ExportBatchItem(path=stem_path, config=cfg, metadata=eff_meta)
                    )
                if stem_batch_items:
                    export_tasks.append(
                        functools.partial(export_buffer_batch, stem, stem_batch_items)
                    )
                final_stem_exports[s_name] = per_stem

            if staged_bus_dir is not None:
                for b_name in selected_bus_names:
                    b_buf = rendered_buses[b_name]
                    base_bus = Path(bus_filenames[b_name]).stem
                    bus_batch_items: list[ExportBatchItem] = []
                    for _, suffix, cfg, eff_meta in bus_export_plan:
                        fname = f"{base_bus}{suffix}"
                        bus_path = _resolve_contained_stem_path(staged_bus_dir, fname)
                        bus_batch_items.append(
                            ExportBatchItem(
                                path=bus_path, config=cfg, metadata=eff_meta
                            )
                        )
                    if bus_batch_items:
                        export_tasks.append(
                            functools.partial(
                                export_buffer_batch, b_buf, bus_batch_items
                            )
                        )

            mix_batch_items: list[ExportBatchItem] = []
            for _, filename, cfg, eff_meta in mix_export_plan:
                staged_file = stage_path / filename
                final_file = out_root / filename
                staged_mix_files.append((staged_file, final_file))
                mix_batch_items.append(
                    ExportBatchItem(path=staged_file, config=cfg, metadata=eff_meta)
                )
            if mix_batch_items:
                from vibewhl.assembly._session_export import (
                    _export_mix_batch_with_sidecars,
                )

                export_tasks.append(
                    functools.partial(
                        _export_mix_batch_with_sidecars,
                        mix_mastered,
                        mix_batch_items,
                        stage_path,
                        out_root,
                        staged_mix_files,
                    )
                )

        def _stage_report() -> tuple[
            AudioAnalysisReport, ReportDiff | None, Path | None
        ]:
            rep = analyze_audio(mix_mastered, true_peak_dbtp=master_true_peak)
            if m4a_trim_db is not None:
                rep = replace(rep, m4a_trim_db=m4a_trim_db)
            assert staged_report is not None
            staged_report.write_text(
                rep.to_json(curve_mode=report_curve_mode) + "\n",
                encoding="utf-8",
            )
            diff_obj: ReportDiff | None = None
            diff_stage_path: Path | None = None
            if prev_report_data is not None:
                try:
                    diff_obj = compare_reports(prev_report_data, rep)
                    diff_stage_path = stage_path / "report_diff.json"
                    diff_stage_path.write_text(
                        diff_obj.to_json() + "\n",
                        encoding="utf-8",
                    )
                except (OSError, ValueError, TypeError, KeyError):
                    diff_obj = None
                    diff_stage_path = None
            return rep, diff_obj, diff_stage_path

        stem_diag_items: list[
            tuple[str, str, AudioBuffer, Literal["track", "bus"]]
        ] = []
        if staged_stem_diag is not None:
            stem_diag_items.extend(
                (name, name, buf, "track") for name, buf in rendered_stems.items()
            )
            seen_track_keys = set(rendered_stems.keys())
            for b_name, b_buf in rendered_buses.items():
                key = f"bus:{b_name}" if b_name in seen_track_keys else b_name
                stem_diag_items.append((key, b_name, b_buf, "bus"))

        def _write_staged_stem_diagnostics(
            s_reps: dict[str, StemDiagnostics],
        ) -> tuple[dict[str, StemDiagnostics], list[StemMaskingEntry]]:
            m_mat = _compute_stem_masking_matrix(list(rendered_stems.keys()), s_reps)
            payload = {
                "third_octave_centers_hz": list(ISO_THIRD_OCTAVE_CENTERS_HZ),
                "stems": {k: v.to_dict() for k, v in s_reps.items()},
                "masking_matrix": [m.to_dict() for m in m_mat],
            }
            assert staged_stem_diag is not None
            staged_stem_diag.write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            return s_reps, m_mat

        try:
            total_tasks = (
                len(export_tasks)
                + (1 if staged_report is not None else 0)
                + len(stem_diag_items)
            )
            if total_tasks <= 1:
                for task in export_tasks:
                    task()
                if staged_report is not None:
                    report_obj, report_diff_obj, staged_report_diff = _stage_report()
                if staged_stem_diag is not None:
                    s_reps: dict[str, StemDiagnostics] = {
                        key: _compute_single_stem_diagnostics(stem_name, buf, kind=kind)
                        for key, stem_name, buf, kind in stem_diag_items
                    }
                    stem_reports_obj, masking_matrix_obj = (
                        _write_staged_stem_diagnostics(s_reps)
                    )
            else:
                max_workers = min(total_tasks, min(8, os.cpu_count() or 4))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures: list[Future[Any]] = [
                        pool.submit(task) for task in export_tasks
                    ]
                    report_future: (
                        Future[
                            tuple[
                                AudioAnalysisReport,
                                ReportDiff | None,
                                Path | None,
                            ]
                        ]
                        | None
                    ) = (
                        pool.submit(_stage_report)
                        if staged_report is not None
                        else None
                    )
                    stem_diag_futures: list[tuple[str, Future[StemDiagnostics]]] = [
                        (
                            key,
                            pool.submit(
                                _compute_single_stem_diagnostics,
                                stem_name,
                                buf,
                                kind=kind,
                            ),
                        )
                        for key, stem_name, buf, kind in stem_diag_items
                    ]
                    all_futures: list[Future[Any]] = list(futures)
                    if report_future is not None:
                        all_futures.append(report_future)
                    all_futures.extend(fut for _, fut in stem_diag_futures)
                    try:
                        for fut in futures:
                            fut.result()
                        if report_future is not None:
                            (
                                report_obj,
                                report_diff_obj,
                                staged_report_diff,
                            ) = report_future.result()
                        if staged_stem_diag is not None:
                            s_reps = {
                                key: fut.result() for key, fut in stem_diag_futures
                            }
                            stem_reports_obj, masking_matrix_obj = (
                                _write_staged_stem_diagnostics(s_reps)
                            )
                    except BaseException:
                        for fut in all_futures:
                            fut.cancel()
                        raise

            if report_diff_obj is not None and staged_report_diff is not None:
                final_report_diff_path = out_root / "report_diff.json"

            if stems_dir.exists():
                staged_stems_dir.chmod(stat.S_IMODE(stems_dir.stat().st_mode))
            if (
                staged_bus_dir is not None
                and bus_stems_dir is not None
                and bus_stems_dir.exists()
            ):
                staged_bus_dir.chmod(stat.S_IMODE(bus_stems_dir.stat().st_mode))
            for staged_file, final_file in staged_mix_files:
                if final_file.exists():
                    staged_file.chmod(stat.S_IMODE(final_file.stat().st_mode))
                else:
                    staged_file.chmod(0o600)
            if (
                staged_report is not None
                and final_report_path is not None
                and final_report_path.exists()
            ):
                staged_report.chmod(stat.S_IMODE(final_report_path.stat().st_mode))
            if (
                staged_stem_diag is not None
                and final_stem_diag_path is not None
                and final_stem_diag_path.exists()
            ):
                staged_stem_diag.chmod(
                    stat.S_IMODE(final_stem_diag_path.stat().st_mode)
                )

            backups: list[tuple[Path, Path | None]] = []
            try:
                # 1. Publish track stems
                old_stems = stage_path / "previous_stems"
                if stems_dir.exists():
                    stems_dir.replace(old_stems)
                    backups.append((stems_dir, old_stems))
                else:
                    backups.append((stems_dir, None))
                staged_stems_dir.replace(stems_dir)

                # 2. Publish bus stems (if requested)
                if staged_bus_dir is not None and bus_stems_dir is not None:
                    old_bus = stage_path / "previous_bus_stems"
                    if bus_stems_dir.exists():
                        bus_stems_dir.replace(old_bus)
                        backups.append((bus_stems_dir, old_bus))
                    else:
                        backups.append((bus_stems_dir, None))
                    staged_bus_dir.replace(bus_stems_dir)

                # 3. Publish mix outputs
                for idx, (staged_file, final_file) in enumerate(staged_mix_files):
                    old_file = stage_path / f"previous_mix_{idx}_{final_file.name}"
                    if final_file.exists():
                        final_file.replace(old_file)
                        backups.append((final_file, old_file))
                    else:
                        backups.append((final_file, None))
                    staged_file.replace(final_file)

                # 4. Publish report.json and optional report_diff.json (if requested)
                if staged_report is not None and final_report_path is not None:
                    old_report = stage_path / "previous_report.json"
                    if final_report_path.exists():
                        final_report_path.replace(old_report)
                        backups.append((final_report_path, old_report))
                    else:
                        backups.append((final_report_path, None))
                    staged_report.replace(final_report_path)

                    if (
                        staged_report_diff is not None
                        and final_report_diff_path is not None
                    ):
                        old_report_diff = stage_path / "previous_report_diff.json"
                        if final_report_diff_path.exists():
                            final_report_diff_path.replace(old_report_diff)
                            backups.append((final_report_diff_path, old_report_diff))
                        else:
                            backups.append((final_report_diff_path, None))
                        staged_report_diff.replace(final_report_diff_path)

                # 5. Publish stem_diagnostics.json (if requested)
                if staged_stem_diag is not None and final_stem_diag_path is not None:
                    old_stem_diag = stage_path / "previous_stem_diagnostics.json"
                    if final_stem_diag_path.exists():
                        final_stem_diag_path.replace(old_stem_diag)
                        backups.append((final_stem_diag_path, old_stem_diag))
                    else:
                        backups.append((final_stem_diag_path, None))
                    staged_stem_diag.replace(final_stem_diag_path)
            except BaseException:
                for dst, bkp in reversed(backups):
                    if dst.exists():
                        if dst.is_dir():
                            shutil.rmtree(dst, ignore_errors=True)
                        else:
                            dst.unlink(missing_ok=True)
                    if bkp is not None and bkp.exists():
                        bkp.replace(dst)
                raise
        finally:
            if tmp_mix_path is not None:
                tmp_mix_path.unlink(missing_ok=True)

    return _PublishedRenderOutputs(
        mix_mastered=mix_mastered,
        mix_path=final_mix_path,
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
    )


def _apply_post_click_ceiling_guard(
    audio: AudioBuffer,
    ceiling_dbtp: float,
) -> tuple[AudioBuffer, float]:
    """Enforce ceiling_dbtp after click-track injection without re-running LUFS targeting.

    Returns ``(audio_guarded, measured_true_peak_dbtp)``.
    """
    from vibewhl.core._loudness import measure_true_peak_dbtp

    ceil_db = float(ceiling_dbtp)
    tp_db = measure_true_peak_dbtp(audio, oversample=8, quality="VHQ")
    if tp_db <= ceil_db:
        return audio, float(tp_db)

    import numpy as np

    from vibewhl.fx.dynamics import adaptive_maximizer

    limited = adaptive_maximizer(
        audio,
        threshold_db=ceil_db,
        ceiling_db=ceil_db,
        release_ms=40.0,
        lookahead_ms=2.0,
        character="transparent",
        true_peak=True,
    )
    tp_after = measure_true_peak_dbtp(limited, oversample=8, quality="VHQ")
    if tp_after > ceil_db:
        # Final 8x VHQ safety trim guarantees zero integer-PCM or inter-sample overshoot.
        scale = float(10.0 ** ((ceil_db - tp_after - 0.01) / 20.0))
        limited = AudioBuffer._from_trusted(
            (limited.data * np.float32(scale)).astype(np.float32)
        )
        tp_after = measure_true_peak_dbtp(limited, oversample=8, quality="VHQ")
    return limited, float(tp_after)


def _apply_click_track_and_count_in(
    mix_mastered: AudioBuffer,
    rendered_stems: dict[str, AudioBuffer],
    rendered_buses: dict[str, AudioBuffer],
    *,
    tl: Any,
    total_beats: float,
    meter_map: Any,
    click_track: bool,
    click_gain_db: float,
    count_in_bars: int,
    bypass_mastering: bool,
    ceiling_dbtp: float,
    master_true_peak: float | None,
) -> tuple[
    AudioBuffer,
    dict[str, AudioBuffer],
    dict[str, AudioBuffer],
    float | None,
    int,
]:
    """Mix click track / prepend count-in and enforce post-click ceiling."""
    if not (click_track or int(count_in_bars) > 0):
        return mix_mastered, rendered_stems, rendered_buses, master_true_peak, 0

    from vibewhl.core.metronome import mix_click_track_into_audio, prepend_count_in

    mix_mastered, ci_samples = mix_click_track_into_audio(
        mix_mastered,
        tl,
        total_beats,
        meter_map=meter_map,
        click_track=bool(click_track),
        click_gain_db=float(click_gain_db),
        count_in_bars=int(count_in_bars),
    )
    if not bypass_mastering:
        mix_mastered, master_true_peak = _apply_post_click_ceiling_guard(
            mix_mastered, float(ceiling_dbtp)
        )
    else:
        master_true_peak = None
    if ci_samples > 0:
        rendered_stems = {
            k: prepend_count_in(v, ci_samples) for k, v in rendered_stems.items()
        }
        rendered_buses = {
            k: prepend_count_in(v, ci_samples) for k, v in rendered_buses.items()
        }
    return mix_mastered, rendered_stems, rendered_buses, master_true_peak, ci_samples


def _embed_auto_wav_metadata_and_cues(
    mix_path: Path,
    playlist: Any,
    tl: Any,
    *,
    count_in_samples: int = 0,
) -> None:
    """Auto-embed key tag and section/marker RIFF cue points onto default mix.wav."""
    if mix_path.suffix.lower() != ".wav" or not mix_path.exists():
        return
    offset_samples = max(0, int(count_in_samples))
    auto_key: str | None = None
    km = getattr(playlist, "key_map", None)
    if km is not None and getattr(km, "markers", None):
        first_km = km.markers[0]
        auto_key = f"{first_km.tonic} {first_km.mode}".strip()
    auto_cues = []
    sec_lane = getattr(playlist, "sections", None)
    mk_lane = getattr(playlist, "markers", None)
    if (sec_lane and getattr(sec_lane, "sections", None)) or (
        mk_lane and getattr(mk_lane, "markers", None)
    ):
        from vibewhl.core._wav_chunks import CueMarker

        for sec_obj in getattr(sec_lane, "sections", ()):
            auto_cues.append(
                CueMarker(
                    position_samples=max(
                        0,
                        offset_samples
                        + int(tl.beats_to_samples(float(sec_obj.start_beat))),
                    ),
                    label=sec_obj.name,
                )
            )
        for mk_obj in getattr(mk_lane, "markers", ()):
            auto_cues.append(
                CueMarker(
                    position_samples=max(
                        0,
                        offset_samples + int(tl.beats_to_samples(float(mk_obj.beat))),
                    ),
                    label=mk_obj.name,
                )
            )
    if auto_key:
        from vibewhl.core._tagging import write_container_tags

        write_container_tags(mix_path, "wav", {"key": auto_key})
    if auto_cues:
        from vibewhl.core._wav_chunks import append_wav_riff_chunks

        append_wav_riff_chunks(mix_path, cue_markers=auto_cues)
