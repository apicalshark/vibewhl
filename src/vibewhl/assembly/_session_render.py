"""Session mixin: _SessionRenderMixin."""

import functools
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from vibewhl.assembly._session_models import (
    _DEFAULT_MASTER_BUS,
    RenderBundle,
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
    analyze_audio,
    analyze_stems,
    compare_reports,
)
from vibewhl.core.buffer import (
    ClipGuard,
    compute_m4a_peak_trim_db,
    validate_m4a_export,
)
from vibewhl.core.dither import DitherMode, normalize_dither_mode
from vibewhl.core.export import ExportConfig, ExportFormat, ExportMetadata
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    MasterLook,
    MasterPipeline,
    master_bus,
)

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


class _SessionRenderMixin(_SessionMixinHost):
    """Internal Session mixin."""

    @overload
    def render(
        self,
        out_dir: str | Path,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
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
        dry_run: Literal[False] = False,
    ) -> RenderBundle: ...

    @overload
    def render(
        self,
        out_dir: str | Path | None = None,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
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
        dry_run: Literal[True],
    ) -> ValidationReport: ...

    def render(
        self,
        out_dir: str | Path | None = None,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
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
        effective_mix_subtype = wav_subtype if wav_subtype is not None else mix_subtype
        effective_post = (
            post_master_fx if post_master_fx is not None else self.post_master_fx
        )

        validation = self.validate(
            master_look=master_look,
            master_chain=master_chain,
            post_master_fx=effective_post,
            report_curve_mode=report_curve_mode,
            export_m4a=export_m4a,
            m4a_bitrate=m4a_bitrate,
            m4a_codec=m4a_codec,
            m4a_max_peak_dbfs=m4a_max_peak_dbfs,
            dither=dither,
            clip_guard=clip_guard,
            exports=exports,
            metadata=metadata,
            include_metadata=include_metadata,
        )
        if dry_run:
            return validation
        validation.raise_for_errors()
        norm_dither = normalize_dither_mode(dither)
        if out_dir is None:
            raise ValueError("out_dir is required when dry_run=False")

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

        # Validate master_look/master_chain and bus DAG before mutating out_dir
        resolved_look, effective_master_chain = self._resolve_master_options(
            master_look, master_chain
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

        captured_curves: dict[str, Any] = {}
        mix_raw, rendered_stems, rendered_buses = self._render_mix_graph(
            tl,
            total,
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
        pipeline = MasterPipeline(
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            master_look=resolved_look,
            master_chain=effective_master_chain,
            master_width=self.master_width,
            master_gain_db=self.master_gain_db,
            post_master_fx=effective_post,
            bypass_mastering=bypass_mastering,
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
        )

        # Stage track stems, optional bus stems, mix outputs, and optional
        # report.json concurrently after mastering and post-master checks
        # succeed, keeping backups until all outputs are published.
        out_root.mkdir(parents=True, exist_ok=True)
        bus_stems_dir: Path | None = out_root / "bus_stems" if save_bus_stems else None
        final_report_path: Path | None = (
            out_root / "report.json" if write_report else None
        )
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
            final_mix_path = out_root / "mix.wav"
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
                            export_tasks.append(
                                functools.partial(b_buf.save_wav, bus_path)
                            )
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
                    for fmt_key, suffix, cfg, eff_meta in stem_export_plan:
                        fname = f"{base_stem}{suffix}"
                        stem_path = _resolve_contained_stem_path(
                            staged_stems_dir, fname
                        )
                        per_stem[fmt_key] = stems_dir / fname
                        export_tasks.append(
                            functools.partial(
                                stem.export,
                                stem_path,
                                config=cfg,
                                metadata=eff_meta,
                            )
                        )
                    final_stem_exports[s_name] = per_stem

                if staged_bus_dir is not None:
                    for b_name in selected_bus_names:
                        b_buf = rendered_buses[b_name]
                        base_bus = Path(bus_filenames[b_name]).stem
                        for _, suffix, cfg, eff_meta in bus_export_plan:
                            fname = f"{base_bus}{suffix}"
                            bus_path = _resolve_contained_stem_path(
                                staged_bus_dir, fname
                            )
                            export_tasks.append(
                                functools.partial(
                                    b_buf.export,
                                    bus_path,
                                    config=cfg,
                                    metadata=eff_meta,
                                )
                            )

                for _, filename, cfg, eff_meta in mix_export_plan:
                    staged_file = stage_path / filename
                    final_file = out_root / filename
                    staged_mix_files.append((staged_file, final_file))
                    export_tasks.append(
                        functools.partial(
                            mix_mastered.export,
                            staged_file,
                            config=cfg,
                            metadata=eff_meta,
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

            def _stage_stem_diagnostics() -> tuple[
                dict[str, StemDiagnostics], list[StemMaskingEntry]
            ]:
                s_reps, m_mat = analyze_stems(rendered_stems, bus_stems=rendered_buses)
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
                    + (1 if staged_stem_diag is not None else 0)
                )
                if total_tasks <= 1:
                    for task in export_tasks:
                        task()
                    if staged_report is not None:
                        report_obj, report_diff_obj, staged_report_diff = (
                            _stage_report()
                        )
                    if staged_stem_diag is not None:
                        stem_reports_obj, masking_matrix_obj = _stage_stem_diagnostics()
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
                        stem_diag_future: (
                            Future[
                                tuple[
                                    dict[str, StemDiagnostics],
                                    list[StemMaskingEntry],
                                ]
                            ]
                            | None
                        ) = (
                            pool.submit(_stage_stem_diagnostics)
                            if staged_stem_diag is not None
                            else None
                        )
                        all_futures: list[Future[Any]] = list(futures)
                        if report_future is not None:
                            all_futures.append(report_future)
                        if stem_diag_future is not None:
                            all_futures.append(stem_diag_future)
                        try:
                            for fut in futures:
                                fut.result()
                            if report_future is not None:
                                (
                                    report_obj,
                                    report_diff_obj,
                                    staged_report_diff,
                                ) = report_future.result()
                            if stem_diag_future is not None:
                                (
                                    stem_reports_obj,
                                    masking_matrix_obj,
                                ) = stem_diag_future.result()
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
                        os.replace(stems_dir, old_stems)
                        backups.append((stems_dir, old_stems))
                    else:
                        backups.append((stems_dir, None))
                    os.replace(staged_stems_dir, stems_dir)

                    # 2. Publish bus stems (if requested)
                    if staged_bus_dir is not None and bus_stems_dir is not None:
                        old_bus = stage_path / "previous_bus_stems"
                        if bus_stems_dir.exists():
                            os.replace(bus_stems_dir, old_bus)
                            backups.append((bus_stems_dir, old_bus))
                        else:
                            backups.append((bus_stems_dir, None))
                        os.replace(staged_bus_dir, bus_stems_dir)

                    # 3. Publish mix outputs
                    for idx, (staged_file, final_file) in enumerate(staged_mix_files):
                        old_file = stage_path / f"previous_mix_{idx}_{final_file.name}"
                        if final_file.exists():
                            os.replace(final_file, old_file)
                            backups.append((final_file, old_file))
                        else:
                            backups.append((final_file, None))
                        os.replace(staged_file, final_file)

                    # 4. Publish report.json and optional report_diff.json (if requested)
                    if staged_report is not None and final_report_path is not None:
                        old_report = stage_path / "previous_report.json"
                        if final_report_path.exists():
                            os.replace(final_report_path, old_report)
                            backups.append((final_report_path, old_report))
                        else:
                            backups.append((final_report_path, None))
                        os.replace(staged_report, final_report_path)

                        if (
                            staged_report_diff is not None
                            and final_report_diff_path is not None
                        ):
                            old_report_diff = stage_path / "previous_report_diff.json"
                            if final_report_diff_path.exists():
                                os.replace(final_report_diff_path, old_report_diff)
                                backups.append(
                                    (final_report_diff_path, old_report_diff)
                                )
                            else:
                                backups.append((final_report_diff_path, None))
                            os.replace(staged_report_diff, final_report_diff_path)

                    # 5. Publish stem_diagnostics.json (if requested)
                    if (
                        staged_stem_diag is not None
                        and final_stem_diag_path is not None
                    ):
                        old_stem_diag = stage_path / "previous_stem_diagnostics.json"
                        if final_stem_diag_path.exists():
                            os.replace(final_stem_diag_path, old_stem_diag)
                            backups.append((final_stem_diag_path, old_stem_diag))
                        else:
                            backups.append((final_stem_diag_path, None))
                        os.replace(staged_stem_diag, final_stem_diag_path)
                except BaseException:
                    for dst, bkp in reversed(backups):
                        if dst.exists():
                            if dst.is_dir():
                                shutil.rmtree(dst, ignore_errors=True)
                            else:
                                dst.unlink(missing_ok=True)
                        if bkp is not None and bkp.exists():
                            os.replace(bkp, dst)
                    raise
            finally:
                if tmp_mix_path is not None:
                    tmp_mix_path.unlink(missing_ok=True)
        mix_path = final_mix_path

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
        )
