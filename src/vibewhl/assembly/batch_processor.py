"""Multi-file batch audio processor with FXChain, loudness targeting, format conversion & wildcards."""

from __future__ import annotations

import copy
import json
import math
import os
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from vibewhl.assembly._session_render import (
    _estimate_chain_tail_sec,
    _trim_tail_silence,
)
from vibewhl.core._loudness import (
    measure_integrated_lufs_array,
    measure_true_peak_dbtp_array,
)
from vibewhl.core._wildcards import sanitize_token_value
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    validate_optional_finite_float,
)
from vibewhl.core.export import (
    ExportConfig,
    ExportFormat,
    _resolve_bit_depth_subtype,
    export_buffer,
)
from vibewhl.core.stream import AudioStreamReader, read_audio_file
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import MasterLook, master_bus, resolve_master_look

_DEFAULT_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".flac", ".aiff", ".aif", ".mp3", ".ogg", ".opus"}
)
_WILDCARD_BRACE_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)(?::([^}]*))?\}")
_ALLOWED_BATCH_TOKENS: frozenset[str] = frozenset(
    {"stem", "ext", "index", "lufs", "sr"}
)
_INTEGER_PCM_SUBTYPES: frozenset[str] = frozenset(
    {"PCM_U8", "PCM_S8", "PCM_16", "PCM_24", "PCM_32"}
)
_LOSSLESS_SF_FORMATS: frozenset[ExportFormat] = frozenset(
    {
        ExportFormat.WAV,
        ExportFormat.RF64,
        ExportFormat.W64,
        ExportFormat.FLAC,
        ExportFormat.AIFF,
    }
)
_UNMASTERED_PCM_CEILING_LIN: float = float(10.0 ** (-0.1 / 20.0))


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def _measure_lufs_and_true_peak(
    data: np.ndarray,
    sample_rate: int,
    *,
    need_true_peak: bool = True,
) -> tuple[float, float | None]:
    """Lightweight BS.1770 loudness and optional oversampled true-peak metering."""
    lufs = float(measure_integrated_lufs_array(data, sample_rate=sample_rate))
    tp: float | None = None
    if need_true_peak:
        tp = float(
            measure_true_peak_dbtp_array(
                data, sample_rate=sample_rate, oversample=4, quality="HQ"
            )
        )
    return lufs, tp


def _probe_audio_source(src: Path, *, allow_ffmpeg: bool) -> int:
    """Validate that ``src`` is a readable audio file and return its native sample rate."""
    with AudioStreamReader(
        src,
        target_sample_rate=SAMPLE_RATE,
        allow_ffmpeg=allow_ffmpeg,
    ) as reader:
        return int(reader.source_sample_rate)


def _apply_unmastered_pcm_headroom_guard(
    data: np.ndarray,
    *,
    sf_subtype: str | None,
) -> tuple[np.ndarray, bool]:
    """Prevent hard-clipping on unmastered integer PCM exports when peak exceeds 0 dBFS."""
    if sf_subtype not in _INTEGER_PCM_SUBTYPES or data.size == 0:
        return data, False
    peak = float(np.max(np.abs(data)))
    if not math.isfinite(peak) or peak <= 1.0:
        return data, False
    scale = np.float32(_UNMASTERED_PCM_CEILING_LIN / peak)
    return np.ascontiguousarray(data * scale, dtype=np.float32), True


def _resolve_batch_bit_depth(
    subtype: str | None, fmt: ExportFormat
) -> int | str | None:
    """Normalize optional ``subtype`` for ``ExportConfig`` while preserving ``PCM_32``."""
    if subtype is None:
        return None if fmt not in _LOSSLESS_SF_FORMATS else 24
    norm = str(subtype).strip().upper()
    if not norm:
        return None if fmt not in _LOSSLESS_SF_FORMATS else 24
    # Validate upfront using ExportConfig's canonical subtype resolver
    _resolve_bit_depth_subtype(norm, fmt)
    return norm


@dataclass(frozen=True)
class BatchProcessItemResult:
    """Result for a single file processed by :func:`batch_process_audio`."""

    source: str
    output: str
    status: str  # "processed" | "dry_run" | "skipped" | "error"
    input_lufs: float | None = None
    output_lufs: float | None = None
    true_peak_dbtp: float | None = None
    duration_seconds: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(
            {
                "source": self.source,
                "output": self.output,
                "status": self.status,
                "input_lufs": self.input_lufs,
                "output_lufs": self.output_lufs,
                "true_peak_dbtp": self.true_peak_dbtp,
                "duration_seconds": self.duration_seconds,
                "error": self.error,
            }
        )


@dataclass
class BatchProcessReport:
    """Structured summary returned by :func:`batch_process_audio`."""

    ok: bool
    dry_run: bool
    output_dir: str
    output_format: str
    total: int
    processed: int
    skipped: int
    failed: int
    items: list[BatchProcessItemResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(
            {
                "ok": self.ok,
                "dry_run": self.dry_run,
                "output_dir": self.output_dir,
                "output_format": self.output_format,
                "total": self.total,
                "processed": self.processed,
                "skipped": self.skipped,
                "failed": self.failed,
                "items": [item.to_dict() for item in self.items],
            }
        )

    def to_json(self, *, compact: bool = False) -> str:
        payload = self.to_dict()
        if compact:
            return json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return json.dumps(payload, indent=2, allow_nan=False)


def expand_batch_inputs(
    inputs: Sequence[str | Path],
    *,
    recursive: bool = False,
    extensions: frozenset[str] = _DEFAULT_AUDIO_EXTENSIONS,
) -> list[Path]:
    """Expand files, directories, and glob patterns into a deterministic sorted list of audio files."""
    if not inputs:
        raise ParameterValidationError(
            "Batch processor requires at least one input file, directory, or glob pattern.",
            parameter="inputs",
        )
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        resolved = p.resolve()
        if resolved not in seen and resolved.is_file():
            seen.add(resolved)
            found.append(resolved)

    for raw in inputs:
        raw_str = str(raw)
        if any(ch in raw_str for ch in ("*", "?", "[")):
            p_raw = Path(raw_str)
            if p_raw.is_absolute():
                root = Path(p_raw.anchor)
                rel_pat = str(p_raw.relative_to(root))
            else:
                root = Path()
                rel_pat = raw_str
            matches = sorted(root.glob(rel_pat))
            for m in matches:
                if m.is_file() and m.suffix.lower() in extensions:
                    _add(m)
            continue
        p = Path(raw_str)
        if not p.exists():
            raise AssetNotFoundError(f"Batch input not found: {p}")
        if p.is_file():
            _add(p)
        elif p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            for child in sorted(it):
                if child.is_file() and child.suffix.lower() in extensions:
                    _add(child)

    if not found:
        raise AssetNotFoundError("No matching audio files found for batch inputs.")
    return found


def format_batch_output_name(
    template: str,
    *,
    stem: str,
    ext: str,
    index: int,
    lufs: float | None = None,
    sr: int = SAMPLE_RATE,
) -> str:
    """Resolve ``{stem}``, ``{ext}``, ``{index}``, ``{lufs}``, ``{sr}`` tokens safely."""
    if not isinstance(template, str) or not template.strip():
        raise ParameterValidationError(
            "name_template must be a non-empty string.",
            parameter="name_template",
        )
    ext_clean = ext.lstrip(".").lower()
    lufs_str = (
        f"{lufs:.1f}lufs" if (lufs is not None and math.isfinite(lufs)) else "raw"
    )
    tokens: dict[str, Any] = {
        "stem": sanitize_token_value(stem, default="audio"),
        "ext": sanitize_token_value(ext_clean, default="wav"),
        "index": index,
        "lufs": sanitize_token_value(lufs_str, default="raw"),
        "sr": int(sr),
    }

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        fmt_spec = match.group(2)
        if key not in _ALLOWED_BATCH_TOKENS:
            raise ParameterValidationError(
                f"Unknown batch naming token '{{{key}}}'. Allowed: {sorted(_ALLOWED_BATCH_TOKENS)}",
                parameter="name_template",
                value=template,
            )
        val = tokens[key]
        if fmt_spec:
            try:
                rendered = format(val, fmt_spec)
            except (ValueError, TypeError) as exc:
                raise ParameterValidationError(
                    f"Invalid format spec ':{fmt_spec}' for token '{{{key}}}': {exc}",
                    parameter="name_template",
                ) from exc
        else:
            rendered = str(val)
        return sanitize_token_value(rendered, default="0")

    rendered_name = _WILDCARD_BRACE_RE.sub(_replace, template.strip())
    if ".." in Path(rendered_name).parts or Path(rendered_name).is_absolute():
        raise ParameterValidationError(
            f"Resolved batch output filename escapes output_dir: {rendered_name!r}",
            parameter="name_template",
        )
    if not Path(rendered_name).suffix:
        rendered_name = f"{rendered_name}.{ext_clean}"
    return rendered_name


def batch_process_audio(
    inputs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    fx: FXChain | None = None,
    master_look: str | MasterLook | None = None,
    target_lufs: float | None = None,
    ceiling_dbtp: float = -1.0,
    output_format: str = "wav",
    subtype: str | None = None,
    sample_rate: int | None = None,
    name_template: str = "{stem}.{ext}",
    recursive: bool = False,
    dry_run: bool = False,
    force: bool = False,
    allow_ffmpeg: bool = False,
    max_workers: int | None = None,
) -> BatchProcessReport:
    """Process multiple audio files with optional FXChain, loudness target, and format conversion."""
    fmt = ExportFormat.parse(output_format)
    t_lufs = validate_optional_finite_float(
        "target_lufs", target_lufs, min_value=-60.0, max_value=-1.0
    )
    c_dbtp = validate_optional_finite_float(
        "ceiling_dbtp", ceiling_dbtp, min_value=-12.0, max_value=0.0
    )
    assert c_dbtp is not None

    resolved_look: MasterLook | None = None
    if master_look is not None:
        try:
            resolved_look = resolve_master_look(master_look)
        except ValueError as exc:
            raise ParameterValidationError(
                str(exc),
                parameter="master_look",
                value=master_look,
            ) from exc
    resolved_bit_depth = _resolve_batch_bit_depth(subtype, fmt)
    sf_subtype = _resolve_bit_depth_subtype(resolved_bit_depth, fmt)

    explicit_sr: int | None = None
    if sample_rate is not None:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
            raise ParameterValidationError(
                f"sample_rate must be a positive integer, got {sample_rate!r}",
                parameter="sample_rate",
            )
        explicit_sr = int(sample_rate)
        if explicit_sr <= 0:
            raise ParameterValidationError(
                f"sample_rate must be > 0, got {explicit_sr}",
                parameter="sample_rate",
            )

    if max_workers is not None and (
        isinstance(max_workers, bool)
        or not isinstance(max_workers, int)
        or max_workers < 1
    ):
        raise ParameterValidationError(
            f"max_workers must be a positive integer, got {max_workers!r}",
            parameter="max_workers",
        )

    files = expand_batch_inputs(inputs, recursive=recursive)
    out_root = Path(output_dir)

    # Probe every input file upfront (validates readability even during --dry-run and captures native SR)
    planned_jobs: list[tuple[int, Path, Path, int, int]] = []
    seen_outputs: set[Path] = set()
    for idx, src in enumerate(files, start=1):
        src_sr = _probe_audio_source(src, allow_ffmpeg=allow_ffmpeg)
        file_out_sr = explicit_sr if explicit_sr is not None else src_sr
        # Validate ExportConfig upfront (catches invalid SR/format/subtype combinations on dry-run)
        ExportConfig(
            format=fmt,
            sample_rate=file_out_sr,
            bit_depth=resolved_bit_depth,
        )
        rel_name = format_batch_output_name(
            name_template,
            stem=src.stem,
            ext=fmt.value,
            index=idx,
            lufs=t_lufs,
            sr=file_out_sr,
        )
        dest = (out_root / rel_name).resolve()
        if dest in seen_outputs:
            raise ParameterValidationError(
                f"Batch naming template produced duplicate output path: {dest}",
                parameter="name_template",
                hint="Include '{index}' or '{stem}' in name_template so each output is unique.",
            )
        if dest.exists() and not force:
            raise FileExistsError(
                f"Output file already exists: {dest} (pass force=True or --force to overwrite)."
            )
        seen_outputs.add(dest)
        planned_jobs.append((idx, src, dest, src_sr, file_out_sr))

    if dry_run:
        items = [
            BatchProcessItemResult(
                source=str(src),
                output=str(dest),
                status="dry_run",
            )
            for _, src, dest, _, _ in planned_jobs
        ]
        return BatchProcessReport(
            ok=True,
            dry_run=True,
            output_dir=str(out_root),
            output_format=fmt.value,
            total=len(items),
            processed=0,
            skipped=len(items),
            failed=0,
            items=items,
        )

    out_root.mkdir(parents=True, exist_ok=True)
    is_passthrough = fx is None and t_lufs is None and resolved_look is None
    fx_tail_sec = _estimate_chain_tail_sec(fx) if fx is not None else 0.0
    worker_count = (
        min(len(planned_jobs), max_workers)
        if max_workers is not None
        else min(len(planned_jobs), max(1, os.cpu_count() or 1), 4)
    )
    if len(planned_jobs) <= 1:
        worker_count = 1

    def _process_one(
        job: tuple[int, Path, Path, int, int],
    ) -> BatchProcessItemResult:
        idx, src, planned_dest, src_sr, file_out_sr = job
        try:
            if is_passthrough:
                # Preserve native hi-res sample rate without downsampling through 48 kHz
                with AudioStreamReader(
                    src,
                    target_sample_rate=src_sr,
                    allow_ffmpeg=allow_ffmpeg,
                ) as reader:
                    work_data = reader.read_all_arrays()
                in_lufs, out_tp = _measure_lufs_and_true_peak(
                    work_data, src_sr, need_true_peak=True
                )
                work_data, was_scaled = _apply_unmastered_pcm_headroom_guard(
                    work_data, sf_subtype=sf_subtype
                )
                if was_scaled:
                    out_lufs, out_tp = _measure_lufs_and_true_peak(
                        work_data, src_sr, need_true_peak=True
                    )
                else:
                    out_lufs = in_lufs

                dest = planned_dest
                if "{lufs" in name_template and t_lufs is None:
                    rel_name = format_batch_output_name(
                        name_template,
                        stem=src.stem,
                        ext=fmt.value,
                        index=idx,
                        lufs=out_lufs,
                        sr=file_out_sr,
                    )
                    dest = (out_root / rel_name).resolve()
                    if dest.exists() and not force:
                        raise FileExistsError(
                            f"Output file already exists: {dest} (pass force=True to overwrite)."
                        )

                dest.parent.mkdir(parents=True, exist_ok=True)
                if fmt in _LOSSLESS_SF_FORMATS and (
                    src_sr != SAMPLE_RATE or file_out_sr != SAMPLE_RATE
                ):
                    export_arr = work_data
                    if file_out_sr != src_sr and export_arr.shape[1] > 0:
                        export_arr = np.ascontiguousarray(
                            soxr.resample(
                                export_arr.T, src_sr, file_out_sr, quality="VHQ"
                            ).T,
                            dtype=np.float32,
                        )
                        export_arr, _ = _apply_unmastered_pcm_headroom_guard(
                            export_arr, sf_subtype=sf_subtype
                        )
                    sf.write(
                        str(dest),
                        export_arr.T,
                        file_out_sr,
                        format=fmt.value.upper(),
                        subtype=sf_subtype,
                    )
                    dur_sec = export_arr.shape[1] / float(file_out_sr)
                else:
                    buf_for_export = (
                        AudioBuffer(work_data)
                        if src_sr == SAMPLE_RATE
                        else AudioBuffer(
                            np.ascontiguousarray(
                                soxr.resample(
                                    work_data.T, src_sr, SAMPLE_RATE, quality="VHQ"
                                ).T,
                                dtype=np.float32,
                            )
                        )
                    )
                    cfg = ExportConfig(
                        format=fmt,
                        sample_rate=file_out_sr,
                        bit_depth=resolved_bit_depth,
                    )
                    export_buffer(buf_for_export, dest, config=cfg)
                    dur_sec = work_data.shape[1] / float(src_sr)

                return BatchProcessItemResult(
                    source=str(src),
                    output=str(dest),
                    status="processed",
                    input_lufs=in_lufs,
                    output_lufs=out_lufs,
                    true_peak_dbtp=out_tp,
                    duration_seconds=dur_sec,
                )

            # DSP / mastering path (canonical 48 kHz internal processing)
            buf: AudioBuffer = read_audio_file(src, allow_ffmpeg=allow_ffmpeg)
            in_lufs, _ = _measure_lufs_and_true_peak(
                buf.data, buf.sample_rate, need_true_peak=False
            )
            work = buf
            if fx is not None:
                local_fx = copy.deepcopy(fx) if worker_count > 1 else fx
                orig_samples = work.num_samples
                tail_samples = (
                    math.ceil(fx_tail_sec * SAMPLE_RATE) if fx_tail_sec > 0.0 else 0
                )
                if tail_samples > 0:
                    work = work.pad_or_trim(orig_samples + tail_samples)
                work = local_fx.process(work)
                if tail_samples > 0:
                    trimmed_len = _trim_tail_silence(
                        work, orig_samples, threshold_db=-80.0
                    )
                    if trimmed_len < work.num_samples:
                        work = work.pad_or_trim(trimmed_len)

            if t_lufs is not None or resolved_look is not None:
                work = master_bus(
                    work,
                    target_lufs=t_lufs if t_lufs is not None else in_lufs,
                    ceiling_dbtp=c_dbtp,
                    look=resolved_look,
                )
            else:
                guarded_data, was_scaled = _apply_unmastered_pcm_headroom_guard(
                    work.data, sf_subtype=sf_subtype
                )
                if was_scaled:
                    work = AudioBuffer(guarded_data)

            out_lufs, out_tp = _measure_lufs_and_true_peak(
                work.data, work.sample_rate, need_true_peak=True
            )

            dest = planned_dest
            if "{lufs" in name_template and t_lufs is None:
                rel_name = format_batch_output_name(
                    name_template,
                    stem=src.stem,
                    ext=fmt.value,
                    index=idx,
                    lufs=out_lufs,
                    sr=file_out_sr,
                )
                dest = (out_root / rel_name).resolve()
                if dest.exists() and not force:
                    raise FileExistsError(
                        f"Output file already exists: {dest} (pass force=True to overwrite)."
                    )

            dest.parent.mkdir(parents=True, exist_ok=True)
            cfg = ExportConfig(
                format=fmt,
                sample_rate=file_out_sr,
                bit_depth=resolved_bit_depth,
            )
            export_buffer(work, dest, config=cfg)
            return BatchProcessItemResult(
                source=str(src),
                output=str(dest),
                status="processed",
                input_lufs=in_lufs,
                output_lufs=out_lufs,
                true_peak_dbtp=out_tp,
                duration_seconds=work.duration_seconds,
            )
        except Exception as exc:  # noqa: BLE001
            return BatchProcessItemResult(
                source=str(src),
                output=str(planned_dest),
                status="error",
                error=str(exc),
            )

    if worker_count > 1:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            items = list(pool.map(_process_one, planned_jobs))
    else:
        items = [_process_one(job) for job in planned_jobs]

    processed = sum(1 for item in items if item.status == "processed")
    failed = sum(1 for item in items if item.status == "error")

    return BatchProcessReport(
        ok=(failed == 0),
        dry_run=False,
        output_dir=str(out_root),
        output_format=fmt.value,
        total=len(items),
        processed=processed,
        skipped=0,
        failed=failed,
        items=items,
    )


__all__ = [
    "BatchProcessItemResult",
    "BatchProcessReport",
    "batch_process_audio",
    "expand_batch_inputs",
    "format_batch_output_name",
]
