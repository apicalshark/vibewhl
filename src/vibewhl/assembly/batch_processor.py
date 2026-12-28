"""Multi-file batch audio processor with FXChain, loudness targeting, format conversion & wildcards."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vibewhl.core._wildcards import sanitize_token_value
from vibewhl.core.analysis import analyze_audio
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    validate_optional_finite_float,
)
from vibewhl.core.export import ExportConfig, ExportFormat, export_buffer
from vibewhl.core.stream import read_audio_file
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import MasterLook, master_bus

_DEFAULT_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".flac", ".aiff", ".aif", ".mp3", ".ogg", ".opus"}
)
_WILDCARD_BRACE_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)(?::([^}]*))?\}")
_ALLOWED_BATCH_TOKENS: frozenset[str] = frozenset(
    {"stem", "ext", "index", "lufs", "sr"}
)


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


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
    out_sr = SAMPLE_RATE if sample_rate is None else int(sample_rate)
    if out_sr <= 0:
        raise ParameterValidationError(
            f"sample_rate must be > 0, got {out_sr}",
            parameter="sample_rate",
        )

    files = expand_batch_inputs(inputs, recursive=recursive)
    out_root = Path(output_dir)

    # Validate template & pre-check output collisions before writing any files
    planned_paths: list[tuple[Path, Path]] = []
    seen_outputs: set[Path] = set()
    for idx, src in enumerate(files, start=1):
        rel_name = format_batch_output_name(
            name_template,
            stem=src.stem,
            ext=fmt.value,
            index=idx,
            lufs=t_lufs,
            sr=out_sr,
        )
        dest = (out_root / rel_name).resolve()
        if dest in seen_outputs:
            raise ParameterValidationError(
                f"Batch naming template produced duplicate output path: {dest}",
                parameter="name_template",
                hint="Include '{index}' or '{stem}' in name_template so each output is unique.",
            )
        if dest.exists() and not force:
            raise ParameterValidationError(
                f"Output file already exists: {dest} (pass force=True or --force to overwrite).",
                parameter="output_dir",
            )
        seen_outputs.add(dest)
        planned_paths.append((src, dest))

    if dry_run:
        items = [
            BatchProcessItemResult(
                source=str(src),
                output=str(dest),
                status="dry_run",
            )
            for src, dest in planned_paths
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
    items = []
    processed = 0
    failed = 0

    for idx, (src, planned_dest) in enumerate(planned_paths, start=1):
        try:
            buf: AudioBuffer = read_audio_file(src, allow_ffmpeg=allow_ffmpeg)
            in_rep = analyze_audio(buf, include_dialogue_lkfs=False)
            work = buf
            if fx is not None:
                work = fx.process(work)
            if t_lufs is not None or master_look is not None:
                work = master_bus(
                    work,
                    target_lufs=t_lufs
                    if t_lufs is not None
                    else in_rep.integrated_lufs,
                    ceiling_dbtp=c_dbtp,
                    look=master_look,
                )
            out_rep = analyze_audio(work, include_dialogue_lkfs=False)

            # Re-resolve destination if {lufs} token was used without explicit target_lufs
            dest = planned_dest
            if "{lufs" in name_template and t_lufs is None:
                rel_name = format_batch_output_name(
                    name_template,
                    stem=src.stem,
                    ext=fmt.value,
                    index=idx,
                    lufs=out_rep.integrated_lufs,
                    sr=out_sr,
                )
                dest = (out_root / rel_name).resolve()
                if dest.exists() and not force:
                    raise ParameterValidationError(
                        f"Output file already exists: {dest} (pass force=True to overwrite)."
                    )

            dest.parent.mkdir(parents=True, exist_ok=True)
            bit_depth = 24
            if subtype:
                st_upper = subtype.upper()
                if "16" in st_upper:
                    bit_depth = 16
                elif "32" in st_upper or "FLOAT" in st_upper:
                    bit_depth = 32
            cfg = ExportConfig(
                format=fmt,
                sample_rate=out_sr,
                bit_depth=bit_depth,
            )
            export_buffer(work, dest, config=cfg)
            items.append(
                BatchProcessItemResult(
                    source=str(src),
                    output=str(dest),
                    status="processed",
                    input_lufs=in_rep.integrated_lufs,
                    output_lufs=out_rep.integrated_lufs,
                    true_peak_dbtp=out_rep.true_peak_dbtp,
                    duration_seconds=work.duration_seconds,
                )
            )
            processed += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            items.append(
                BatchProcessItemResult(
                    source=str(src),
                    output=str(planned_dest),
                    status="error",
                    error=str(exc),
                )
            )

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
