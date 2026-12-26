"""Leaf ffmpeg M4A (AAC) export helpers shared by ``core.buffer`` and ``core.export``.

Extracted out of ``vibewhl.core.buffer`` so ``core.buffer`` and ``core.export``
form a strictly one-way dependency (``buffer -> export -> _m4a`` and ``buffer -> _m4a``).
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soxr

if TYPE_CHECKING:
    from vibewhl.core.buffer import AudioBuffer

SAMPLE_RATE: int = 48000
CHANNELS: int = 2
_BITRATE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kKmM])?\s*$")

__all__ = [
    "_encode_m4a_frames",
    "_measure_true_peak_linear",
    "_parse_bitrate_kbps",
    "_resolve_aac_cutoff_hz",
    "_safe_ffmpeg_file_arg",
    "_safe_player_file_arg",
    "compute_m4a_peak_trim_db",
    "format_ffmetadata",
    "validate_m4a_export",
    "validate_m4a_export_options",
]


def _escape_ffmetadata_value(value: str) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", "\\\n")
    )


def format_ffmetadata(
    *,
    tags: Mapping[str, str] | None = None,
    chapters: Sequence[tuple[float, float | None, str]] = (),
    duration_seconds: float | None = None,
) -> str:
    """Format an FFmpeg ``FFMETADATA1`` text document with global tags and chapters."""
    lines: list[str] = [";FFMETADATA1"]
    if tags:
        meta_key_map = {
            "title": "title",
            "artist": "artist",
            "album": "album",
            "album_artist": "album_artist",
            "composer": "composer",
            "genre": "genre",
            "date": "date",
            "comment": "comment",
            "bpm": "TBPM",
            "replaygain_track_gain": "replaygain_track_gain",
            "replaygain_track_peak": "replaygain_track_peak",
            "replaygain_album_gain": "replaygain_album_gain",
            "replaygain_album_peak": "replaygain_album_peak",
            "r128_track_gain": "R128_TRACK_GAIN",
            "r128_album_gain": "R128_ALBUM_GAIN",
        }
        for key, value in tags.items():
            ff_key = meta_key_map.get(key)
            if ff_key is not None:
                lines.append(f"{ff_key}={_escape_ffmetadata_value(value)}")

    ordered = sorted(chapters, key=lambda c: float(c[0]))
    for idx, (start_s, end_s, title) in enumerate(ordered):
        s_ms = max(0, round(float(start_s) * 1000.0))
        if end_s is not None:
            e_ms = max(s_ms, round(float(end_s) * 1000.0))
        elif idx + 1 < len(ordered):
            e_ms = max(s_ms, round(float(ordered[idx + 1][0]) * 1000.0))
        elif duration_seconds is not None:
            e_ms = max(s_ms, round(float(duration_seconds) * 1000.0))
        else:
            e_ms = s_ms
        lines.extend(
            [
                "",
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={s_ms}",
                f"END={e_ms}",
                f"title={_escape_ffmetadata_value(title)}",
            ]
        )
    return "\n".join(lines) + "\n"


def _safe_player_file_arg(path: str | Path) -> str:
    """Validate and resolve a local file path to an absolute string safe for CLI players."""
    raw = os.fspath(path)
    if not isinstance(raw, str) or "\x00" in raw or not raw.strip():
        raise ValueError(f"Invalid local file path: {path!r}")
    return str(Path(raw).expanduser().resolve())


def _safe_ffmpeg_file_arg(path: str | Path) -> str:
    """Format a local file path with an explicit ``file:`` protocol for ffmpeg/ffplay."""
    return f"file:{_safe_player_file_arg(path)}"


def _measure_true_peak_linear(
    frames_ch: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    oversample: int = 8,
    quality: str = "VHQ",
) -> float:
    """Return linear oversampled true peak of a channel-last (N, C) array."""
    n = frames_ch.shape[0]
    if n == 0 or frames_ch.size == 0:
        return 0.0
    pad = int(min(8192, max(0, n - 1))) if oversample > 1 and n > 1 else 0
    work = np.pad(frames_ch, ((pad, pad), (0, 0)), mode="reflect") if pad else frames_ch
    if oversample > 1:
        os_audio = soxr.resample(
            np.ascontiguousarray(work, dtype=np.float32),
            sample_rate,
            sample_rate * oversample,
            quality=quality,
        )
        if pad:
            os_audio = os_audio[pad * oversample : len(os_audio) - pad * oversample]
    else:
        os_audio = work
    return max(float(os_audio.max()), float(-os_audio.min()))


def _parse_bitrate_kbps(bitrate: str) -> float | None:
    match = _BITRATE_RE.match(bitrate)
    if match is None:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    if unit in ("k", "K"):
        return value
    if unit in ("m", "M"):
        return value * 1000.0
    return value / 1000.0


def _resolve_aac_cutoff_hz(bitrate: str, cutoff_hz: int | None) -> int | None:
    if cutoff_hz is not None:
        if isinstance(cutoff_hz, bool) or cutoff_hz <= 0:
            raise ValueError(f"cutoff_hz must be a positive integer, got {cutoff_hz!r}")
        return int(cutoff_hz)
    kbps = _parse_bitrate_kbps(bitrate)
    if kbps is None or kbps >= 256.0:
        return None
    if kbps >= 160.0:
        return 18000
    return 16000


def _encode_m4a_frames(
    frames: np.ndarray,
    path: str | Path,
    *,
    sample_rate: int = SAMPLE_RATE,
    bitrate: str = "320k",
    codec: str = "aac",
    max_peak_dbfs: float | None = None,
    cutoff_hz: int | None = None,
    tags: Mapping[str, str] | None = None,
    chapters: Sequence[tuple[float, float | None, str]] = (),
    warn_on_trim: bool = True,
) -> Path:
    """Shared ffmpeg M4A encoder used by AudioBuffer.save_m4a and core.export."""
    resolved_cutoff_hz = (
        _resolve_aac_cutoff_hz(bitrate, cutoff_hz)
        if (codec == "aac" or cutoff_hz is not None)
        else None
    )
    ffmpeg_bin = validate_m4a_export(
        bitrate=bitrate,
        codec=codec,
        max_peak_dbfs=max_peak_dbfs,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = frames
    if max_peak_dbfs is not None and work.size > 0:
        peak = _measure_true_peak_linear(
            work, sample_rate=sample_rate, oversample=8, quality="VHQ"
        )
        ceil = float(10.0 ** (float(max_peak_dbfs) / 20.0))
        if peak > ceil and peak > 1e-9:
            scale = (ceil * (1.0 - 1e-6)) / peak
            trim_db = float(20.0 * np.log10(scale))
            peak_db = float(20.0 * np.log10(peak))
            work = (work.astype(np.float64) * scale).astype(np.float32)
            if warn_on_trim:
                warnings.warn(
                    f"AudioBuffer.save_m4a trimmed true peak from {peak_db:.2f} dBTP "
                    f"to {float(max_peak_dbfs):.2f} dBFS ({trim_db:.2f} dB attenuation).",
                    UserWarning,
                    stacklevel=3,
                )
    pcm = np.ascontiguousarray(work, dtype="<f4").tobytes()
    codec_flags: list[str] = []
    if codec == "aac":
        codec_flags.extend(["-aac_pns", "0"])
    if resolved_cutoff_hz is not None:
        codec_flags.extend(["-cutoff", str(resolved_cutoff_hz)])
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(CHANNELS),
        "-i",
        "pipe:0",
    ]
    ffmeta_tmp: Path | None = None
    try:
        if chapters:
            duration_s = (
                float(work.shape[0]) / float(sample_rate) if sample_rate > 0 else None
            )
            ffmeta_text = format_ffmetadata(
                tags=tags,
                chapters=chapters,
                duration_seconds=duration_s,
            )
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".ffmeta",
                delete=False,
            ) as tmp_fh:
                tmp_fh.write(ffmeta_text)
                ffmeta_tmp = Path(tmp_fh.name)
            cmd.extend(
                [
                    "-f",
                    "ffmetadata",
                    "-i",
                    _safe_ffmpeg_file_arg(ffmeta_tmp),
                    "-map",
                    "0:a",
                    "-map_metadata",
                    "1",
                    "-map_chapters",
                    "1",
                ]
            )
        cmd.extend(
            [
                "-c:a",
                codec,
                "-b:a",
                bitrate,
                *codec_flags,
            ]
        )
        if tags and not chapters:
            meta_key_map = {
                "title": "title",
                "artist": "artist",
                "album": "album",
                "comment": "comment",
                "bpm": "TBPM",
            }
            for key, value in tags.items():
                ff_key = meta_key_map.get(key)
                if ff_key is not None:
                    cmd.extend(["-metadata", f"{ff_key}={value}"])
        safe_out = _safe_ffmpeg_file_arg(out)
        cmd.extend(["-movflags", "+faststart", "-f", "ipod", safe_out])
        proc = subprocess.run(cmd, input=pcm, capture_output=True, check=False)
    finally:
        if ffmeta_tmp is not None:
            with contextlib.suppress(OSError):
                ffmeta_tmp.unlink()
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg .m4a encoding failed (exit {proc.returncode}): {err}"
        )
    return out


def _validate_m4a_codec_and_peak(
    *,
    codec: str = "aac",
    max_peak_dbfs: float | None = None,
) -> None:
    if not isinstance(codec, str) or not codec.strip() or codec.strip().startswith("-"):
        raise ValueError(f"Invalid codec: {codec!r}")
    if max_peak_dbfs is not None and (
        isinstance(max_peak_dbfs, bool)
        or not isinstance(max_peak_dbfs, (int, float, np.floating))
        or not np.isfinite(float(max_peak_dbfs))
        or float(max_peak_dbfs) > 0.0
    ):
        raise ValueError(
            f"max_peak_dbfs must be a finite number <= 0.0, got {max_peak_dbfs!r}"
        )


def _validate_m4a_options(
    *,
    bitrate: str = "320k",
    codec: str = "aac",
    max_peak_dbfs: float | None = None,
) -> None:
    if not isinstance(bitrate, str) or not _BITRATE_RE.match(bitrate):
        raise ValueError(f"Invalid bitrate {bitrate!r}; expected e.g. '320k' or '256k'")
    if codec is None:
        raise ValueError(f"Invalid codec: {codec!r}")
    _validate_m4a_codec_and_peak(codec=codec, max_peak_dbfs=max_peak_dbfs)


def validate_m4a_export(
    *,
    bitrate: str = "320k",
    codec: str = "aac",
    max_peak_dbfs: float | None = None,
) -> str:
    """Validate M4A export arguments and ffmpeg availability, returning the ffmpeg path."""
    _validate_m4a_options(
        bitrate=bitrate,
        codec=codec,
        max_peak_dbfs=max_peak_dbfs,
    )
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "Optional host 'ffmpeg' executable not found on PATH; required only for opt-in .m4a export. "
            "Ensure 'ffmpeg' is installed and available on PATH, or disable M4A export with export_m4a=False "
            "(core WAV/FLAC/AIFF/OGG/MP3 export requires no external binaries)."
        )
    return ffmpeg_bin


validate_m4a_export_options = validate_m4a_export


def compute_m4a_peak_trim_db(
    buf: AudioBuffer,
    max_peak_dbfs: float | None,
    *,
    sample_rate: int | None = None,
) -> float:
    """Return 8x true-peak attenuation in dB (<= 0.0) applied by `_encode_m4a_frames`."""
    if max_peak_dbfs is None or buf.num_samples == 0:
        return 0.0
    target_sr = buf.sample_rate if sample_rate is None else int(sample_rate)
    frames = buf.to_frames_channels()
    if target_sr != buf.sample_rate and frames.shape[0] > 0:
        frames = soxr.resample(
            np.ascontiguousarray(frames, dtype=np.float32),
            buf.sample_rate,
            target_sr,
            quality="VHQ",
        )
    peak = _measure_true_peak_linear(
        frames, sample_rate=target_sr, oversample=8, quality="VHQ"
    )
    if peak <= 1e-9:
        return 0.0
    ceil = float(10.0 ** (float(max_peak_dbfs) / 20.0))
    if peak <= ceil:
        return 0.0
    scale = (ceil * (1.0 - 1e-6)) / peak
    return float(20.0 * np.log10(scale))
