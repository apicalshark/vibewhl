"""Opt-in FFmpeg video audio extraction (MP4/MOV) and lossless video stream-copy muxing."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core._m4a import _safe_ffmpeg_file_arg
from vibewhl.core.buffer import CHANNELS, SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    AssetNotFoundError,
    DSPExecutionError,
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.export import ExportConfig, ExportFormat, export_buffer

SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".m4v"})


def _require_allow_ffmpeg(*, allow_ffmpeg: bool, operation: str) -> None:
    if not allow_ffmpeg:
        raise DSPExecutionError(
            f"{operation} requires opt-in FFmpeg execution. Pass allow_ffmpeg=True to enable.",
            hint="Pass allow_ffmpeg=True explicitly (ADR 0012 / ADR 0017).",
        )


def _require_binary(name: str) -> str:
    exe = shutil.which(name)
    if exe is None:
        raise DSPExecutionError(
            f"Required external binary '{name}' was not found on PATH.",
            hint=f"Install ffmpeg/ffprobe and ensure '{name}' is available on PATH.",
        )
    return exe


def _validate_ffmpeg_token(name: str, value: Any) -> str:
    """Validate a string option passed to FFmpeg against leading-dash flag injection."""
    if not isinstance(value, str):
        raise TypeValidationError(
            f"{name} must be a string, got {type(value).__name__}",
            parameter=name,
            expected_type="str",
            actual_type=type(value).__name__,
        )
    token = value.strip()
    if not token:
        raise ParameterValidationError(
            f"{name} must be a non-empty string.",
            parameter=name,
            value=value,
        )
    if token.startswith("-"):
        raise ParameterValidationError(
            f"{name} must not start with '-' (flag injection rejected): {value!r}",
            parameter=name,
            value=value,
            hint=f"Pass a plain value for {name} without a leading '-'.",
        )
    if any(ord(ch) < 32 or ch == "\x7f" for ch in token):
        raise ParameterValidationError(
            f"{name} contains disallowed control characters: {value!r}",
            parameter=name,
            value=value,
        )
    return token


def _parse_finite_nonneg_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def _parse_optional_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0.0 and math.isfinite(num / den):
                return round(num / den, 4)
        except ValueError:
            return None
        return None
    try:
        val = float(rate_str)
        return round(val, 4) if math.isfinite(val) and val > 0.0 else None
    except ValueError:
        return None


@dataclass(frozen=True)
class AudioStreamInfo:
    """Metadata for an individual audio track inside a video container."""

    index: int
    stream_order: int
    codec_name: str
    sample_rate: int | None = None
    channels: int | None = None
    channel_layout: str | None = None
    language: str | None = None
    title: str | None = None
    duration_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "stream_order": self.stream_order,
            "codec_name": self.codec_name,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "channel_layout": self.channel_layout,
            "language": self.language,
            "title": self.title,
            "duration_sec": self.duration_sec,
        }


@dataclass(frozen=True)
class VideoMetadata:
    """Probed container, video, timecode, and audio-stream metadata."""

    path: str
    format_name: str
    duration_sec: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    video_codec: str | None = None
    timecode: str | None = None
    audio_streams: tuple[AudioStreamInfo, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "format_name": self.format_name,
            "duration_sec": self.duration_sec,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "video_codec": self.video_codec,
            "timecode": self.timecode,
            "audio_streams": [s.to_dict() for s in self.audio_streams],
        }

    def to_json(self, *, compact: bool = False) -> str:
        payload = self.to_dict()
        if compact:
            return json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return json.dumps(payload, indent=2, allow_nan=False)


@dataclass(frozen=True)
class VideoMuxResult:
    """Result returned by :func:`mux_audio_into_video`."""

    video_path: str
    audio_path: str
    output_path: str
    command: list[str]
    audio_codec: str
    audio_bitrate: str
    offset_sec: float = 0.0
    timecode: str | None = None
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_path": self.video_path,
            "audio_path": self.audio_path,
            "output_path": self.output_path,
            "command": list(self.command),
            "audio_codec": self.audio_codec,
            "audio_bitrate": self.audio_bitrate,
            "offset_sec": self.offset_sec,
            "timecode": self.timecode,
            "dry_run": self.dry_run,
        }

    def to_json(self, *, compact: bool = False) -> str:
        payload = self.to_dict()
        if compact:
            return json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return json.dumps(payload, indent=2, allow_nan=False)


def parse_ffprobe_metadata(
    video_path: str | Path, payload: dict[str, Any]
) -> VideoMetadata:
    """Parse raw ``ffprobe -show_format -show_streams`` JSON into :class:`VideoMetadata`."""
    if not isinstance(payload, Mapping):
        raise TypeValidationError(
            f"ffprobe payload must be a JSON object/mapping, got {type(payload).__name__}",
            parameter="payload",
            expected_type="Mapping[str, Any]",
            actual_type=type(payload).__name__,
            hint="Pass the decoded dict returned by ffprobe -print_format json.",
        )
    fmt_raw = payload.get("format")
    if fmt_raw is not None and not isinstance(fmt_raw, Mapping):
        raise ParameterValidationError(
            f"Malformed ffprobe payload: 'format' must be a mapping, got {type(fmt_raw).__name__}",
            parameter="payload.format",
            value=fmt_raw,
        )
    fmt: Mapping[str, Any] = fmt_raw or {}

    streams_raw = payload.get("streams")
    if streams_raw is not None and not isinstance(streams_raw, list):
        raise ParameterValidationError(
            f"Malformed ffprobe payload: 'streams' must be a list, got {type(streams_raw).__name__}",
            parameter="payload.streams",
            value=streams_raw,
        )
    streams: list[Any] = streams_raw or []

    fmt_tags_raw = fmt.get("tags")
    if fmt_tags_raw is not None and not isinstance(fmt_tags_raw, Mapping):
        raise ParameterValidationError(
            f"Malformed ffprobe payload: 'format.tags' must be a mapping, got {type(fmt_tags_raw).__name__}",
            parameter="payload.format.tags",
            value=fmt_tags_raw,
        )
    fmt_tags: Mapping[str, Any] = fmt_tags_raw or {}
    tc_raw = fmt_tags.get("timecode")
    timecode: str | None = (
        str(tc_raw) if tc_raw is not None and str(tc_raw).strip() else None
    )

    duration_sec = _parse_finite_nonneg_float(fmt.get("duration"))

    width: int | None = None
    height: int | None = None
    fps: float | None = None
    video_codec: str | None = None
    audio_streams: list[AudioStreamInfo] = []

    for st in streams:
        if not isinstance(st, Mapping):
            continue
        ctype = st.get("codec_type")
        tags_raw = st.get("tags")
        tags: Mapping[str, Any] = tags_raw if isinstance(tags_raw, Mapping) else {}
        if timecode is None and tags.get("timecode"):
            timecode = str(tags["timecode"])
        if ctype == "video" and video_codec is None:
            video_codec = str(st.get("codec_name") or "") or None
            width = _parse_optional_int(st.get("width"))
            height = _parse_optional_int(st.get("height"))
            rate_raw = st.get("avg_frame_rate") or st.get("r_frame_rate")
            fps = _parse_fps(str(rate_raw) if rate_raw is not None else None)
        elif ctype == "audio":
            sr_val = _parse_optional_int(st.get("sample_rate"))
            ch_val = _parse_optional_int(st.get("channels"))
            sdur_raw = st.get("duration")
            sdur_val = (
                _parse_finite_nonneg_float(sdur_raw)
                if sdur_raw is not None
                else duration_sec
            )
            idx_val = _parse_optional_int(st.get("index"))
            audio_streams.append(
                AudioStreamInfo(
                    index=idx_val if idx_val is not None else len(audio_streams),
                    stream_order=len(audio_streams),
                    codec_name=str(st.get("codec_name") or "unknown"),
                    sample_rate=sr_val,
                    channels=ch_val,
                    channel_layout=str(st["channel_layout"])
                    if st.get("channel_layout")
                    else None,
                    language=str(tags["language"]) if tags.get("language") else None,
                    title=str(tags["title"]) if tags.get("title") else None,
                    duration_sec=sdur_val,
                )
            )

    return VideoMetadata(
        path=str(video_path),
        format_name=str(fmt.get("format_name") or Path(video_path).suffix.lstrip(".")),
        duration_sec=duration_sec,
        width=width,
        height=height,
        fps=fps,
        video_codec=video_codec,
        timecode=timecode,
        audio_streams=tuple(audio_streams),
    )


def probe_video_metadata(
    video_path: str | Path,
    *,
    allow_ffmpeg: bool = False,
) -> VideoMetadata:
    """Probe MP4/MOV video container metadata, timecode, and audio streams via ``ffprobe``."""
    _require_allow_ffmpeg(allow_ffmpeg=allow_ffmpeg, operation="probe_video_metadata")
    vp = Path(video_path)
    if not vp.is_file():
        raise AssetNotFoundError(f"Video file not found: {vp}")
    ffprobe_exe = _require_binary("ffprobe")
    cmd = [
        ffprobe_exe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        _safe_ffmpeg_file_arg(vp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise DSPExecutionError(
            f"ffprobe failed for '{vp}' (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise DSPExecutionError(
            f"ffprobe returned invalid JSON for '{vp}': {exc}"
        ) from exc
    return parse_ffprobe_metadata(vp, payload)


def build_extract_audio_command(
    video_path: str | Path,
    *,
    audio_stream_index: int = 0,
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build deterministic ``ffmpeg`` command to decode a selected audio stream to float32 PCM."""
    if (
        isinstance(audio_stream_index, bool)
        or not isinstance(audio_stream_index, int)
        or audio_stream_index < 0
    ):
        raise ParameterValidationError(
            f"audio_stream_index must be an integer >= 0, got {audio_stream_index!r}",
            parameter="audio_stream_index",
        )
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate <= 0
    ):
        raise ParameterValidationError(
            f"sample_rate must be a positive integer, got {sample_rate!r}",
            parameter="sample_rate",
            value=sample_rate,
            valid_range="> 0 (int)",
        )
    if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
        raise ParameterValidationError(
            f"channels must be a positive integer, got {channels!r}",
            parameter="channels",
            value=channels,
            valid_range="> 0 (int)",
        )
    return [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        _safe_ffmpeg_file_arg(Path(video_path)),
        "-map",
        f"0:a:{audio_stream_index}",
        "-vn",
        "-ac",
        str(int(channels)),
        "-ar",
        str(int(sample_rate)),
        "-f",
        "f32le",
        "pipe:1",
    ]


def extract_audio_from_video(
    video_path: str | Path,
    *,
    audio_stream_index: int = 0,
    target_sample_rate: int = SAMPLE_RATE,
    probe_metadata: bool = True,
    allow_ffmpeg: bool = False,
    dry_run: bool = False,
) -> tuple[AudioBuffer, VideoMetadata | None]:
    """Extract a selected audio stream from an MP4/MOV video into a canonical ``AudioBuffer``."""
    if not dry_run:
        _require_allow_ffmpeg(
            allow_ffmpeg=allow_ffmpeg, operation="extract_audio_from_video"
        )
    vp = Path(video_path)
    if not vp.is_file():
        raise AssetNotFoundError(f"Video file not found: {vp}")
    if vp.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ParameterValidationError(
            f"Unsupported video container extension {vp.suffix!r}. "
            f"Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}",
            parameter="video_path",
        )
    if (
        isinstance(audio_stream_index, bool)
        or not isinstance(audio_stream_index, int)
        or audio_stream_index < 0
    ):
        raise ParameterValidationError(
            f"audio_stream_index must be an integer >= 0, got {audio_stream_index!r}",
            parameter="audio_stream_index",
        )
    if (
        isinstance(target_sample_rate, bool)
        or not isinstance(target_sample_rate, int)
        or target_sample_rate <= 0
    ):
        raise ParameterValidationError(
            f"target_sample_rate must be a positive integer, got {target_sample_rate!r}",
            parameter="target_sample_rate",
            value=target_sample_rate,
            valid_range="> 0 (int)",
        )
    if dry_run:
        build_extract_audio_command(
            vp,
            audio_stream_index=audio_stream_index,
            sample_rate=target_sample_rate,
            channels=CHANNELS,
        )
        return AudioBuffer.silence(0), None

    meta: VideoMetadata | None = None
    if probe_metadata and shutil.which("ffprobe") is not None:
        meta = probe_video_metadata(vp, allow_ffmpeg=allow_ffmpeg)
        if meta.audio_streams and audio_stream_index >= len(meta.audio_streams):
            raise ParameterValidationError(
                f"Requested audio_stream_index={audio_stream_index}, but '{vp.name}' has only "
                f"{len(meta.audio_streams)} audio stream(s).",
                parameter="audio_stream_index",
                value=audio_stream_index,
            )

    ffmpeg_exe = _require_binary("ffmpeg")
    cmd = build_extract_audio_command(
        vp,
        audio_stream_index=audio_stream_index,
        sample_rate=target_sample_rate,
        channels=CHANNELS,
        ffmpeg_bin=ffmpeg_exe,
    )
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise DSPExecutionError(
            f"ffmpeg audio extraction failed for '{vp}' (stream 0:a:{audio_stream_index}): {err}"
        )
    raw = proc.stdout
    frame_bytes = CHANNELS * 4
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        return AudioBuffer.silence(0), meta
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype="<f4").reshape(
        n_frames, CHANNELS
    )
    stereo = np.ascontiguousarray(arr.T, dtype=np.float32)
    return AudioBuffer(stereo), meta


def build_mux_video_command(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
    *,
    audio_codec: str = "aac",
    audio_bitrate: str = "320k",
    offset_sec: float = 0.0,
    timecode: str | None = None,
    shortest: bool = False,
    replace_audio: bool = True,
    force: bool = True,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build deterministic ``ffmpeg`` command to stream-copy video and mux rendered audio."""
    off = validate_finite_float("offset_sec", offset_sec)
    codec_tok = _validate_ffmpeg_token("audio_codec", audio_codec)
    bitrate_tok = _validate_ffmpeg_token("audio_bitrate", audio_bitrate)
    tc_tok: str | None = None
    if timecode is not None:
        if not isinstance(timecode, str):
            raise TypeValidationError(
                f"timecode must be a string or None, got {type(timecode).__name__}",
                parameter="timecode",
                expected_type="str | None",
                actual_type=type(timecode).__name__,
            )
        if timecode.strip():
            tc_tok = _validate_ffmpeg_token("timecode", timecode)
    cmd = [ffmpeg_bin, "-v", "error", "-y" if force else "-n"]
    cmd.extend(["-i", _safe_ffmpeg_file_arg(Path(video_path))])
    if abs(off) > 1e-9:
        cmd.extend(["-itsoffset", f"{off:.6f}"])
    cmd.extend(["-i", _safe_ffmpeg_file_arg(Path(audio_path))])
    if replace_audio:
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
    else:
        cmd.extend(["-map", "0:v:0", "-map", "0:a?", "-map", "1:a:0"])
    cmd.extend(["-c:v", "copy", "-c:a", codec_tok])
    if codec_tok.lower() not in (
        "copy",
        "pcm_s16le",
        "pcm_s24le",
        "pcm_f32le",
        "flac",
    ):
        cmd.extend(["-b:a", bitrate_tok])
    if tc_tok is not None:
        cmd.extend(["-timecode", tc_tok])
    if shortest:
        cmd.append("-shortest")
    if Path(output_path).suffix.lower() in (".mp4", ".m4v"):
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(_safe_ffmpeg_file_arg(Path(output_path)))
    return cmd


def mux_audio_into_video(
    video_path: str | Path,
    audio_or_path: AudioBuffer | str | Path,
    output_path: str | Path,
    *,
    audio_codec: str = "aac",
    audio_bitrate: str = "320k",
    offset_sec: float = 0.0,
    timecode: str | None = None,
    shortest: bool = False,
    replace_audio: bool = True,
    force: bool = False,
    dry_run: bool = False,
    allow_ffmpeg: bool = False,
) -> VideoMuxResult:
    """Mux an ``AudioBuffer`` or audio file into an MP4/MOV video with lossless ``-c:v copy``."""
    if not dry_run:
        _require_allow_ffmpeg(
            allow_ffmpeg=allow_ffmpeg, operation="mux_audio_into_video"
        )
    vp = Path(video_path)
    if not vp.is_file():
        raise AssetNotFoundError(f"Video file not found: {vp}")
    if vp.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ParameterValidationError(
            f"Unsupported input video extension {vp.suffix!r}. "
            f"Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}",
            parameter="video_path",
        )
    out_p = Path(output_path)
    if out_p.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ParameterValidationError(
            f"Unsupported output video extension {out_p.suffix!r}. "
            f"Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}",
            parameter="output_path",
        )
    if out_p.exists() and not force:
        raise ParameterValidationError(
            f"Output video file already exists: {out_p} (pass force=True to overwrite).",
            parameter="output_path",
        )
    off = validate_finite_float("offset_sec", offset_sec)

    if isinstance(audio_or_path, AudioBuffer):
        if dry_run:
            cmd = build_mux_video_command(
                vp,
                Path("<in-memory-audio.wav>"),
                out_p,
                audio_codec=audio_codec,
                audio_bitrate=audio_bitrate,
                offset_sec=off,
                timecode=timecode,
                shortest=shortest,
                replace_audio=replace_audio,
                force=force,
            )
            return VideoMuxResult(
                video_path=str(vp),
                audio_path="<in-memory-audio.wav>",
                output_path=str(out_p),
                command=cmd,
                audio_codec=audio_codec,
                audio_bitrate=audio_bitrate,
                offset_sec=off,
                timecode=timecode,
                dry_run=True,
            )
        ffmpeg_exe = _require_binary("ffmpeg")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="vibewhl_mux_") as td:
            tmp_wav = Path(td) / "mux_audio.wav"
            export_buffer(
                audio_or_path,
                tmp_wav,
                config=ExportConfig(format=ExportFormat.WAV, bit_depth=24),
            )
            cmd = build_mux_video_command(
                vp,
                tmp_wav,
                out_p,
                audio_codec=audio_codec,
                audio_bitrate=audio_bitrate,
                offset_sec=off,
                timecode=timecode,
                shortest=shortest,
                replace_audio=replace_audio,
                force=force,
                ffmpeg_bin=ffmpeg_exe,
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise DSPExecutionError(
                    f"ffmpeg video mux failed (exit {proc.returncode}): {proc.stderr.strip()}"
                )
        return VideoMuxResult(
            video_path=str(vp),
            audio_path="<in-memory-audio.wav>",
            output_path=str(out_p),
            command=cmd,
            audio_codec=audio_codec,
            audio_bitrate=audio_bitrate,
            offset_sec=off,
            timecode=timecode,
            dry_run=False,
        )

    ap = Path(audio_or_path)
    if not ap.is_file():
        raise AssetNotFoundError(f"Audio file not found: {ap}")
    if dry_run:
        cmd = build_mux_video_command(
            vp,
            ap,
            out_p,
            audio_codec=audio_codec,
            audio_bitrate=audio_bitrate,
            offset_sec=off,
            timecode=timecode,
            shortest=shortest,
            replace_audio=replace_audio,
            force=force,
        )
        return VideoMuxResult(
            video_path=str(vp),
            audio_path=str(ap),
            output_path=str(out_p),
            command=cmd,
            audio_codec=audio_codec,
            audio_bitrate=audio_bitrate,
            offset_sec=off,
            timecode=timecode,
            dry_run=True,
        )

    ffmpeg_exe = _require_binary("ffmpeg")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_mux_video_command(
        vp,
        ap,
        out_p,
        audio_codec=audio_codec,
        audio_bitrate=audio_bitrate,
        offset_sec=off,
        timecode=timecode,
        shortest=shortest,
        replace_audio=replace_audio,
        force=force,
        ffmpeg_bin=ffmpeg_exe,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise DSPExecutionError(
            f"ffmpeg video mux failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return VideoMuxResult(
        video_path=str(vp),
        audio_path=str(ap),
        output_path=str(out_p),
        command=cmd,
        audio_codec=audio_codec,
        audio_bitrate=audio_bitrate,
        offset_sec=off,
        timecode=timecode,
        dry_run=False,
    )


__all__ = [
    "SUPPORTED_VIDEO_EXTENSIONS",
    "AudioStreamInfo",
    "VideoMetadata",
    "VideoMuxResult",
    "build_extract_audio_command",
    "build_mux_video_command",
    "extract_audio_from_video",
    "mux_audio_into_video",
    "parse_ffprobe_metadata",
    "probe_video_metadata",
]
