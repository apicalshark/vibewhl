"""Pure-Python sidecar CUE sheet formatter and writer (75 fps CD-DA MM:SS:FF)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from vibewhl.core._wav_chunks import CueMarker
from vibewhl.core.errors import ParameterValidationError

_MAX_CUE_TRACKS = 99
_CDDA_FPS = 75
_CONTROL_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f]+")

__all__ = [
    "format_cue_sheet",
    "write_cue_sheet",
]


def _sanitize_cue_text(text: str) -> str:
    """Strip control characters and replace double quotes for valid CUE syntax."""
    cleaned = _CONTROL_RE.sub(" ", text).replace('"', "'").strip()
    return cleaned


def _samples_to_cue_index(position_samples: int, sample_rate: int) -> str:
    """Convert a non-negative sample offset to CD-DA 75 fps ``MM:SS:FF``."""
    if position_samples < 0:
        raise ParameterValidationError(
            f"Marker position_samples must be >= 0, got {position_samples}",
            parameter="position_samples",
            value=position_samples,
            valid_range=">= 0",
        )
    if sample_rate <= 0:
        raise ParameterValidationError(
            f"sample_rate must be > 0, got {sample_rate}",
            parameter="sample_rate",
            value=sample_rate,
            valid_range="> 0",
        )
    total_frames = (position_samples * _CDDA_FPS + sample_rate // 2) // sample_rate
    minutes = total_frames // (60 * _CDDA_FPS)
    seconds = (total_frames // _CDDA_FPS) % 60
    frames = total_frames % _CDDA_FPS
    return f"{minutes:02d}:{seconds:02d}:{frames:02d}"


def _cue_file_type(audio_filename: str) -> str:
    suffix = Path(audio_filename).suffix.lower()
    if suffix == ".mp3":
        return "MP3"
    if suffix in (".aif", ".aiff"):
        return "AIFF"
    return "WAVE"


def format_cue_sheet(
    audio_filename: str,
    markers: Sequence[CueMarker] = (),
    *,
    sample_rate: int = 48000,
    title: str | None = None,
    performer: str | None = None,
    genre: str | None = None,
    date: str | None = None,
    comment: str | None = None,
    isrc: str | None = None,
) -> str:
    """Format a standards-compliant CUE sheet string for ``audio_filename`` and ``markers``.

    Markers are sorted chronologically by ``position_samples`` and converted to
    75 fps ``MM:SS:FF`` indices. Enforces the 99-track CD-DA limit via
    :class:`ParameterValidationError`, and emits a safe single-track ``00:00:00``
    entry when zero markers are supplied.
    """
    if not audio_filename or not isinstance(audio_filename, str):
        raise ParameterValidationError(
            f"audio_filename must be a non-empty string, got {audio_filename!r}",
            parameter="audio_filename",
            value=audio_filename,
        )
    if sample_rate <= 0:
        raise ParameterValidationError(
            f"sample_rate must be > 0, got {sample_rate}",
            parameter="sample_rate",
            value=sample_rate,
            valid_range="> 0",
        )
    if len(markers) > _MAX_CUE_TRACKS:
        raise ParameterValidationError(
            f"CUE sheet supports at most {_MAX_CUE_TRACKS} tracks, got {len(markers)}",
            parameter="markers",
            value=len(markers),
            valid_range=f"<= {_MAX_CUE_TRACKS}",
        )

    lines: list[str] = []
    if genre:
        clean_genre = _sanitize_cue_text(genre)
        if clean_genre:
            lines.append(f'REM GENRE "{clean_genre}"')
    if date:
        clean_date = _sanitize_cue_text(date)
        if clean_date:
            lines.append(f"REM DATE {clean_date}")
    if comment:
        clean_comment = _sanitize_cue_text(comment)
        if clean_comment:
            lines.append(f'REM COMMENT "{clean_comment}"')

    clean_performer = _sanitize_cue_text(performer) if performer else ""
    clean_title = _sanitize_cue_text(title) if title else ""
    if clean_performer:
        lines.append(f'PERFORMER "{clean_performer}"')
    if clean_title:
        lines.append(f'TITLE "{clean_title}"')

    safe_file = _sanitize_cue_text(Path(audio_filename).name)
    file_type = _cue_file_type(safe_file)
    lines.append(f'FILE "{safe_file}" {file_type}')

    sorted_markers = sorted(
        markers,
        key=lambda m: (
            int(m.position_samples),
            m.cue_id if m.cue_id is not None else 0,
        ),
    )

    if not sorted_markers:
        fallback_title = (
            clean_title or _sanitize_cue_text(Path(safe_file).stem) or "Track 01"
        )
        lines.append("  TRACK 01 AUDIO")
        lines.append(f'    TITLE "{fallback_title}"')
        if clean_performer:
            lines.append(f'    PERFORMER "{clean_performer}"')
        if isrc:
            clean_isrc = _sanitize_cue_text(isrc)
            if clean_isrc:
                lines.append(f"    ISRC {clean_isrc}")
        lines.append("    INDEX 01 00:00:00")
    else:
        for track_num, marker in enumerate(sorted_markers, start=1):
            track_title = _sanitize_cue_text(marker.label) or f"Track {track_num:02d}"
            idx_str = _samples_to_cue_index(int(marker.position_samples), sample_rate)
            lines.append(f"  TRACK {track_num:02d} AUDIO")
            lines.append(f'    TITLE "{track_title}"')
            if clean_performer:
                lines.append(f'    PERFORMER "{clean_performer}"')
            if isrc and track_num == 1:
                clean_isrc = _sanitize_cue_text(isrc)
                if clean_isrc:
                    lines.append(f"    ISRC {clean_isrc}")
            lines.append(f"    INDEX 01 {idx_str}")

    return "\n".join(lines) + "\n"


def write_cue_sheet(
    cue_path: str | Path,
    audio_filename: str,
    markers: Sequence[CueMarker] = (),
    *,
    sample_rate: int = 48000,
    title: str | None = None,
    performer: str | None = None,
    genre: str | None = None,
    date: str | None = None,
    comment: str | None = None,
    isrc: str | None = None,
) -> Path:
    """Write a sidecar CUE sheet to ``cue_path`` and return its :class:`Path`."""
    content = format_cue_sheet(
        audio_filename,
        markers,
        sample_rate=sample_rate,
        title=title,
        performer=performer,
        genre=genre,
        date=date,
        comment=comment,
        isrc=isrc,
    )
    out = Path(cue_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return out
