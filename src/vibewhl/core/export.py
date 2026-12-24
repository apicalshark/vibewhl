"""Unified multi-format audio export with resampling, TPDF dithering, and metadata."""

from __future__ import annotations

import contextlib
import io
import math
import os
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import pedalboard.io as pb_io
import soundfile as sf

from vibewhl.core._tagging import (
    read_container_tags as _read_container_tags,
)
from vibewhl.core._tagging import (
    write_container_tags as _write_container_tags,
)
from vibewhl.core._wav_chunks import (
    BwfMetadata,
    CueMarker,
    SamplerLoop,
    append_wav_riff_chunks,
)
from vibewhl.core.buffer import (
    ClipGuard,
    _validate_wav_export_options,
    prepare_export_frames,
)
from vibewhl.core.dither import DitherMode, normalize_dither_mode
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.params import Param

if TYPE_CHECKING:
    from vibewhl.core.buffer import AudioBuffer

SAMPLE_RATE: int = 48000
CHANNELS: int = 2
_UNSET: Any = object()

_MIN_SAMPLE_RATE: int = 8000
_MAX_SAMPLE_RATE: int = 192000

_MP3_VALID_SAMPLE_RATES: frozenset[int] = frozenset(
    {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000}
)
_MP3_VALID_CBR_KBPS: frozenset[int] = frozenset(
    {32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320}
)
_OGG_VALID_KBPS: frozenset[int] = frozenset(
    {64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 500}
)
_PEDALBOARD_NAMED_QUALITIES: frozenset[str] = frozenset(
    {"best", "worst", "fastest", "slowest"}
)
_METADATA_STRING_FIELDS: tuple[str, ...] = (
    "title",
    "artist",
    "album",
    "album_artist",
    "composer",
    "songwriter",
    "producer",
    "arranger",
    "original_artist",
    "website",
    "genre",
    "date",
    "year",
    "comment",
    "isrc",
    "copyright",
    "publisher",
    "key",
    "mood",
    "grouping",
    "lyrics",
    "encoder",
)
_METADATA_INT_FIELDS: tuple[str, ...] = (
    "track_number",
    "track_total",
    "disc_number",
    "disc_total",
)
_METADATA_KEYS: frozenset[str] = frozenset(
    {
        *_METADATA_STRING_FIELDS,
        *_METADATA_INT_FIELDS,
        "bpm",
        "cover_art",
        "cover_art_mime",
        "bwf",
        "cue_markers",
        "sampler_loop",
    }
)

_EXTENSION_TO_FORMAT: dict[str, str] = {
    ".wav": "wav",
    ".flac": "flac",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".aif": "aiff",
    ".aiff": "aiff",
    ".m4a": "m4a",
}

_LOSSLESS_FORMATS: frozenset[str] = frozenset({"wav", "flac", "aiff"})
_LOSSY_FORMATS: frozenset[str] = frozenset({"mp3", "ogg", "m4a"})

_BITRATE_RE = re.compile(r"^\s*(\d+)\s*(?:k|kbps)?\s*$", re.IGNORECASE)
_VBR_RE = re.compile(r"^\s*v([0-9])\s*$", re.IGNORECASE)


class ExportFormat(str, Enum):
    """Supported audio export container formats."""

    WAV = "wav"
    FLAC = "flac"
    MP3 = "mp3"
    OGG = "ogg"
    AIFF = "aiff"
    M4A = "m4a"

    @classmethod
    def parse(cls, value: ExportFormat | str) -> ExportFormat:
        """Parse a format enum or case-insensitive string (e.g. 'wav', 'aif', 'MP3')."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"Unsupported export format: {value!r}")
        norm = value.strip().lower().lstrip(".")
        if norm == "aif":
            norm = "aiff"
        try:
            return cls(norm)
        except ValueError as exc:
            supported = ", ".join(fmt.value for fmt in cls)
            raise ValueError(
                f"Unsupported export format {value!r}. Supported formats: {supported}."
            ) from exc

    @classmethod
    def from_path(cls, path: str | Path) -> ExportFormat:
        """Infer ExportFormat from a file path extension."""
        suffix = Path(path).suffix.lower()
        fmt_str = _EXTENSION_TO_FORMAT.get(suffix)
        if fmt_str is None:
            supported = ", ".join(sorted(_EXTENSION_TO_FORMAT))
            raise ValueError(
                f"Cannot infer export format from extension {suffix!r} on {str(path)!r}. "
                f"Pass format=... explicitly or use a supported extension ({supported})."
            )
        return cls(fmt_str)


@dataclass(frozen=True)
class ExportResult(os.PathLike[str]):
    """Structured result returned by ``export_buffer()`` and ``AudioBuffer.export()``."""

    path: Path
    format: ExportFormat
    written_tags: tuple[str, ...] = ()
    dropped_tags: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def __fspath__(self) -> str:
        return os.fspath(self.path)

    def __str__(self) -> str:
        return str(self.path)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ExportResult):
            return (
                self.path == other.path
                and self.format == other.format
                and self.written_tags == other.written_tags
                and self.dropped_tags == other.dropped_tags
                and self.warnings == other.warnings
            )
        if isinstance(other, PurePath):
            return self.path == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.path)


@dataclass(frozen=True)
class ExportMetadata:
    """Container metadata tags, cover art, and WAV RIFF chunk metadata."""

    title: str | None = None
    artist: str | None = None
    album: str | None = None
    album_artist: str | None = None
    composer: str | None = None
    songwriter: str | None = None
    producer: str | None = None
    arranger: str | None = None
    original_artist: str | None = None
    website: str | None = None
    genre: str | None = None
    date: str | None = None
    year: str | int | None = None
    track_number: int | None = None
    track_total: int | None = None
    disc_number: int | None = None
    disc_total: int | None = None
    comment: str | None = None
    isrc: str | None = None
    copyright: str | None = None
    publisher: str | None = None
    bpm: Annotated[
        float | int | str | None,
        Param(
            min=1.0,
            max=999.0,
            unit="BPM",
            description="Track tempo in beats per minute",
        ),
    ] = None
    key: str | None = None
    mood: str | None = None
    grouping: str | None = None
    lyrics: str | None = None
    encoder: str | None = None
    cover_art: Path | bytes | None = None
    cover_art_mime: str | None = None
    bwf: BwfMetadata | None = None
    cue_markers: tuple[CueMarker, ...] = ()
    sampler_loop: SamplerLoop | None = None

    def __post_init__(self) -> None:
        for field_name in _METADATA_STRING_FIELDS:
            val = getattr(self, field_name)
            if val is None:
                continue
            if (
                field_name == "year"
                and isinstance(val, int)
                and not isinstance(val, bool)
            ):
                object.__setattr__(self, "year", str(val))
                continue
            if not isinstance(val, str):
                raise TypeValidationError(
                    f"Metadata field {field_name!r} must be a string, got {type(val).__name__}",
                    parameter=field_name,
                    expected_type="str",
                    actual_type=type(val).__name__,
                )
        for field_name in _METADATA_INT_FIELDS:
            val = getattr(self, field_name)
            if val is not None and (
                isinstance(val, bool) or not isinstance(val, int) or val < 1
            ):
                raise ParameterValidationError(
                    f"Metadata field {field_name!r} must be a positive int, got {val!r}",
                    parameter=field_name,
                    value=val,
                )
        if self.bpm is not None:
            _format_bpm(self.bpm)
        if self.cover_art is not None and not isinstance(
            self.cover_art, (bytes, bytearray, Path, str)
        ):
            raise TypeValidationError(
                f"Metadata field 'cover_art' must be bytes or Path, got {type(self.cover_art).__name__}",
                parameter="cover_art",
                expected="bytes | Path",
                actual=type(self.cover_art).__name__,
            )
        if isinstance(self.cover_art, str):
            object.__setattr__(self, "cover_art", Path(self.cover_art))
        elif isinstance(self.cover_art, bytearray):
            object.__setattr__(self, "cover_art", bytes(self.cover_art))
        if self.cover_art_mime is not None and not isinstance(self.cover_art_mime, str):
            raise TypeValidationError(
                f"Metadata field 'cover_art_mime' must be a string, got {type(self.cover_art_mime).__name__}",
                parameter="cover_art_mime",
                expected="str",
                actual=type(self.cover_art_mime).__name__,
            )
        if self.bwf is not None and not isinstance(self.bwf, BwfMetadata):
            raise TypeValidationError(
                f"Metadata field 'bwf' must be BwfMetadata or None, got {type(self.bwf).__name__}",
                parameter="bwf",
                expected="BwfMetadata | None",
                actual=type(self.bwf).__name__,
            )
        if self.cue_markers:
            norm_cues = tuple(self.cue_markers)
            for cm in norm_cues:
                if not isinstance(cm, CueMarker):
                    raise TypeValidationError(
                        f"cue_markers entries must be CueMarker instances, got {type(cm).__name__}",
                        parameter="cue_markers",
                        expected="CueMarker",
                        actual=type(cm).__name__,
                    )
            object.__setattr__(self, "cue_markers", norm_cues)
        if self.sampler_loop is not None and not isinstance(
            self.sampler_loop, SamplerLoop
        ):
            raise TypeValidationError(
                f"Metadata field 'sampler_loop' must be SamplerLoop or None, got {type(self.sampler_loop).__name__}",
                parameter="sampler_loop",
                expected="SamplerLoop | None",
                actual=type(self.sampler_loop).__name__,
            )

    @classmethod
    def coerce(
        cls, value: ExportMetadata | Mapping[str, Any] | None
    ) -> ExportMetadata | None:
        """Coerce an ExportMetadata instance or dict-like mapping into ExportMetadata."""
        if value is None:
            return None
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            unknown = set(value.keys()) - _METADATA_KEYS
            if unknown:
                raise ValueError(
                    f"Unsupported metadata field(s): {sorted(unknown)}. "
                    f"Supported fields: {sorted(_METADATA_KEYS)}."
                )
            kwargs: dict[str, Any] = {k: value[k] for k in value}
            if "cue_markers" in kwargs and kwargs["cue_markers"] is not None:
                kwargs["cue_markers"] = tuple(kwargs["cue_markers"])
            return cls(**kwargs)
        raise ValueError(
            f"metadata must be ExportMetadata, mapping, or None; got {type(value).__name__}"
        )

    def merged_with_defaults(
        self,
        *,
        title: str | None = None,
        bpm: float | str | None = None,
        key: str | None = None,
        cue_markers: Sequence[CueMarker] = (),
    ) -> ExportMetadata:
        """Return a copy filling in unset title/bpm/key/cue_markers from defaults."""
        return ExportMetadata(
            title=self.title if self.title is not None else title,
            artist=self.artist,
            album=self.album,
            album_artist=self.album_artist,
            composer=self.composer,
            songwriter=self.songwriter,
            producer=self.producer,
            arranger=self.arranger,
            original_artist=self.original_artist,
            website=self.website,
            genre=self.genre,
            date=self.date,
            year=self.year,
            track_number=self.track_number,
            track_total=self.track_total,
            disc_number=self.disc_number,
            disc_total=self.disc_total,
            comment=self.comment,
            isrc=self.isrc,
            copyright=self.copyright,
            publisher=self.publisher,
            bpm=self.bpm if self.bpm is not None else bpm,
            key=self.key if self.key is not None else key,
            mood=self.mood,
            grouping=self.grouping,
            lyrics=self.lyrics,
            encoder=self.encoder,
            cover_art=self.cover_art,
            cover_art_mime=self.cover_art_mime,
            bwf=self.bwf,
            cue_markers=self.cue_markers if self.cue_markers else tuple(cue_markers),
            sampler_loop=self.sampler_loop,
        )

    def merged_over(self, base: ExportMetadata) -> ExportMetadata:
        """Overlay non-None fields of ``self`` on top of ``base``."""
        return ExportMetadata(
            title=self.title if self.title is not None else base.title,
            artist=self.artist if self.artist is not None else base.artist,
            album=self.album if self.album is not None else base.album,
            album_artist=self.album_artist
            if self.album_artist is not None
            else base.album_artist,
            composer=self.composer if self.composer is not None else base.composer,
            songwriter=self.songwriter
            if self.songwriter is not None
            else base.songwriter,
            producer=self.producer if self.producer is not None else base.producer,
            arranger=self.arranger if self.arranger is not None else base.arranger,
            original_artist=self.original_artist
            if self.original_artist is not None
            else base.original_artist,
            website=self.website if self.website is not None else base.website,
            genre=self.genre if self.genre is not None else base.genre,
            date=self.date if self.date is not None else base.date,
            year=self.year if self.year is not None else base.year,
            track_number=self.track_number
            if self.track_number is not None
            else base.track_number,
            track_total=self.track_total
            if self.track_total is not None
            else base.track_total,
            disc_number=self.disc_number
            if self.disc_number is not None
            else base.disc_number,
            disc_total=self.disc_total
            if self.disc_total is not None
            else base.disc_total,
            comment=self.comment if self.comment is not None else base.comment,
            isrc=self.isrc if self.isrc is not None else base.isrc,
            copyright=self.copyright if self.copyright is not None else base.copyright,
            publisher=self.publisher if self.publisher is not None else base.publisher,
            bpm=self.bpm if self.bpm is not None else base.bpm,
            key=self.key if self.key is not None else base.key,
            mood=self.mood if self.mood is not None else base.mood,
            grouping=self.grouping if self.grouping is not None else base.grouping,
            lyrics=self.lyrics if self.lyrics is not None else base.lyrics,
            encoder=self.encoder if self.encoder is not None else base.encoder,
            cover_art=self.cover_art if self.cover_art is not None else base.cover_art,
            cover_art_mime=self.cover_art_mime
            if self.cover_art_mime is not None
            else base.cover_art_mime,
            bwf=self.bwf if self.bwf is not None else base.bwf,
            cue_markers=self.cue_markers if self.cue_markers else base.cue_markers,
            sampler_loop=self.sampler_loop
            if self.sampler_loop is not None
            else base.sampler_loop,
        )

    def resolve_cover_art_bytes(self) -> bytes | None:
        """Read cover art bytes if ``cover_art`` is set."""
        if self.cover_art is None:
            return None
        if isinstance(self.cover_art, bytes):
            return self.cover_art
        p = Path(self.cover_art)
        if not p.exists():
            raise AssetNotFoundError(
                f"Cover art file not found: {p}",
                path=str(p),
            )
        return p.read_bytes()

    def to_tag_dict(self) -> dict[str, str]:
        """Return non-empty string tags keyed by lowercase field name."""
        tags: dict[str, str] = {}
        for field_name in _METADATA_STRING_FIELDS:
            val = getattr(self, field_name)
            if val is not None:
                tags[field_name] = str(val)
        for field_name in _METADATA_INT_FIELDS:
            val = getattr(self, field_name)
            if val is not None:
                tags[field_name] = str(val)
        if self.bpm is not None:
            tags["bpm"] = _format_bpm(self.bpm)
        return tags


def _format_bpm(bpm: float | str) -> str:
    """Validate and format a BPM value as a clean numeric string."""
    if isinstance(bpm, bool):
        raise TypeError(f"Invalid BPM value: {bpm!r}")
    try:
        numeric = float(bpm)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid BPM value: {bpm!r}") from exc
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"BPM must be a positive finite number, got {bpm!r}")
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:g}"


def _validate_sample_rate(sample_rate: int, fmt: ExportFormat) -> int:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise TypeError(f"sample_rate must be an integer, got {sample_rate!r}")
    if sample_rate < _MIN_SAMPLE_RATE or sample_rate > _MAX_SAMPLE_RATE:
        raise ValueError(
            f"sample_rate must be between {_MIN_SAMPLE_RATE} and {_MAX_SAMPLE_RATE} Hz, "
            f"got {sample_rate}"
        )
    if fmt == ExportFormat.MP3 and sample_rate not in _MP3_VALID_SAMPLE_RATES:
        valid = ", ".join(str(r) for r in sorted(_MP3_VALID_SAMPLE_RATES))
        raise ValueError(
            f"MP3 does not support sample_rate={sample_rate}. Supported MP3 rates: {valid}."
        )
    return sample_rate


def _resolve_bit_depth_subtype(
    bit_depth: int | str | None,
    fmt: ExportFormat,
) -> str | None:
    """Validate bit_depth for `fmt` and return soundfile subtype (or None for lossy)."""
    if fmt.value in _LOSSY_FORMATS:
        if bit_depth is not None:
            raise ValueError(
                f"bit_depth={bit_depth!r} is not supported for lossy format {fmt.value!r}."
            )
        return None

    if bit_depth is None:
        return "PCM_24"

    if isinstance(bit_depth, bool):
        raise TypeError(f"Invalid bit_depth: {bit_depth!r}")

    if isinstance(bit_depth, int):
        mapping = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}
        subtype = mapping.get(bit_depth)
    elif isinstance(bit_depth, str):
        norm = bit_depth.strip().upper()
        mapping_str = {
            "16": "PCM_16",
            "PCM_16": "PCM_16",
            "INT16": "PCM_16",
            "24": "PCM_24",
            "PCM_24": "PCM_24",
            "INT24": "PCM_24",
            "PCM_32": "PCM_32",
            "INT32": "PCM_32",
            "32": "FLOAT",
            "FLOAT": "FLOAT",
            "FLOAT32": "FLOAT",
            "32F": "FLOAT",
            "64": "DOUBLE",
            "DOUBLE": "DOUBLE",
            "FLOAT64": "DOUBLE",
            "64F": "DOUBLE",
            "PCM_U8": "PCM_U8",
            "PCM_S8": "PCM_S8",
        }
        subtype = mapping_str.get(norm)
        if subtype is None and fmt == ExportFormat.WAV and sf.check_format("WAV", norm):
            subtype = norm
    else:
        subtype = None

    if subtype is None:
        raise ValueError(
            f"Unsupported bit_depth={bit_depth!r} for format {fmt.value!r}. "
            "Use 16 ('PCM_16'), 24 ('PCM_24'), 32 ('FLOAT' / 'float32'), "
            "'PCM_32', or 'DOUBLE'."
        )

    if fmt == ExportFormat.FLAC and subtype not in {"PCM_16", "PCM_24", "PCM_S8"}:
        raise ValueError(
            "FLAC only supports 16-bit ('PCM_16') and 24-bit ('PCM_24') integer PCM; "
            f"{subtype!r} is not supported."
        )
    if not sf.check_format(fmt.value.upper(), subtype):
        raise ValueError(
            f"Unsupported bit_depth/subtype {bit_depth!r} ({subtype!r}) for format {fmt.value!r}."
        )
    return subtype


def _resolve_lossy_quality(
    quality: str | float | None,
    fmt: ExportFormat,
) -> str | int | None:
    """Validate and normalize lossy quality/bitrate for MP3, OGG, or M4A."""
    if fmt.value in _LOSSLESS_FORMATS:
        if quality is not None:
            raise ValueError(
                f"quality/bitrate={quality!r} is not supported for lossless format {fmt.value!r}."
            )
        return None

    if fmt == ExportFormat.MP3:
        if quality is None:
            return "320 kbps"
        if isinstance(quality, bool):
            raise ValueError(f"Invalid MP3 quality: {quality!r}")
        if isinstance(quality, (int, float)):
            kbps = int(quality)
            if float(quality) != float(kbps) or kbps not in _MP3_VALID_CBR_KBPS:
                valid = ", ".join(str(b) for b in sorted(_MP3_VALID_CBR_KBPS))
                raise ValueError(
                    f"Unsupported MP3 bitrate {quality!r}. Valid CBR bitrates (kbps): {valid}."
                )
            return f"{kbps} kbps"
        if isinstance(quality, str):
            low = quality.strip().lower()
            if low in _PEDALBOARD_NAMED_QUALITIES:
                return low
            vbr_m = _VBR_RE.match(quality)
            if vbr_m:
                return f"V{vbr_m.group(1)}"
            br_m = _BITRATE_RE.match(quality)
            if br_m:
                kbps = int(br_m.group(1))
                if kbps not in _MP3_VALID_CBR_KBPS:
                    valid = ", ".join(str(b) for b in sorted(_MP3_VALID_CBR_KBPS))
                    raise ValueError(
                        f"Unsupported MP3 bitrate {quality!r}. Valid CBR bitrates (kbps): {valid}."
                    )
                return f"{kbps} kbps"
        raise ValueError(
            f"Unsupported MP3 quality {quality!r}. Use a CBR bitrate (e.g. 128, 320, '320k'), "
            "a VBR preset ('V0'-'V9'), or 'best'/'worst'/'fastest'/'slowest'."
        )

    if fmt == ExportFormat.OGG:
        if quality is None:
            return "192 kbps"
        if isinstance(quality, bool):
            raise ValueError(f"Invalid OGG quality: {quality!r}")
        if isinstance(quality, (int, float)):
            kbps = int(quality)
            if float(quality) != float(kbps) or kbps not in _OGG_VALID_KBPS:
                valid = ", ".join(str(b) for b in sorted(_OGG_VALID_KBPS))
                raise ValueError(
                    f"Unsupported OGG bitrate {quality!r}. Valid bitrates (kbps): {valid}."
                )
            return f"{kbps} kbps"
        if isinstance(quality, str):
            low = quality.strip().lower()
            if low in _PEDALBOARD_NAMED_QUALITIES:
                return low
            br_m = _BITRATE_RE.match(quality)
            if br_m:
                kbps = int(br_m.group(1))
                if kbps not in _OGG_VALID_KBPS:
                    valid = ", ".join(str(b) for b in sorted(_OGG_VALID_KBPS))
                    raise ValueError(
                        f"Unsupported OGG bitrate {quality!r}. Valid bitrates (kbps): {valid}."
                    )
                return f"{kbps} kbps"
        raise ValueError(
            f"Unsupported OGG quality {quality!r}. Use a bitrate (e.g. 128, '192k', 320) "
            "or 'best'/'worst'/'fastest'/'slowest'."
        )

    if fmt == ExportFormat.M4A:
        if quality is None:
            return "320k"
        if isinstance(quality, bool):
            raise ValueError(f"Invalid M4A bitrate: {quality!r}")
        if isinstance(quality, (int, float)):
            kbps = int(quality)
            if kbps <= 0 or float(quality) != float(kbps):
                raise ValueError(f"Invalid M4A bitrate: {quality!r}")
            return f"{kbps}k"
        if isinstance(quality, str):
            stripped = quality.strip()
            if not stripped or stripped.startswith("-"):
                raise ValueError(f"Invalid M4A bitrate: {quality!r}")
            br_m = _BITRATE_RE.match(stripped)
            if br_m:
                kbps = int(br_m.group(1))
                if kbps <= 0:
                    raise ValueError(f"Invalid M4A bitrate: {quality!r}")
                return f"{kbps}k"
        raise ValueError(
            f"Invalid M4A bitrate {quality!r}. Use a positive bitrate like '192k', '320k', or 256."
        )

    raise ValueError(f"Unsupported export format: {fmt!r}")


def _validate_filename(filename: str | None) -> str | None:
    if filename is None:
        return None
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(f"Invalid export filename: {filename!r}")
    p = Path(filename)
    if p.is_absolute() or p.name != filename or filename in (".", ".."):
        raise ValueError(
            f"Export filename must be a plain filename without directory components: {filename!r}"
        )
    return filename


def _coerce_dither_mode(
    value: DitherMode | bool | None,
    *,
    default: DitherMode = "auto",
) -> DitherMode:
    """Coerce bool, DitherMode string, or None into a validated DitherMode."""
    if value is None:
        return default
    if isinstance(value, bool):
        return "auto" if value else "none"
    if isinstance(value, str):
        return normalize_dither_mode(value)
    raise TypeError(
        f"dither must be a DitherMode string, bool, or None, got {type(value).__name__}"
    )


def _validate_clip_guard(
    value: ClipGuard | None,
    *,
    default: ClipGuard = "warn",
) -> ClipGuard:
    """Validate clip_guard against allowed modes, applying `default` when None."""
    from vibewhl.core.buffer import _VALID_CLIP_GUARDS

    if value is None:
        return default
    if not isinstance(value, str) or value not in _VALID_CLIP_GUARDS:
        valid = ", ".join(sorted(_VALID_CLIP_GUARDS))
        raise ValueError(f"Invalid clip_guard {value!r}; expected one of: {valid}")
    return value  # type: ignore[return-value]


def _validate_m4a_fields(
    fmt: ExportFormat,
    *,
    m4a_codec: str | None,
    m4a_max_peak_dbfs: float | None,
) -> None:
    """Validate M4A-only fields and reject them when configured on non-M4A formats."""
    from vibewhl.core._m4a import _validate_m4a_codec_and_peak

    if fmt != ExportFormat.M4A:
        if m4a_codec is not None:
            raise ValueError(
                f"m4a_codec={m4a_codec!r} is only supported for format 'm4a', got {fmt.value!r}."
            )
        if m4a_max_peak_dbfs is not None:
            raise ValueError(
                f"m4a_max_peak_dbfs={m4a_max_peak_dbfs!r} is only supported for format 'm4a', "
                f"got {fmt.value!r}."
            )
        return
    _validate_m4a_codec_and_peak(
        codec="aac" if m4a_codec is None else m4a_codec,
        max_peak_dbfs=m4a_max_peak_dbfs,
    )


@dataclass(frozen=True)
class ExportConfig:
    """Configuration for exporting an audio file or Session.render() output."""

    format: Annotated[
        ExportFormat | str,
        Param(description="Target audio container format"),
    ] = ExportFormat.WAV
    sample_rate: Annotated[
        int,
        Param(
            min=_MIN_SAMPLE_RATE,
            max=_MAX_SAMPLE_RATE,
            unit="Hz",
            description="Output sample rate",
        ),
    ] = SAMPLE_RATE
    bit_depth: Annotated[
        int | str | None,
        Param(
            choices=(16, 24, 32, "PCM_16", "PCM_24", "FLOAT"),
            unit="bits",
            description="PCM bit depth or subtype",
        ),
    ] = None
    quality: Annotated[
        str | int | float | None,
        Param(description="Lossy encoder bitrate or named quality preset"),
    ] = None
    dither: Annotated[
        DitherMode | bool | None,
        Param(description="Dithering mode for integer PCM exports"),
    ] = None
    dither_seed: Annotated[
        int | None,
        Param(min=0, description="Deterministic PRNG seed for dithering"),
    ] = 0
    clip_guard: Annotated[
        ClipGuard | None,
        Param(description="Peak protection mode before quantization"),
    ] = None
    m4a_codec: Annotated[
        str | None,
        Param(choices=("aac", "alac"), description="M4A container audio codec"),
    ] = None
    m4a_max_peak_dbfs: Annotated[
        float | None,
        Param(min=-24.0, max=0.0, unit="dBFS", description="Optional M4A peak ceiling"),
    ] = None
    metadata: ExportMetadata | None = None
    filename: str | None = None
    include_stems: bool = False
    include_bus_stems: bool = False

    if TYPE_CHECKING:

        def __init__(
            self,
            format: ExportFormat | str = ExportFormat.WAV,
            sample_rate: int = SAMPLE_RATE,
            bit_depth: int | str | None = None,
            quality: str | float | None = None,
            dither: DitherMode | bool | None = None,
            dither_seed: int | None = 0,
            clip_guard: ClipGuard | None = None,
            m4a_codec: str | None = None,
            m4a_max_peak_dbfs: float | None = None,
            metadata: ExportMetadata | Mapping[str, Any] | None = None,
            filename: str | None = None,
            include_stems: bool = False,
            include_bus_stems: bool = False,
        ) -> None: ...

    def __post_init__(self) -> None:
        fmt = ExportFormat.parse(self.format)
        object.__setattr__(self, "format", fmt)
        _validate_sample_rate(self.sample_rate, fmt)
        _resolve_bit_depth_subtype(self.bit_depth, fmt)
        _resolve_lossy_quality(self.quality, fmt)
        if self.clip_guard is not None:
            _validate_clip_guard(self.clip_guard)
        if self.dither is not None:
            norm_dither = _coerce_dither_mode(self.dither, default="auto")
            object.__setattr__(self, "dither", norm_dither)
        if self.dither_seed is not None and (
            isinstance(self.dither_seed, bool) or not isinstance(self.dither_seed, int)
        ):
            raise ValueError(
                f"dither_seed must be an int or None, got {self.dither_seed!r}"
            )
        _validate_m4a_fields(
            fmt,
            m4a_codec=self.m4a_codec,
            m4a_max_peak_dbfs=self.m4a_max_peak_dbfs,
        )
        coerced_meta = ExportMetadata.coerce(self.metadata)
        object.__setattr__(self, "metadata", coerced_meta)
        _validate_filename(self.filename)

    @property
    def resolved_subtype(self) -> str | None:
        """Resolved soundfile subtype for lossless formats, or None for lossy formats."""
        return _resolve_bit_depth_subtype(
            self.bit_depth, ExportFormat.parse(self.format)
        )

    @property
    def resolved_quality(self) -> str | int | None:
        """Resolved normalized quality/bitrate for lossy formats, or None for lossless."""
        return _resolve_lossy_quality(self.quality, ExportFormat.parse(self.format))

    @property
    def resolved_dither(self) -> DitherMode:
        """Resolved DitherMode (defaulting to ``'auto'`` when unset)."""
        return _coerce_dither_mode(self.dither, default="auto")

    @property
    def resolved_clip_guard(self) -> ClipGuard:
        """Resolved ClipGuard (defaulting to ``'warn'`` when unset)."""
        return _validate_clip_guard(self.clip_guard, default="warn")


def apply_tpdf_dither(
    frames: np.ndarray,
    *,
    bit_depth: int = 16,
    seed: int | None = 0,
) -> np.ndarray:
    """Apply Triangular PDF (TPDF) dither before integer PCM quantization.

    Returns ``float64`` quantized to the exact ``bit_depth`` integer PCM grid so
    24-bit writes via ``soundfile`` incur zero LSB rounding error.
    """
    from vibewhl.core.dither import apply_dither

    if frames.size == 0:
        return frames.astype(np.float64, copy=True)
    if bit_depth <= 0:
        raise ValueError(f"bit_depth must be positive, got {bit_depth}")
    dithered = apply_dither(
        frames,
        bit_depth=bit_depth,
        mode="tpdf",
        seed=seed,
        sample_axis=0,
    )
    return np.ascontiguousarray(dithered, dtype=np.float64)


def _prepare_frames(
    buffer: AudioBuffer,
    *,
    sample_rate: int,
    subtype: str | None,
    dither: DitherMode | bool,
    dither_seed: int | None,
    clip_guard: ClipGuard = "warn",
    context: str = "export_buffer",
    warn_stacklevel: int = 4,
) -> np.ndarray:
    """Return (N, 2) frames prepared via the shared resample -> clip_guard -> dither pipeline."""
    return prepare_export_frames(
        buffer,
        sample_rate=sample_rate,
        subtype=subtype,
        clip_guard=clip_guard,
        dither=dither,
        dither_seed=dither_seed,
        context=context,
        warn_stacklevel=warn_stacklevel,
    )


# ---------------------------------------------------------------------------
# Pure-Python container metadata helpers (ID3v2.3, FLAC Vorbis Comment, OGG)
# ---------------------------------------------------------------------------


def _build_id3v23(tags: Mapping[str, str]) -> bytes:
    """Build a standards-compliant ID3v2.3 tag block from lowercase tag keys."""
    frames = bytearray()

    def _add_text_frame(frame_id: str, value: str) -> None:
        payload = b"\x01" + value.encode("utf-16")
        frames.extend(frame_id.encode("ascii"))
        frames.extend(struct.pack(">I", len(payload)))
        frames.extend(b"\x00\x00")
        frames.extend(payload)

    if "title" in tags:
        _add_text_frame("TIT2", tags["title"])
    if "artist" in tags:
        _add_text_frame("TPE1", tags["artist"])
    if "album" in tags:
        _add_text_frame("TALB", tags["album"])
    if "bpm" in tags:
        _add_text_frame("TBPM", tags["bpm"])
    if "comment" in tags:
        # Encoding 0x01 (UTF-16 w/ BOM), language 'eng', empty short descriptor, value
        payload = b"\x01eng\xff\xfe\x00\x00" + tags["comment"].encode("utf-16")
        frames.extend(b"COMM")
        frames.extend(struct.pack(">I", len(payload)))
        frames.extend(b"\x00\x00")
        frames.extend(payload)

    if not frames:
        return b""

    size = len(frames)
    syncsafe = bytes(
        [
            (size >> 21) & 0x7F,
            (size >> 14) & 0x7F,
            (size >> 7) & 0x7F,
            size & 0x7F,
        ]
    )
    return b"ID3\x03\x00\x00" + syncsafe + bytes(frames)


_ID3V23_TAG_KEYS: frozenset[str] = frozenset(
    {"title", "artist", "album", "comment", "bpm"}
)


def _append_wav_id3_chunk(path: Path, tags: Mapping[str, str]) -> set[str]:
    """Append an 'id3 ' RIFF chunk to a standard WAV file so TBPM and ID3 tags are preserved."""
    id3 = _build_id3v23(tags)
    if not id3:
        return set()
    raw = bytearray(path.read_bytes())
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return set()
    if len(raw) % 2 == 1:
        raw.append(0)
    raw.extend(b"id3 ")
    raw.extend(struct.pack("<I", len(id3)))
    raw.extend(id3)
    if len(id3) % 2 == 1:
        raw.append(0)
    struct.pack_into("<I", raw, 4, len(raw) - 8)
    path.write_bytes(raw)
    return {k for k in tags if k in _ID3V23_TAG_KEYS}


def _append_aiff_id3_chunk(path: Path, tags: Mapping[str, str]) -> set[str]:
    """Append an 'ID3 ' IFF chunk to an AIFF or AIFC file so all ID3 tags (including album and BPM) persist."""
    id3 = _build_id3v23(tags)
    if not id3:
        return set()
    raw = bytearray(path.read_bytes())
    if len(raw) < 12 or raw[:4] != b"FORM" or raw[8:12] not in (b"AIFF", b"AIFC"):
        return set()
    if len(raw) % 2 == 1:
        raw.append(0)
    raw.extend(b"ID3 ")
    raw.extend(struct.pack(">I", len(id3)))
    raw.extend(id3)
    if len(id3) % 2 == 1:
        raw.append(0)
    struct.pack_into(">I", raw, 4, len(raw) - 8)
    path.write_bytes(raw)
    return {k for k in tags if k in _ID3V23_TAG_KEYS}


def _build_vorbis_comment_body(vendor: bytes, comments: list[tuple[str, str]]) -> bytes:
    """Encode a Vorbis Comment payload (vendor string + KEY=VALUE list)."""
    out = bytearray()
    out.extend(struct.pack("<I", len(vendor)))
    out.extend(vendor)
    out.extend(struct.pack("<I", len(comments)))
    for key, val in comments:
        entry = f"{key.upper()}={val}".encode()
        out.extend(struct.pack("<I", len(entry)))
        out.extend(entry)
    return bytes(out)


def _inject_flac_vorbis_comments(path: Path, tags: Mapping[str, str]) -> set[str]:
    """Update or insert a FLAC VORBIS_COMMENT metadata block with all tags (including BPM)."""
    if not tags:
        return set()
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:4] != b"fLaC":
        return set()

    tag_pairs = [(k.upper(), v) for k, v in tags.items()]
    tag_keys = {k for k, _ in tag_pairs}

    pos = 4
    blocks: list[tuple[int, bytes]] = []
    while pos + 4 <= len(raw):
        header = raw[pos]
        is_last = bool(header & 0x80)
        block_type = header & 0x7F
        length = int.from_bytes(raw[pos + 1 : pos + 4], "big")
        pos += 4
        payload = raw[pos : pos + length]
        pos += length
        blocks.append((block_type, payload))
        if is_last:
            break
    audio_frames = raw[pos:]

    found_vc = False
    new_blocks: list[tuple[int, bytes]] = []
    for block_type, payload in blocks:
        if block_type == 4 and not found_vc:
            found_vc = True
            vendor = b"vibewhl"
            existing: list[tuple[str, str]] = []
            if len(payload) >= 8:
                vlen = struct.unpack_from("<I", payload, 0)[0]
                if 4 + vlen + 4 <= len(payload):
                    vendor = payload[4 : 4 + vlen]
                    cpos = 4 + vlen
                    count = struct.unpack_from("<I", payload, cpos)[0]
                    cpos += 4
                    for _ in range(count):
                        if cpos + 4 > len(payload):
                            break
                        clen = struct.unpack_from("<I", payload, cpos)[0]
                        cpos += 4
                        entry = payload[cpos : cpos + clen].decode(
                            "utf-8", errors="replace"
                        )
                        cpos += clen
                        if "=" in entry:
                            k, v = entry.split("=", 1)
                            if k.upper() not in tag_keys:
                                existing.append((k.upper(), v))
            new_payload = _build_vorbis_comment_body(vendor, existing + tag_pairs)
            new_blocks.append((4, new_payload))
        else:
            new_blocks.append((block_type, payload))

    if not found_vc:
        vc_payload = _build_vorbis_comment_body(b"vibewhl", tag_pairs)
        insert_at = 1 if new_blocks else 0
        new_blocks.insert(insert_at, (4, vc_payload))

    out = bytearray(b"fLaC")
    for idx, (block_type, payload) in enumerate(new_blocks):
        is_last_bit = 0x80 if idx == len(new_blocks) - 1 else 0x00
        out.append(is_last_bit | (block_type & 0x7F))
        out.extend(len(payload).to_bytes(3, "big"))
        out.extend(payload)
    out.extend(audio_frames)
    path.write_bytes(out)
    return set(tags.keys())


def _build_ogg_crc32_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        r = i << 24
        for _ in range(8):
            if r & 0x80000000:
                r = ((r << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
            else:
                r = (r << 1) & 0xFFFFFFFF
        table.append(r)
    return tuple(table)


_OGG_CRC32_TABLE: tuple[int, ...] = _build_ogg_crc32_table()


def _ogg_crc32(data: bytes | bytearray) -> int:
    """Compute Ogg CRC-32 (polynomial 0x04c11db7, non-reflected, init 0, no final xor)."""
    crc = 0
    table = _OGG_CRC32_TABLE
    for byte in data:
        crc = ((crc << 8) ^ table[((crc >> 24) ^ byte) & 0xFF]) & 0xFFFFFFFF
    return crc


def _lace_packet(length: int) -> list[int]:
    """Encode an Ogg packet length as lacing values."""
    full, rem = divmod(length, 255)
    return [255] * full + [rem]


def _build_ogg_page(
    *,
    header_type: int,
    granule: int,
    serial: int,
    seqno: int,
    segments: list[int],
    body: bytes,
) -> bytes:
    header = bytearray(
        struct.pack(
            "<4sBBQIIIB",
            b"OggS",
            0,
            header_type,
            granule,
            serial,
            seqno,
            0,
            len(segments),
        )
    )
    header.extend(segments)
    page = header + body
    crc = _ogg_crc32(page)
    struct.pack_into("<I", page, 22, crc)
    return bytes(page)


def _inject_ogg_vorbis_comments(data: bytes, tags: Mapping[str, str]) -> bytes:
    """Rewrite the Vorbis Comment header packet (\\x03vorbis) in an Ogg Vorbis bitstream."""
    if not tags or len(data) < 27 or data[:4] != b"OggS":
        return data

    # Parse all Ogg pages
    pages: list[dict[str, Any]] = []
    pos = 0
    while pos + 27 <= len(data) and data[pos : pos + 4] == b"OggS":
        ver, htype, granule, serial, seqno, _crc, nsegs = struct.unpack_from(
            "<BBQIIIB", data, pos + 4
        )
        if ver != 0:
            return data
        seg_start = pos + 27
        seg_end = seg_start + nsegs
        segs = list(data[seg_start:seg_end])
        body_len = sum(segs)
        body = data[seg_end : seg_end + body_len]
        pages.append(
            {
                "htype": htype,
                "granule": granule,
                "serial": serial,
                "seqno": seqno,
                "segs": segs,
                "body": body,
            }
        )
        pos = seg_end + body_len

    if len(pages) < 2:
        return data

    # Page 1 starts with the Vorbis comment packet (\x03vorbis)
    p1 = pages[1]
    body1: bytes = p1["body"]
    if not body1.startswith(b"\x03vorbis"):
        return data

    # Find end of the first packet in page 1 using segment lacing
    comment_pkt_len = 0
    pkt1_seg_count = 0
    for seg in p1["segs"]:
        comment_pkt_len += seg
        pkt1_seg_count += 1
        if seg < 255:
            break

    old_comment_pkt = body1[:comment_pkt_len]
    rest_body = body1[comment_pkt_len:]
    rest_segs = p1["segs"][pkt1_seg_count:]

    # Preserve vendor string from existing comment packet if present
    vendor = b"vibewhl"
    if len(old_comment_pkt) >= 11:
        vlen = struct.unpack_from("<I", old_comment_pkt, 7)[0]
        if 11 + vlen <= len(old_comment_pkt):
            vendor = old_comment_pkt[11 : 11 + vlen]

    tag_pairs = [(k.upper(), v) for k, v in tags.items()]
    new_comment_pkt = (
        b"\x03vorbis" + _build_vorbis_comment_body(vendor, tag_pairs) + b"\x01"
    )
    new_comment_segs = _lace_packet(len(new_comment_pkt))

    rebuilt_pages: list[bytes] = []
    # Page 0 unchanged
    p0 = pages[0]
    rebuilt_pages.append(
        _build_ogg_page(
            header_type=p0["htype"],
            granule=p0["granule"],
            serial=p0["serial"],
            seqno=0,
            segments=p0["segs"],
            body=p0["body"],
        )
    )

    next_seq = 1
    if len(new_comment_segs) + len(rest_segs) <= 255:
        rebuilt_pages.append(
            _build_ogg_page(
                header_type=p1["htype"],
                granule=p1["granule"],
                serial=p1["serial"],
                seqno=next_seq,
                segments=new_comment_segs + rest_segs,
                body=new_comment_pkt + rest_body,
            )
        )
        next_seq += 1
    else:
        # Split comment packet across one or more pages, then emit remaining setup packet
        offset = 0
        seg_idx = 0
        first_chunk = True
        while seg_idx < len(new_comment_segs):
            chunk_segs = new_comment_segs[seg_idx : seg_idx + 255]
            chunk_len = sum(chunk_segs)
            chunk_body = new_comment_pkt[offset : offset + chunk_len]
            htype = p1["htype"] if first_chunk else (p1["htype"] | 0x01)
            rebuilt_pages.append(
                _build_ogg_page(
                    header_type=htype,
                    granule=0,
                    serial=p1["serial"],
                    seqno=next_seq,
                    segments=chunk_segs,
                    body=chunk_body,
                )
            )
            next_seq += 1
            offset += chunk_len
            seg_idx += len(chunk_segs)
            first_chunk = False
        if rest_segs:
            rebuilt_pages.append(
                _build_ogg_page(
                    header_type=0,
                    granule=0,
                    serial=p1["serial"],
                    seqno=next_seq,
                    segments=rest_segs,
                    body=rest_body,
                )
            )
            next_seq += 1

    # Re-emit remaining audio pages with updated seqno and CRC if seqno shifted
    for page in pages[2:]:
        rebuilt_pages.append(
            _build_ogg_page(
                header_type=page["htype"],
                granule=page["granule"],
                serial=page["serial"],
                seqno=next_seq,
                segments=page["segs"],
                body=page["body"],
            )
        )
        next_seq += 1

    return b"".join(rebuilt_pages)


def _parse_id3v2(raw: bytes) -> dict[str, str]:
    """Parse common text and COMM frames from an ID3v2.3 or ID3v2.4 header."""
    if len(raw) < 10 or raw[:3] != b"ID3":
        return {}
    major_ver = raw[3]
    tag_size = (
        ((raw[6] & 0x7F) << 21)
        | ((raw[7] & 0x7F) << 14)
        | ((raw[8] & 0x7F) << 7)
        | (raw[9] & 0x7F)
    )
    end = min(len(raw), 10 + tag_size)
    pos = 10
    tags: dict[str, str] = {}
    id_map = {"TIT2": "title", "TPE1": "artist", "TALB": "album", "TBPM": "bpm"}

    def _decode_text(enc: int, payload: bytes) -> str:
        if enc == 0:
            return payload.decode("latin-1", errors="replace").rstrip("\x00")
        if enc == 1:
            return payload.decode("utf-16", errors="replace").rstrip("\x00")
        if enc == 2:
            return payload.decode("utf-16-be", errors="replace").rstrip("\x00")
        return payload.decode("utf-8", errors="replace").rstrip("\x00")

    while pos + 10 <= end:
        fid_bytes = raw[pos : pos + 4]
        if fid_bytes == b"\x00\x00\x00\x00":
            break
        fid = fid_bytes.decode("ascii", errors="replace")
        if major_ver == 4:
            fsize = (
                ((raw[pos + 4] & 0x7F) << 21)
                | ((raw[pos + 5] & 0x7F) << 14)
                | ((raw[pos + 6] & 0x7F) << 7)
                | (raw[pos + 7] & 0x7F)
            )
        else:
            fsize = struct.unpack_from(">I", raw, pos + 4)[0]
        pos += 10
        if fsize <= 0 or pos + fsize > end:
            break
        fdata = raw[pos : pos + fsize]
        pos += fsize
        if fid in id_map and len(fdata) >= 1:
            tags[id_map[fid]] = _decode_text(fdata[0], fdata[1:])
        elif fid == "COMM" and len(fdata) >= 5:
            enc = fdata[0]
            body = fdata[4:]  # skip 3-byte language
            if enc in (1, 2):
                # Split on UTF-16 null terminator (2-byte aligned)
                sep = -1
                for i in range(0, len(body) - 1, 2):
                    if body[i : i + 2] == b"\x00\x00":
                        sep = i
                        break
                text_bytes = body[sep + 2 :] if sep >= 0 else body
            else:
                sep = body.find(b"\x00")
                text_bytes = body[sep + 1 :] if sep >= 0 else body
            tags["comment"] = _decode_text(enc, text_bytes)
    return tags


def _parse_vorbis_comments(payload: bytes) -> dict[str, str]:
    """Parse a Vorbis Comment payload into lowercase key -> value dict."""
    if len(payload) < 8:
        return {}
    vlen = struct.unpack_from("<I", payload, 0)[0]
    pos = 4 + vlen
    if pos + 4 > len(payload):
        return {}
    count = struct.unpack_from("<I", payload, pos)[0]
    pos += 4
    out: dict[str, str] = {}
    for _ in range(count):
        if pos + 4 > len(payload):
            break
        clen = struct.unpack_from("<I", payload, pos)[0]
        pos += 4
        entry = payload[pos : pos + clen].decode("utf-8", errors="replace")
        pos += clen
        if "=" in entry:
            k, v = entry.split("=", 1)
            out[k.lower()] = v
    return out


def read_audio_metadata(path: str | Path) -> dict[str, str]:
    """Read standard metadata tags (title, artist, album, comment, bpm) from an audio file."""
    p = Path(path)
    tags: dict[str, str] = {}
    with (
        contextlib.suppress(sf.LibsndfileError, OSError),
        sf.SoundFile(str(p), "r") as f,
    ):
        for k, v in f.copy_metadata().items():
            if v:
                tags[k.lower()] = v

    raw = p.read_bytes()
    if raw.startswith(b"ID3"):
        tags.update(_parse_id3v2(raw))
    elif raw.startswith(b"fLaC"):
        pos = 4
        while pos + 4 <= len(raw):
            header = raw[pos]
            is_last = bool(header & 0x80)
            btype = header & 0x7F
            length = int.from_bytes(raw[pos + 1 : pos + 4], "big")
            pos += 4
            if btype == 4:
                tags.update(_parse_vorbis_comments(raw[pos : pos + length]))
                break
            pos += length
            if is_last:
                break
    elif raw.startswith(b"OggS"):
        idx = raw.find(b"\x03vorbis")
        if idx >= 0:
            tags.update(_parse_vorbis_comments(raw[idx + 7 :]))
    elif len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        pos = 12
        while pos + 8 <= len(raw):
            cid = raw[pos : pos + 4]
            csize = struct.unpack_from("<I", raw, pos + 4)[0]
            pos += 8
            if cid.lower() == b"id3 ":
                tags.update(_parse_id3v2(raw[pos : pos + csize]))
            pos += csize + (csize % 2)
    elif len(raw) >= 12 and raw[:4] == b"FORM" and raw[8:12] in (b"AIFF", b"AIFC"):
        pos = 12
        while pos + 8 <= len(raw):
            cid = raw[pos : pos + 4]
            csize = struct.unpack_from(">I", raw, pos + 4)[0]
            pos += 8
            if cid.lower() == b"id3 ":
                tags.update(_parse_id3v2(raw[pos : pos + csize]))
            pos += csize + (csize % 2)
    tags.update(_read_container_tags(p))
    return tags


# ---------------------------------------------------------------------------
# Main export entry point
# ---------------------------------------------------------------------------


def _export_m4a_ffmpeg(
    frames: np.ndarray,
    path: Path,
    *,
    sample_rate: int,
    bitrate: str,
    codec: str = "aac",
    max_peak_dbfs: float | None = None,
    tags: Mapping[str, str] | None = None,
    warn_on_trim: bool = True,
) -> Path:
    from vibewhl.core._m4a import _encode_m4a_frames

    return _encode_m4a_frames(
        frames,
        path,
        sample_rate=sample_rate,
        bitrate=bitrate,
        codec=codec,
        max_peak_dbfs=max_peak_dbfs,
        tags=tags,
        warn_on_trim=warn_on_trim,
    )


def _build_export_result(
    out: Path,
    fmt: ExportFormat,
    tags: Mapping[str, str],
    written_set: set[str],
    native_errors: Mapping[str, str] | None = None,
    extra_warnings: Sequence[str] = (),
) -> ExportResult:
    written = tuple(k for k in tags if k in written_set)
    dropped = tuple(k for k in tags if k not in written_set)
    warn_list: list[str] = list(extra_warnings)
    errs = native_errors or {}
    for key in dropped:
        detail = errs.get(key)
        if detail:
            warn_list.append(
                f"Container format '{fmt.value}' rejected metadata tag '{key}': {detail}"
            )
        else:
            warn_list.append(
                f"Container format '{fmt.value}' did not persist metadata tag '{key}'."
            )
    return ExportResult(
        path=out,
        format=fmt,
        written_tags=written,
        dropped_tags=dropped,
        warnings=tuple(warn_list),
    )


def export_buffer(
    buffer: AudioBuffer,
    path: str | Path,
    *,
    format: Annotated[
        ExportFormat | str | None,
        Param(
            description="Target audio container format (inferred from extension if None)"
        ),
    ] = None,
    sample_rate: Annotated[
        int,
        Param(
            min=_MIN_SAMPLE_RATE,
            max=_MAX_SAMPLE_RATE,
            unit="Hz",
            description="Output sample rate",
        ),
    ] = SAMPLE_RATE,
    bit_depth: Annotated[
        int | str | None,
        Param(
            choices=(16, 24, 32, "PCM_16", "PCM_24", "FLOAT"),
            unit="bits",
            description="PCM bit depth or subtype",
        ),
    ] = None,
    quality: Annotated[
        str | float | None,
        Param(description="Lossy encoder bitrate or named quality preset"),
    ] = None,
    bitrate: Annotated[
        str | int | None,
        Param(
            min=32, max=500, unit="kbps", description="Lossy encoder bitrate in kbps"
        ),
    ] = None,
    dither: Annotated[
        DitherMode | bool | None,
        Param(description="Dithering mode for integer PCM exports"),
    ] = None,
    dither_seed: Annotated[
        int | None,
        Param(min=0, description="Deterministic PRNG seed for dithering"),
    ] = _UNSET,
    clip_guard: Annotated[
        ClipGuard | None,
        Param(description="Peak protection mode before quantization"),
    ] = None,
    m4a_codec: Annotated[
        str | None,
        Param(choices=("aac", "alac"), description="M4A container audio codec"),
    ] = None,
    m4a_max_peak_dbfs: Annotated[
        float | None,
        Param(min=-24.0, max=0.0, unit="dBFS", description="Optional M4A peak ceiling"),
    ] = None,
    metadata: ExportMetadata | Mapping[str, Any] | None = None,
    config: ExportConfig | None = None,
) -> ExportResult:
    """Export an AudioBuffer to WAV, FLAC, MP3, OGG, AIFF, or M4A.

    Validates all parameters before creating parent directories or writing any file,
    and returns a ``PathLike`` ``ExportResult`` with written/dropped metadata tags
    and any diagnostic warnings.
    """
    out = Path(path)

    if config is not None:
        if (
            format is not None
            or sample_rate != SAMPLE_RATE
            or bit_depth is not None
            or quality is not None
            or bitrate is not None
            or dither is not None
            or dither_seed is not _UNSET
            or clip_guard is not None
            or m4a_codec is not None
            or m4a_max_peak_dbfs is not None
        ):
            raise ValueError(
                "Pass either config=ExportConfig(...) or explicit format/sample_rate/"
                "bit_depth/quality/bitrate/dither/clip_guard/m4a_* kwargs, not both."
            )
        fmt = ExportFormat.parse(config.format)
        eff_sr = config.sample_rate
        eff_bit_depth = config.bit_depth
        eff_quality = config.quality
        eff_dither = config.resolved_dither
        eff_seed: int | None = 0 if config.dither_seed is None else config.dither_seed
        eff_clip_guard = config.resolved_clip_guard
        eff_m4a_codec = config.m4a_codec
        eff_m4a_max_peak_dbfs = config.m4a_max_peak_dbfs
        eff_meta = (
            ExportMetadata.coerce(metadata) if metadata is not None else config.metadata
        )
    else:
        if quality is not None and bitrate is not None:
            raise ValueError("Pass either quality or bitrate, not both.")
        fmt = (
            ExportFormat.parse(format)
            if format is not None
            else ExportFormat.from_path(out)
        )
        eff_sr = sample_rate
        eff_bit_depth = bit_depth
        eff_quality = bitrate if bitrate is not None else quality
        eff_dither = _coerce_dither_mode(dither, default="auto")
        eff_seed = 0 if dither_seed is _UNSET else dither_seed
        eff_clip_guard = _validate_clip_guard(clip_guard, default="warn")
        eff_m4a_codec = m4a_codec
        eff_m4a_max_peak_dbfs = m4a_max_peak_dbfs
        eff_meta = ExportMetadata.coerce(metadata)

    _validate_wav_export_options(eff_clip_guard, eff_dither)
    norm_dither = normalize_dither_mode(eff_dither)
    if eff_seed is not None and (
        isinstance(eff_seed, bool) or not isinstance(eff_seed, int)
    ):
        raise ValueError(f"dither_seed must be an int or None, got {eff_seed!r}")
    _validate_m4a_fields(
        fmt,
        m4a_codec=eff_m4a_codec,
        m4a_max_peak_dbfs=eff_m4a_max_peak_dbfs,
    )

    _validate_sample_rate(eff_sr, fmt)
    subtype = _resolve_bit_depth_subtype(eff_bit_depth, fmt)
    resolved_quality = _resolve_lossy_quality(eff_quality, fmt)
    tags = eff_meta.to_tag_dict() if eff_meta is not None else {}
    cover_bytes = eff_meta.resolve_cover_art_bytes() if eff_meta is not None else None
    cover_mime = eff_meta.cover_art_mime if eff_meta is not None else None

    requested_keys: dict[str, str] = dict(tags)
    if cover_bytes is not None:
        requested_keys["cover_art"] = "binary"
    if eff_meta is not None:
        if eff_meta.bwf is not None:
            requested_keys["bwf"] = "chunk"
        if eff_meta.cue_markers:
            requested_keys["cue_markers"] = "chunk"
        if eff_meta.sampler_loop is not None:
            requested_keys["sampler_loop"] = "chunk"

    frames = _prepare_frames(
        buffer,
        sample_rate=eff_sr,
        subtype=subtype,
        dither=norm_dither,
        dither_seed=eff_seed,
        clip_guard=eff_clip_guard,
        context=f"export_buffer({out.name!r}, format={fmt.value!r})",
        warn_stacklevel=4,
    )

    if fmt == ExportFormat.M4A:
        written_path = _export_m4a_ffmpeg(
            frames,
            out,
            sample_rate=eff_sr,
            bitrate=str(resolved_quality),
            codec=eff_m4a_codec or "aac",
            max_peak_dbfs=eff_m4a_max_peak_dbfs,
            tags=tags,
        )
        m4a_written: set[str]
        if tags or cover_bytes is not None:
            from mutagen import MutagenError

            try:
                m4a_written = _write_container_tags(
                    written_path,
                    "m4a",
                    tags,
                    cover_art=cover_bytes,
                    cover_art_mime=cover_mime,
                )
            except MutagenError:
                m4a_written = set(tags.keys())
        else:
            m4a_written = set()
        return _build_export_result(written_path, fmt, requested_keys, m4a_written)

    out.parent.mkdir(parents=True, exist_ok=True)

    if fmt in (ExportFormat.WAV, ExportFormat.FLAC, ExportFormat.AIFF):
        sf_format = fmt.value.upper()
        native_attempted: set[str] = set()
        native_errors: dict[str, str] = {}
        with sf.SoundFile(
            str(out),
            mode="w",
            samplerate=eff_sr,
            channels=CHANNELS,
            format=sf_format,
            subtype=subtype,
        ) as f:
            for attr in ("title", "artist", "album", "comment"):
                val = tags.get(attr)
                if val is not None:
                    try:
                        setattr(f, attr, val)
                        native_attempted.add(attr)
                    except (sf.LibsndfileError, RuntimeError) as exc:
                        native_errors[attr] = str(exc) or type(exc).__name__
            f.write(frames)

        native_written: set[str] = set()
        if native_attempted:
            with (
                contextlib.suppress(sf.LibsndfileError, OSError),
                sf.SoundFile(str(out), "r") as rf,
            ):
                persisted = {k.lower(): v for k, v in rf.copy_metadata().items() if v}
                native_written = {
                    attr for attr in native_attempted if attr in persisted
                }

        chunk_written: set[str] = set()
        if tags or cover_bytes is not None:
            chunk_written |= _write_container_tags(
                out,
                fmt.value,
                tags,
                cover_art=cover_bytes,
                cover_art_mime=cover_mime,
            )
        if fmt == ExportFormat.WAV and eff_meta is not None:
            riff_written = append_wav_riff_chunks(
                out,
                bwf=eff_meta.bwf,
                cue_markers=eff_meta.cue_markers,
                sampler_loop=eff_meta.sampler_loop,
                sample_rate=eff_sr,
            )
            chunk_written.update(riff_written)
        return _build_export_result(
            out,
            fmt,
            requested_keys,
            native_written | chunk_written,
            native_errors=native_errors,
        )

    if fmt in (ExportFormat.MP3, ExportFormat.OGG):
        buf = io.BytesIO()
        ch_first = np.ascontiguousarray(frames.T, dtype=np.float32)
        with pb_io.AudioFile(
            buf,
            "w",
            samplerate=eff_sr,
            num_channels=CHANNELS,
            format=fmt.value,
            quality=resolved_quality,
        ) as f:
            if ch_first.shape[1] > 0:
                f.write(ch_first)
        out.write_bytes(buf.getvalue())
        written_set: set[str] = set()
        if tags or cover_bytes is not None:
            written_set = _write_container_tags(
                out,
                fmt.value,
                tags,
                cover_art=cover_bytes,
                cover_art_mime=cover_mime,
            )
        return _build_export_result(out, fmt, requested_keys, written_set)

    raise ValueError(f"Unsupported export format: {fmt!r}")
