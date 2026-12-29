"""Unified multi-format audio export with resampling, TPDF dithering, and metadata."""

from __future__ import annotations

import contextlib
import io
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import pedalboard.io as pb_io
import soundfile as sf

from vibewhl.core._cue_sheet import (
    format_cue_sheet,  # noqa: F401
    write_cue_sheet,
)
from vibewhl.core._tagging import (
    read_container_tags as _read_container_tags,
)
from vibewhl.core._tagging import (
    write_container_tags as _write_container_tags,
)
from vibewhl.core._wav_chunks import (
    AcidMetadata,
    AdmMetadata,
    BwfMetadata,
    CueMarker,
    IxmlMetadata,
    SamplerLoop,
    append_wav_riff_chunks,
)
from vibewhl.core.buffer import (
    ClipGuard,
    _validate_wav_export_options,
    prepare_export_frames,
    prepare_resampled_frames,
    quantize_export_frames,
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
_OPUS_VALID_SAMPLE_RATES: frozenset[int] = frozenset({8000, 12000, 16000, 24000, 48000})
_OPUS_MIN_KBPS: int = 6
_OPUS_MAX_KBPS: int = 510
_WAV_RF64_PROMOTION_BYTES: int = 0xFFFFFFFF
_SUBTYPE_BYTES_PER_SAMPLE: dict[str, int] = {
    "PCM_U8": 1,
    "PCM_S8": 1,
    "PCM_16": 2,
    "PCM_24": 3,
    "PCM_32": 4,
    "FLOAT": 4,
    "DOUBLE": 8,
}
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
        "ixml",
        "replaygain_track_gain",
        "replaygain_track_peak",
        "replaygain_album_gain",
        "replaygain_album_peak",
        "r128_track_gain",
        "r128_album_gain",
        "chapters",
    }
)

_EXTENSION_TO_FORMAT: dict[str, str] = {
    ".wav": "wav",
    ".rf64": "rf64",
    ".w64": "w64",
    ".flac": "flac",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".opus": "opus",
    ".aif": "aiff",
    ".aiff": "aiff",
    ".m4a": "m4a",
}

_LOSSLESS_FORMATS: frozenset[str] = frozenset({"wav", "rf64", "w64", "flac", "aiff"})
_LOSSY_FORMATS: frozenset[str] = frozenset({"mp3", "ogg", "opus", "m4a"})

_BITRATE_RE = re.compile(r"^\s*(\d+)\s*(?:k|kbps)?\s*$", re.IGNORECASE)
_VBR_RE = re.compile(r"^\s*v([0-9])\s*$", re.IGNORECASE)


class ExportFormat(StrEnum):
    """Supported audio export container formats."""

    WAV = "wav"
    RF64 = "rf64"
    W64 = "w64"
    FLAC = "flac"
    MP3 = "mp3"
    OGG = "ogg"
    OPUS = "opus"
    AIFF = "aiff"
    M4A = "m4a"

    @classmethod
    def parse(cls, value: ExportFormat | str) -> ExportFormat:
        """Parse a format enum or case-insensitive string (e.g. 'wav', 'aif', 'MP3')."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeValidationError(f"Unsupported export format: {value!r}")
        norm = value.strip().lower().lstrip(".")
        if norm == "aif":
            norm = "aiff"
        try:
            return cls(norm)
        except ValueError as exc:
            supported = ", ".join(fmt.value for fmt in cls)
            raise ParameterValidationError(
                f"Unsupported export format {value!r}. Supported formats: {supported}."
            ) from exc

    @classmethod
    def from_path(cls, path: str | Path) -> ExportFormat:
        """Infer ExportFormat from a file path extension."""
        suffix = Path(path).suffix.lower()
        fmt_str = _EXTENSION_TO_FORMAT.get(suffix)
        if fmt_str is None:
            supported = ", ".join(sorted(_EXTENSION_TO_FORMAT))
            raise ParameterValidationError(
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
    sidecar_paths: tuple[Path, ...] = ()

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
                and self.sidecar_paths == other.sidecar_paths
            )
        if isinstance(other, PurePath):
            return self.path == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.path)


@dataclass(frozen=True)
class ChapterMarker:
    """Timed chapter marker for MP3 (ID3 CHAP/CTOC), Vorbis/FLAC/Opus, and M4A exports."""

    start_seconds: float
    end_seconds: float | None = None
    title: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.start_seconds, bool) or not isinstance(
            self.start_seconds, (int, float)
        ):
            raise TypeValidationError(
                f"ChapterMarker.start_seconds must be a float, got {type(self.start_seconds).__name__}",
                parameter="ChapterMarker.start_seconds",
                expected_type="float",
                actual_type=type(self.start_seconds).__name__,
            )
        start_f = float(self.start_seconds)
        if not math.isfinite(start_f) or start_f < 0.0:
            raise ParameterValidationError(
                f"ChapterMarker.start_seconds must be finite and >= 0, got {self.start_seconds!r}",
                parameter="ChapterMarker.start_seconds",
                value=self.start_seconds,
            )
        object.__setattr__(self, "start_seconds", start_f)
        if self.end_seconds is not None:
            if isinstance(self.end_seconds, bool) or not isinstance(
                self.end_seconds, (int, float)
            ):
                raise TypeValidationError(
                    f"ChapterMarker.end_seconds must be a float or None, got {type(self.end_seconds).__name__}",
                    parameter="ChapterMarker.end_seconds",
                    expected_type="float | None",
                    actual_type=type(self.end_seconds).__name__,
                )
            end_f = float(self.end_seconds)
            if not math.isfinite(end_f) or end_f < start_f:
                raise ParameterValidationError(
                    f"ChapterMarker.end_seconds ({end_f}) must be finite and >= start_seconds ({start_f})",
                    parameter="ChapterMarker.end_seconds",
                    value=self.end_seconds,
                )
            object.__setattr__(self, "end_seconds", end_f)
        if not isinstance(self.title, str):
            raise TypeValidationError(
                f"ChapterMarker.title must be a str, got {type(self.title).__name__}",
                parameter="ChapterMarker.title",
                expected_type="str",
                actual_type=type(self.title).__name__,
            )


def _format_replaygain_db(value: float | str) -> str:
    if isinstance(value, bool):
        raise TypeValidationError(
            f"ReplayGain gain must be a float or str, got {type(value).__name__}",
            expected_type="float | str",
            actual_type=type(value).__name__,
        )
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ParameterValidationError("ReplayGain gain string must be non-empty.")
        return s
    num = float(value)
    if not math.isfinite(num):
        raise ParameterValidationError(f"ReplayGain gain must be finite, got {value!r}")
    return f"{num:+.2f} dB"


def _format_replaygain_peak(value: float | str) -> str:
    if isinstance(value, bool):
        raise TypeValidationError(
            f"ReplayGain peak must be a float or str, got {type(value).__name__}",
            expected_type="float | str",
            actual_type=type(value).__name__,
        )
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ParameterValidationError("ReplayGain peak string must be non-empty.")
        return s
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ParameterValidationError(
            f"ReplayGain peak must be finite and >= 0, got {value!r}"
        )
    return f"{num:.6f}"


def _format_r128_gain(value: float | str) -> str:
    """Format RFC 7845 / EBU R128 Q7.8 fixed-point gain integer string."""
    if isinstance(value, bool):
        raise TypeValidationError(
            f"R128 gain must be an int, float, or str, got {type(value).__name__}",
            expected_type="int | float | str",
            actual_type=type(value).__name__,
        )
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ParameterValidationError("R128 gain string must be non-empty.")
        return s
    if isinstance(value, int):
        return str(max(-32768, min(32767, value)))
    num = float(value)
    if not math.isfinite(num):
        raise ParameterValidationError(f"R128 gain must be finite, got {value!r}")
    return str(max(-32768, min(32767, round(num * 256.0))))


@dataclass(frozen=True)
class ExportMetadata:
    """Container metadata tags, cover art, ReplayGain/R128, chapters, and WAV RIFF chunk metadata."""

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
    acid: AcidMetadata | None = None
    ixml: IxmlMetadata | None = None
    replaygain_track_gain: Annotated[
        float | str | None,
        Param(
            min=-60.0,
            max=60.0,
            unit="dB",
            description="ReplayGain 2.0 track gain adjustment",
        ),
    ] = None
    replaygain_track_peak: Annotated[
        float | str | None,
        Param(
            min=0.0,
            max=10.0,
            unit="linear",
            description="ReplayGain 2.0 track sample peak",
        ),
    ] = None
    replaygain_album_gain: Annotated[
        float | str | None,
        Param(
            min=-60.0,
            max=60.0,
            unit="dB",
            description="ReplayGain 2.0 album gain adjustment",
        ),
    ] = None
    replaygain_album_peak: Annotated[
        float | str | None,
        Param(
            min=0.0,
            max=10.0,
            unit="linear",
            description="ReplayGain 2.0 album sample peak",
        ),
    ] = None
    r128_track_gain: Annotated[
        int | float | str | None,
        Param(
            min=-128.0,
            max=128.0,
            unit="dB",
            description="RFC 7845 / EBU R128 track gain",
        ),
    ] = None
    r128_album_gain: Annotated[
        int | float | str | None,
        Param(
            min=-128.0,
            max=128.0,
            unit="dB",
            description="RFC 7845 / EBU R128 album gain",
        ),
    ] = None
    chapters: tuple[ChapterMarker, ...] = ()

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
                expected_type="bytes | Path",
                actual_type=type(self.cover_art).__name__,
            )
        if isinstance(self.cover_art, str):
            object.__setattr__(self, "cover_art", Path(self.cover_art))
        elif isinstance(self.cover_art, bytearray):
            object.__setattr__(self, "cover_art", bytes(self.cover_art))
        if self.cover_art_mime is not None and not isinstance(self.cover_art_mime, str):
            raise TypeValidationError(
                f"Metadata field 'cover_art_mime' must be a string, got {type(self.cover_art_mime).__name__}",
                parameter="cover_art_mime",
                expected_type="str",
                actual_type=type(self.cover_art_mime).__name__,
            )
        if self.bwf is not None and not isinstance(self.bwf, BwfMetadata):
            raise TypeValidationError(
                f"Metadata field 'bwf' must be BwfMetadata or None, got {type(self.bwf).__name__}",
                parameter="bwf",
                expected_type="BwfMetadata | None",
                actual_type=type(self.bwf).__name__,
            )
        if self.cue_markers:
            norm_cues = tuple(self.cue_markers)
            for cm in norm_cues:
                if not isinstance(cm, CueMarker):
                    raise TypeValidationError(
                        f"cue_markers entries must be CueMarker instances, got {type(cm).__name__}",
                        parameter="cue_markers",
                        expected_type="CueMarker",
                        actual_type=type(cm).__name__,
                    )
            object.__setattr__(self, "cue_markers", norm_cues)
        if self.sampler_loop is not None and not isinstance(
            self.sampler_loop, SamplerLoop
        ):
            raise TypeValidationError(
                f"Metadata field 'sampler_loop' must be SamplerLoop or None, got {type(self.sampler_loop).__name__}",
                parameter="sampler_loop",
                expected_type="SamplerLoop | None",
                actual_type=type(self.sampler_loop).__name__,
            )
        if self.acid is not None and not isinstance(self.acid, AcidMetadata):
            raise TypeValidationError(
                f"Metadata field 'acid' must be AcidMetadata or None, got {type(self.acid).__name__}",
                parameter="acid",
                expected_type="AcidMetadata | None",
                actual_type=type(self.acid).__name__,
            )
        if self.ixml is not None and not isinstance(self.ixml, IxmlMetadata):
            raise TypeValidationError(
                f"Metadata field 'ixml' must be IxmlMetadata or None, got {type(self.ixml).__name__}",
                parameter="ixml",
                expected_type="IxmlMetadata | None",
                actual_type=type(self.ixml).__name__,
            )
        if self.replaygain_track_gain is not None:
            _format_replaygain_db(self.replaygain_track_gain)
        if self.replaygain_album_gain is not None:
            _format_replaygain_db(self.replaygain_album_gain)
        if self.replaygain_track_peak is not None:
            _format_replaygain_peak(self.replaygain_track_peak)
        if self.replaygain_album_peak is not None:
            _format_replaygain_peak(self.replaygain_album_peak)
        if self.r128_track_gain is not None:
            _format_r128_gain(self.r128_track_gain)
        if self.r128_album_gain is not None:
            _format_r128_gain(self.r128_album_gain)
        if self.chapters:
            norm_chaps = tuple(self.chapters)
            for ch in norm_chaps:
                if not isinstance(ch, ChapterMarker):
                    raise TypeValidationError(
                        f"chapters entries must be ChapterMarker instances, got {type(ch).__name__}",
                        parameter="chapters",
                        expected_type="ChapterMarker",
                        actual_type=type(ch).__name__,
                    )
            object.__setattr__(self, "chapters", norm_chaps)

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
                raise ParameterValidationError(
                    f"Unsupported metadata field(s): {sorted(unknown)}. "
                    f"Supported fields: {sorted(_METADATA_KEYS)}."
                )
            kwargs: dict[str, Any] = {k: value[k] for k in value}
            if "cue_markers" in kwargs and kwargs["cue_markers"] is not None:
                kwargs["cue_markers"] = tuple(kwargs["cue_markers"])
            if "chapters" in kwargs and kwargs["chapters"] is not None:
                kwargs["chapters"] = tuple(kwargs["chapters"])
            return cls(**kwargs)
        raise ParameterValidationError(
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
            ixml=self.ixml,
            replaygain_track_gain=self.replaygain_track_gain,
            replaygain_track_peak=self.replaygain_track_peak,
            replaygain_album_gain=self.replaygain_album_gain,
            replaygain_album_peak=self.replaygain_album_peak,
            r128_track_gain=self.r128_track_gain,
            r128_album_gain=self.r128_album_gain,
            chapters=self.chapters,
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
            ixml=self.ixml if self.ixml is not None else base.ixml,
            replaygain_track_gain=self.replaygain_track_gain
            if self.replaygain_track_gain is not None
            else base.replaygain_track_gain,
            replaygain_track_peak=self.replaygain_track_peak
            if self.replaygain_track_peak is not None
            else base.replaygain_track_peak,
            replaygain_album_gain=self.replaygain_album_gain
            if self.replaygain_album_gain is not None
            else base.replaygain_album_gain,
            replaygain_album_peak=self.replaygain_album_peak
            if self.replaygain_album_peak is not None
            else base.replaygain_album_peak,
            r128_track_gain=self.r128_track_gain
            if self.r128_track_gain is not None
            else base.r128_track_gain,
            r128_album_gain=self.r128_album_gain
            if self.r128_album_gain is not None
            else base.r128_album_gain,
            chapters=self.chapters if self.chapters else base.chapters,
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
        if self.replaygain_track_gain is not None:
            tags["replaygain_track_gain"] = _format_replaygain_db(
                self.replaygain_track_gain
            )
        if self.replaygain_track_peak is not None:
            tags["replaygain_track_peak"] = _format_replaygain_peak(
                self.replaygain_track_peak
            )
        if self.replaygain_album_gain is not None:
            tags["replaygain_album_gain"] = _format_replaygain_db(
                self.replaygain_album_gain
            )
        if self.replaygain_album_peak is not None:
            tags["replaygain_album_peak"] = _format_replaygain_peak(
                self.replaygain_album_peak
            )
        if self.r128_track_gain is not None:
            tags["r128_track_gain"] = _format_r128_gain(self.r128_track_gain)
        if self.r128_album_gain is not None:
            tags["r128_album_gain"] = _format_r128_gain(self.r128_album_gain)
        return tags


def _format_bpm(bpm: float | str) -> str:
    """Validate and format a BPM value as a clean numeric string."""
    if isinstance(bpm, bool):
        raise TypeValidationError(f"Invalid BPM value: {bpm!r}")
    try:
        numeric = float(bpm)
    except (TypeError, ValueError) as exc:
        raise ParameterValidationError(f"Invalid BPM value: {bpm!r}") from exc
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ParameterValidationError(
            f"BPM must be a positive finite number, got {bpm!r}"
        )
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:g}"


def _validate_sample_rate(sample_rate: int, fmt: ExportFormat) -> int:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise TypeValidationError(
            f"sample_rate must be an integer, got {sample_rate!r}"
        )
    if sample_rate < _MIN_SAMPLE_RATE or sample_rate > _MAX_SAMPLE_RATE:
        raise ParameterValidationError(
            f"sample_rate must be between {_MIN_SAMPLE_RATE} and {_MAX_SAMPLE_RATE} Hz, "
            f"got {sample_rate}"
        )
    if fmt == ExportFormat.MP3 and sample_rate not in _MP3_VALID_SAMPLE_RATES:
        valid = ", ".join(str(r) for r in sorted(_MP3_VALID_SAMPLE_RATES))
        raise ParameterValidationError(
            f"MP3 does not support sample_rate={sample_rate}. Supported MP3 rates: {valid}."
        )
    if fmt == ExportFormat.OPUS and sample_rate not in _OPUS_VALID_SAMPLE_RATES:
        valid = ", ".join(str(r) for r in sorted(_OPUS_VALID_SAMPLE_RATES))
        raise ParameterValidationError(
            f"Opus does not support sample_rate={sample_rate}. Supported Opus rates: {valid}."
        )
    return sample_rate


def _resolve_bit_depth_subtype(
    bit_depth: int | str | None,
    fmt: ExportFormat,
) -> str | None:
    """Validate bit_depth for `fmt` and return soundfile subtype (or None for lossy)."""
    if fmt.value in _LOSSY_FORMATS:
        if bit_depth is not None:
            raise ParameterValidationError(
                f"bit_depth={bit_depth!r} is not supported for lossy format {fmt.value!r}."
            )
        return None

    if bit_depth is None:
        return "PCM_24"

    if isinstance(bit_depth, bool):
        raise TypeValidationError(f"Invalid bit_depth: {bit_depth!r}")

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
        if (
            subtype is None
            and fmt in (ExportFormat.WAV, ExportFormat.RF64, ExportFormat.W64)
            and sf.check_format(fmt.value.upper(), norm)
        ):
            subtype = norm
    else:
        subtype = None

    if subtype is None:
        raise ParameterValidationError(
            f"Unsupported bit_depth={bit_depth!r} for format {fmt.value!r}. "
            "Use 16 ('PCM_16'), 24 ('PCM_24'), 32 ('FLOAT' / 'float32'), "
            "'PCM_32', or 'DOUBLE'."
        )

    if fmt == ExportFormat.FLAC and subtype not in {"PCM_16", "PCM_24", "PCM_S8"}:
        raise ParameterValidationError(
            "FLAC only supports 16-bit ('PCM_16') and 24-bit ('PCM_24') integer PCM; "
            f"{subtype!r} is not supported."
        )
    if not sf.check_format(fmt.value.upper(), subtype):
        raise ParameterValidationError(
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
            raise ParameterValidationError(
                f"quality/bitrate={quality!r} is not supported for lossless format {fmt.value!r}."
            )
        return None

    if fmt == ExportFormat.MP3:
        if quality is None:
            return "320 kbps"
        if isinstance(quality, bool):
            raise ParameterValidationError(f"Invalid MP3 quality: {quality!r}")
        if isinstance(quality, (int, float)):
            kbps = int(quality)
            if float(quality) != float(kbps) or kbps not in _MP3_VALID_CBR_KBPS:
                valid = ", ".join(str(b) for b in sorted(_MP3_VALID_CBR_KBPS))
                raise ParameterValidationError(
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
                    raise ParameterValidationError(
                        f"Unsupported MP3 bitrate {quality!r}. Valid CBR bitrates (kbps): {valid}."
                    )
                return f"{kbps} kbps"
        raise ParameterValidationError(
            f"Unsupported MP3 quality {quality!r}. Use a CBR bitrate (e.g. 128, 320, '320k'), "
            "a VBR preset ('V0'-'V9'), or 'best'/'worst'/'fastest'/'slowest'."
        )

    if fmt == ExportFormat.OGG:
        if quality is None:
            return "192 kbps"
        if isinstance(quality, bool):
            raise ParameterValidationError(f"Invalid OGG quality: {quality!r}")
        if isinstance(quality, (int, float)):
            kbps = int(quality)
            if float(quality) != float(kbps) or kbps not in _OGG_VALID_KBPS:
                valid = ", ".join(str(b) for b in sorted(_OGG_VALID_KBPS))
                raise ParameterValidationError(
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
                    raise ParameterValidationError(
                        f"Unsupported OGG bitrate {quality!r}. Valid bitrates (kbps): {valid}."
                    )
                return f"{kbps} kbps"
        raise ParameterValidationError(
            f"Unsupported OGG quality {quality!r}. Use a bitrate (e.g. 128, '192k', 320) "
            "or 'best'/'worst'/'fastest'/'slowest'."
        )

    if fmt == ExportFormat.OPUS:
        if quality is None:
            return "128k"
        if isinstance(quality, bool):
            raise ParameterValidationError(f"Invalid Opus quality: {quality!r}")
        if isinstance(quality, (int, float)):
            kbps = int(quality)
            if float(quality) != float(kbps) or not (
                _OPUS_MIN_KBPS <= kbps <= _OPUS_MAX_KBPS
            ):
                raise ParameterValidationError(
                    f"Unsupported Opus bitrate {quality!r}. "
                    f"Valid range: {_OPUS_MIN_KBPS}..{_OPUS_MAX_KBPS} kbps."
                )
            return f"{kbps}k"
        if isinstance(quality, str):
            low = quality.strip().lower()
            if low in _PEDALBOARD_NAMED_QUALITIES:
                return low
            br_m = _BITRATE_RE.match(quality)
            if br_m:
                kbps = int(br_m.group(1))
                if not (_OPUS_MIN_KBPS <= kbps <= _OPUS_MAX_KBPS):
                    raise ParameterValidationError(
                        f"Unsupported Opus bitrate {quality!r}. "
                        f"Valid range: {_OPUS_MIN_KBPS}..{_OPUS_MAX_KBPS} kbps."
                    )
                return f"{kbps}k"
        raise ParameterValidationError(
            f"Unsupported Opus quality {quality!r}. Use a bitrate (e.g. 96, '128k', 256) "
            "or 'best'/'worst'/'fastest'/'slowest'."
        )

    if fmt == ExportFormat.M4A:
        if quality is None:
            return "320k"
        if isinstance(quality, bool):
            raise ParameterValidationError(f"Invalid M4A bitrate: {quality!r}")
        if isinstance(quality, (int, float)):
            kbps = int(quality)
            if kbps <= 0 or float(quality) != float(kbps):
                raise ParameterValidationError(f"Invalid M4A bitrate: {quality!r}")
            return f"{kbps}k"
        if isinstance(quality, str):
            stripped = quality.strip()
            if not stripped or stripped.startswith("-"):
                raise ParameterValidationError(f"Invalid M4A bitrate: {quality!r}")
            br_m = _BITRATE_RE.match(stripped)
            if br_m:
                kbps = int(br_m.group(1))
                if kbps <= 0:
                    raise ParameterValidationError(f"Invalid M4A bitrate: {quality!r}")
                return f"{kbps}k"
        raise ParameterValidationError(
            f"Invalid M4A bitrate {quality!r}. Use a positive bitrate like '192k', '320k', or 256."
        )

    raise ParameterValidationError(f"Unsupported export format: {fmt!r}")


def _validate_filename(filename: str | None) -> str | None:
    if filename is None:
        return None
    if not isinstance(filename, str) or not filename.strip():
        raise ParameterValidationError(f"Invalid export filename: {filename!r}")
    p = Path(filename)
    if p.is_absolute() or p.name != filename or filename in (".", ".."):
        raise ParameterValidationError(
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
    raise TypeValidationError(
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
        raise ParameterValidationError(
            f"Invalid clip_guard {value!r}; expected one of: {valid}"
        )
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
            raise ParameterValidationError(
                f"m4a_codec={m4a_codec!r} is only supported for format 'm4a', got {fmt.value!r}."
            )
        if m4a_max_peak_dbfs is not None:
            raise ParameterValidationError(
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
    write_cue_sheet: bool = False
    write_replaygain: bool = False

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
            write_cue_sheet: bool = False,
            write_replaygain: bool = False,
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
            raise ParameterValidationError(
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
        raise ParameterValidationError(f"bit_depth must be positive, got {bit_depth}")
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
    chapters: Sequence[tuple[float, float | None, str]] = (),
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
        chapters=chapters,
        warn_on_trim=warn_on_trim,
    )


def _build_export_result(
    out: Path,
    fmt: ExportFormat,
    tags: Mapping[str, str],
    written_set: set[str],
    native_errors: Mapping[str, str] | None = None,
    extra_warnings: Sequence[str] = (),
    sidecar_paths: tuple[Path, ...] = (),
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
        sidecar_paths=sidecar_paths,
    )


@dataclass(frozen=True)
class ExportBatchItem:
    """Single target specification for :func:`export_buffer_batch`."""

    path: str | Path
    config: ExportConfig | None = None
    metadata: ExportMetadata | Mapping[str, Any] | None = None


@dataclass(frozen=True)
class _ResolvedExportSpec:
    """Validated, fully resolved export options ready for frame prep and encoding."""

    out: Path
    fmt: ExportFormat
    sample_rate: int
    subtype: str | None
    resolved_quality: Any
    norm_dither: DitherMode
    dither_seed: int | None
    clip_guard: ClipGuard
    m4a_codec: str | None
    m4a_max_peak_dbfs: float | None
    metadata: ExportMetadata | None
    tags: dict[str, str]
    cover_bytes: bytes | None
    cover_mime: str | None
    requested_keys: dict[str, str]
    write_cue_sheet: bool = False
    write_replaygain: bool = False


def _resolve_export_spec(
    path: str | Path,
    *,
    format: ExportFormat | str | None = None,
    sample_rate: int = SAMPLE_RATE,
    bit_depth: int | str | None = None,
    quality: float | str | None = None,
    bitrate: str | int | None = None,
    dither: DitherMode | bool | None = None,
    dither_seed: int | None = _UNSET,
    clip_guard: ClipGuard | None = None,
    m4a_codec: str | None = None,
    m4a_max_peak_dbfs: float | None = None,
    metadata: ExportMetadata | Mapping[str, Any] | None = None,
    config: ExportConfig | None = None,
    write_cue_sheet: bool = False,
    write_replaygain: bool = False,
) -> _ResolvedExportSpec:
    """Validate and resolve all export options without performing any I/O."""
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
            raise ParameterValidationError(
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
        eff_write_cue_sheet = bool(write_cue_sheet or config.write_cue_sheet)
        eff_write_replaygain = bool(write_replaygain or config.write_replaygain)
    else:
        if quality is not None and bitrate is not None:
            raise ParameterValidationError("Pass either quality or bitrate, not both.")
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
        eff_write_cue_sheet = bool(write_cue_sheet)
        eff_write_replaygain = bool(write_replaygain)

    _validate_wav_export_options(eff_clip_guard, eff_dither)
    norm_dither = normalize_dither_mode(eff_dither)
    if eff_seed is not None and (
        isinstance(eff_seed, bool) or not isinstance(eff_seed, int)
    ):
        raise ParameterValidationError(
            f"dither_seed must be an int or None, got {eff_seed!r}"
        )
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
    cover_mime = eff_meta.cover_art_mime if eff_meta is not None else "image/png"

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
        if eff_meta.ixml is not None:
            requested_keys["ixml"] = "chunk"
        if eff_meta.chapters:
            requested_keys["chapters"] = "chapters"

    return _ResolvedExportSpec(
        out=out,
        fmt=fmt,
        sample_rate=eff_sr,
        subtype=subtype,
        resolved_quality=resolved_quality,
        norm_dither=norm_dither,
        dither_seed=eff_seed,
        clip_guard=eff_clip_guard,
        m4a_codec=eff_m4a_codec,
        m4a_max_peak_dbfs=eff_m4a_max_peak_dbfs,
        metadata=eff_meta,
        tags=tags,
        cover_bytes=cover_bytes,
        cover_mime=cover_mime,
        requested_keys=requested_keys,
        write_cue_sheet=eff_write_cue_sheet,
        write_replaygain=eff_write_replaygain,
    )


def _rescale_metadata_for_sample_rate(
    metadata: ExportMetadata | None,
    *,
    source_sr: int,
    target_sr: int,
    target_frame_count: int,
) -> ExportMetadata | None:
    """Return a non-mutating copy of ``metadata`` with sample-indexed fields scaled to ``target_sr``."""
    if metadata is None or source_sr == target_sr or source_sr <= 0 or target_sr <= 0:
        return metadata
    scale = float(target_sr) / float(source_sr)
    max_frame = max(0, int(target_frame_count))

    new_cues = metadata.cue_markers
    if metadata.cue_markers:
        new_cues = tuple(
            replace(
                cm,
                position_samples=max(
                    0, min(max_frame, round(cm.position_samples * scale))
                ),
            )
            for cm in metadata.cue_markers
        )

    new_loop = metadata.sampler_loop
    if metadata.sampler_loop is not None:
        sl = metadata.sampler_loop
        scaled_start = max(0, round(sl.start_sample * scale))
        scaled_end = max(1, round(sl.end_sample * scale))
        if max_frame >= 2:
            scaled_start = min(scaled_start, max_frame - 1)
            scaled_end = max(scaled_start + 1, min(max_frame, scaled_end))
        elif max_frame == 1:
            scaled_start = 0
            scaled_end = 1
        else:
            scaled_end = max(scaled_start + 1, scaled_end)
        new_loop = replace(sl, start_sample=scaled_start, end_sample=scaled_end)

    new_bwf = metadata.bwf
    if metadata.bwf is not None and metadata.bwf.time_reference:
        new_bwf = replace(
            metadata.bwf,
            time_reference=max(0, round(metadata.bwf.time_reference * scale)),
        )

    return replace(
        metadata,
        cue_markers=new_cues,
        sampler_loop=new_loop,
        bwf=new_bwf,
    )


def _maybe_write_sidecar_cue_sheet(
    spec: _ResolvedExportSpec,
    out_path: Path,
    *,
    eff_meta: ExportMetadata | None = None,
) -> Path | None:
    if not spec.write_cue_sheet:
        return None
    meta = eff_meta if eff_meta is not None else spec.metadata
    cue_path = out_path.with_suffix(".cue")
    write_cue_sheet(
        cue_path,
        out_path.name,
        markers=meta.cue_markers if meta is not None else (),
        sample_rate=spec.sample_rate,
        title=(meta.album or meta.title) if meta is not None else None,
        performer=(meta.album_artist or meta.artist) if meta is not None else None,
        genre=meta.genre if meta is not None else None,
        date=(meta.date or (str(meta.year) if meta.year is not None else None))
        if meta is not None
        else None,
        comment=meta.comment if meta is not None else None,
        isrc=meta.isrc if meta is not None else None,
    )
    return cue_path


def _compute_replaygain_tags(
    frames: np.ndarray,
    *,
    sample_rate: int,
    fmt: ExportFormat,
) -> dict[str, str]:
    """Compute ReplayGain 2.0 (-18 LUFS) and R128 (-23 LUFS, Q7.8) tags from `(N, C)` frames."""
    from vibewhl.core._loudness import measure_integrated_lufs_array

    if frames.size == 0 or frames.shape[0] == 0:
        return {}
    ch_first = np.ascontiguousarray(frames.T, dtype=np.float32)
    lufs = measure_integrated_lufs_array(ch_first, sample_rate=sample_rate)
    peak = float(np.max(np.abs(frames))) if frames.size > 0 else 0.0
    out: dict[str, str] = {}
    if math.isfinite(lufs):
        rg_gain = -18.0 - lufs
        r128_q78 = max(-32768, min(32767, round((-23.0 - lufs) * 256.0)))
        if fmt == ExportFormat.OPUS:
            out["r128_track_gain"] = str(r128_q78)
        else:
            out["replaygain_track_gain"] = f"{rg_gain:+.2f} dB"
            out["replaygain_track_peak"] = f"{peak:.6f}"
            if fmt in (ExportFormat.OGG, ExportFormat.FLAC):
                out["r128_track_gain"] = str(r128_q78)
    return out


def _estimate_wav_total_bytes(
    num_frames: int, channels: int, subtype: str | None
) -> int:
    bps = _SUBTYPE_BYTES_PER_SAMPLE.get((subtype or "PCM_24").upper(), 4)
    return 44 + int(num_frames) * int(channels) * bps


def _opus_compression_level(resolved_quality: Any) -> float | None:
    if resolved_quality is None:
        return None
    if isinstance(resolved_quality, str):
        low = resolved_quality.strip().lower()
        # libsndfile compression_level: 0.0 = highest quality / lowest compression,
        # 1.0 = lowest quality / highest compression.
        named = {"best": 0.0, "slowest": 0.0, "fastest": 0.7, "worst": 0.9}
        if low in named:
            return named[low]
        m = _BITRATE_RE.match(low)
        if m:
            kbps = int(m.group(1))
            norm = max(
                0.0,
                min(1.0, (kbps - _OPUS_MIN_KBPS) / (_OPUS_MAX_KBPS - _OPUS_MIN_KBPS)),
            )
            return 1.0 - norm
    return None


def _encode_prepared_frames(
    frames: np.ndarray,
    spec: _ResolvedExportSpec,
    *,
    source_sample_rate: int | None = None,
) -> ExportResult:
    """Encode already-prepared ``(N, 2)`` frames to the container specified by ``spec``."""
    out = spec.out
    fmt = spec.fmt
    eff_sr = spec.sample_rate
    subtype = spec.subtype
    resolved_quality = spec.resolved_quality
    tags = dict(spec.tags)
    cover_bytes = spec.cover_bytes
    cover_mime = spec.cover_mime
    requested_keys = dict(spec.requested_keys)
    extra_warnings: list[str] = []
    eff_meta = (
        _rescale_metadata_for_sample_rate(
            spec.metadata,
            source_sr=source_sample_rate,
            target_sr=eff_sr,
            target_frame_count=int(frames.shape[0]),
        )
        if source_sample_rate is not None
        else spec.metadata
    )

    if spec.write_replaygain:
        computed_rg = _compute_replaygain_tags(frames, sample_rate=eff_sr, fmt=fmt)
        for rg_key, rg_val in computed_rg.items():
            if rg_key not in tags:
                tags[rg_key] = rg_val
                requested_keys[rg_key] = rg_val

    chapters_tuples: tuple[tuple[float, float | None, str], ...] = (
        tuple((c.start_seconds, c.end_seconds, c.title) for c in eff_meta.chapters)
        if eff_meta is not None and eff_meta.chapters
        else ()
    )
    duration_seconds = (
        float(frames.shape[0]) / float(eff_sr)
        if eff_sr > 0 and frames.shape[0] > 0
        else 0.0
    )

    if fmt == ExportFormat.M4A:
        written_path = _export_m4a_ffmpeg(
            frames,
            out,
            sample_rate=eff_sr,
            bitrate=str(resolved_quality),
            codec=spec.m4a_codec or "aac",
            max_peak_dbfs=spec.m4a_max_peak_dbfs,
            tags=tags,
            chapters=chapters_tuples,
        )
        m4a_written: set[str] = set()
        if chapters_tuples:
            m4a_written.add("chapters")
        if tags or cover_bytes is not None:
            from mutagen import MutagenError

            try:
                m4a_written |= _write_container_tags(
                    written_path,
                    "m4a",
                    tags,
                    cover_art=cover_bytes,
                    cover_art_mime=cover_mime,
                )
            except MutagenError:
                m4a_written |= set(tags.keys())
        cue_path = _maybe_write_sidecar_cue_sheet(spec, written_path, eff_meta=eff_meta)
        return _build_export_result(
            written_path,
            fmt,
            requested_keys,
            m4a_written,
            extra_warnings=extra_warnings,
            sidecar_paths=(cue_path,) if cue_path is not None else (),
        )

    out.parent.mkdir(parents=True, exist_ok=True)

    effective_fmt = fmt
    if (
        fmt == ExportFormat.WAV
        and _estimate_wav_total_bytes(int(frames.shape[0]), CHANNELS, subtype)
        > _WAV_RF64_PROMOTION_BYTES
    ):
        effective_fmt = ExportFormat.RF64
        extra_warnings.append(
            "WAV export exceeded 4 GiB RIFF limit; automatically promoted container to RF64."
        )

    if effective_fmt in (
        ExportFormat.WAV,
        ExportFormat.RF64,
        ExportFormat.W64,
        ExportFormat.FLAC,
        ExportFormat.AIFF,
    ):
        sf_format = effective_fmt.value.upper()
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
        if effective_fmt in (
            ExportFormat.WAV,
            ExportFormat.FLAC,
            ExportFormat.AIFF,
        ) and (tags or cover_bytes is not None or chapters_tuples):
            chunk_written |= _write_container_tags(
                out,
                effective_fmt.value,
                tags,
                cover_art=cover_bytes,
                cover_art_mime=cover_mime,
                chapters=chapters_tuples,
                duration_seconds=duration_seconds,
            )
        if (
            effective_fmt in (ExportFormat.WAV, ExportFormat.RF64)
            and eff_meta is not None
        ):
            riff_written = append_wav_riff_chunks(
                out,
                bwf=eff_meta.bwf,
                cue_markers=eff_meta.cue_markers,
                sampler_loop=eff_meta.sampler_loop,
                acid=eff_meta.acid,
                ixml=eff_meta.ixml,
                sample_rate=eff_sr,
            )
            chunk_written.update(riff_written)
        cue_path = _maybe_write_sidecar_cue_sheet(spec, out, eff_meta=eff_meta)
        return _build_export_result(
            out,
            effective_fmt,
            requested_keys,
            native_written | chunk_written,
            native_errors=native_errors,
            extra_warnings=extra_warnings,
            sidecar_paths=(cue_path,) if cue_path is not None else (),
        )

    if fmt == ExportFormat.OPUS:
        comp_level = _opus_compression_level(resolved_quality)
        opus_kwargs: dict[str, Any] = {
            "mode": "w",
            "samplerate": eff_sr,
            "channels": CHANNELS,
            "format": "OGG",
            "subtype": "OPUS",
        }
        if comp_level is not None:
            opus_kwargs["compression_level"] = comp_level
        try:
            sf_ctx = sf.SoundFile(str(out), **opus_kwargs)
        except TypeError:
            opus_kwargs.pop("compression_level", None)
            extra_warnings.append(
                "Installed soundfile does not support compression_level for OPUS; using default quality."
            )
            sf_ctx = sf.SoundFile(str(out), **opus_kwargs)
        with sf_ctx as f:
            f.write(np.ascontiguousarray(frames, dtype=np.float32))
        written_set: set[str] = set()
        if tags or cover_bytes is not None or chapters_tuples:
            written_set = _write_container_tags(
                out,
                "opus",
                tags,
                cover_art=cover_bytes,
                cover_art_mime=cover_mime,
                chapters=chapters_tuples,
                duration_seconds=duration_seconds,
            )
        cue_path = _maybe_write_sidecar_cue_sheet(spec, out, eff_meta=eff_meta)
        return _build_export_result(
            out,
            fmt,
            requested_keys,
            written_set,
            extra_warnings=extra_warnings,
            sidecar_paths=(cue_path,) if cue_path is not None else (),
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
        written_set = set()
        if tags or cover_bytes is not None or chapters_tuples:
            written_set = _write_container_tags(
                out,
                fmt.value,
                tags,
                cover_art=cover_bytes,
                cover_art_mime=cover_mime,
                chapters=chapters_tuples,
                duration_seconds=duration_seconds,
            )
        cue_path = _maybe_write_sidecar_cue_sheet(spec, out, eff_meta=eff_meta)
        return _build_export_result(
            out,
            fmt,
            requested_keys,
            written_set,
            extra_warnings=extra_warnings,
            sidecar_paths=(cue_path,) if cue_path is not None else (),
        )

    raise ParameterValidationError(f"Unsupported export format: {fmt!r}")


def export_buffer_batch(
    buffer: AudioBuffer,
    specs: Sequence[
        ExportBatchItem
        | tuple[str | Path, ExportConfig | None]
        | tuple[
            str | Path, ExportConfig | None, ExportMetadata | Mapping[str, Any] | None
        ]
    ],
) -> list[ExportResult]:
    """Export ``buffer`` to multiple formats while reusing resampled and quantized frames.

    Validates every target specification before writing any file. Groups targets by
    sample rate (resampling once per unique rate) and by quantization key
    ``(subtype, clip_guard, dither, dither_seed)`` (dithering once per shared setting),
    releasing intermediate arrays immediately after their group is encoded.
    """
    if not specs:
        return []

    resolved: list[_ResolvedExportSpec] = []
    for item in specs:
        if isinstance(item, ExportBatchItem):
            resolved.append(
                _resolve_export_spec(
                    item.path,
                    config=item.config,
                    metadata=item.metadata,
                )
            )
        elif len(item) == 2:
            path_val, cfg_val = item
            resolved.append(_resolve_export_spec(path_val, config=cfg_val))
        elif len(item) == 3:
            path_val, cfg_val, meta_val = item
            resolved.append(
                _resolve_export_spec(path_val, config=cfg_val, metadata=meta_val)
            )
        else:
            raise TypeValidationError(
                "Each batch export spec must be an ExportBatchItem or a 2/3-tuple "
                "(path, config[, metadata])."
            )

    results: list[ExportResult | None] = [None] * len(resolved)

    # Group indices by target sample rate to resample once per rate.
    by_sr: dict[int, list[int]] = {}
    for idx, spec in enumerate(resolved):
        by_sr.setdefault(spec.sample_rate, []).append(idx)

    for target_sr, sr_indices in by_sr.items():
        resampled = prepare_resampled_frames(buffer, sample_rate=target_sr)

        # Sub-group by quantization setting so formats sharing (subtype, clip_guard,
        # dither, dither_seed) share a single clip-guard + dither pass.
        by_quant: dict[
            tuple[str | None, ClipGuard, DitherMode, int | None], list[int]
        ] = {}
        for idx in sr_indices:
            spec = resolved[idx]
            subtype_key = spec.subtype.upper() if spec.subtype is not None else None
            q_key = (
                subtype_key,
                spec.clip_guard,
                spec.norm_dither,
                spec.dither_seed,
            )
            by_quant.setdefault(q_key, []).append(idx)

        for (
            subtype_key,
            eff_clip_guard,
            eff_dither,
            eff_seed,
        ), q_indices in by_quant.items():
            first_spec = resolved[q_indices[0]]
            ctx_label = (
                f"export_buffer({first_spec.out.name!r}, format={first_spec.fmt.value!r})"
                if len(q_indices) == 1
                else f"export_buffer_batch({len(q_indices)} targets @ {target_sr} Hz)"
            )
            prepared = quantize_export_frames(
                resampled,
                subtype=subtype_key,
                clip_guard=eff_clip_guard,
                dither=eff_dither,
                dither_seed=eff_seed,
                context=ctx_label,
                warn_stacklevel=4,
            )
            for idx in q_indices:
                results[idx] = _encode_prepared_frames(
                    prepared, resolved[idx], source_sample_rate=buffer.sample_rate
                )
            del prepared

        del resampled

    return [res for res in results if res is not None]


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
    write_cue_sheet: bool = False,
    write_replaygain: bool = False,
) -> ExportResult:
    """Export an AudioBuffer to WAV, RF64, W64, FLAC, MP3, OGG, OPUS, AIFF, or M4A.

    Validates all parameters before creating parent directories or writing any file,
    and returns a ``PathLike`` ``ExportResult`` with written/dropped metadata tags
    and any diagnostic warnings.
    """
    spec = _resolve_export_spec(
        path,
        format=format,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        quality=quality,
        bitrate=bitrate,
        dither=dither,
        dither_seed=dither_seed,
        clip_guard=clip_guard,
        m4a_codec=m4a_codec,
        m4a_max_peak_dbfs=m4a_max_peak_dbfs,
        metadata=metadata,
        config=config,
        write_cue_sheet=write_cue_sheet,
        write_replaygain=write_replaygain,
    )
    frames = _prepare_frames(
        buffer,
        sample_rate=spec.sample_rate,
        subtype=spec.subtype,
        dither=spec.norm_dither,
        dither_seed=spec.dither_seed,
        clip_guard=spec.clip_guard,
        context=f"export_buffer({spec.out.name!r}, format={spec.fmt.value!r})",
        warn_stacklevel=4,
    )
    return _encode_prepared_frames(frames, spec, source_sample_rate=buffer.sample_rate)


def export_adm_bwf(
    buffer: Any,
    path: str | Path,
    *,
    adm: AdmMetadata,
    rf64: bool = False,
    bit_depth: int | str = 24,
    sample_rate: int | None = None,
    bwf: BwfMetadata | None = None,
) -> Path:
    """Write a multichannel PCM WAV/RF64 file with embedded ADM ``chna`` and ``axml`` chunks."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(buffer.data, dtype=np.float32)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    sr = int(
        sample_rate
        if sample_rate is not None
        else getattr(buffer, "sample_rate", SAMPLE_RATE)
    )

    if isinstance(bit_depth, int):
        subtype_map = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}
        subtype = subtype_map.get(bit_depth, "PCM_24")
    else:
        subtype = str(bit_depth).strip().upper()

    frames = np.ascontiguousarray(data.T, dtype=np.float32)
    bytes_per_sample = _SUBTYPE_BYTES_PER_SAMPLE.get(subtype, 3)
    estimated_bytes = int(frames.size) * bytes_per_sample
    use_rf64 = bool(rf64) or (estimated_bytes >= _WAV_RF64_PROMOTION_BYTES)
    sf_format = "RF64" if use_rf64 else "WAV"

    sf.write(str(out_path), frames, sr, subtype=subtype, format=sf_format)
    append_wav_riff_chunks(
        out_path,
        bwf=bwf if bwf is not None else BwfMetadata(description=adm.programme_name),
        adm=adm,
        sample_rate=sr,
    )
    return out_path
