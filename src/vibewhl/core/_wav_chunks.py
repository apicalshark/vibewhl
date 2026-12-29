"""Pure-Python WAV RIFF chunk writer/reader for BWF (bext), cue, LIST adtl, and smpl (#46)."""

from __future__ import annotations

import math
import struct
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vibewhl.core._archive_security import parse_xml_bytes_safe
from vibewhl.core.errors import AssetNotFoundError, ParameterValidationError

_MAX_IXML_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap for iXML RIFF chunks
_MAX_AXML_BYTES = 8 * 1024 * 1024  # 8 MiB safety cap for ADM axml RIFF chunks


@dataclass(frozen=True)
class AdmTrackSpec:
    """Single ADM BWF audio track/object specification for ``axml`` and ``chna`` chunks."""

    track_index: int  # 1-based channel index in the multichannel WAV
    name: str
    role: str = "object"  # "bed" or "object"
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0
    distance_m: float = 1.0
    gain_db: float = 0.0
    lfe_send: float = 0.0
    keyframes: tuple[tuple[float, float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.track_index, bool) or not isinstance(self.track_index, int):
            raise ParameterValidationError(
                f"AdmTrackSpec.track_index must be an int, got {self.track_index!r}",
                parameter="AdmTrackSpec.track_index",
                value=self.track_index,
            )
        if self.track_index < 1:
            raise ParameterValidationError(
                f"AdmTrackSpec.track_index must be >= 1, got {self.track_index}",
                parameter="AdmTrackSpec.track_index",
                value=self.track_index,
            )
        role_norm = str(self.role).strip().lower()
        if role_norm not in ("bed", "object"):
            raise ParameterValidationError(
                f"AdmTrackSpec.role must be 'bed' or 'object', got {self.role!r}",
                parameter="AdmTrackSpec.role",
                value=self.role,
            )
        object.__setattr__(self, "role", role_norm)
        if not isinstance(self.keyframes, tuple):
            object.__setattr__(self, "keyframes", tuple(self.keyframes))


@dataclass(frozen=True)
class AdmMetadata:
    """ITU-R BS.2076 ADM BWF metadata container for ``axml`` and ``chna`` chunks."""

    programme_name: str = "vibewhl_spatial"
    duration_s: float = 0.0
    tracks: tuple[AdmTrackSpec, ...] = ()
    sample_rate: int = 48000

    def __post_init__(self) -> None:
        if not isinstance(self.tracks, tuple):
            object.__setattr__(self, "tracks", tuple(self.tracks))


def _format_adm_time(seconds: float) -> str:
    """Format seconds as ITU-R BS.2076 ``HH:MM:SS.SSSSS``."""
    s = max(0.0, float(seconds))
    hours = int(s // 3600)
    rem = s - hours * 3600
    minutes = int(rem // 60)
    secs = rem - minutes * 60
    return f"{hours:02d}:{minutes:02d}:{secs:08.5f}"


def _adm_ids_for_track(spec: AdmTrackSpec, ordinal: int) -> dict[str, str]:
    """Generate deterministic ITU-R BS.2076 IDs for one ADM track."""
    type_hex = "0001" if spec.role == "bed" else "0003"
    idx_hex = f"{0x1000 + ordinal:04x}"
    return {
        "uid": f"ATU_{ordinal:08x}",
        "object_id": f"AO_{0x1000 + ordinal:04x}",
        "pack_id": f"AP_{type_hex}{idx_hex}",
        "channel_id": f"AC_{type_hex}{idx_hex}",
        "stream_id": f"AS_{type_hex}{idx_hex}",
        "track_fmt_id": f"AT_{type_hex}{idx_hex}_01",
        "block_prefix": f"AB_{type_hex}{idx_hex}",
    }


def build_axml_chunk(adm: AdmMetadata) -> bytes:
    """Serialize ``AdmMetadata`` into an ITU-R BS.2076 RIFF ``axml`` chunk."""
    root = ET.Element(
        "ebuCoreMain",
        attrib={"xmlns": "urn:ebu:metadata-schema:ebuCore_2014"},
    )
    core_meta = ET.SubElement(root, "coreMetadata")
    fmt = ET.SubElement(core_meta, "format")
    afe = ET.SubElement(
        fmt, "audioFormatExtended", attrib={"version": "ITU-R_BS.2076-2"}
    )

    prog = ET.SubElement(
        afe,
        "audioProgramme",
        attrib={
            "audioProgrammeID": "APR_1001",
            "audioProgrammeName": adm.programme_name or "vibewhl_spatial",
            "start": _format_adm_time(0.0),
            "end": _format_adm_time(adm.duration_s),
        },
    )
    ET.SubElement(prog, "audioContentIDRef").text = "ACO_1001"

    content = ET.SubElement(
        afe,
        "audioContent",
        attrib={
            "audioContentID": "ACO_1001",
            "audioContentName": adm.programme_name or "vibewhl_spatial",
        },
    )

    for ordinal, spec in enumerate(adm.tracks, start=1):
        ids = _adm_ids_for_track(spec, ordinal)
        ET.SubElement(content, "audioObjectIDRef").text = ids["object_id"]

    for ordinal, spec in enumerate(adm.tracks, start=1):
        ids = _adm_ids_for_track(spec, ordinal)
        ao = ET.SubElement(
            afe,
            "audioObject",
            attrib={
                "audioObjectID": ids["object_id"],
                "audioObjectName": spec.name,
                "start": _format_adm_time(0.0),
                "duration": _format_adm_time(adm.duration_s),
            },
        )
        ET.SubElement(ao, "audioPackFormatIDRef").text = ids["pack_id"]
        ET.SubElement(ao, "audioTrackUIDRef").text = ids["uid"]

    for ordinal, spec in enumerate(adm.tracks, start=1):
        ids = _adm_ids_for_track(spec, ordinal)
        type_label = "0001" if spec.role == "bed" else "0003"
        type_def = "DirectSpeakers" if spec.role == "bed" else "Objects"
        apf = ET.SubElement(
            afe,
            "audioPackFormat",
            attrib={
                "audioPackFormatID": ids["pack_id"],
                "audioPackFormatName": spec.name,
                "typeLabel": type_label,
                "typeDefinition": type_def,
            },
        )
        ET.SubElement(apf, "audioChannelFormatIDRef").text = ids["channel_id"]

    for ordinal, spec in enumerate(adm.tracks, start=1):
        ids = _adm_ids_for_track(spec, ordinal)
        type_label = "0001" if spec.role == "bed" else "0003"
        type_def = "DirectSpeakers" if spec.role == "bed" else "Objects"
        acf = ET.SubElement(
            afe,
            "audioChannelFormat",
            attrib={
                "audioChannelFormatID": ids["channel_id"],
                "audioChannelFormatName": spec.name,
                "typeLabel": type_label,
                "typeDefinition": type_def,
            },
        )
        kfs = spec.keyframes or (
            (0.0, spec.azimuth_deg, spec.elevation_deg, spec.distance_m),
        )
        gain_lin = 10.0 ** (float(spec.gain_db) / 20.0)
        for b_idx, kf in enumerate(kfs, start=1):
            t0, az, el, dist = kf
            t1 = kfs[b_idx][0] if b_idx < len(kfs) else max(t0, adm.duration_s)
            dur = max(0.0, t1 - t0)
            abf = ET.SubElement(
                acf,
                "audioBlockFormat",
                attrib={
                    "audioBlockFormatID": f"{ids['block_prefix']}_{b_idx:08x}",
                    "rtime": _format_adm_time(t0),
                    "duration": _format_adm_time(dur),
                },
            )
            pos_az = ET.SubElement(abf, "position", attrib={"coordinate": "azimuth"})
            pos_az.text = f"{-float(az):.4f}"
            pos_el = ET.SubElement(abf, "position", attrib={"coordinate": "elevation"})
            pos_el.text = f"{float(el):.4f}"
            pos_d = ET.SubElement(abf, "position", attrib={"coordinate": "distance"})
            pos_d.text = f"{float(dist):.4f}"
            gain_el = ET.SubElement(abf, "gain", attrib={"gainUnit": "linear"})
            gain_el.text = f"{gain_lin:.6f}"

    for ordinal, spec in enumerate(adm.tracks, start=1):
        ids = _adm_ids_for_track(spec, ordinal)
        asf = ET.SubElement(
            afe,
            "audioStreamFormat",
            attrib={
                "audioStreamFormatID": ids["stream_id"],
                "audioStreamFormatName": spec.name,
                "formatLabel": "0001",
                "formatDefinition": "PCM",
            },
        )
        ET.SubElement(asf, "audioChannelFormatIDRef").text = ids["channel_id"]
        ET.SubElement(asf, "audioPackFormatIDRef").text = ids["pack_id"]
        ET.SubElement(asf, "audioTrackFormatIDRef").text = ids["track_fmt_id"]

    for ordinal, spec in enumerate(adm.tracks, start=1):
        ids = _adm_ids_for_track(spec, ordinal)
        atf = ET.SubElement(
            afe,
            "audioTrackFormat",
            attrib={
                "audioTrackFormatID": ids["track_fmt_id"],
                "audioTrackFormatName": spec.name,
                "formatLabel": "0001",
                "formatDefinition": "PCM",
            },
        )
        ET.SubElement(atf, "audioStreamFormatIDRef").text = ids["stream_id"]

    for ordinal, spec in enumerate(adm.tracks, start=1):
        ids = _adm_ids_for_track(spec, ordinal)
        atu = ET.SubElement(
            afe,
            "audioTrackUID",
            attrib={
                "UID": ids["uid"],
                "sampleRate": str(int(adm.sample_rate)),
            },
        )
        ET.SubElement(atu, "audioTrackFormatIDRef").text = ids["track_fmt_id"]
        ET.SubElement(atu, "audioPackFormatIDRef").text = ids["pack_id"]

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return _wrap_riff_chunk(b"axml", xml_bytes)


def build_chna_chunk(adm: AdmMetadata) -> bytes:
    """Serialize ``AdmMetadata`` into an ITU-R BS.2076 binary RIFF ``chna`` chunk."""
    num_tracks = len({t.track_index for t in adm.tracks})
    num_uids = len(adm.tracks)
    body = bytearray(struct.pack("<HH", num_tracks, num_uids))
    for ordinal, spec in enumerate(adm.tracks, start=1):
        ids = _adm_ids_for_track(spec, ordinal)
        body.extend(
            struct.pack(
                "<H12s14s11sB",
                int(spec.track_index),
                _pad_ascii(ids["uid"], 12),
                _pad_ascii(ids["track_fmt_id"], 14),
                _pad_ascii(ids["pack_id"], 11),
                0,
            )
        )
    return _wrap_riff_chunk(b"chna", bytes(body))


@dataclass(frozen=True)
class BwfMetadata:
    """Broadcast Wave Format (EBU Tech 3285) ``bext`` chunk metadata."""

    description: str = ""
    originator: str = "vibewhl"
    originator_reference: str = ""
    origination_date: str = ""  # YYYY-MM-DD
    origination_time: str = ""  # HH:MM:SS
    time_reference: int = 0
    umid: bytes = b""
    loudness_value: float | None = None
    loudness_range: float | None = None
    max_true_peak_level: float | None = None
    max_momentary_loudness: float | None = None
    max_short_term_loudness: float | None = None
    coding_history: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.time_reference, bool) or not isinstance(
            self.time_reference, int
        ):
            raise ParameterValidationError(
                f"BwfMetadata.time_reference must be an int, got {self.time_reference!r}",
                parameter="BwfMetadata.time_reference",
                value=self.time_reference,
            )
        if self.time_reference < 0:
            raise ParameterValidationError(
                f"BwfMetadata.time_reference must be >= 0, got {self.time_reference}",
                parameter="BwfMetadata.time_reference",
                value=self.time_reference,
                valid_range=">= 0",
            )


@dataclass(frozen=True)
class CueMarker:
    """WAV ``cue `` + ``LIST adtl`` (``labl`` / ``note``) timeline marker."""

    position_samples: int
    label: str = ""
    cue_id: int | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.position_samples, bool) or not isinstance(
            self.position_samples, int
        ):
            raise ParameterValidationError(
                f"CueMarker.position_samples must be an int, got {self.position_samples!r}",
                parameter="CueMarker.position_samples",
                value=self.position_samples,
            )
        if self.position_samples < 0:
            raise ParameterValidationError(
                f"CueMarker.position_samples must be >= 0, got {self.position_samples}",
                parameter="CueMarker.position_samples",
                value=self.position_samples,
                valid_range=">= 0",
            )
        if not isinstance(self.note, str):
            raise ParameterValidationError(
                f"CueMarker.note must be a str, got {type(self.note).__name__}",
                parameter="CueMarker.note",
                value=self.note,
            )


@dataclass(frozen=True)
class AcidMetadata:
    """Sony ACID WAV ``acid`` chunk metadata (tempo, beats, meter, root note, loop flags)."""

    tempo: float = 120.0
    num_beats: int = 4
    root_note: int = 60
    meter_numerator: int = 4
    meter_denominator: int = 4
    flags: int = (
        0x02  # bit 0=one-shot, bit 1=root note set, bit 2=stretch, bit 3=disk-based
    )

    def __post_init__(self) -> None:
        for name in (
            "num_beats",
            "root_note",
            "meter_numerator",
            "meter_denominator",
            "flags",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ParameterValidationError(
                    f"AcidMetadata.{name} must be an int, got {val!r}",
                    parameter=f"AcidMetadata.{name}",
                    value=val,
                )
        if not (0 <= self.root_note <= 127):
            raise ParameterValidationError(
                f"AcidMetadata.root_note must be in [0, 127], got {self.root_note}",
                parameter="AcidMetadata.root_note",
                value=self.root_note,
                valid_range="[0, 127]",
            )
        if self.num_beats < 0:
            raise ParameterValidationError(
                f"AcidMetadata.num_beats must be >= 0, got {self.num_beats}",
                parameter="AcidMetadata.num_beats",
                value=self.num_beats,
                valid_range=">= 0",
            )
        if self.meter_numerator < 1 or self.meter_denominator < 1:
            raise ParameterValidationError(
                f"AcidMetadata meter must be positive, got {self.meter_numerator}/{self.meter_denominator}",
                parameter="AcidMetadata.meter",
                value=(self.meter_numerator, self.meter_denominator),
            )
        if (
            isinstance(self.tempo, bool)
            or not isinstance(self.tempo, (int, float))
            or not math.isfinite(float(self.tempo))
            or float(self.tempo) < 0.0
        ):
            raise ParameterValidationError(
                f"AcidMetadata.tempo must be a finite non-negative number, got {self.tempo!r}",
                parameter="AcidMetadata.tempo",
                value=self.tempo,
                valid_range=">= 0 (finite)",
            )
        object.__setattr__(self, "tempo", float(self.tempo))


@dataclass(frozen=True)
class SamplerLoop:
    """WAV ``smpl`` chunk loop specification for samplers and game engines."""

    start_sample: int
    end_sample: int
    loop_type: int = 0  # 0=forward, 1=ping-pong, 2=reverse
    midi_unity_note: int = 60
    midi_pitch_fraction: int = 0
    play_count: int = 0  # 0=infinite

    def __post_init__(self) -> None:
        for name in (
            "start_sample",
            "end_sample",
            "loop_type",
            "midi_unity_note",
            "play_count",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ParameterValidationError(
                    f"SamplerLoop.{name} must be an int, got {val!r}",
                    parameter=f"SamplerLoop.{name}",
                    value=val,
                )
        if self.start_sample < 0 or self.end_sample <= self.start_sample:
            raise ParameterValidationError(
                f"SamplerLoop requires 0 <= start_sample < end_sample, got ({self.start_sample}, {self.end_sample})",
                parameter="SamplerLoop",
                value=(self.start_sample, self.end_sample),
            )
        if self.loop_type not in (0, 1, 2):
            raise ParameterValidationError(
                f"SamplerLoop.loop_type must be 0 (forward), 1 (ping-pong), or 2 (reverse), got {self.loop_type!r}",
                parameter="SamplerLoop.loop_type",
                value=self.loop_type,
                valid_range="0, 1, or 2",
            )
        if self.play_count < 0:
            raise ParameterValidationError(
                f"SamplerLoop.play_count must be >= 0, got {self.play_count!r}",
                parameter="SamplerLoop.play_count",
                value=self.play_count,
                valid_range=">= 0",
            )
        if not (0 <= self.midi_unity_note <= 127):
            raise ParameterValidationError(
                f"SamplerLoop.midi_unity_note must be in [0, 127], got {self.midi_unity_note}",
                parameter="SamplerLoop.midi_unity_note",
                value=self.midi_unity_note,
                valid_range="[0, 127]",
            )


@dataclass(frozen=True)
class IxmlMetadata:
    """Broadcast Wave iXML (v2.1) chunk metadata for film, TV, and field recording."""

    project: str = ""
    scene: str = ""
    take: str = ""
    tape: str = ""
    note: str = ""
    circled: bool = False
    wild_track: bool = False
    file_uid: str = ""
    ubits: str = ""
    timecode_rate: str = ""
    timecode_flag: str = ""
    track_names: tuple[str, ...] = ()
    speed_note: str = ""
    extra: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.track_names, tuple):
            object.__setattr__(self, "track_names", tuple(self.track_names))
        if not isinstance(self.extra, tuple):
            object.__setattr__(self, "extra", tuple(self.extra))
        for field_name in (
            "project",
            "scene",
            "take",
            "tape",
            "note",
            "file_uid",
            "ubits",
            "timecode_rate",
            "timecode_flag",
            "speed_note",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, str):
                raise ParameterValidationError(
                    f"IxmlMetadata.{field_name} must be a str, got {type(val).__name__}",
                    parameter=f"IxmlMetadata.{field_name}",
                    value=val,
                )
        for idx, tname in enumerate(self.track_names):
            if not isinstance(tname, str):
                raise ParameterValidationError(
                    f"IxmlMetadata.track_names[{idx}] must be a str, got {type(tname).__name__}",
                    parameter="IxmlMetadata.track_names",
                    value=tname,
                )


def build_ixml_chunk(ixml: IxmlMetadata) -> bytes:
    """Serialize ``IxmlMetadata`` into a valid RIFF ``iXML`` chunk with even-byte padding."""
    root = ET.Element("BWFXML")
    ver = ET.SubElement(root, "IXML_VERSION")
    ver.text = "2.1"

    simple_fields: tuple[tuple[str, str], ...] = (
        ("PROJECT", ixml.project),
        ("SCENE", ixml.scene),
        ("TAKE", ixml.take),
        ("TAPE", ixml.tape),
        ("NOTE", ixml.note),
        ("FILE_UID", ixml.file_uid),
        ("UBITS", ixml.ubits),
    )
    for tag, value in simple_fields:
        if value:
            el = ET.SubElement(root, tag)
            el.text = value

    if ixml.circled:
        el = ET.SubElement(root, "CIRCLED")
        el.text = "TRUE"
    if ixml.wild_track:
        el = ET.SubElement(root, "WILD_TRACK")
        el.text = "TRUE"

    if ixml.timecode_rate or ixml.timecode_flag or ixml.speed_note:
        speed = ET.SubElement(root, "SPEED")
        if ixml.timecode_rate:
            el = ET.SubElement(speed, "TIMECODE_RATE")
            el.text = ixml.timecode_rate
        if ixml.timecode_flag:
            el = ET.SubElement(speed, "TIMECODE_FLAG")
            el.text = ixml.timecode_flag
        if ixml.speed_note:
            el = ET.SubElement(speed, "NOTE")
            el.text = ixml.speed_note

    if ixml.track_names:
        tlist = ET.SubElement(root, "TRACK_LIST")
        tcount = ET.SubElement(tlist, "TRACK_COUNT")
        tcount.text = str(len(ixml.track_names))
        for idx, tname in enumerate(ixml.track_names, start=1):
            trk = ET.SubElement(tlist, "TRACK")
            ch_idx = ET.SubElement(trk, "CHANNEL_INDEX")
            ch_idx.text = str(idx)
            name_el = ET.SubElement(trk, "NAME")
            name_el.text = tname

    if ixml.extra:
        user_el = ET.SubElement(root, "USER")
        for key, value in ixml.extra:
            safe_tag = "".join(
                ch if (ch.isalnum() or ch in ("_", "-")) else "_"
                for ch in str(key).strip().upper()
            )
            if not safe_tag or not (safe_tag[0].isalpha() or safe_tag[0] == "_"):
                safe_tag = f"F_{safe_tag}"
            el = ET.SubElement(user_el, safe_tag)
            el.text = str(value)

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return _wrap_riff_chunk(b"iXML", xml_bytes)


def _pad_ascii(text: str, length: int) -> bytes:
    raw = text.encode("ascii", errors="replace")[:length]
    return raw.ljust(length, b"\x00")


def _encode_bwf_loudness(val: float | None) -> int:
    if val is None:
        return 0x7FFF
    scaled = round(float(val) * 100.0)
    return max(-32768, min(32767, scaled))


def build_bext_chunk(bwf: BwfMetadata) -> bytes:
    """Serialize ``BwfMetadata`` into a valid RIFF ``bext`` chunk (v1 or v2)."""
    has_loudness = any(
        v is not None
        for v in (
            bwf.loudness_value,
            bwf.loudness_range,
            bwf.max_true_peak_level,
            bwf.max_momentary_loudness,
            bwf.max_short_term_loudness,
        )
    )
    version = 2 if has_loudness else 1
    umid = bwf.umid[:64].ljust(64, b"\x00")
    time_lo = bwf.time_reference & 0xFFFFFFFF
    time_hi = (bwf.time_reference >> 32) & 0xFFFFFFFF

    fixed = bytearray()
    fixed.extend(_pad_ascii(bwf.description, 256))
    fixed.extend(_pad_ascii(bwf.originator, 32))
    fixed.extend(_pad_ascii(bwf.originator_reference, 32))
    fixed.extend(_pad_ascii(bwf.origination_date, 10))
    fixed.extend(_pad_ascii(bwf.origination_time, 8))
    fixed.extend(struct.pack("<IIH", time_lo, time_hi, version))
    fixed.extend(umid)
    if version >= 2:
        fixed.extend(
            struct.pack(
                "<hhhhh",
                _encode_bwf_loudness(bwf.loudness_value),
                _encode_bwf_loudness(bwf.loudness_range),
                _encode_bwf_loudness(bwf.max_true_peak_level),
                _encode_bwf_loudness(bwf.max_momentary_loudness),
                _encode_bwf_loudness(bwf.max_short_term_loudness),
            )
        )
        fixed.extend(b"\x00" * 180)
    else:
        fixed.extend(b"\x00" * 190)

    if bwf.coding_history:
        ch = bwf.coding_history.encode("ascii", errors="replace")
        if not ch.endswith(b"\r\n"):
            ch += b"\r\n"
        fixed.extend(ch)

    return _wrap_riff_chunk(b"bext", bytes(fixed))


def build_cue_and_adtl_chunks(markers: Sequence[CueMarker]) -> bytes:
    """Serialize ``CueMarker`` items into ``cue `` and optional ``LIST adtl`` (``labl``/``note``) chunks."""
    if not markers:
        return b""
    cue_body = bytearray(struct.pack("<I", len(markers)))
    adtl_subchunks = bytearray()
    for idx, marker in enumerate(markers, start=1):
        cid = marker.cue_id if marker.cue_id is not None else idx
        pos = int(marker.position_samples)
        cue_body.extend(
            struct.pack(
                "<II4sIII",
                cid,
                pos,
                b"data",
                0,
                0,
                pos,
            )
        )
        if marker.label:
            label_bytes = marker.label.encode("utf-8", errors="replace") + b"\x00"
            labl_payload = struct.pack("<I", cid) + label_bytes
            adtl_subchunks.extend(_wrap_riff_chunk(b"labl", labl_payload))
        if marker.note:
            note_bytes = marker.note.encode("utf-8", errors="replace") + b"\x00"
            note_payload = struct.pack("<I", cid) + note_bytes
            adtl_subchunks.extend(_wrap_riff_chunk(b"note", note_payload))

    out = bytearray(_wrap_riff_chunk(b"cue ", bytes(cue_body)))
    if adtl_subchunks:
        adtl_payload = b"adtl" + bytes(adtl_subchunks)
        out.extend(_wrap_riff_chunk(b"LIST", adtl_payload))
    return bytes(out)


def build_smpl_unity_chunk(
    midi_unity_note: int,
    *,
    sample_rate: int = 48000,
    midi_pitch_fraction: int = 0,
) -> bytes:
    """Serialize a loop-free RIFF ``smpl`` chunk carrying ``midi_unity_note``."""
    if isinstance(midi_unity_note, bool) or not isinstance(midi_unity_note, int):
        raise ParameterValidationError(
            f"midi_unity_note must be an int, got {midi_unity_note!r}",
            parameter="midi_unity_note",
            value=midi_unity_note,
        )
    if not (0 <= midi_unity_note <= 127):
        raise ParameterValidationError(
            f"midi_unity_note must be in [0, 127], got {midi_unity_note}",
            parameter="midi_unity_note",
            value=midi_unity_note,
            valid_range="[0, 127]",
        )
    sample_period_ns = round(1_000_000_000 / max(1, int(sample_rate)))
    header = struct.pack(
        "<9I",
        0,  # manufacturer
        0,  # product
        sample_period_ns,
        int(midi_unity_note),
        int(midi_pitch_fraction),
        0,  # smpte_format
        0,  # smpte_offset
        0,  # num_sample_loops
        0,  # sampler_data
    )
    return _wrap_riff_chunk(b"smpl", header)


def build_acid_chunk(acid: AcidMetadata) -> bytes:
    """Serialize ``AcidMetadata`` into a 24-byte RIFF ``acid`` chunk."""
    payload = struct.pack(
        "<IHHfIHHf",
        int(acid.flags) & 0xFFFFFFFF,
        int(acid.root_note) & 0xFFFF,
        0x8000,
        0.0,
        int(acid.num_beats) & 0xFFFFFFFF,
        int(acid.meter_denominator) & 0xFFFF,
        int(acid.meter_numerator) & 0xFFFF,
        float(acid.tempo),
    )
    return _wrap_riff_chunk(b"acid", payload)


def build_smpl_chunk(loop: SamplerLoop, *, sample_rate: int = 48000) -> bytes:
    """Serialize ``SamplerLoop`` into a valid RIFF ``smpl`` chunk."""
    sample_period_ns = round(1_000_000_000 / max(1, int(sample_rate)))
    header = struct.pack(
        "<9I",
        0,  # manufacturer
        0,  # product
        sample_period_ns,
        int(loop.midi_unity_note),
        int(loop.midi_pitch_fraction),
        0,  # smpte_format
        0,  # smpte_offset
        1,  # num_sample_loops
        0,  # sampler_data
    )
    loop_entry = struct.pack(
        "<6I",
        0,  # cue_point_id
        int(loop.loop_type),
        int(loop.start_sample),
        int(loop.end_sample),
        0,  # fraction
        int(loop.play_count),
    )
    return _wrap_riff_chunk(b"smpl", header + loop_entry)


def _wrap_riff_chunk(chunk_id: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if (len(payload) % 2) else b""
    return chunk_id + struct.pack("<I", len(payload)) + payload + pad


_RF64_SIZE_SENTINEL = 0xFFFFFFFF


def _read_rf64_ds64(fh: Any) -> tuple[int, int, int, int] | None:
    """Read (ds64_payload_offset, riff_size, data_size, sample_count) from an open RF64 file."""
    fh.seek(12)
    hdr = fh.read(8)
    if len(hdr) < 8 or hdr[:4] != b"ds64":
        return None
    ds64_size = struct.unpack_from("<I", hdr, 4)[0]
    if ds64_size < 28:
        return None
    payload_offset = 20
    body = fh.read(24)
    if len(body) < 24:
        return None
    riff_size, data_size, sample_count = struct.unpack_from("<QQQ", body, 0)
    return payload_offset, riff_size, data_size, sample_count


def append_wav_riff_chunks(
    wav_path: Path,
    *,
    bwf: BwfMetadata | None = None,
    cue_markers: Sequence[CueMarker] = (),
    sampler_loop: SamplerLoop | None = None,
    sampler_unity_note: int | None = None,
    acid: AcidMetadata | None = None,
    ixml: IxmlMetadata | None = None,
    adm: AdmMetadata | None = None,
    sample_rate: int = 48000,
) -> tuple[str, ...]:
    """Append requested chunks in-place to an existing WAV (RIFF) or RF64 file.

    Updates the 32-bit RIFF header size for standard WAV files, or the 64-bit
    ``ds64`` ``riffSize`` field in-place for RF64 files without reading audio
    frames into memory.

    Returns the tuple of logical metadata keys written
    (``'bwf'``, ``'cue_markers'``, ``'sampler_loop'``, ``'sampler_unity_note'``,
    ``'acid'``, ``'ixml'``, ``'adm'``).
    """
    chunks = bytearray()
    written: list[str] = []
    if bwf is not None:
        chunks.extend(build_bext_chunk(bwf))
        written.append("bwf")
    if cue_markers:
        chunks.extend(build_cue_and_adtl_chunks(cue_markers))
        written.append("cue_markers")
    if sampler_loop is not None:
        chunks.extend(build_smpl_chunk(sampler_loop, sample_rate=sample_rate))
        written.append("sampler_loop")
    elif sampler_unity_note is not None:
        chunks.extend(
            build_smpl_unity_chunk(sampler_unity_note, sample_rate=sample_rate)
        )
        written.append("sampler_unity_note")
    if acid is not None:
        chunks.extend(build_acid_chunk(acid))
        written.append("acid")
    if ixml is not None:
        chunks.extend(build_ixml_chunk(ixml))
        written.append("ixml")
    if adm is not None:
        chunks.extend(build_chna_chunk(adm))
        chunks.extend(build_axml_chunk(adm))
        written.append("adm")

    if not chunks:
        return ()

    if not wav_path.is_file():
        raise AssetNotFoundError(
            f"WAV file not found: {wav_path}",
            path=str(wav_path),
            hint="Ensure the WAV/RF64 file exists before writing RIFF metadata chunks.",
        )

    with wav_path.open("r+b") as fh:
        header = fh.read(12)
        if len(header) < 12 or header[8:12] != b"WAVE":
            return ()
        magic = header[:4]
        if magic not in (b"RIFF", b"RF64"):
            return ()

        ds64_info = _read_rf64_ds64(fh) if magic == b"RF64" else None
        if magic == b"RF64" and ds64_info is None:
            return ()

        fh.seek(0, 2)
        end_pos = fh.tell()
        if end_pos % 2 == 1:
            fh.write(b"\x00")
            end_pos += 1
        fh.write(chunks)
        new_size = end_pos + len(chunks)
        new_riff_size = new_size - 8

        if magic == b"RIFF":
            if new_riff_size > _RF64_SIZE_SENTINEL:
                raise ParameterValidationError(
                    "Standard RIFF WAV cannot exceed 4 GiB after appending metadata chunks; "
                    "export as RF64 instead.",
                    parameter="wav_path",
                    value=str(wav_path),
                )
            fh.seek(4)
            fh.write(struct.pack("<I", new_riff_size))
        else:
            assert ds64_info is not None
            payload_offset = ds64_info[0]
            fh.seek(4)
            fh.write(struct.pack("<I", _RF64_SIZE_SENTINEL))
            fh.seek(payload_offset)
            fh.write(struct.pack("<Q", new_riff_size))

    return tuple(written)


def read_wav_riff_chunks(wav_path: str | Path) -> dict[str, Any]:
    """Parse ``bext``, ``cue ``, ``LIST adtl`` (``labl``/``note``), ``smpl``, ``acid``, ``iXML``, and ``ds64`` chunks from a WAV or RF64 file."""
    p = Path(wav_path)
    if not p.is_file():
        raise AssetNotFoundError(
            f"WAV file not found: {p}",
            path=str(p),
            hint="Provide a path to an existing WAV or RF64 file.",
        )
    out: dict[str, Any] = {}
    cue_positions: dict[int, int] = {}
    cue_labels: dict[int, str] = {}
    cue_notes: dict[int, str] = {}

    with p.open("rb") as fh:
        fh.seek(0, 2)
        file_len = fh.tell()
        fh.seek(0)
        header = fh.read(12)
        if len(header) < 12 or header[8:12] != b"WAVE":
            return {}
        magic = header[:4]
        if magic not in (b"RIFF", b"RF64"):
            return {}

        ds64_data_size: int | None = None
        ds64_table: dict[bytes, int] = {}
        pos = 12
        while pos + 8 <= file_len:
            fh.seek(pos)
            ch_hdr = fh.read(8)
            if len(ch_hdr) < 8:
                break
            cid = ch_hdr[:4]
            csize = struct.unpack_from("<I", ch_hdr, 4)[0]
            effective_size = csize
            if csize == _RF64_SIZE_SENTINEL:
                if cid == b"data" and ds64_data_size is not None:
                    effective_size = ds64_data_size
                elif cid in ds64_table:
                    effective_size = ds64_table[cid]
            data_start = pos + 8
            next_pos = data_start + effective_size + (effective_size % 2)
            if next_pos <= pos:
                break

            if cid == b"ds64" and effective_size >= 28:
                payload = fh.read(min(effective_size, 65536))
                riff_sz, data_sz, sample_cnt, tbl_len = struct.unpack_from(
                    "<QQQI", payload, 0
                )
                ds64_data_size = data_sz
                out["ds64"] = {
                    "riff_size": riff_sz,
                    "data_size": data_sz,
                    "sample_count": sample_cnt,
                    "table_length": tbl_len,
                }
                tpos = 28
                for _ in range(tbl_len):
                    if tpos + 12 > len(payload):
                        break
                    tid = payload[tpos : tpos + 4]
                    tsz = struct.unpack_from("<Q", payload, tpos + 4)[0]
                    ds64_table[tid] = tsz
                    tpos += 12
                pos = next_pos
                continue

            if cid not in (
                b"bext",
                b"cue ",
                b"LIST",
                b"smpl",
                b"acid",
                b"iXML",
                b"axml",
                b"chna",
            ):
                pos = next_pos
                continue

            if cid == b"iXML" and effective_size > _MAX_IXML_BYTES:
                raise ParameterValidationError(
                    f"WAV iXML chunk exceeds maximum size ({_MAX_IXML_BYTES} bytes).",
                    parameter="iXML",
                    value=effective_size,
                )
            if cid == b"axml" and effective_size > _MAX_AXML_BYTES:
                raise ParameterValidationError(
                    f"WAV ADM axml chunk exceeds maximum size ({_MAX_AXML_BYTES} bytes).",
                    parameter="axml",
                    value=effective_size,
                )

            payload = fh.read(effective_size)
            pos = next_pos

            if cid == b"bext" and len(payload) >= 348:
                desc = (
                    payload[0:256]
                    .split(b"\x00", 1)[0]
                    .decode("ascii", errors="replace")
                )
                orig = (
                    payload[256:288]
                    .split(b"\x00", 1)[0]
                    .decode("ascii", errors="replace")
                )
                orig_ref = (
                    payload[288:320]
                    .split(b"\x00", 1)[0]
                    .decode("ascii", errors="replace")
                )
                orig_date = (
                    payload[320:330]
                    .split(b"\x00", 1)[0]
                    .decode("ascii", errors="replace")
                )
                orig_time = (
                    payload[330:338]
                    .split(b"\x00", 1)[0]
                    .decode("ascii", errors="replace")
                )
                t_lo, t_hi, ver = struct.unpack_from("<IIH", payload, 338)
                out["bext"] = {
                    "description": desc,
                    "originator": orig,
                    "originator_reference": orig_ref,
                    "origination_date": orig_date,
                    "origination_time": orig_time,
                    "time_reference": (t_hi << 32) | t_lo,
                    "version": ver,
                }
            elif cid == b"cue " and len(payload) >= 4:
                count = struct.unpack_from("<I", payload, 0)[0]
                cpos = 4
                for _ in range(count):
                    if cpos + 24 > len(payload):
                        break
                    cue_id, sample_pos = struct.unpack_from("<II", payload, cpos)
                    cue_positions[cue_id] = sample_pos
                    cpos += 24
            elif cid == b"LIST" and len(payload) >= 4 and payload[:4] == b"adtl":
                apos = 4
                while apos + 8 <= len(payload):
                    sub_id = payload[apos : apos + 4]
                    sub_sz = struct.unpack_from("<I", payload, apos + 4)[0]
                    apos += 8
                    sub_data = payload[apos : apos + sub_sz]
                    apos += sub_sz + (sub_sz % 2)
                    if sub_id == b"labl" and len(sub_data) >= 4:
                        cue_id = struct.unpack_from("<I", sub_data, 0)[0]
                        lbl = (
                            sub_data[4:]
                            .split(b"\x00", 1)[0]
                            .decode("utf-8", errors="replace")
                        )
                        cue_labels[cue_id] = lbl
                    elif sub_id == b"note" and len(sub_data) >= 4:
                        cue_id = struct.unpack_from("<I", sub_data, 0)[0]
                        note_txt = (
                            sub_data[4:]
                            .split(b"\x00", 1)[0]
                            .decode("utf-8", errors="replace")
                        )
                        cue_notes[cue_id] = note_txt
            elif cid == b"acid" and len(payload) >= 24:
                (
                    a_flags,
                    a_root,
                    _unk1,
                    _unk2,
                    a_beats,
                    a_den,
                    a_num,
                    a_tempo,
                ) = struct.unpack_from("<IHHfIHHf", payload, 0)
                out["acid"] = {
                    "flags": int(a_flags),
                    "root_note": int(a_root),
                    "num_beats": int(a_beats),
                    "meter_denominator": int(a_den),
                    "meter_numerator": int(a_num),
                    "tempo": float(a_tempo),
                    "one_shot": bool(a_flags & 0x01),
                    "root_note_set": bool(a_flags & 0x02),
                    "stretch": bool(a_flags & 0x04),
                }
            elif cid == b"smpl" and len(payload) >= 36:
                fields = struct.unpack_from("<9I", payload, 0)
                num_loops = fields[7]
                loops: list[dict[str, int]] = []
                lpos = 36
                for _ in range(num_loops):
                    if lpos + 24 > len(payload):
                        break
                    l_id, l_type, l_start, l_end, _frac, l_count = struct.unpack_from(
                        "<6I", payload, lpos
                    )
                    loops.append(
                        {
                            "id": l_id,
                            "type": l_type,
                            "start_sample": l_start,
                            "end_sample": l_end,
                            "play_count": l_count,
                        }
                    )
                    lpos += 24
                out["smpl"] = {
                    "sample_period_ns": fields[2],
                    "midi_unity_note": fields[3],
                    "loops": loops,
                }
            elif cid == b"iXML" and payload:
                xml_raw = payload.rstrip(b"\x00")
                if xml_raw:
                    root = parse_xml_bytes_safe(
                        xml_raw,
                        context="WAV iXML chunk",
                        max_xml_bytes=_MAX_IXML_BYTES,
                        error_cls=ParameterValidationError,
                        wrap_parse_error=True,
                    )

                    def _txt(parent: ET.Element | None, tag: str) -> str:
                        if parent is None:
                            return ""
                        node = parent.find(tag)
                        return (node.text or "").strip() if node is not None else ""

                    speed_el = root.find("SPEED")
                    tlist_el = root.find("TRACK_LIST")
                    track_names: list[str] = []
                    if tlist_el is not None:
                        for trk in tlist_el.findall("TRACK"):
                            tname = _txt(trk, "NAME")
                            if tname:
                                track_names.append(tname)
                    user_el = root.find("USER")
                    extra_map: dict[str, str] = {}
                    if user_el is not None:
                        for child in list(user_el):
                            extra_map[child.tag] = (child.text or "").strip()

                    out["ixml"] = {
                        "version": _txt(root, "IXML_VERSION"),
                        "project": _txt(root, "PROJECT"),
                        "scene": _txt(root, "SCENE"),
                        "take": _txt(root, "TAKE"),
                        "tape": _txt(root, "TAPE"),
                        "note": _txt(root, "NOTE"),
                        "circled": _txt(root, "CIRCLED").upper() == "TRUE",
                        "wild_track": _txt(root, "WILD_TRACK").upper() == "TRUE",
                        "file_uid": _txt(root, "FILE_UID"),
                        "ubits": _txt(root, "UBITS"),
                        "timecode_rate": _txt(speed_el, "TIMECODE_RATE"),
                        "timecode_flag": _txt(speed_el, "TIMECODE_FLAG"),
                        "speed_note": _txt(speed_el, "NOTE"),
                        "track_names": track_names,
                        "extra": extra_map,
                    }
            elif cid == b"chna" and len(payload) >= 4:
                num_tracks, num_uids = struct.unpack_from("<HH", payload, 0)
                entries: list[dict[str, Any]] = []
                cpos = 4
                for _ in range(num_uids):
                    if cpos + 40 > len(payload):
                        break
                    trk_idx, uid_b, tfmt_b, pfmt_b, _pad = struct.unpack_from(
                        "<H12s14s11sB", payload, cpos
                    )
                    entries.append(
                        {
                            "track_index": int(trk_idx),
                            "uid": uid_b.split(b"\x00", 1)[0].decode(
                                "ascii", errors="replace"
                            ),
                            "track_format_id": tfmt_b.split(b"\x00", 1)[0].decode(
                                "ascii", errors="replace"
                            ),
                            "pack_format_id": pfmt_b.split(b"\x00", 1)[0].decode(
                                "ascii", errors="replace"
                            ),
                        }
                    )
                    cpos += 40
                out["chna"] = {
                    "num_tracks": int(num_tracks),
                    "num_uids": int(num_uids),
                    "tracks": entries,
                }
            elif cid == b"axml" and payload:
                xml_raw = payload.rstrip(b"\x00")
                if xml_raw:
                    root = parse_xml_bytes_safe(
                        xml_raw,
                        context="WAV ADM axml chunk",
                        max_xml_bytes=_MAX_AXML_BYTES,
                        error_cls=ParameterValidationError,
                        wrap_parse_error=True,
                    )

                    # Strip XML namespace prefixes for clean querying
                    def _local(tag: str) -> str:
                        return tag.split("}", 1)[-1] if "}" in tag else tag

                    prog_name = ""
                    objects: list[dict[str, Any]] = []
                    channels: list[dict[str, Any]] = []
                    for el in root.iter():
                        lt = _local(el.tag)
                        if lt == "audioProgramme" and not prog_name:
                            prog_name = el.attrib.get("audioProgrammeName", "")
                        elif lt == "audioObject":
                            objects.append(
                                {
                                    "id": el.attrib.get("audioObjectID", ""),
                                    "name": el.attrib.get("audioObjectName", ""),
                                    "start": el.attrib.get("start", ""),
                                    "duration": el.attrib.get("duration", ""),
                                }
                            )
                        elif lt == "audioChannelFormat":
                            blocks: list[dict[str, Any]] = []
                            for child in list(el):
                                if _local(child.tag) == "audioBlockFormat":
                                    coords: dict[str, float] = {}
                                    for bch in list(child):
                                        if _local(bch.tag) == "position" and bch.text:
                                            cname = bch.attrib.get("coordinate", "")
                                            try:
                                                coords[cname] = float(bch.text.strip())
                                            except ValueError:
                                                pass
                                    blocks.append(
                                        {
                                            "id": child.attrib.get(
                                                "audioBlockFormatID", ""
                                            ),
                                            "rtime": child.attrib.get("rtime", ""),
                                            "duration": child.attrib.get(
                                                "duration", ""
                                            ),
                                            "position": coords,
                                        }
                                    )
                            channels.append(
                                {
                                    "id": el.attrib.get("audioChannelFormatID", ""),
                                    "name": el.attrib.get("audioChannelFormatName", ""),
                                    "type_definition": el.attrib.get(
                                        "typeDefinition", ""
                                    ),
                                    "blocks": blocks,
                                }
                            )
                    out["axml"] = {
                        "programme_name": prog_name,
                        "objects": objects,
                        "channels": channels,
                        "xml": xml_raw.decode("utf-8", errors="replace"),
                    }

    if cue_positions:
        out["cue_markers"] = [
            {
                "cue_id": cid,
                "position_samples": pos_val,
                "label": cue_labels.get(cid, ""),
                "note": cue_notes.get(cid, ""),
            }
            for cid, pos_val in sorted(cue_positions.items())
        ]
    return out


def read_adm_chunks(wav_path: str | Path) -> dict[str, Any]:
    """Read ADM BWF chunks (``axml``, ``chna``, and optional RF64 ``ds64``) from a WAV/RF64 file."""
    chunks = read_wav_riff_chunks(wav_path)
    result: dict[str, Any] = {}
    for key in ("axml", "chna", "ds64", "bext"):
        if key in chunks:
            result[key] = chunks[key]
    return result
