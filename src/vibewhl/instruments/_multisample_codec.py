"""Low-level Bitwig ``.multisample`` and DecentSampler ``.dspreset`` codec.

Pure XML/ZIP serialization and deserialization helpers with archive/XXE
security guards, kept free of ``sampler.py`` imports so ``sampler.py`` and
``multisample_io.py`` form an acyclic dependency graph.
"""

from __future__ import annotations

import io
import math
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from vibewhl.core._archive_security import (
    parse_xml_bytes_safe,
    read_zip_member_bounded,
    validate_zip_member_path,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import AssetNotFoundError, ParameterValidationError
from vibewhl.core.interchange import InterchangeReport

_MAX_XML_BYTES = 8 * 1024 * 1024
_MAX_SAMPLE_BYTES = 128 * 1024 * 1024
_MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
_MAX_ARCHIVE_FILES = 1024


@dataclass(frozen=True)
class MultisampleZoneData:
    """Intermediate zone payload exchanged between codec and ``MultiZoneSampler``."""

    buffer: AudioBuffer
    lokey: int = 0
    hikey: int = 127
    root_note: int = 60
    lovel: int = 0
    hivel: int = 127
    rr_group: int | None = None
    gain_db: float = 0.0
    tune_cents: float = 0.0
    loop: bool = False
    loop_start: int | None = None
    loop_end: int | None = None


_DETERMINISTIC_ZIP_DT = (2020, 1, 1, 0, 0, 0)


def _decode_audio_bytes_with_sr(
    data: bytes, *, label: str = "audio"
) -> tuple[AudioBuffer, int]:
    try:
        frames, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, ValueError, OSError) as exc:
        raise ParameterValidationError(
            f"Failed to decode audio sample {label!r}: {exc}",
            parameter="path",
            value=label,
        ) from exc
    orig_sr = int(sr)
    if frames.shape[1] == 1:
        frames = np.repeat(frames, 2, axis=1)
    elif frames.shape[1] > 2:
        frames = frames[:, :2]
    if orig_sr != SAMPLE_RATE:
        frames = soxr.resample(frames, orig_sr, SAMPLE_RATE, quality="VHQ").astype(
            np.float32
        )
    return AudioBuffer.from_frames_channels(frames, sample_rate=SAMPLE_RATE), orig_sr


def _decode_audio_bytes(data: bytes) -> AudioBuffer:
    buf, _ = _decode_audio_bytes_with_sr(data)
    return buf


def _rescale_loop_point(point: int | None, orig_sr: int, max_idx: int) -> int | None:
    if point is None:
        return None
    if orig_sr > 0 and orig_sr != SAMPLE_RATE:
        scaled = round(float(point) * (float(SAMPLE_RATE) / float(orig_sr)))
    else:
        scaled = int(point)
    return max(0, min(max_idx, scaled))


def _encode_wav_bytes(buf: AudioBuffer) -> bytes:
    bio = io.BytesIO()
    sf.write(bio, buf.to_frames_channels(), SAMPLE_RATE, format="WAV", subtype="PCM_24")
    return bio.getvalue()


def _parse_int_attr(elem: ET.Element | None, attr: str, default: int) -> int:
    if elem is None:
        return default
    raw = elem.attrib.get(attr)
    if raw is None or raw == "":
        return default
    try:
        return round(float(raw))
    except ValueError:
        return default


def _parse_float_attr(elem: ET.Element | None, attr: str, default: float) -> float:
    if elem is None:
        return default
    raw = elem.attrib.get(attr)
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) else default
    except ValueError:
        return default


def _parse_ds_volume_db(raw: str | None) -> float:
    if not raw:
        return 0.0
    s = raw.strip().lower()
    if s.endswith("db"):
        try:
            v = float(s[:-2].strip())
            return v if math.isfinite(v) else 0.0
        except ValueError:
            return 0.0
    try:
        lin = float(s)
        if lin > 0.0 and math.isfinite(lin):
            return float(20.0 * math.log10(lin))
    except ValueError:
        pass
    return 0.0


def _resolve_relative_sample_path(
    raw_path: str,
    *,
    root_dir: Path,
    allow_external_paths: bool,
) -> Path:
    if not raw_path or "\x00" in raw_path:
        raise ParameterValidationError(
            f"Invalid sample path in dspreset: {raw_path!r}",
            parameter="path",
            value=raw_path,
        )
    norm = raw_path.replace("\\", "/")
    candidate = Path(norm)
    if not candidate.is_absolute():
        candidate = root_dir / candidate
    if candidate.is_symlink():
        raise ParameterValidationError(
            f"Symlink sample path rejected in dspreset: {raw_path!r}",
            parameter="path",
            value=raw_path,
        )
    resolved = candidate.resolve()
    if not allow_external_paths and not resolved.is_relative_to(root_dir.resolve()):
        raise ParameterValidationError(
            f"Sample path escapes dspreset directory: {raw_path!r}",
            parameter="path",
            value=raw_path,
        )
    return resolved


def write_multisample_zones(
    zones: Sequence[Any],
    path: str | Path,
    *,
    name: str = "",
    category: str = "Synth",
    creator: str = "vibewhl",
) -> InterchangeReport:
    """Serialize sampler zones to a Bitwig ``.multisample`` ZIP archive."""
    out_path = Path(path)
    report = InterchangeReport(format="multisample", direction="export")

    root = ET.Element("multisample", {"name": name or out_path.stem})
    ET.SubElement(root, "generator").text = "vibewhl"
    ET.SubElement(root, "category").text = category
    ET.SubElement(root, "creator").text = creator
    ET.SubElement(root, "description").text = "Exported by vibewhl"
    layer_el = ET.SubElement(root, "layer", {"name": "Layer 1"})

    wav_entries: list[tuple[str, bytes]] = []
    for idx, zone in enumerate(zones):
        rel_wav = f"samples/zone_{idx:03d}_n{zone.root_note:03d}.wav"
        wav_entries.append((rel_wav, _encode_wav_bytes(zone.buffer)))

        sample_attrs = {
            "file": rel_wav,
            "gain": f"{float(zone.gain_db):.3f}",
            "sample-start": "0",
            "sample-stop": str(max(0, zone.buffer.num_samples - 1)),
            "zone-logic": "round-robin" if zone.rr_group is not None else "always-play",
        }
        s_el = ET.SubElement(layer_el, "sample", sample_attrs)
        ET.SubElement(
            s_el,
            "key",
            {
                "root": str(zone.root_note),
                "low": str(zone.lokey),
                "high": str(zone.hikey),
                "tune": f"{float(zone.tune_cents) / 100.0:.4f}",
            },
        )
        ET.SubElement(
            s_el,
            "velocity",
            {
                "low": str(zone.lovel),
                "high": str(zone.hivel),
            },
        )
        loop_attrs = {
            "mode": "loop" if zone.loop else "off",
            "start": str(zone.loop_start if zone.loop_start is not None else 0),
            "stop": str(
                zone.loop_end
                if zone.loop_end is not None
                else max(0, zone.buffer.num_samples - 1)
            ),
        }
        ET.SubElement(s_el, "loop", loop_attrs)
        if zone.rr_group is not None:
            report.add_approximated(
                "zone",
                f"zone:{idx}",
                f"Bitwig .multisample has no explicit round-robin group index (rr_group={zone.rr_group}); exported as zone-logic='round-robin'.",
            )
        report.add_converted(f"zone:{idx}:root={zone.root_note}")

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        xml_info = zipfile.ZipInfo("multisample.xml", date_time=_DETERMINISTIC_ZIP_DT)
        xml_info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(xml_info, xml_bytes)
        for rel_wav, wav_bytes in sorted(wav_entries, key=lambda item: item[0]):
            wav_info = zipfile.ZipInfo(rel_wav, date_time=_DETERMINISTIC_ZIP_DT)
            wav_info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(wav_info, wav_bytes)
    return report


def read_multisample_zones(
    path: str | Path,
    *,
    max_archive_bytes: int = _MAX_ARCHIVE_BYTES,
) -> tuple[list[MultisampleZoneData], InterchangeReport]:
    """Read a Bitwig ``.multisample`` archive into zone records and a report."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"Multisample archive not found: {p}", path=str(p))

    report = InterchangeReport(format="multisample", direction="import")
    try:
        zf_ctx = zipfile.ZipFile(p, "r")
    except zipfile.BadZipFile as exc:
        raise ParameterValidationError(
            f"Invalid .multisample ZIP archive: {p}", parameter="path", value=str(p)
        ) from exc

    with zf_ctx as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_ARCHIVE_FILES:
            raise ParameterValidationError(
                f"Multisample archive contains too many entries ({len(infos)} > {_MAX_ARCHIVE_FILES}).",
                parameter="path",
                value=str(p),
            )
        by_name: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            if info.is_dir():
                continue
            canon = validate_zip_member_path(
                info.filename,
                error_cls=ParameterValidationError,
                archive_label="multisample",
            )
            by_name[canon] = info

        if "multisample.xml" not in by_name:
            raise ParameterValidationError(
                f"Multisample archive missing multisample.xml: {p}",
                parameter="path",
                value=str(p),
            )

        budget = int(max_archive_bytes)
        xml_bytes = read_zip_member_bounded(
            zf,
            by_name["multisample.xml"],
            max_bytes=_MAX_XML_BYTES,
            total_budget_remaining=budget,
            total_limit=max_archive_bytes,
            error_cls=ParameterValidationError,
            archive_label="multisample",
        )
        budget -= len(xml_bytes)
        root = parse_xml_bytes_safe(
            xml_bytes,
            context="multisample.xml",
            max_xml_bytes=_MAX_XML_BYTES,
            error_cls=ParameterValidationError,
            reject_all_doctype=True,
            wrap_parse_error=True,
        )

        zones: list[MultisampleZoneData] = []
        sample_elems = list(root.findall(".//sample"))
        for idx, s_el in enumerate(sample_elems):
            raw_file = s_el.attrib.get("file", "")
            if not raw_file:
                report.add_dropped(
                    "sample", f"sample[{idx}]", "Missing 'file' attribute."
                )
                continue
            canon_file = validate_zip_member_path(
                raw_file,
                error_cls=ParameterValidationError,
                archive_label="multisample",
            )
            sample_info = by_name.get(canon_file)
            if sample_info is None:
                report.add_dropped(
                    "sample",
                    canon_file,
                    f"Referenced sample not found in archive: {canon_file}",
                )
                continue
            audio_bytes = read_zip_member_bounded(
                zf,
                sample_info,
                max_bytes=_MAX_SAMPLE_BYTES,
                total_budget_remaining=budget,
                total_limit=max_archive_bytes,
                error_cls=ParameterValidationError,
                archive_label="multisample",
            )
            budget -= len(audio_bytes)
            buf, orig_sr = _decode_audio_bytes_with_sr(audio_bytes, label=canon_file)

            key_el = s_el.find("key")
            vel_el = s_el.find("velocity")
            loop_el = s_el.find("loop")

            root_note = _parse_int_attr(key_el, "root", 60)
            lokey = _parse_int_attr(key_el, "low", 0)
            hikey = _parse_int_attr(key_el, "high", 127)
            tune_semitones = _parse_float_attr(key_el, "tune", 0.0)
            lovel = _parse_int_attr(vel_el, "low", 0)
            hivel = _parse_int_attr(vel_el, "high", 127)
            gain_db = _parse_float_attr(s_el, "gain", 0.0)
            loop_mode = (
                (loop_el.attrib.get("mode", "off") if loop_el is not None else "off")
                .strip()
                .lower()
            )
            loop_enabled = loop_mode in ("loop", "ping-pong", "sustain", "true", "1")
            max_idx = max(0, buf.num_samples - 1)
            raw_loop_start = (
                _parse_int_attr(loop_el, "start", 0) if loop_enabled else None
            )
            raw_loop_end = (
                _parse_int_attr(loop_el, "stop", max_idx)
                if loop_enabled and loop_el is not None and "stop" in loop_el.attrib
                else (max_idx if loop_enabled else None)
            )
            loop_start = _rescale_loop_point(raw_loop_start, orig_sr, max_idx)
            loop_end = (
                _rescale_loop_point(raw_loop_end, orig_sr, max_idx)
                if (loop_enabled and loop_el is not None and "stop" in loop_el.attrib)
                else raw_loop_end
            )
            if loop_mode == "ping-pong":
                report.add_approximated(
                    "loop",
                    f"zone:{idx}:{canon_file}",
                    "Bitwig ping-pong loop mode approximated as forward loop.",
                )
            zones.append(
                MultisampleZoneData(
                    buffer=buf,
                    lokey=lokey,
                    hikey=hikey,
                    root_note=root_note,
                    lovel=lovel,
                    hivel=hivel,
                    gain_db=gain_db,
                    tune_cents=tune_semitones * 100.0,
                    loop=loop_enabled,
                    loop_start=loop_start,
                    loop_end=loop_end,
                )
            )
            report.add_converted(f"zone:{idx}:{canon_file}")

    return zones, report


def write_dspreset_zones(
    zones: Sequence[Any],
    path: str | Path,
    *,
    samples_dir: str = "Samples",
    name: str = "",
) -> InterchangeReport:
    """Serialize sampler zones to a DecentSampler ``.dspreset`` XML file + WAVs."""
    out_path = Path(path)
    out_dir = out_path.parent
    canon_subdir = validate_zip_member_path(
        samples_dir,
        error_cls=ParameterValidationError,
        archive_label="dspreset samples_dir",
    )
    wav_dir = out_dir / canon_subdir
    if wav_dir.is_symlink():
        raise ParameterValidationError(
            f"samples_dir must not be a symlink: {samples_dir!r}",
            parameter="samples_dir",
            value=samples_dir,
        )

    report = InterchangeReport(format="dspreset", direction="export")
    root = ET.Element("DecentSampler", {"minVersion": "1.0.0"})
    groups_el = ET.SubElement(root, "groups")
    group_attrs: dict[str, str] = {"name": name or out_path.stem}
    has_rr = any(z.rr_group is not None for z in zones)
    if has_rr:
        group_attrs["seqMode"] = "round_robin"
    group_el = ET.SubElement(groups_el, "group", group_attrs)

    wav_dir.mkdir(parents=True, exist_ok=True)
    for idx, zone in enumerate(zones):
        wav_name = f"zone_{idx:03d}_n{zone.root_note:03d}.wav"
        wav_file = wav_dir / wav_name
        zone.buffer.save_wav(wav_file)
        rel_ref = f"{canon_subdir}/{wav_name}"
        attrs: dict[str, str] = {
            "path": rel_ref,
            "rootNote": str(zone.root_note),
            "loNote": str(zone.lokey),
            "hiNote": str(zone.hikey),
            "loVel": str(zone.lovel),
            "hiVel": str(zone.hivel),
            "volume": f"{float(zone.gain_db):.3f}dB",
            "tuning": f"{float(zone.tune_cents) / 100.0:.4f}",
        }
        if zone.loop:
            attrs["loopEnabled"] = "true"
            if zone.loop_start is not None:
                attrs["loopStart"] = str(zone.loop_start)
            if zone.loop_end is not None:
                attrs["loopEnd"] = str(zone.loop_end)
        if zone.rr_group is not None:
            attrs["seqPosition"] = str(zone.rr_group)
        ET.SubElement(group_el, "sample", attrs)
        report.add_converted(f"zone:{idx}:{rel_ref}")

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(xml_bytes)
    return report


def read_dspreset_zones(
    path: str | Path,
    *,
    allow_external_paths: bool = False,
) -> tuple[list[MultisampleZoneData], InterchangeReport]:
    """Read a DecentSampler ``.dspreset`` XML preset into zone records and a report."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"DecentSampler preset not found: {p}", path=str(p))
    if p.stat().st_size > _MAX_XML_BYTES:
        raise ParameterValidationError(
            f"DecentSampler preset exceeds {_MAX_XML_BYTES} bytes: {p}",
            parameter="path",
            value=str(p),
        )
    xml_bytes = p.read_bytes()
    root = parse_xml_bytes_safe(
        xml_bytes,
        context=p.name,
        max_xml_bytes=_MAX_XML_BYTES,
        error_cls=ParameterValidationError,
        reject_all_doctype=True,
        wrap_parse_error=True,
    )

    report = InterchangeReport(format="dspreset", direction="import")
    for unsupported_tag in ("effects", "modulators", "midi", "ui"):
        if root.find(f".//{unsupported_tag}") is not None:
            report.add_dropped(
                unsupported_tag,
                f"dspreset:{unsupported_tag}",
                f"DecentSampler <{unsupported_tag}> block is not supported by MultiZoneSampler.",
            )
    zones: list[MultisampleZoneData] = []
    sample_elems = list(root.findall(".//sample"))
    if len(sample_elems) > _MAX_ARCHIVE_FILES:
        raise ParameterValidationError(
            f"DecentSampler preset references too many samples ({len(sample_elems)} > {_MAX_ARCHIVE_FILES}).",
            parameter="path",
            value=str(p),
        )
    total_sample_bytes = 0
    for idx, s_el in enumerate(sample_elems):
        raw_ref = s_el.attrib.get("path", "")
        if not raw_ref:
            report.add_dropped("sample", f"sample[{idx}]", "Missing 'path' attribute.")
            continue
        resolved = _resolve_relative_sample_path(
            raw_ref,
            root_dir=p.parent,
            allow_external_paths=allow_external_paths,
        )
        if not resolved.is_file():
            report.add_dropped(
                "sample",
                raw_ref,
                f"Referenced sample file not found: {resolved}",
            )
            continue
        fsize = resolved.stat().st_size
        if fsize > _MAX_SAMPLE_BYTES:
            raise ParameterValidationError(
                f"DecentSampler sample exceeds {_MAX_SAMPLE_BYTES} bytes: {resolved}",
                parameter="path",
                value=str(resolved),
            )
        total_sample_bytes += fsize
        if total_sample_bytes > _MAX_ARCHIVE_BYTES:
            raise ParameterValidationError(
                f"DecentSampler total sample bytes exceed {_MAX_ARCHIVE_BYTES} bytes.",
                parameter="path",
                value=str(p),
            )
        buf, orig_sr = _decode_audio_bytes_with_sr(
            resolved.read_bytes(), label=str(resolved)
        )
        root_note = _parse_int_attr(s_el, "rootNote", 60)
        lokey = _parse_int_attr(s_el, "loNote", 0)
        hikey = _parse_int_attr(s_el, "hiNote", 127)
        lovel = _parse_int_attr(s_el, "loVel", 0)
        hivel = _parse_int_attr(s_el, "hiVel", 127)
        gain_db = _parse_ds_volume_db(s_el.attrib.get("volume"))
        tune_semitones = _parse_float_attr(s_el, "tuning", 0.0)
        loop_enabled = s_el.attrib.get("loopEnabled", "false").strip().lower() in (
            "true",
            "1",
            "yes",
        )
        max_idx = max(0, buf.num_samples - 1)
        raw_loop_start = _parse_int_attr(s_el, "loopStart", 0) if loop_enabled else None
        raw_loop_end = (
            _parse_int_attr(s_el, "loopEnd", max_idx)
            if loop_enabled and "loopEnd" in s_el.attrib
            else (max_idx if loop_enabled else None)
        )
        loop_start = _rescale_loop_point(raw_loop_start, orig_sr, max_idx)
        loop_end = (
            _rescale_loop_point(raw_loop_end, orig_sr, max_idx)
            if (loop_enabled and "loopEnd" in s_el.attrib)
            else raw_loop_end
        )
        seq_pos = s_el.attrib.get("seqPosition")
        rr_group = int(seq_pos) if seq_pos and seq_pos.isdigit() else None
        zones.append(
            MultisampleZoneData(
                buffer=buf,
                lokey=lokey,
                hikey=hikey,
                root_note=root_note,
                lovel=lovel,
                hivel=hivel,
                rr_group=rr_group,
                gain_db=gain_db,
                tune_cents=tune_semitones * 100.0,
                loop=loop_enabled,
                loop_start=loop_start,
                loop_end=loop_end,
            )
        )
        report.add_converted(f"zone:{idx}:{raw_ref}")

    return zones, report
