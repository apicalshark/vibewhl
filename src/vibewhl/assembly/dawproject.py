"""Pure-Python bidirectional .dawproject v1.0 XML/ZIP import and export (Phase 6 / ADR 0009).

Uses only the Python standard library (``zipfile`` and ``xml.etree.ElementTree``)
plus existing ``vibewhl`` primitives—zero native XML C extensions, zero VST3/CLAP
hosting, and zero proprietary binary parsers.
"""

from __future__ import annotations

import copy
import io
import json
import math
import re
import stat
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pedalboard import (
    Compressor as PbCompressor,
)
from pedalboard import (
    HighpassFilter,
    HighShelfFilter,
    LowpassFilter,
    LowShelfFilter,
    PeakFilter,
)
from pedalboard import (
    Reverb as PbReverb,
)

from vibewhl.assembly._session_models import SendRoute as _SessionSendRoute
from vibewhl.assembly._session_models import _normalize_sends
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    ChordBlock,
    KeyMarker,
    PatternClip,
    Section,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.theory.meter import MeterChange, MeterMap, default_accent_grouping

if TYPE_CHECKING:
    from vibewhl.assembly.session import Bus, SendRoute, Session, Track

__all__ = [
    "export_dawproject",
    "import_dawproject",
]

DAWPROJECT_VERSION = "1.0"
_VIBEWHL_SIDECAR_PATH = "vibewhl/extensions.json"
_VIBEWHL_MEDIA_PREFIX = "vibewhl/media/"
_VIBEWHL_SIDECAR_SCHEMA_VERSION = 5
_SUPPORTED_SIDECAR_VERSIONS: tuple[int, ...] = (1, 2, 3, 4, 5)
_BAR_BEAT_EPS = 1e-5

# Security limits for untrusted .dawproject ZIP/XML archives
_MAX_ZIP_MEMBERS = 2048
_MAX_ZIP_ENTRY_BYTES = 128 * 1024 * 1024  # 128 MiB per archive entry
_MAX_ZIP_TOTAL_BYTES = 512 * 1024 * 1024  # 512 MiB cumulative uncompressed
_MAX_XML_BYTES = 16 * 1024 * 1024  # 16 MiB per XML document
_MAX_AUDIO_CLIP_SAMPLES = (
    SAMPLE_RATE * 1800
)  # 30 min at 48 kHz (~659 MiB stereo float32)
_MAX_AUDIO_TOTAL_SAMPLES = SAMPLE_RATE * 3600  # 60 min cumulative decoded PCM at 48 kHz
_MAX_TIMELINE_BEATS = 65536.0
_MAX_SESSION_BARS = 16384.0
_MAX_SESSION_SECONDS = 7200.0  # 2 hours max imported session duration
_MAX_SESSION_SAMPLES = round(_MAX_SESSION_SECONDS * SAMPLE_RATE)
_MAX_WARP_SECONDS = 1800.0  # 30 min max warp marker time
_MIN_BPM = 10.0
_MAX_BPM = 999.0
_MAX_METER_NUMERATOR = 64
_MAX_SIDECAR_BYTES = 4 * 1024 * 1024  # 4 MiB for vibewhl/extensions.json

_METADATA_FIELDS: tuple[tuple[str, str], ...] = (
    ("title", "Title"),
    ("artist", "Artist"),
    ("album", "Album"),
    ("original_artist", "OriginalArtist"),
    ("composer", "Composer"),
    ("songwriter", "Songwriter"),
    ("producer", "Producer"),
    ("arranger", "Arranger"),
    ("year", "Year"),
    ("genre", "Genre"),
    ("copyright", "Copyright"),
    ("website", "Website"),
    ("comment", "Comment"),
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class _IdGenerator:
    """Deterministic XML ``xs:ID`` generator producing valid NCNames."""

    def __init__(self) -> None:
        self._counter = 0

    def next(self, prefix: str = "id") -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"


def _fmt_float(value: float) -> str:
    """Format a finite float compactly for XML attributes."""
    v = float(value)
    if not math.isfinite(v):
        return "0"
    if abs(v) < 1e-12:
        return "0"
    return f"{v:.6f}".rstrip("0").rstrip(".")


def _fmt_bool(value: bool) -> str:
    return "true" if value else "false"


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("true", "1", "yes")


def _parse_float(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except ValueError:
        return default


def _parse_int(value: str | None, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return round(float(value))
    except ValueError:
        return default


def _pan_to_normalized(pan: float) -> float:
    """Convert vibewhl pan ``[-1.0, +1.0]`` to .dawproject normalized ``[0.0, 1.0]``."""
    return max(0.0, min(1.0, (float(pan) + 1.0) * 0.5))


def _normalized_to_pan(
    value: float, unit: str | None, min_val: float | None, max_val: float | None
) -> float:
    """Convert .dawproject pan parameter value to vibewhl pan ``[-1.0, +1.0]``."""
    if unit == "linear" and (min_val is None or min_val < 0.0):
        return max(-1.0, min(1.0, float(value)))
    # Default .dawproject pan is normalized 0.0 (L) .. 0.5 (C) .. 1.0 (R)
    lo = 0.0 if min_val is None else float(min_val)
    hi = 1.0 if max_val is None else float(max_val)
    if hi > lo:
        norm = (float(value) - lo) / (hi - lo)
    else:
        norm = float(value)
    return max(-1.0, min(1.0, norm * 2.0 - 1.0))


def _volume_to_db(value: float, unit: str | None) -> float:
    """Convert .dawproject volume value (decibel or linear) to dB."""
    if unit == "decibel":
        return float(value)
    if value <= 1e-6:
        return -96.0
    return float(20.0 * math.log10(value))


def _safe_audio_filename(name: str, index: int, used: set[str]) -> str:
    stem = _SAFE_NAME_RE.sub("_", name.strip()).strip("._") or "clip"
    candidate = f"audio/{stem}_{index}.wav"
    suffix = 1
    while candidate in used:
        candidate = f"audio/{stem}_{index}_{suffix}.wav"
        suffix += 1
    used.add(candidate)
    return candidate


def _validate_zip_member_path(member_path: str) -> str:
    """Validate an archive member path to reject directory traversal and absolute paths."""
    from vibewhl.core._archive_security import validate_zip_member_path

    return validate_zip_member_path(
        member_path,
        error_cls=ParameterValidationError,
        archive_label="archive",
    )


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_bytes: int,
    total_budget_remaining: int,
) -> bytes:
    """Stream-read a ZIP member with symlink rejection and strict per-entry/cumulative byte caps."""
    from vibewhl.core._archive_security import read_zip_member_bounded

    return read_zip_member_bounded(
        zf,
        info,
        max_bytes=max_bytes,
        total_budget_remaining=total_budget_remaining,
        total_limit=_MAX_ZIP_TOTAL_BYTES,
        error_cls=ParameterValidationError,
        archive_label=".dawproject archive",
    )


def _parse_xml_bytes_safe(data: bytes, *, context: str) -> ET.Element:
    """Reject oversized XML and parser-level DTD/ENTITY/NOTATION declarations."""
    from vibewhl.core._archive_security import parse_xml_bytes_safe

    return parse_xml_bytes_safe(
        data,
        context=context,
        max_xml_bytes=_MAX_XML_BYTES,
        error_cls=ParameterValidationError,
        reject_all_doctype=True,
        wrap_parse_error=False,
    )


def _xml_to_bytes(root: ET.Element) -> bytes:
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def _get_package_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("vibewhl")
    except PackageNotFoundError:
        return "0.3.1"


# ---------------------------------------------------------------------------
# FXChain <-> .dawproject <Devices> mapping
# ---------------------------------------------------------------------------


def _export_fx_chain(
    fx: FXChain | None,
    owner: str,
    ids: _IdGenerator,
    report: InterchangeReport,
    *,
    param_registry: dict[tuple[Any, ...], tuple[str, str, Any]] | None = None,
    owner_kind: str = "",
    raw_owner_name: str = "",
) -> ET.Element | None:
    """Map supported FXChain stages to .dawproject <Devices> elements."""
    if fx is None or not fx.stages:
        return None

    devices_el = ET.Element("Devices")
    eq_bands: list[tuple[int, str, float, float | None, float | None, bool]] = []
    any_emitted = False

    def _reg(
        stage_idx: int, pname: str, pid: str, unit: str, xform: Any = None
    ) -> None:
        if param_registry is not None and owner_kind and raw_owner_name:
            param_registry[(owner_kind, raw_owner_name, "fx", (stage_idx, pname))] = (
                pid,
                unit,
                xform,
            )

    def _flush_eq() -> None:
        nonlocal any_emitted
        if not eq_bands:
            return
        eq_el = ET.SubElement(
            devices_el,
            "Equalizer",
            {
                "id": ids.next("dev"),
                "deviceName": "vibewhl EQ",
                "deviceRole": "audioFX",
                "deviceVendor": "vibewhl",
                "loaded": "true",
            },
        )
        ET.SubElement(eq_el, "Enabled", {"id": ids.next("par"), "value": "true"})
        for st_idx, band_type, freq_hz, gain_db, q_val, enabled in eq_bands:
            band_el = ET.SubElement(eq_el, "Band", {"type": band_type})
            freq_id = ids.next("par")
            ET.SubElement(
                band_el,
                "Freq",
                {"id": freq_id, "unit": "hertz", "value": _fmt_float(freq_hz)},
            )
            _reg(st_idx, "cutoff_hz", freq_id, "hertz")
            _reg(st_idx, "cutoff_frequency_hz", freq_id, "hertz")
            if gain_db is not None:
                gain_id = ids.next("par")
                ET.SubElement(
                    band_el,
                    "Gain",
                    {
                        "id": gain_id,
                        "unit": "decibel",
                        "value": _fmt_float(gain_db),
                    },
                )
                _reg(st_idx, "gain_db", gain_id, "decibel")
            if q_val is not None:
                q_id = ids.next("par")
                ET.SubElement(
                    band_el,
                    "Q",
                    {
                        "id": q_id,
                        "unit": "linear",
                        "value": _fmt_float(q_val),
                    },
                )
                _reg(st_idx, "q", q_id, "linear")
            ET.SubElement(
                band_el,
                "Enabled",
                {"id": ids.next("par"), "value": _fmt_bool(enabled)},
            )
        eq_bands.clear()
        any_emitted = True

    for stage_idx, stage in enumerate(fx.stages):
        proc = stage.processor
        if isinstance(proc, HighpassFilter):
            eq_bands.append(
                (
                    stage_idx,
                    "highPass",
                    float(proc.cutoff_frequency_hz),
                    None,
                    None,
                    stage.enabled,
                )
            )
            report.add_approximated(
                "effects",
                f"{owner}.{stage.name}",
                "Mapped HighpassFilter to generic .dawproject Equalizer highPass band.",
            )
        elif isinstance(proc, LowpassFilter):
            eq_bands.append(
                (
                    stage_idx,
                    "lowPass",
                    float(proc.cutoff_frequency_hz),
                    None,
                    None,
                    stage.enabled,
                )
            )
            report.add_approximated(
                "effects",
                f"{owner}.{stage.name}",
                "Mapped LowpassFilter to generic .dawproject Equalizer lowPass band.",
            )
        elif isinstance(proc, PeakFilter):
            eq_bands.append(
                (
                    stage_idx,
                    "bell",
                    float(proc.cutoff_frequency_hz),
                    float(proc.gain_db),
                    float(proc.q),
                    stage.enabled,
                )
            )
            report.add_approximated(
                "effects",
                f"{owner}.{stage.name}",
                "Mapped PeakFilter to generic .dawproject Equalizer bell band.",
            )
        elif isinstance(proc, LowShelfFilter):
            eq_bands.append(
                (
                    stage_idx,
                    "lowShelf",
                    float(proc.cutoff_frequency_hz),
                    float(proc.gain_db),
                    float(proc.q),
                    stage.enabled,
                )
            )
            report.add_approximated(
                "effects",
                f"{owner}.{stage.name}",
                "Mapped LowShelfFilter to generic .dawproject Equalizer lowShelf band.",
            )
        elif isinstance(proc, HighShelfFilter):
            eq_bands.append(
                (
                    stage_idx,
                    "highShelf",
                    float(proc.cutoff_frequency_hz),
                    float(proc.gain_db),
                    float(proc.q),
                    stage.enabled,
                )
            )
            report.add_approximated(
                "effects",
                f"{owner}.{stage.name}",
                "Mapped HighShelfFilter to generic .dawproject Equalizer highShelf band.",
            )
        elif (
            isinstance(proc, PbCompressor) or type(proc).__name__ == "StereoCompressor"
        ):
            _flush_eq()
            comp_el = ET.SubElement(
                devices_el,
                "Compressor",
                {
                    "id": ids.next("dev"),
                    "deviceName": "vibewhl Compressor",
                    "deviceRole": "audioFX",
                    "deviceVendor": "vibewhl",
                    "loaded": "true",
                },
            )
            # Base type (device) sequence: Enabled comes before Compressor children
            ET.SubElement(
                comp_el,
                "Enabled",
                {"id": ids.next("par"), "value": _fmt_bool(stage.enabled)},
            )
            # Compressor sequence order: Attack, AutoMakeup, InputGain, OutputGain, Ratio, Release, Threshold
            att_id = ids.next("par")
            ET.SubElement(
                comp_el,
                "Attack",
                {
                    "id": att_id,
                    "unit": "seconds",
                    "value": _fmt_float(float(proc.attack_ms) / 1000.0),
                },
            )
            _reg(stage_idx, "attack_ms", att_id, "seconds", lambda v: float(v) / 1000.0)
            ratio_id = ids.next("par")
            ET.SubElement(
                comp_el,
                "Ratio",
                {
                    "id": ratio_id,
                    "unit": "linear",
                    "value": _fmt_float(float(proc.ratio)),
                },
            )
            _reg(stage_idx, "ratio", ratio_id, "linear")
            rel_id = ids.next("par")
            ET.SubElement(
                comp_el,
                "Release",
                {
                    "id": rel_id,
                    "unit": "seconds",
                    "value": _fmt_float(float(proc.release_ms) / 1000.0),
                },
            )
            _reg(
                stage_idx, "release_ms", rel_id, "seconds", lambda v: float(v) / 1000.0
            )
            thresh_id = ids.next("par")
            ET.SubElement(
                comp_el,
                "Threshold",
                {
                    "id": thresh_id,
                    "unit": "decibel",
                    "value": _fmt_float(float(proc.threshold_db)),
                },
            )
            _reg(stage_idx, "threshold_db", thresh_id, "decibel")
            any_emitted = True
            report.add_approximated(
                "effects",
                f"{owner}.{stage.name}",
                "Mapped Compressor to generic .dawproject Compressor metadata.",
            )
        elif isinstance(proc, PbReverb):
            _flush_eq()
            rev_el = ET.SubElement(
                devices_el,
                "BuiltinDevice",
                {
                    "id": ids.next("dev"),
                    "deviceName": "Reverb",
                    "deviceRole": "audioFX",
                    "deviceVendor": "vibewhl",
                    "loaded": "true",
                },
            )
            params_el = ET.SubElement(rev_el, "Parameters")
            for pname, pval in (
                ("room_size", float(proc.room_size)),
                ("damping", float(proc.damping)),
                ("wet_level", float(proc.wet_level)),
                ("dry_level", float(proc.dry_level)),
                ("width", float(proc.width)),
            ):
                pid = ids.next("par")
                ET.SubElement(
                    params_el,
                    "RealParameter",
                    {
                        "id": pid,
                        "name": pname,
                        "unit": "normalized",
                        "min": "0",
                        "max": "1",
                        "value": _fmt_float(pval),
                    },
                )
                _reg(stage_idx, pname, pid, "normalized")
            ET.SubElement(
                rev_el,
                "Enabled",
                {"id": ids.next("par"), "value": _fmt_bool(stage.enabled)},
            )
            any_emitted = True
            report.add_approximated(
                "effects",
                f"{owner}.{stage.name}",
                "Mapped Reverb to generic .dawproject BuiltinDevice metadata.",
            )
        else:
            _flush_eq()
            report.add_dropped(
                "effects",
                f"{owner}.{stage.name}",
                f"FX stage '{stage.name}' has no standard .dawproject v1.0 equivalent.",
            )

    _flush_eq()
    return devices_el if any_emitted else None


def _import_fx_chain(
    devices_el: ET.Element | None,
    owner: str,
    report: InterchangeReport,
    *,
    param_registry: dict[str, tuple[Any, ...]] | None = None,
    owner_kind: str = "",
    raw_owner_name: str = "",
) -> FXChain | None:
    """Reconstruct supported FXChain stages from .dawproject <Devices>."""
    if devices_el is None:
        return None

    def _reg_fx(
        el: ET.Element | None,
        stage_idx: int,
        param_name: str,
        default_unit: str | None = None,
    ) -> None:
        if (
            param_registry is None
            or el is None
            or "id" not in el.attrib
            or not owner_kind
            or not raw_owner_name
        ):
            return
        unit = el.attrib.get("unit") or default_unit
        p_min = _parse_float(el.attrib.get("min"), 0.0) if "min" in el.attrib else None
        p_max = _parse_float(el.attrib.get("max"), 1.0) if "max" in el.attrib else None
        param_registry[el.attrib["id"]] = (
            owner_kind,
            raw_owner_name,
            "fx",
            unit,
            p_min,
            p_max,
            (stage_idx, param_name),
        )

    chain = FXChain()
    for dev in list(devices_el):
        tag = dev.tag
        dev_name = dev.attrib.get("deviceName", tag)
        dev_role = dev.attrib.get("deviceRole", "audioFX")
        enabled_el = dev.find("Enabled")
        enabled = _parse_bool(
            enabled_el.attrib.get("value") if enabled_el is not None else None, True
        )

        if tag == "Equalizer":
            band_count = 0
            for band in dev.findall("Band"):
                btype = band.attrib.get("type", "")
                freq_el = band.find("Freq")
                gain_el = band.find("Gain")
                q_el = band.find("Q")
                b_enabled_el = band.find("Enabled")
                b_enabled = enabled and _parse_bool(
                    b_enabled_el.attrib.get("value")
                    if b_enabled_el is not None
                    else None,
                    True,
                )
                freq = _parse_float(
                    freq_el.attrib.get("value") if freq_el is not None else None, 1000.0
                )
                gain = _parse_float(
                    gain_el.attrib.get("value") if gain_el is not None else None, 0.0
                )
                q = max(
                    0.1,
                    _parse_float(
                        q_el.attrib.get("value") if q_el is not None else None, 1.0
                    ),
                )

                if btype == "highPass":
                    chain.highpass(cutoff_hz=freq)
                elif btype == "lowPass":
                    chain.lowpass(cutoff_hz=freq)
                elif btype == "bell":
                    chain.peak_eq(cutoff_hz=freq, gain_db=gain, q=q)
                elif btype == "lowShelf":
                    chain.low_shelf(cutoff_hz=freq, gain_db=gain, q=q)
                elif btype == "highShelf":
                    chain.high_shelf(cutoff_hz=freq, gain_db=gain, q=q)
                else:
                    report.add_dropped(
                        "effects",
                        f"{owner}.{dev_name}:{btype}",
                        f"Unsupported EQ band type '{btype}' dropped on import.",
                    )
                    continue
                stage_idx = len(chain.stages) - 1
                chain.stages[stage_idx].set_enabled(b_enabled)
                _reg_fx(freq_el, stage_idx, "cutoff_hz", "hertz")
                if btype in ("bell", "lowShelf", "highShelf"):
                    _reg_fx(gain_el, stage_idx, "gain_db", "decibel")
                    _reg_fx(q_el, stage_idx, "q", "linear")
                band_count += 1
            if band_count > 0:
                report.add_approximated(
                    "effects",
                    f"{owner}.{dev_name}",
                    f"Imported generic Equalizer ({band_count} bands) as vibewhl Pedalboard EQ stages.",
                )
        elif tag == "Compressor":
            att_el = dev.find("Attack")
            rel_el = dev.find("Release")
            ratio_el = dev.find("Ratio")
            thresh_el = dev.find("Threshold")
            att_sec = _parse_float(
                att_el.attrib.get("value") if att_el is not None else None, 0.008
            )
            rel_sec = _parse_float(
                rel_el.attrib.get("value") if rel_el is not None else None, 0.09
            )
            ratio = max(
                1.0,
                _parse_float(
                    ratio_el.attrib.get("value") if ratio_el is not None else None, 3.5
                ),
            )
            thresh = _parse_float(
                thresh_el.attrib.get("value") if thresh_el is not None else None, -18.0
            )
            chain.compressor(
                threshold_db=thresh,
                ratio=ratio,
                attack_ms=max(0.1, att_sec * 1000.0),
                release_ms=max(1.0, rel_sec * 1000.0),
            )
            stage_idx = len(chain.stages) - 1
            chain.stages[stage_idx].set_enabled(enabled)
            _reg_fx(att_el, stage_idx, "attack_ms", "seconds")
            _reg_fx(rel_el, stage_idx, "release_ms", "seconds")
            _reg_fx(ratio_el, stage_idx, "ratio", "linear")
            _reg_fx(thresh_el, stage_idx, "threshold_db", "decibel")
            report.add_approximated(
                "effects",
                f"{owner}.{dev_name}",
                "Imported generic Compressor metadata as vibewhl Compressor stage.",
            )
        elif tag == "BuiltinDevice" and dev_name.lower() == "reverb":
            params: dict[str, float] = {}
            param_els: dict[str, ET.Element] = {}
            params_el = dev.find("Parameters")
            if params_el is not None:
                for p in params_el.findall("RealParameter"):
                    pname = p.attrib.get("name", "")
                    if pname:
                        params[pname] = _parse_float(p.attrib.get("value"), 0.5)
                        param_els[pname] = p
            from pedalboard import Reverb

            chain.add_processor(
                Reverb(
                    room_size=max(0.0, min(1.0, params.get("room_size", 0.5))),
                    damping=max(0.0, min(1.0, params.get("damping", 0.5))),
                    wet_level=max(0.0, min(1.0, params.get("wet_level", 0.25))),
                    dry_level=max(0.0, min(1.0, params.get("dry_level", 0.85))),
                    width=max(0.0, min(1.0, params.get("width", 1.0))),
                )
            )
            stage_idx = len(chain.stages) - 1
            chain.stages[stage_idx].set_enabled(enabled)
            for pname, pel in param_els.items():
                if pname in ("room_size", "damping", "wet_level", "dry_level", "width"):
                    _reg_fx(pel, stage_idx, pname, "normalized")
            report.add_approximated(
                "effects",
                f"{owner}.{dev_name}",
                "Imported generic Reverb BuiltinDevice metadata as vibewhl Reverb stage.",
            )
        else:
            category = "instrument" if dev_role == "instrument" else "effects"
            report.add_dropped(
                category,
                f"{owner}.{dev_name}",
                f"External or unsupported .dawproject device ({tag}, role={dev_role}) dropped on import.",
            )

    return chain if len(chain) > 0 else None


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _build_metadata_xml(
    session: Session,
    metadata: Mapping[str, str] | None,
) -> ET.Element:
    root = ET.Element("MetaData")
    merged: dict[str, str] = {"title": session.title}
    if metadata:
        for k, v in metadata.items():
            if v is not None:
                merged[str(k).lower()] = str(v)
    for key, tag in _METADATA_FIELDS:
        if merged.get(key):
            el = ET.SubElement(root, tag)
            el.text = merged[key]
    return root


def _export_automation_points(
    parent: ET.Element,
    lane: AutomationLane,
    target_param_id: str,
    *,
    unit: str,
    ids: _IdGenerator,
    owner_label: str,
    report: InterchangeReport,
    value_transform: Any = None,
    is_boolean: bool = False,
) -> None:
    if not lane.points:
        return
    sorted_pts = sorted(lane.points, key=lambda p: p.beat)
    if not is_boolean:
        has_curved_or_tensioned = False
        for pt in sorted_pts:
            eff_curve = pt.curve if pt.curve is not None else lane.curve
            if eff_curve in ("smooth", "exp", "log") or (
                eff_curve != "step" and abs(float(pt.tension)) > 1e-9
            ):
                has_curved_or_tensioned = True
                break
        if has_curved_or_tensioned:
            report.add_approximated(
                "automation",
                owner_label,
                "Curved or tensioned automation segments approximated as linear breakpoints in .dawproject.",
            )
    pts_attrs: dict[str, str] = {"id": ids.next("pts"), "timeUnit": "beats"}
    if not is_boolean:
        pts_attrs["unit"] = unit
    pts_el = ET.SubElement(parent, "Points", pts_attrs)
    ET.SubElement(pts_el, "Target", {"parameter": target_param_id})
    for pt in sorted_pts:
        if is_boolean:
            ET.SubElement(
                pts_el,
                "BoolPoint",
                {
                    "time": _fmt_float(pt.beat),
                    "value": _fmt_bool(float(pt.value) >= 0.5),
                },
            )
        else:
            eff_curve = pt.curve if pt.curve is not None else lane.curve
            interp = "hold" if eff_curve == "step" else "linear"
            val = value_transform(pt.value) if value_transform is not None else pt.value
            ET.SubElement(
                pts_el,
                "RealPoint",
                {
                    "time": _fmt_float(pt.beat),
                    "value": _fmt_float(val),
                    "interpolation": interp,
                },
            )
    report.add_converted(f"automation:{owner_label}")


def _export_pattern_clip(
    clips_el: ET.Element,
    clip: PatternClip,
    track_name: str,
    ids: _IdGenerator,
    report: InterchangeReport,
    *,
    start_beat_offset: float = 0.0,
    include_vibewhl_sidecar: bool = False,
) -> None:
    pat = clip.pattern
    if clip.track_lane is not None and pat.tracks and clip.track_lane in pat.tracks:
        raw_notes = list(pat.tracks[clip.track_lane])
    else:
        raw_notes = list(pat.notes)

    offset = float(clip.offset_beats)
    clip_len = clip.effective_length_beats
    non_destructive_trim = offset > 0.0 or clip.length_beats is not None

    export_notes: list[NoteEvent] = []
    for n in raw_notes:
        pitch = max(0, min(127, int(n.pitch) + int(clip.transpose)))
        export_notes.append(n.model_copy(update={"pitch": pitch}))

        # Report expressive note features that .dawproject v1.0 does not preserve natively
        if n.slide or n.porta:
            report.add_dropped(
                "notes",
                f"{track_name}:note@{clip.start_beat + float(n.start_beat):.2f}",
                "Per-note slide/portamento flag is not supported in .dawproject v1.0.",
            )
        if n.expression is not None and (
            n.expression.pitch or n.expression.timbre or n.expression.pressure
        ):
            report.add_dropped(
                "notes",
                f"{track_name}:note@{clip.start_beat + float(n.start_beat):.2f}",
                "Per-note MPE expression curves dropped during .dawproject export.",
            )
        if n.chance < 1.0 or n.velocity_range > 0:
            report.add_dropped(
                "notes",
                f"{track_name}:note@{clip.start_beat + float(n.start_beat):.2f}",
                "Per-note probability (chance) or velocity_range dropped during .dawproject export.",
            )
        if abs(n.fine_pitch_cents) > 1e-6 or abs(n.pan) > 1e-6:
            report.add_dropped(
                "notes",
                f"{track_name}:note@{clip.start_beat + float(n.start_beat):.2f}",
                "Per-note fine_pitch_cents/pan offsets dropped during .dawproject export.",
            )

    export_ccs: list[CCEvent] = list(pat.cc_events)
    export_bends: list[PitchBendEvent] = list(pat.pitch_bends)

    if clip.groove is not None:
        if include_vibewhl_sidecar:
            report.add_approximated(
                "clips",
                f"{track_name}:PatternClip@{clip.start_beat}",
                (
                    "Clip groove template has no .dawproject v1.0 representation for "
                    f"external DAWs; preserved in {_VIBEWHL_SIDECAR_PATH}."
                ),
            )
        else:
            report.add_dropped(
                "clips",
                f"{track_name}:PatternClip@{clip.start_beat}",
                "Clip groove template is not exported to .dawproject.",
            )
    if clip.follow_chords:
        report.add_dropped(
            "clips",
            f"{track_name}:PatternClip@{clip.start_beat}",
            "Clip follow_chords dynamic re-pitching is not exported to .dawproject.",
        )
    if clip.midi_fx is not None and len(clip.midi_fx) > 0:
        report.add_dropped(
            "midi_fx",
            f"{track_name}:PatternClip@{clip.start_beat}.midi_fx",
            f"Clip MidiFXChain ({len(clip.midi_fx)} stage(s)) is not supported in .dawproject v1.0.",
        )

    duration = clip_len
    if duration <= 0.0:
        max_end = max(
            [n.start_beat + n.duration_beats for n in export_notes]
            + [c.beat for c in export_ccs]
            + [b.beat for b in export_bends],
            default=1.0,
        )
        duration = max(1.0, max_end)

    eff_start_beat = max(0.0, float(clip.start_beat) + float(start_beat_offset))
    clip_attrs: dict[str, str] = {
        "name": pat.name or track_name,
        "time": _fmt_float(eff_start_beat),
        "duration": _fmt_float(duration),
        "contentTimeUnit": "beats",
        "enable": _fmt_bool(not clip.mute),
    }
    if non_destructive_trim:
        clip_attrs["playStart"] = _fmt_float(offset)
        clip_attrs["playStop"] = _fmt_float(offset + duration)
    clip_el = ET.SubElement(clips_el, "Clip", clip_attrs)

    def _populate_notes(parent: ET.Element) -> None:
        notes_el = ET.SubElement(
            parent, "Notes", {"id": ids.next("notes"), "timeUnit": "beats"}
        )
        for n in sorted(export_notes, key=lambda e: (e.start_beat, e.pitch, e.channel)):
            ET.SubElement(
                notes_el,
                "Note",
                {
                    "time": _fmt_float(n.start_beat),
                    "duration": _fmt_float(n.duration_beats),
                    "channel": str(int(n.channel)),
                    "key": str(int(n.pitch)),
                    "vel": _fmt_float(float(n.velocity) / 127.0),
                },
            )

    if export_ccs or export_bends:
        inner_lanes = ET.SubElement(
            clip_el, "Lanes", {"id": ids.next("lanes"), "timeUnit": "beats"}
        )
        _populate_notes(inner_lanes)

        cc_groups: dict[tuple[int, int], list[CCEvent]] = defaultdict(list)
        for cc in export_ccs:
            cc_groups[(int(cc.channel), int(cc.controller))].append(cc)
        for (ch, ctrl), events in sorted(cc_groups.items()):
            pts_el = ET.SubElement(
                inner_lanes,
                "Points",
                {"id": ids.next("pts"), "timeUnit": "beats", "unit": "normalized"},
            )
            ET.SubElement(
                pts_el,
                "Target",
                {
                    "expression": "channelController",
                    "channel": str(ch),
                    "controller": str(ctrl),
                },
            )
            for ev in sorted(events, key=lambda e: e.beat):
                ET.SubElement(
                    pts_el,
                    "RealPoint",
                    {
                        "time": _fmt_float(ev.beat),
                        "value": _fmt_float(float(ev.value) / 127.0),
                        "interpolation": "linear",
                    },
                )

        bend_groups: dict[int, list[PitchBendEvent]] = defaultdict(list)
        for pb in export_bends:
            bend_groups[int(pb.channel)].append(pb)
        for ch, bend_events in sorted(bend_groups.items()):
            pts_el = ET.SubElement(
                inner_lanes,
                "Points",
                {"id": ids.next("pts"), "timeUnit": "beats", "unit": "semitones"},
            )
            ET.SubElement(
                pts_el,
                "Target",
                {"expression": "pitchBend", "channel": str(ch)},
            )
            for pb_ev in sorted(bend_events, key=lambda e: e.beat):
                ET.SubElement(
                    pts_el,
                    "RealPoint",
                    {
                        "time": _fmt_float(pb_ev.beat),
                        "value": _fmt_float(pb_ev.semitones),
                        "interpolation": "linear",
                    },
                )
    else:
        _populate_notes(clip_el)

    report.add_converted(f"midi_clip:{track_name}@{clip.start_beat}")


def _export_audio_clip(
    clips_el: ET.Element,
    *,
    buf: AudioBuffer,
    name: str,
    start_beat: float,
    duration_beats: float,
    trim_start_sec: float,
    trim_end_sec: float | None,
    fade_in_ms: float,
    fade_out_ms: float,
    mute: bool,
    warp_markers: list[tuple[float, float]] | None,
    warp_time_unit: str = "seconds",
    loop: bool = False,
    loop_start_sec: float | None = None,
    loop_end_sec: float | None = None,
    audio_arc_path: str,
    audio_entries: list[tuple[str, AudioBuffer]],
    ids: _IdGenerator,
    report: InterchangeReport,
) -> None:
    audio_entries.append((audio_arc_path, buf))
    src_dur = buf.duration_seconds
    play_stop = src_dur if trim_end_sec is None else min(src_dur, float(trim_end_sec))

    clip_attrs: dict[str, str] = {
        "name": name,
        "time": _fmt_float(max(0.0, start_beat)),
        "duration": _fmt_float(max(0.0, duration_beats)),
        "contentTimeUnit": "seconds",
        "playStart": _fmt_float(max(0.0, trim_start_sec)),
        "playStop": _fmt_float(max(0.0, play_stop)),
        "fadeTimeUnit": "seconds",
        "fadeInTime": _fmt_float(max(0.0, fade_in_ms / 1000.0)),
        "fadeOutTime": _fmt_float(max(0.0, fade_out_ms / 1000.0)),
        "enable": _fmt_bool(not mute),
    }
    if loop:
        lp_start = (
            max(0.0, float(loop_start_sec))
            if loop_start_sec is not None
            else max(0.0, trim_start_sec)
        )
        lp_end = (
            min(src_dur, float(loop_end_sec))
            if loop_end_sec is not None
            else max(lp_start, play_stop)
        )
        if lp_end > lp_start:
            clip_attrs["loopStart"] = _fmt_float(lp_start)
            clip_attrs["loopEnd"] = _fmt_float(lp_end)
    clip_el = ET.SubElement(clips_el, "Clip", clip_attrs)

    def _add_audio_el(parent: ET.Element) -> ET.Element:
        audio_el = ET.SubElement(
            parent,
            "Audio",
            {
                "id": ids.next("aud"),
                "duration": _fmt_float(src_dur),
                "channels": "2",
                "sampleRate": str(SAMPLE_RATE),
            },
        )
        ET.SubElement(audio_el, "File", {"path": audio_arc_path, "external": "false"})
        return audio_el

    if warp_markers and len(warp_markers) >= 2:
        warps_el = ET.SubElement(
            clip_el,
            "Warps",
            {
                "id": ids.next("warps"),
                "timeUnit": warp_time_unit,
                "contentTimeUnit": "seconds",
            },
        )
        _add_audio_el(warps_el)
        for src_sec, dst_val in warp_markers:
            ET.SubElement(
                warps_el,
                "Warp",
                {"time": _fmt_float(dst_val), "contentTime": _fmt_float(src_sec)},
            )
    else:
        _add_audio_el(clip_el)

    report.add_converted(f"audio_clip:{name}@{start_beat}")


def _export_sends(
    channel_el: ET.Element,
    sends_raw: Any,
    owner_name: str,
    bus_channel_ids: dict[str, str],
    ids: _IdGenerator,
    report: InterchangeReport,
    *,
    param_registry: dict[tuple[Any, ...], tuple[str, str, Any]] | None = None,
    owner_kind: str = "",
    raw_owner_name: str = "",
) -> None:
    from vibewhl.assembly.session import _normalize_sends

    normalized = _normalize_sends(sends_raw)
    if not normalized:
        return

    emitted: list[SendRoute] = []
    for route in normalized.values():
        if route.sidechain_only:
            report.add_dropped(
                "sidechain",
                f"{owner_name}->send:{route.target}",
                "Sidechain-only SendRoute has no direct .dawproject v1.0 equivalent.",
            )
            continue
        if route.target not in bus_channel_ids:
            report.add_dropped(
                "routing",
                f"{owner_name}->send:{route.target}",
                f"Send target bus '{route.target}' not found in Session.buses.",
            )
            continue
        emitted.append(route)

    if not emitted:
        return

    sends_el = ET.SubElement(channel_el, "Sends")
    for route in emitted:
        send_el = ET.SubElement(
            sends_el,
            "Send",
            {
                "id": ids.next("send"),
                "destination": bus_channel_ids[route.target],
                "type": "pre" if route.pre_fader else "post",
            },
        )
        send_vol_id = ids.next("par")
        ET.SubElement(
            send_el,
            "Volume",
            {
                "id": send_vol_id,
                "unit": "decibel",
                "value": _fmt_float(route.gain_db),
            },
        )
        if param_registry is not None and owner_kind and raw_owner_name:
            param_registry[(owner_kind, raw_owner_name, "send", route.target)] = (
                send_vol_id,
                "decibel",
                None,
            )
        if route.pan is not None:
            report.add_dropped(
                "routing",
                f"{owner_name}->send_pan:{route.target}",
                f"Independent SendRoute.pan={route.pan:+.2f} has no direct .dawproject v1.0 <Send> equivalent.",
            )
        report.add_converted(
            f"send:{owner_name}->{route.target}({'pre' if route.pre_fader else 'post'})"
        )


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeValidationError(
            f"Expected finite number for {field_name}, got {type(value).__name__}."
        )
    out = float(value)
    if not math.isfinite(out):
        raise ParameterValidationError(
            f"Expected finite number for {field_name}, got {value!r}."
        )
    return out


def _safe_media_token(name: str) -> str:
    """Return a filesystem/ZIP-safe token for an embedded sidecar media filename."""
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    return cleaned[:48] or "item"


def _serialize_sidecar_instruments(
    session: Session,
    media_entries: list[tuple[str, AudioBuffer]],
    *,
    report: InterchangeReport | None = None,
) -> dict[str, Any]:
    """Serialize all track instruments into v3 sidecar presets, externalizing raw AudioBuffers."""
    from vibewhl.core.presets import preset_from_instrument

    out: dict[str, Any] = {}
    for idx, (t_name, trk) in enumerate(session.tracks.items()):
        inst = trk.instrument
        if inst is None:
            continue
        safe_t = _safe_media_token(t_name)
        restores: list[tuple[Any, str, Any]] = []
        try:
            # Externalize raw in-memory AudioBuffers on DrumKit pad layers
            if type(inst).__name__ == "DrumKit":
                pad_cfgs = getattr(inst, "_pad_configs", None)
                if isinstance(pad_cfgs, Mapping):
                    for note_id, cfg in sorted(pad_cfgs.items()):
                        for li, layer in enumerate(getattr(cfg, "layers", ())):
                            if (
                                getattr(layer, "source", None) is None
                                and getattr(layer, "generator", None) is None
                                and isinstance(
                                    getattr(layer, "buffer", None), AudioBuffer
                                )
                            ):
                                rel_path = (
                                    f"{_VIBEWHL_MEDIA_PREFIX}inst_{idx}_{safe_t}"
                                    f"_pad_{int(note_id)}_layer_{li}.wav"
                                )
                                media_entries.append((rel_path, layer.buffer))
                                restores.append((layer, "source", layer.source))
                                layer.source = rel_path
            # Externalize raw in-memory AudioBuffer on SpectralSynth / GranularSynth / SampleInstrument
            elif getattr(inst, "_source_ref", None) is None:
                raw_buf = getattr(inst, "_source_buffer", None) or getattr(
                    inst, "buffer", None
                )
                if isinstance(raw_buf, AudioBuffer):
                    rel_path = f"{_VIBEWHL_MEDIA_PREFIX}inst_{idx}_{safe_t}_src.wav"
                    media_entries.append((rel_path, raw_buf))
                    if hasattr(inst, "_source_ref"):
                        restores.append((inst, "_source_ref", inst._source_ref))
                        inst._source_ref = rel_path
                elif hasattr(inst, "_preset_state"):
                    # Externalize custom in-memory audio buffers on sample-bearing studio instruments
                    for attr_name in ("_source", "_sample", "_buf"):
                        arr = getattr(inst, attr_name, None)
                        if isinstance(arr, np.ndarray) and arr.size > 0:
                            arr2d = (
                                np.vstack([arr, arr]) if arr.ndim == 1 else arr[:2]
                            ).astype(np.float32, copy=False)
                            rel_path = (
                                f"{_VIBEWHL_MEDIA_PREFIX}inst_{idx}_{safe_t}_src.wav"
                            )
                            media_entries.append(
                                (rel_path, AudioBuffer(arr2d, sample_rate=SAMPLE_RATE))
                            )
                            prev_ref = getattr(inst, "_source_ref", None)
                            restores.append((inst, "_source_ref", prev_ref))
                            inst._source_ref = rel_path
                            break
                    else:
                        for list_attr in ("_pool", "_layers"):
                            items = getattr(inst, list_attr, None)
                            if (
                                isinstance(items, (list, tuple))
                                and items
                                and all(
                                    isinstance(x, np.ndarray) and x.size > 0
                                    for x in items
                                )
                            ):
                                rel_paths: list[str] = []
                                for li, item_arr in enumerate(items):
                                    arr2d = (
                                        np.vstack([item_arr, item_arr])
                                        if item_arr.ndim == 1
                                        else item_arr[:2]
                                    ).astype(np.float32, copy=False)
                                    rel_p = f"{_VIBEWHL_MEDIA_PREFIX}inst_{idx}_{safe_t}_src_{li}.wav"
                                    media_entries.append(
                                        (
                                            rel_p,
                                            AudioBuffer(arr2d, sample_rate=SAMPLE_RATE),
                                        )
                                    )
                                    rel_paths.append(rel_p)
                                prev_refs = getattr(inst, "_source_refs", None)
                                restores.append((inst, "_source_refs", prev_refs))
                                inst._source_refs = rel_paths
                                break
            preset = preset_from_instrument(inst, name=f"track_{t_name}_inst")
            out[t_name] = preset.model_dump(mode="json")
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            if report is not None:
                report.add_dropped(
                    "instrument",
                    t_name,
                    f"Failed to serialize track instrument '{type(inst).__name__}' to sidecar: {exc}",
                )
            continue
        finally:
            for obj, attr, prev_val in restores:
                setattr(obj, attr, prev_val)
    return out


def _build_vibewhl_sidecar_bundle(
    session: Session,
    *,
    report: InterchangeReport | None = None,
) -> tuple[bytes, list[tuple[str, AudioBuffer]]]:
    """Serialize vibewhl-specific extensions (v3) and collect embedded WAV media entries."""
    media_entries: list[tuple[str, AudioBuffer]] = []
    take_lanes_payload: dict[str, Any] = {}
    for lane_idx, (t_name, ln) in enumerate(
        getattr(session.playlist, "take_lanes", {}).items()
    ):
        safe_t = _safe_media_token(t_name)
        takes_meta: list[dict[str, Any]] = []
        for take_idx, clip in enumerate(getattr(ln, "takes", ())):
            if isinstance(clip, PatternClip):
                pat = clip.pattern
                takes_meta.append(
                    {
                        "kind": "midi",
                        "start_beat": float(clip.start_beat),
                        "length_beats": None
                        if clip.length_beats is None
                        else float(clip.length_beats),
                        "offset_beats": float(clip.offset_beats),
                        "transpose": int(clip.transpose),
                        "gain_db": float(clip.gain_db),
                        "mute": bool(clip.mute),
                        "follow_chords": bool(clip.follow_chords),
                        "follow_key": bool(clip.follow_key),
                        "key_mode": str(clip.key_mode),
                        "seed": int(clip.seed),
                        "track_lane": clip.track_lane,
                        "pattern": {
                            "name": str(pat.name),
                            "length_beats": None
                            if pat.length_beats is None
                            else float(pat.length_beats),
                            "notes": [n.model_dump() for n in pat.notes],
                            "cc_events": [e.model_dump() for e in pat.cc_events],
                            "pitch_bends": [e.model_dump() for e in pat.pitch_bends],
                        },
                    }
                )
                continue
            src = getattr(clip, "source", None)
            if isinstance(src, AudioBuffer):
                audio_buf = src
            elif isinstance(src, (str, Path)):
                audio_buf = AudioBuffer.load_wav(src)
            else:
                continue
            media_rel = (
                f"{_VIBEWHL_MEDIA_PREFIX}take_{lane_idx}_{safe_t}_{take_idx}.wav"
            )
            media_entries.append((media_rel, audio_buf))
            takes_meta.append(
                {
                    "kind": "audio",
                    "media_path": media_rel,
                    "start_beat": float(clip.start_beat),
                    "length_beats": None
                    if clip.length_beats is None
                    else float(clip.length_beats),
                    "trim_start_sec": float(clip.trim_start_sec),
                    "trim_end_sec": None
                    if clip.trim_end_sec is None
                    else float(clip.trim_end_sec),
                    "gain_db": float(clip.gain_db),
                    "pan": float(clip.pan),
                    "fade_in_ms": float(clip.fade_in_ms),
                    "fade_out_ms": float(clip.fade_out_ms),
                    "fade_curve": str(clip.fade_curve),
                    "mute": bool(clip.mute),
                    "pitch_semitones": float(clip.pitch_semitones),
                    "warp_mode": str(clip.warp_mode),
                }
            )
        take_lanes_payload[t_name] = {
            "name": str(ln.name),
            "mute": bool(ln.mute),
            "default_crossfade_ms": float(ln.default_crossfade_ms),
            "takes": takes_meta,
            "comp_regions": [
                {
                    "start_beat": float(cr.start_beat),
                    "end_beat": float(cr.end_beat),
                    "take_index": int(cr.take_index),
                    "crossfade_ms": None
                    if cr.crossfade_ms is None
                    else float(cr.crossfade_ms),
                    "gain_db": float(cr.gain_db),
                    "mute": bool(cr.mute),
                }
                for cr in ln.comp_regions
            ],
        }

    from vibewhl.assembly._dawproject_sidecar_v5 import (
        serialize_sidecar_v5_note_articulations,
        serialize_sidecar_v5_session_fields,
        serialize_sidecar_v5_track_fields,
    )

    payload: dict[str, Any] = {
        "schema_version": _VIBEWHL_SIDECAR_SCHEMA_VERSION,
        "session": serialize_sidecar_v5_session_fields(session, report=report),
        "sections": [
            {
                "name": str(sec.name),
                "start_beat": float(sec.start_beat),
                "length_beats": float(sec.length_beats),
                "mute": bool(sec.mute),
            }
            for sec in session.playlist.sections.sections
        ],
        "markers": [
            {
                "beat": float(mk.beat),
                "name": str(mk.name),
                "color": str(mk.color),
                "comment": str(mk.comment),
            }
            for mk in getattr(getattr(session.playlist, "markers", None), "markers", ())
        ],
        "chord_lane": [
            {
                "start_beat": float(block.start_beat),
                "duration_beats": float(block.duration_beats),
                "chord": (
                    block.chord.symbol
                    if hasattr(block.chord, "symbol")
                    else str(block.chord)
                ),
            }
            for block in session.playlist.chord_lane.blocks
        ],
        "key_map": [
            {
                "start_beat": float(marker.start_beat),
                "tonic": str(marker.tonic),
                "mode": str(marker.mode),
                "label": str(marker.label),
            }
            for marker in session.playlist.key_map.markers
        ],
        "tracks": serialize_sidecar_v5_track_fields(session, report=report),
        "note_articulations": serialize_sidecar_v5_note_articulations(session),
        "buses": {
            bus_name: {
                "trim_db": float(bus.trim_db),
                "fader_db": float(bus.fader_db),
            }
            for bus_name, bus in session.buses.items()
        },
        "vca_groups": [
            {
                "name": str(vca.name),
                "members": [str(m) for m in vca.members],
                "fader_db": float(vca.fader_db),
                "mute": bool(vca.mute),
                "solo": bool(vca.solo),
            }
            for vca in session.vca_groups.values()
        ],
        "take_lanes": take_lanes_payload,
        "send_options": {
            "tracks": {
                t_name: {
                    s_tgt: {
                        "tap": str(route.tap),
                        "mute": bool(route.mute),
                    }
                    for s_tgt, route in _normalize_sends(track.sends).items()
                }
                for t_name, track in session.tracks.items()
                if track.sends
            },
            "buses": {
                b_name: {
                    s_tgt: {
                        "tap": str(route.tap),
                        "mute": bool(route.mute),
                    }
                    for s_tgt, route in _normalize_sends(bus.sends).items()
                }
                for b_name, bus in session.buses.items()
                if bus.sends
            },
        },
        "fx_racks": _serialize_sidecar_fx_racks(session, report=report),
        "instruments": _serialize_sidecar_instruments(
            session, media_entries, report=report
        ),
        "drum_kit_multi_out": _serialize_sidecar_drum_kit_multi_out(session),
        "midi_fx": _serialize_sidecar_midi_fx(session, report=report),
        "audio_clips": _serialize_sidecar_audio_clips(session, report=report),
        "pattern_clips": _serialize_sidecar_pattern_clips(session),
        "link_groups": [
            {
                "name": str(lg.name),
                "members": [str(m) for m in lg.members],
                "link_pan": bool(lg.link_pan),
                "link_width": bool(lg.link_width),
                "link_phase": bool(lg.link_phase),
                "link_mute": bool(lg.link_mute),
                "link_solo": bool(lg.link_solo),
                "link_sends": bool(lg.link_sends),
                "link_comping": bool(lg.link_comping),
                "link_warp": bool(lg.link_warp),
                "enabled": bool(lg.enabled),
            }
            for lg in session.link_groups.values()
        ],
        "mix_snapshots": [
            {
                "name": str(snap.name),
                "tracks": copy.deepcopy(snap.tracks),
                "buses": copy.deepcopy(snap.buses),
                "vca_groups": copy.deepcopy(snap.vca_groups),
                "master": copy.deepcopy(snap.master),
            }
            for snap in getattr(session, "_mix_snapshots", {}).values()
        ],
        **_serialize_sidecar_modulations(session, report=report),
    }
    return (
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        media_entries,
    )


def _serialize_sidecar_modulation_route(
    route: Any,
    *,
    label: str,
    report: InterchangeReport | None = None,
) -> dict[str, Any] | None:
    from vibewhl.core._modulator_registry import serialize_modulator
    from vibewhl.core.automation import AutomationLane

    src = route.source
    encoded_source: dict[str, Any]
    if isinstance(src, str):
        encoded_source = {"kind": "ref", "name": src}
    elif isinstance(src, AutomationLane):
        encoded_source = {
            "kind": "automation_lane",
            "lane": _serialize_sidecar_automation_lane(src),
        }
    else:
        ser = serialize_modulator(src)
        if ser is None:
            if report is not None:
                report.add_dropped(
                    "modulation",
                    f"{label}:{route.target}",
                    f"Modulation source {type(src).__name__!r} is not in the built-in modulator registry.",
                )
            return None
        encoded_source = {"kind": "inline", "modulator": ser}

    trigger_val: str | None = None
    if isinstance(route.trigger, str):
        trigger_val = route.trigger
    elif route.trigger is not None and report is not None:
        report.add_approximated(
            "modulation",
            f"{label}:{route.target}",
            f"Non-string modulation trigger {type(route.trigger).__name__!r} omitted from sidecar.",
        )

    return {
        "target": str(route.target),
        "source": encoded_source,
        "depth": float(route.depth),
        "base": None if route.base is None else float(route.base),
        "mode": None if route.mode is None else str(route.mode),
        "enabled": bool(route.enabled),
        "min_value": None if route.min_value is None else float(route.min_value),
        "max_value": None if route.max_value is None else float(route.max_value),
        "trigger": trigger_val,
        "sample_range": (
            [int(route.sample_range[0]), int(route.sample_range[1])]
            if route.sample_range is not None
            else None
        ),
        "trigger_tap": None if route.trigger_tap is None else str(route.trigger_tap),
    }


def _serialize_sidecar_modulations(
    session: Session,
    *,
    report: InterchangeReport | None = None,
) -> dict[str, Any]:
    from vibewhl.core._modulator_registry import serialize_modulator

    modulators_out: dict[str, Any] = {}
    dropped_mod_names: set[str] = set()
    for mod_name, mod_obj in getattr(session, "modulators", {}).items():
        ser = serialize_modulator(mod_obj)
        if ser is None:
            dropped_mod_names.add(str(mod_name))
            if report is not None:
                report.add_dropped(
                    "modulator",
                    str(mod_name),
                    f"Custom or unsupported modulator {type(mod_obj).__name__!r} cannot be serialized in sidecar.",
                )
            continue
        modulators_out[str(mod_name)] = ser

    def _serialize_route_checked(route: Any, label: str) -> dict[str, Any] | None:
        if isinstance(route.source, str) and route.source in dropped_mod_names:
            if report is not None:
                report.add_dropped(
                    "modulation",
                    f"{label}:{route.target}",
                    f"Modulation route referencing dropped modulator {route.source!r} pruned from sidecar.",
                )
            return None
        return _serialize_sidecar_modulation_route(route, label=label, report=report)

    session_mods_out: list[dict[str, Any]] = []
    for route in getattr(session, "modulations", []):
        enc = _serialize_route_checked(route, "session")
        if enc is not None:
            session_mods_out.append(enc)

    track_mods_out: dict[str, list[dict[str, Any]]] = {}
    for t_name, trk in session.tracks.items():
        t_routes: list[dict[str, Any]] = []
        for route in getattr(trk, "modulations", []):
            enc = _serialize_route_checked(route, f"track:{t_name}")
            if enc is not None:
                t_routes.append(enc)
        if t_routes:
            track_mods_out[t_name] = t_routes

    bus_mods_out: dict[str, list[dict[str, Any]]] = {}
    for b_name, bus in session.buses.items():
        b_routes: list[dict[str, Any]] = []
        for route in getattr(bus, "modulations", []):
            enc = _serialize_route_checked(route, f"bus:{b_name}")
            if enc is not None:
                b_routes.append(enc)
        if b_routes:
            bus_mods_out[b_name] = b_routes

    return {
        "modulators": modulators_out,
        "modulations": session_mods_out,
        "track_modulations": track_mods_out,
        "bus_modulations": bus_mods_out,
    }


def _parse_sidecar_modulation_route(item: Any, label: str) -> Any:
    from vibewhl.assembly._session_models import ModulationRoute
    from vibewhl.core._modulator_registry import deserialize_modulator

    if not isinstance(item, dict):
        raise TypeValidationError(f"Sidecar {label} must be an object.")
    target = item.get("target")
    if not isinstance(target, str) or not target:
        raise ParameterValidationError(
            f"Sidecar {label}.target must be a non-empty string."
        )
    src_obj = item.get("source")
    if not isinstance(src_obj, dict):
        raise TypeValidationError(f"Sidecar {label}.source must be an object.")
    kind = src_obj.get("kind")
    source: Any
    if kind == "ref":
        ref_name = src_obj.get("name")
        if not isinstance(ref_name, str) or not ref_name:
            raise ParameterValidationError(
                f"Sidecar {label}.source.name must be a non-empty string."
            )
        source = ref_name
    elif kind == "inline":
        mod_data = src_obj.get("modulator")
        if not isinstance(mod_data, Mapping):
            raise TypeValidationError(
                f"Sidecar {label}.source.modulator must be an object."
            )
        source = deserialize_modulator(mod_data)
    elif kind == "automation_lane":
        lane_data = src_obj.get("lane")
        if not isinstance(lane_data, Mapping):
            raise TypeValidationError(f"Sidecar {label}.source.lane must be an object.")
        source = _deserialize_sidecar_automation_lane(lane_data)
    else:
        raise ParameterValidationError(
            f"Unsupported sidecar {label}.source.kind {kind!r}."
        )

    sr_raw = item.get("sample_range")
    sample_range: tuple[int, int] | None = None
    if sr_raw is not None:
        if (
            not isinstance(sr_raw, list)
            or len(sr_raw) != 2
            or isinstance(sr_raw[0], bool)
            or isinstance(sr_raw[1], bool)
        ):
            raise ParameterValidationError(
                f"Sidecar {label}.sample_range must be a 2-element integer list."
            )
        sample_range = (int(sr_raw[0]), int(sr_raw[1]))

    mode_raw = item.get("mode")
    if mode_raw is not None and mode_raw not in ("add", "replace", "multiply"):
        raise ParameterValidationError(f"Invalid sidecar {label}.mode {mode_raw!r}.")
    tap_raw = item.get("trigger_tap")
    if tap_raw is not None and tap_raw not in ("pre_fx", "post_fx", "bus"):
        raise ParameterValidationError(
            f"Invalid sidecar {label}.trigger_tap {tap_raw!r}."
        )
    return ModulationRoute(
        target=target,
        source=source,
        depth=_require_finite_float(item.get("depth", 1.0), f"{label}.depth"),
        base=(
            None
            if item.get("base") is None
            else _require_finite_float(item["base"], f"{label}.base")
        ),
        mode=mode_raw,
        enabled=bool(item.get("enabled", True)),
        min_value=(
            None
            if item.get("min_value") is None
            else _require_finite_float(item["min_value"], f"{label}.min_value")
        ),
        max_value=(
            None
            if item.get("max_value") is None
            else _require_finite_float(item["max_value"], f"{label}.max_value")
        ),
        trigger=None if item.get("trigger") is None else str(item["trigger"]),
        sample_range=sample_range,
        trigger_tap=tap_raw,
    )


def _serialize_sidecar_automation_lane(lane: Any) -> dict[str, Any]:
    return {
        "curve": str(getattr(lane, "curve", "smooth")),
        "points": [
            {
                "beat": float(p.beat),
                "value": float(p.value),
                "curve": None if p.curve is None else str(p.curve),
                "tension": float(getattr(p, "tension", 0.0)),
            }
            for p in lane.points
        ],
    }


def _deserialize_sidecar_automation_lane(data: Mapping[str, Any]) -> Any:
    from vibewhl.core.automation import AutomationLane, AutomationPoint

    pts = [
        AutomationPoint(
            beat=float(p["beat"]),
            value=float(p["value"]),
            curve=None if p.get("curve") is None else str(p["curve"]),  # type: ignore[arg-type]
            tension=float(p.get("tension", 0.0)),
        )
        for p in data.get("points", [])
        if isinstance(p, Mapping) and "beat" in p and "value" in p
    ]
    return AutomationLane(
        points=pts,
        curve=str(data.get("curve", "smooth")),  # type: ignore[arg-type]
    )


def _serialize_sidecar_pattern_clips(
    session: Session,
) -> dict[str, list[dict[str, Any]]]:
    """Serialize PatternClip groove metadata for lossless sidecar round-trip."""
    out: dict[str, list[dict[str, Any]]] = {}
    for t_name, trk in session.tracks.items():
        entries: list[dict[str, Any]] = []
        pat_idx = 0
        for clip in session._merged_clips(trk):
            if not isinstance(clip, PatternClip):
                continue
            has_groove = (
                clip.groove is not None
                or abs(float(clip.groove_amount) - 1.0) > 1e-6
                or abs(float(clip.groove_quantize)) > 1e-6
            )
            if has_groove:
                entry: dict[str, Any] = {
                    "clip_index": pat_idx,
                    "start_beat": float(clip.start_beat),
                    "groove_amount": float(clip.groove_amount),
                    "groove_quantize": float(clip.groove_quantize),
                }
                if clip.groove is not None:
                    if isinstance(clip.groove, str):
                        entry["groove"] = clip.groove
                    else:
                        from vibewhl.assembly._session_groove import (
                            serialize_groove_template,
                        )

                        entry["groove"] = serialize_groove_template(clip.groove)
                entries.append(entry)
            pat_idx += 1
        if entries:
            out[t_name] = entries
    return out


def _serialize_sidecar_audio_clips(
    session: Session,
    *,
    report: InterchangeReport | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Serialize Wave 1-4 AudioClip extensions (pitch_map, fx, envelopes, gain/pan/fade_curve)."""
    from vibewhl.fx.chain import FXChain
    from vibewhl.fx.presets import preset_from_fx_chain

    out: dict[str, list[dict[str, Any]]] = {}
    for t_name, trk in session.tracks.items():
        entries: list[dict[str, Any]] = []
        audio_idx = 0
        for clip in session._merged_clips(trk):
            if not isinstance(clip, AudioClip):
                continue
            entry: dict[str, Any] = {
                "clip_index": audio_idx,
                "start_beat": float(clip.start_beat),
                "gain_db": float(clip.gain_db),
                "pan": float(clip.pan),
                "fade_curve": str(clip.fade_curve),
                "fx_tail_sec": float(clip.fx_tail_sec),
                "phase_invert": bool(clip.phase_invert),
                "groove_timing_amount": float(clip.groove_timing_amount),
                "groove_velocity_amount": float(clip.groove_velocity_amount),
                "groove_quantize_amount": float(clip.groove_quantize_amount),
            }
            if clip.groove is not None:
                if isinstance(clip.groove, str):
                    entry["groove"] = clip.groove
                else:
                    from vibewhl.assembly._session_groove import (
                        serialize_groove_template,
                    )

                    entry["groove"] = serialize_groove_template(clip.groove)
            if clip.pitch_map is not None and hasattr(clip.pitch_map, "to_dict"):
                entry["pitch_map"] = clip.pitch_map.to_dict()
            if isinstance(clip.fx, FXChain) and len(clip.fx) > 0:
                try:
                    entry["fx"] = preset_from_fx_chain(
                        clip.fx, name=f"{t_name}_clip_{audio_idx}_fx"
                    ).model_dump(mode="json")
                except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                    if report is not None:
                        report.add_dropped(
                            "audio_clip",
                            f"{t_name}_clip_{audio_idx}_fx",
                            f"Failed to serialize AudioClip FX chain to sidecar: {exc}",
                        )
            if clip.gain_envelope is not None:
                entry["gain_envelope"] = _serialize_sidecar_automation_lane(
                    clip.gain_envelope
                )
            if clip.pan_envelope is not None:
                entry["pan_envelope"] = _serialize_sidecar_automation_lane(
                    clip.pan_envelope
                )
            if clip.pitch_envelope is not None:
                entry["pitch_envelope"] = _serialize_sidecar_automation_lane(
                    clip.pitch_envelope
                )
            if clip.fx_envelopes:
                entry["fx_envelopes"] = [
                    {
                        "stage": stage_key,
                        "params": {
                            p_name: _serialize_sidecar_automation_lane(lane)
                            for p_name, lane in pmap.items()
                        },
                    }
                    for stage_key, pmap in clip.fx_envelopes.items()
                ]
            entries.append(entry)
            audio_idx += 1
        if entries:
            out[t_name] = entries
    return out


def _serialize_sidecar_midi_fx(
    session: Session,
    *,
    report: InterchangeReport | None = None,
) -> dict[str, Any]:
    """Serialize track-level and pattern-clip-level MidiFXChain or MidiFXRack specs for sidecar round-trip."""
    from vibewhl.core.midi_fx_rack import MidiFXRack
    from vibewhl.core.presets import _midi_fx_chain_to_specs

    def _encode_mfx(obj: Any, label: str) -> dict[str, Any] | None:
        if obj is None or len(obj) == 0:
            return None
        if isinstance(obj, MidiFXRack):
            return {
                "kind": "midi_fx_rack",
                "preset": obj.to_preset(name=obj.name or label).model_dump(mode="json"),
            }
        specs = _midi_fx_chain_to_specs(obj)
        return {
            "kind": "midi_fx_chain",
            "seed": int(getattr(obj, "seed", 0)),
            "stages": [s.model_dump() for s in specs],
        }

    track_chains: dict[str, Any] = {}
    clip_chains: dict[str, list[dict[str, Any]]] = {}
    for t_name, trk in session.tracks.items():
        if trk.midi_fx is not None and len(trk.midi_fx) > 0:
            try:
                encoded = _encode_mfx(trk.midi_fx, f"{t_name}_midi_fx")
                if encoded is not None:
                    track_chains[t_name] = encoded
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                if report is not None:
                    report.add_dropped(
                        "midi_fx",
                        f"{t_name}_midi_fx",
                        f"Failed to serialize track MIDI FX chain to sidecar: {exc}",
                    )
        c_entries: list[dict[str, Any]] = []
        for c_idx, clip in enumerate(session._merged_clips(trk)):
            if (
                isinstance(clip, PatternClip)
                and clip.midi_fx is not None
                and len(clip.midi_fx) > 0
            ):
                try:
                    encoded = _encode_mfx(
                        clip.midi_fx, f"{t_name}_clip_{c_idx}_midi_fx"
                    )
                    if encoded is not None:
                        c_entries.append(
                            {
                                "clip_index": c_idx,
                                "start_beat": float(clip.start_beat),
                                **encoded,
                            }
                        )
                except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                    if report is not None:
                        report.add_dropped(
                            "midi_fx",
                            f"{t_name}_clip_{c_idx}_midi_fx",
                            f"Failed to serialize clip MIDI FX chain to sidecar: {exc}",
                        )
        if c_entries:
            clip_chains[t_name] = c_entries
    return {"tracks": track_chains, "clips": clip_chains}


_SIDECAR_FX_METHODS: frozenset[str] = frozenset(
    {
        "parametric_eq",
        "linear_phase_eq",
        "match_eq",
        "multiband_compressor",
        "dynamic_eq",
        "spectral_compressor",
    }
)


_PEDALBOARD_STAGE_METHODS: frozenset[str] = frozenset(
    {
        "highpass",
        "lowpass",
        "peak_eq",
        "low_shelf",
        "high_shelf",
        "compressor",
        "noise_gate",
        "limiter",
        "chorus",
        "delay",
        "reverb",
        "distortion",
        "gain",
        "pitch_shift",
        "phaser",
    }
)


def _serialize_sidecar_fx_racks(
    session: Session,
    *,
    report: InterchangeReport | None = None,
) -> dict[str, Any]:
    """Serialize FXChains with racks, container stages, registered non-Pedalboard stages, and post_master_fx."""
    from vibewhl.fx.chain import FX_STAGE_REGISTRY
    from vibewhl.fx.presets import preset_from_fx_chain

    def _maybe_chain(
        chain: Any, label: str, *, require_sidecar: bool = True
    ) -> dict[str, Any] | None:
        if chain is None or not hasattr(chain, "stages") or len(chain.stages) == 0:
            return None
        if require_sidecar:
            needs_sidecar = any(
                getattr(st, "method_name", None) == "effect_rack"
                or getattr(
                    getattr(st, "processor", None), "_is_fx_container_stage", False
                )
                or getattr(st, "method_name", None) in _SIDECAR_FX_METHODS
                or (
                    not getattr(st, "is_plugin", False)
                    and getattr(st, "method_name", None) in FX_STAGE_REGISTRY
                    and getattr(st, "method_name", None)
                    not in _PEDALBOARD_STAGE_METHODS
                )
                for st in chain.stages
            )
            if not needs_sidecar:
                return None
        try:
            return preset_from_fx_chain(chain, name=label).model_dump(mode="json")
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            if report is not None:
                report.add_dropped(
                    "effects",
                    label,
                    f"Failed to serialize FXChain '{label}' to sidecar fx_racks: {exc}",
                )
            return None

    out: dict[str, Any] = {"tracks": {}, "buses": {}}
    for t_name, trk in session.tracks.items():
        p = _maybe_chain(trk.fx, f"track_{t_name}_fx")
        if p is not None:
            out["tracks"][t_name] = p
    for b_name, bus in session.buses.items():
        p = _maybe_chain(bus.fx, f"bus_{b_name}_fx")
        if p is not None:
            out["buses"][b_name] = p
    mf = _maybe_chain(session.master_fx, "master_fx")
    if mf is not None:
        out["master_fx"] = mf
    pmf = _maybe_chain(session.post_master_fx, "post_master_fx", require_sidecar=False)
    if pmf is not None:
        out["post_master_fx"] = pmf
    return out


def _serialize_sidecar_drum_kit_multi_out(session: Session) -> dict[str, Any]:
    """Serialize DrumKit per-pad output_bus multi-out mappings without materializing lazy pads."""
    out: dict[str, Any] = {}
    for t_name, trk in session.tracks.items():
        inst = trk.instrument
        if inst is None or type(inst).__name__ != "DrumKit":
            continue
        pad_cfgs = getattr(inst, "_pad_configs", None)
        if not isinstance(pad_cfgs, Mapping):
            continue
        pad_routes: dict[str, dict[str, Any]] = {}
        for note_key, pad in pad_cfgs.items():
            bus_name = getattr(pad, "output_bus", None)
            if bus_name:
                entry: dict[str, Any] = {
                    "name": str(getattr(pad, "name", f"pad_{note_key}")),
                    "output_bus": str(bus_name),
                    "gain_db": float(getattr(pad, "gain_db", 0.0)),
                    "pan": float(getattr(pad, "pan", 0.0)),
                }
                sends = getattr(pad, "sends", None)
                if isinstance(sends, Mapping) and sends:
                    entry["sends"] = {str(k): float(v) for k, v in sends.items()}
                pad_routes[str(int(note_key))] = entry
        if pad_routes:
            out[t_name] = pad_routes
    return out


def _parse_vibewhl_sidecar(raw_bytes: bytes) -> dict[str, Any]:
    """Parse and validate ``vibewhl/extensions.json`` before mutating a Session."""
    try:
        decoded = raw_bytes.decode("utf-8")
        data = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ParameterValidationError(
            f"Malformed JSON in '{_VIBEWHL_SIDECAR_PATH}': {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise TypeValidationError(f"Expected JSON object in '{_VIBEWHL_SIDECAR_PATH}'.")

    version = data.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise TypeValidationError(
            f"Missing or invalid 'schema_version' in '{_VIBEWHL_SIDECAR_PATH}'."
        )
    if version not in _SUPPORTED_SIDECAR_VERSIONS:
        raise ParameterValidationError(
            f"Unsupported sidecar schema_version {version} in '{_VIBEWHL_SIDECAR_PATH}' "
            f"(supported: {_SUPPORTED_SIDECAR_VERSIONS})."
        )

    bars: float | None = None
    session_meta = data.get("session")
    if session_meta is not None:
        if not isinstance(session_meta, dict):
            raise TypeValidationError("Sidecar 'session' field must be an object.")
        if "bars" in session_meta:
            bars = _require_finite_float(session_meta["bars"], "session.bars")
            if bars <= 0.0:
                raise ParameterValidationError(
                    f"Sidecar 'session.bars' must be > 0, got {bars}."
                )
            if bars > _MAX_SESSION_BARS:
                raise ParameterValidationError(
                    f"Sidecar 'session.bars' ({bars}) exceeds maximum allowed limit ({_MAX_SESSION_BARS})."
                )

    sections: list[Section] = []
    raw_sections = data.get("sections", [])
    if not isinstance(raw_sections, list):
        raise TypeValidationError("Sidecar 'sections' field must be a list.")
    seen_section_names: set[str] = set()
    for idx, item in enumerate(raw_sections):
        if not isinstance(item, dict):
            raise TypeValidationError(f"Sidecar sections[{idx}] must be an object.")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ParameterValidationError(
                f"Sidecar sections[{idx}].name must be a non-empty string."
            )
        if name in seen_section_names:
            raise ParameterValidationError(
                f"Duplicate section name {name!r} in sidecar."
            )
        seen_section_names.add(name)
        start_beat = _require_finite_float(
            item.get("start_beat"), f"sections[{idx}].start_beat"
        )
        length_beats = _require_finite_float(
            item.get("length_beats"), f"sections[{idx}].length_beats"
        )
        mute = item.get("mute", False)
        if not isinstance(mute, bool):
            raise TypeValidationError(
                f"Sidecar sections[{idx}].mute must be a boolean."
            )
        sections.append(
            Section(
                name=name,
                start_beat=start_beat,
                length_beats=length_beats,
                mute=mute,
            )
        )
    sections.sort(key=lambda s: s.start_beat)

    chord_blocks: list[ChordBlock] = []
    raw_chords = data.get("chord_lane", [])
    if not isinstance(raw_chords, list):
        raise TypeValidationError("Sidecar 'chord_lane' field must be a list.")
    for idx, item in enumerate(raw_chords):
        if not isinstance(item, dict):
            raise TypeValidationError(f"Sidecar chord_lane[{idx}] must be an object.")
        start_beat = _require_finite_float(
            item.get("start_beat"), f"chord_lane[{idx}].start_beat"
        )
        duration_beats = _require_finite_float(
            item.get("duration_beats"), f"chord_lane[{idx}].duration_beats"
        )
        chord_sym = item.get("chord")
        if not isinstance(chord_sym, str) or not chord_sym.strip():
            raise ParameterValidationError(
                f"Sidecar chord_lane[{idx}].chord must be a non-empty string."
            )
        chord_blocks.append(
            ChordBlock(
                start_beat=start_beat,
                duration_beats=duration_beats,
                chord=chord_sym,
            )
        )
    chord_blocks.sort(key=lambda b: b.start_beat)

    key_markers: list[KeyMarker] = []
    raw_keys = data.get("key_map", [])
    if not isinstance(raw_keys, list):
        raise TypeValidationError("Sidecar 'key_map' field must be a list.")
    for idx, item in enumerate(raw_keys):
        if not isinstance(item, dict):
            raise TypeValidationError(f"Sidecar key_map[{idx}] must be an object.")
        start_beat = _require_finite_float(
            item.get("start_beat"), f"key_map[{idx}].start_beat"
        )
        tonic = item.get("tonic")
        mode = item.get("mode", "major")
        label = item.get("label", "")
        if not isinstance(tonic, str) or not tonic.strip():
            raise ParameterValidationError(
                f"Sidecar key_map[{idx}].tonic must be a non-empty string."
            )
        if not isinstance(mode, str) or not mode.strip():
            raise ParameterValidationError(
                f"Sidecar key_map[{idx}].mode must be a non-empty string."
            )
        if not isinstance(label, str):
            raise TypeValidationError(f"Sidecar key_map[{idx}].label must be a string.")
        key_markers.append(
            KeyMarker(
                start_beat=start_beat,
                tonic=tonic,
                mode=mode,
                label=label,
            )
        )
    key_markers.sort(key=lambda m: float(m.start_beat))

    def _parse_gain_map(
        raw_map: Any, field_name: str
    ) -> dict[str, tuple[float, float]]:
        if not isinstance(raw_map, dict):
            raise TypeValidationError(
                f"Sidecar '{field_name}' field must be an object."
            )
        parsed: dict[str, tuple[float, float]] = {}
        for name, entry in raw_map.items():
            if not isinstance(name, str) or not isinstance(entry, dict):
                raise TypeValidationError(
                    f"Sidecar {field_name}[{name!r}] must be an object."
                )
            trim_db = _require_finite_float(
                entry.get("trim_db"), f"{field_name}[{name!r}].trim_db"
            )
            fader_db = _require_finite_float(
                entry.get("fader_db"), f"{field_name}[{name!r}].fader_db"
            )
            parsed[name] = (trim_db, fader_db)
        return parsed

    from vibewhl.assembly._dawproject_sidecar_v5 import parse_sidecar_v5_extensions

    tracks = _parse_gain_map(data.get("tracks", {}), "tracks")
    buses = _parse_gain_map(data.get("buses", {}), "buses")
    v5_parsed = parse_sidecar_v5_extensions(data)

    return {
        "schema_version": version,
        "bars": bars,
        "sections": sections,
        "markers": data.get("markers", [])
        if isinstance(data.get("markers"), list)
        else [],
        "chord_blocks": chord_blocks,
        "key_markers": key_markers,
        "tracks": tracks,
        "buses": buses,
        "vca_groups": data.get("vca_groups", [])
        if isinstance(data.get("vca_groups"), list)
        else [],
        "take_lanes": data.get("take_lanes", {})
        if isinstance(data.get("take_lanes"), dict)
        else {},
        "send_options": data.get("send_options", {})
        if isinstance(data.get("send_options"), dict)
        else {},
        "fx_racks": data.get("fx_racks", {})
        if isinstance(data.get("fx_racks"), dict)
        else {},
        "instruments": data.get("instruments", {})
        if isinstance(data.get("instruments"), dict)
        else {},
        "drum_kit_multi_out": data.get("drum_kit_multi_out", {})
        if isinstance(data.get("drum_kit_multi_out"), dict)
        else {},
        "midi_fx": data.get("midi_fx", {})
        if isinstance(data.get("midi_fx"), dict)
        else {},
        "audio_clips": data.get("audio_clips", {})
        if isinstance(data.get("audio_clips"), dict)
        else {},
        "pattern_clips": data.get("pattern_clips", {})
        if isinstance(data.get("pattern_clips"), dict)
        else {},
        "link_groups": data.get("link_groups", [])
        if isinstance(data.get("link_groups"), list)
        else [],
        "mix_snapshots": data.get("mix_snapshots", [])
        if isinstance(data.get("mix_snapshots"), list)
        else [],
        **v5_parsed,
        **_parse_sidecar_modulations_block(data),
    }


def _parse_sidecar_modulations_block(data: Mapping[str, Any]) -> dict[str, Any]:
    from vibewhl.core._modulator_registry import deserialize_modulator

    parsed_modulators: dict[str, Any] = {}
    dropped_modulators: list[tuple[str, str]] = []
    dropped_mod_names: set[str] = set()
    dropped_routes: list[tuple[str, str]] = []

    raw_mods = data.get("modulators")
    if raw_mods is not None:
        if not isinstance(raw_mods, dict):
            raise TypeValidationError("Sidecar 'modulators' field must be an object.")
        for mod_name, mod_spec in raw_mods.items():
            if not isinstance(mod_name, str) or not mod_name:
                dropped_modulators.append(
                    (
                        str(mod_name),
                        "Sidecar modulator name must be a non-empty string.",
                    )
                )
                continue
            if (
                isinstance(mod_spec, Mapping)
                and mod_spec.get("class") == "AquanodeModularPatchModulator"
            ):
                dropped_mod_names.add(mod_name)
                dropped_modulators.append(
                    (
                        mod_name,
                        "AquanodeModularPatchModulator cannot be deserialized from sidecar.",
                    )
                )
                continue
            try:
                parsed_modulators[mod_name] = deserialize_modulator(mod_spec)
            except (
                ParameterValidationError,
                TypeValidationError,
                ValueError,
                TypeError,
                KeyError,
            ) as exc:
                dropped_mod_names.add(mod_name)
                dropped_modulators.append(
                    (
                        mod_name,
                        f"Failed to deserialize sidecar modulator '{mod_name}': {exc}",
                    )
                )

    def _parse_route_isolated(item: Any, label: str) -> Any | None:
        try:
            route = _parse_sidecar_modulation_route(item, label)
        except (
            ParameterValidationError,
            TypeValidationError,
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            dropped_routes.append(
                (
                    label,
                    f"Failed to deserialize sidecar modulation route {label}: {exc}",
                )
            )
            return None
        if isinstance(route.source, str) and (
            route.source in dropped_mod_names
            or (raw_mods is not None and route.source not in parsed_modulators)
        ):
            dropped_routes.append(
                (
                    f"{label}:{route.target}",
                    f"Pruned orphaned modulation route referencing unavailable modulator {route.source!r}.",
                )
            )
            return None
        return route

    parsed_modulations: list[Any] = []
    raw_routes = data.get("modulations")
    if raw_routes is not None:
        if not isinstance(raw_routes, list):
            raise TypeValidationError("Sidecar 'modulations' field must be a list.")
        for idx, item in enumerate(raw_routes):
            route = _parse_route_isolated(item, f"modulations[{idx}]")
            if route is not None:
                parsed_modulations.append(route)

    parsed_track_mods: dict[str, list[Any]] = {}
    raw_tmods = data.get("track_modulations")
    if raw_tmods is not None:
        if not isinstance(raw_tmods, dict):
            raise TypeValidationError(
                "Sidecar 'track_modulations' field must be an object."
            )
        for t_name, r_list in raw_tmods.items():
            if not isinstance(r_list, list):
                raise TypeValidationError(
                    f"Sidecar track_modulations[{t_name!r}] must be a list."
                )
            kept: list[Any] = []
            for idx, item in enumerate(r_list):
                route = _parse_route_isolated(
                    item, f"track_modulations[{t_name!r}][{idx}]"
                )
                if route is not None:
                    kept.append(route)
            parsed_track_mods[str(t_name)] = kept

    parsed_bus_mods: dict[str, list[Any]] = {}
    raw_bmods = data.get("bus_modulations")
    if raw_bmods is not None:
        if not isinstance(raw_bmods, dict):
            raise TypeValidationError(
                "Sidecar 'bus_modulations' field must be an object."
            )
        for b_name, r_list in raw_bmods.items():
            if not isinstance(r_list, list):
                raise TypeValidationError(
                    f"Sidecar bus_modulations[{b_name!r}] must be a list."
                )
            kept = []
            for idx, item in enumerate(r_list):
                route = _parse_route_isolated(
                    item, f"bus_modulations[{b_name!r}][{idx}]"
                )
                if route is not None:
                    kept.append(route)
            parsed_bus_mods[str(b_name)] = kept

    return {
        "modulators": parsed_modulators,
        "modulations": parsed_modulations,
        "track_modulations": parsed_track_mods,
        "bus_modulations": parsed_bus_mods,
        "dropped_modulators": dropped_modulators,
        "dropped_modulation_routes": dropped_routes,
    }


def export_dawproject(
    session: Session,
    path: str | Path,
    *,
    metadata: Mapping[str, str] | None = None,
    include_vibewhl_sidecar: bool = True,
) -> InterchangeReport:
    """Export a ``vibewhl.Session`` into a schema-valid ``.dawproject`` v1.0 ZIP archive.

    Packages ``metadata.xml``, ``project.xml``, and embedded 48 kHz stereo WAV files
    under ``audio/`` written via ``AudioBuffer.save_wav``. When
    ``include_vibewhl_sidecar=True`` (the default), also writes a versioned
    ``vibewhl/extensions.json`` sidecar preserving arrangement metadata and separate
    ``trim_db`` / ``fader_db`` gain staging for lossless ``vibewhl`` round-trips.
    Returns a structured ``InterchangeReport`` detailing converted, approximated,
    and dropped features.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ids = _IdGenerator()
    report = InterchangeReport(format="dawproject", direction="export")
    tl = session.timeline

    # Root <Project version="1.0">
    project_el = ET.Element("Project", {"version": DAWPROJECT_VERSION})
    ET.SubElement(
        project_el,
        "Application",
        {"name": "vibewhl", "version": _get_package_version()},
    )

    # <Transport>
    transport_el = ET.SubElement(project_el, "Transport")
    tempo_id = ids.next("tempo")
    ET.SubElement(
        transport_el,
        "Tempo",
        {
            "id": tempo_id,
            "unit": "bpm",
            "min": "20",
            "max": "999",
            "value": _fmt_float(session.bpm),
        },
    )
    init_num = session.beats_per_bar
    init_den = 4
    if tl.meter_map is not None and tl.meter_map.changes:
        init_num = tl.meter_map.changes[0].numerator
        init_den = tl.meter_map.changes[0].denominator
    ts_id = ids.next("timesig")
    ET.SubElement(
        transport_el,
        "TimeSignature",
        {
            "id": ts_id,
            "numerator": str(int(init_num)),
            "denominator": str(int(init_den)),
        },
    )
    report.add_converted(f"transport:{session.bpm}bpm,{init_num}/{init_den}")

    # <Structure>
    structure_el = ET.SubElement(project_el, "Structure")

    # Pre-assign IDs for master, buses, and tracks so destinations/sends can reference them
    master_track_id = ids.next("trk")
    master_ch_id = ids.next("ch")
    master_vol_id = ids.next("vol")

    # Unified export parameter registry:
    # (owner_kind, owner_name, category, extra) -> (param_id, unit, value_transform)
    export_param_registry: dict[tuple[Any, ...], tuple[str, str, Any]] = {
        ("master", "master", "gain_db", None): (master_vol_id, "decibel", None),
    }

    bus_track_ids: dict[str, str] = {}
    bus_ch_ids: dict[str, str] = {}
    bus_vol_ids: dict[str, str] = {}
    bus_pan_ids: dict[str, str] = {}
    bus_mute_ids: dict[str, str] = {}
    for bus_name in session.buses:
        bus_track_ids[bus_name] = ids.next("trk")
        bus_ch_ids[bus_name] = ids.next("ch")
        bus_vol_ids[bus_name] = ids.next("vol")
        bus_pan_ids[bus_name] = ids.next("pan")
        bus_mute_ids[bus_name] = ids.next("mute")
        for cat in ("gain_db", "fader_db", "trim_db"):
            export_param_registry[("bus", bus_name, cat, None)] = (
                bus_vol_ids[bus_name],
                "decibel",
                None,
            )
        export_param_registry[("bus", bus_name, "pan", None)] = (
            bus_pan_ids[bus_name],
            "normalized",
            _pan_to_normalized,
        )
        export_param_registry[("bus", bus_name, "mute", None)] = (
            bus_mute_ids[bus_name],
            "boolean",
            None,
        )

    track_ids: dict[str, str] = {}
    track_ch_ids: dict[str, str] = {}
    track_vol_ids: dict[str, str] = {}
    track_pan_ids: dict[str, str] = {}
    track_mute_ids: dict[str, str] = {}
    for track_name in session.tracks:
        track_ids[track_name] = ids.next("trk")
        track_ch_ids[track_name] = ids.next("ch")
        track_vol_ids[track_name] = ids.next("vol")
        track_pan_ids[track_name] = ids.next("pan")
        track_mute_ids[track_name] = ids.next("mute")
        for cat in ("gain_db", "fader_db", "trim_db"):
            export_param_registry[("track", track_name, cat, None)] = (
                track_vol_ids[track_name],
                "decibel",
                None,
            )
        export_param_registry[("track", track_name, "pan", None)] = (
            track_pan_ids[track_name],
            "normalized",
            _pan_to_normalized,
        )
        export_param_registry[("track", track_name, "mute", None)] = (
            track_mute_ids[track_name],
            "boolean",
            None,
        )

    # Master track/channel
    master_track_el = ET.SubElement(
        structure_el,
        "Track",
        {
            "id": master_track_id,
            "name": "Master",
            "contentType": "audio notes",
            "loaded": "true",
        },
    )
    master_ch_el = ET.SubElement(
        master_track_el,
        "Channel",
        {
            "id": master_ch_id,
            "name": "Master",
            "role": "master",
            "audioChannels": "2",
        },
    )
    master_devs = _export_fx_chain(
        session.master_fx,
        "master",
        ids,
        report,
        param_registry=export_param_registry,
        owner_kind="master",
        raw_owner_name="master",
    )
    if master_devs is not None:
        master_ch_el.append(master_devs)
    if session.post_master_fx is not None and len(session.post_master_fx) > 0:
        report.add_dropped(
            "effects",
            "master.post_master_fx",
            "Session.post_master_fx stages are not supported in .dawproject v1.0.",
        )
    ET.SubElement(
        master_ch_el,
        "Volume",
        {
            "id": master_vol_id,
            "unit": "decibel",
            "value": _fmt_float(session.master_gain_db),
        },
    )
    if abs(float(session.master_width) - 1.0) > 1e-6:
        report.add_dropped(
            "mixer",
            "master.master_width",
            f"Master stereo M/S width ({session.master_width}) has no .dawproject v1.0 channel attribute.",
        )

    # Buses (submix and aux/effect)
    for bus_name, bus in session.buses.items():
        role = "effect" if bus.is_aux else "submix"
        dest_id = master_ch_id
        if (
            bus.output_bus
            and bus.output_bus != "master"
            and bus.output_bus in bus_ch_ids
        ):
            dest_id = bus_ch_ids[bus.output_bus]

        bus_track_el = ET.SubElement(
            structure_el,
            "Track",
            {
                "id": bus_track_ids[bus_name],
                "name": bus_name,
                "contentType": "audio",
                "loaded": "true",
            },
        )
        bus_ch_el = ET.SubElement(
            bus_track_el,
            "Channel",
            {
                "id": bus_ch_ids[bus_name],
                "name": bus_name,
                "role": role,
                "audioChannels": "2",
                "destination": dest_id,
                "solo": _fmt_bool(bus.solo),
            },
        )
        # Project.xsd Channel sequence: Devices, Mute, Pan, Sends, Volume
        bus_devs = _export_fx_chain(
            bus.fx,
            f"bus:{bus_name}",
            ids,
            report,
            param_registry=export_param_registry,
            owner_kind="bus",
            raw_owner_name=bus_name,
        )
        if bus_devs is not None:
            bus_ch_el.append(bus_devs)
        ET.SubElement(
            bus_ch_el,
            "Mute",
            {"id": bus_mute_ids[bus_name], "value": _fmt_bool(bus.mute)},
        )
        ET.SubElement(
            bus_ch_el,
            "Pan",
            {
                "id": bus_pan_ids[bus_name],
                "unit": "normalized",
                "min": "0",
                "max": "1",
                "value": _fmt_float(_pan_to_normalized(bus.pan)),
            },
        )
        _export_sends(
            bus_ch_el,
            bus.sends,
            f"bus:{bus_name}",
            bus_ch_ids,
            ids,
            report,
            param_registry=export_param_registry,
            owner_kind="bus",
            raw_owner_name=bus_name,
        )
        total_bus_gain_db = float(bus.trim_db) + float(bus.fader_db)
        if abs(float(bus.trim_db)) > 1e-6:
            report.add_approximated(
                "mixer",
                f"bus:{bus_name}.trim_db",
                (
                    f"Pre-FX trim_db ({bus.trim_db:+.2f} dB) and post-FX fader_db ({bus.fader_db:+.2f} dB) "
                    f"merged into post-FX <Volume> ({total_bus_gain_db:+.2f} dB)."
                ),
            )
        ET.SubElement(
            bus_ch_el,
            "Volume",
            {
                "id": bus_vol_ids[bus_name],
                "unit": "decibel",
                "value": _fmt_float(total_bus_gain_db),
            },
        )
        if abs(float(bus.trim_db)) > 1e-9:
            sidecar_note = (
                f" Preserved separately in {_VIBEWHL_SIDECAR_PATH}."
                if include_vibewhl_sidecar
                else ""
            )
            report.add_approximated(
                "mixer",
                f"bus:{bus_name}.trim_db",
                (
                    f"Pre-FX trim_db ({bus.trim_db:g} dB) folded with post-FX fader_db "
                    f"({bus.fader_db:g} dB) into a single .dawproject v1.0 Volume for "
                    f"external DAWs.{sidecar_note}"
                ),
            )

        if abs(bus.width - 1.0) > 1e-6:
            report.add_dropped(
                "mixer",
                f"bus:{bus_name}.width",
                f"Stereo M/S width ({bus.width}) has no .dawproject v1.0 channel attribute.",
            )
        if bus.phase_invert:
            report.add_dropped(
                "mixer",
                f"bus:{bus_name}.phase_invert",
                "Bus phase invert flag has no .dawproject v1.0 channel attribute.",
            )
        if abs(float(getattr(bus, "delay_ms", 0.0))) > 1e-9:
            report.add_dropped(
                "mixer",
                f"bus:{bus_name}.delay_ms",
                f"Post-strip channel delay ({bus.delay_ms:g} ms) has no .dawproject v1.0 channel attribute.",
            )
        if bus.width_automation is not None and bus.width_automation.points:
            report.add_dropped(
                "automation",
                f"bus:{bus_name}.width_automation",
                "Stereo width automation is not supported in .dawproject v1.0.",
            )
        report.add_converted(f"bus:{bus_name}({role})")

    # Tracks
    for track_name, track in session.tracks.items():
        merged_clips = session._merged_clips(track)
        has_audio = track.audio is not None or any(
            isinstance(c, AudioClip) for c in merged_clips
        )
        has_notes = any(isinstance(c, PatternClip) for c in merged_clips)
        if has_audio and has_notes:
            content_type = "audio notes"
        elif has_notes:
            content_type = "notes"
        else:
            content_type = "audio"

        dest_id = master_ch_id
        if track.bus and track.bus != "master" and track.bus in bus_ch_ids:
            dest_id = bus_ch_ids[track.bus]

        track_el = ET.SubElement(
            structure_el,
            "Track",
            {
                "id": track_ids[track_name],
                "name": track_name,
                "contentType": content_type,
                "loaded": "true",
            },
        )
        ch_el = ET.SubElement(
            track_el,
            "Channel",
            {
                "id": track_ch_ids[track_name],
                "name": track_name,
                "role": "regular",
                "audioChannels": "2",
                "destination": dest_id,
                "solo": _fmt_bool(track.solo),
            },
        )
        # Project.xsd Channel sequence: Devices, Mute, Pan, Sends, Volume
        track_devs = _export_fx_chain(
            track.fx,
            track_name,
            ids,
            report,
            param_registry=export_param_registry,
            owner_kind="track",
            raw_owner_name=track_name,
        )
        if track_devs is not None:
            ch_el.append(track_devs)

        if track.instrument is not None:
            inst_desc = type(track.instrument).__name__
            preset_name = getattr(track.instrument, "preset", None) or getattr(
                track.instrument, "name", None
            )
            if preset_name:
                inst_desc = f"{inst_desc}({preset_name})"
            report.add_dropped(
                "instrument",
                f"{track_name}:{inst_desc}",
                "Custom vibewhl instrument engine cannot be represented losslessly in .dawproject v1.0.",
            )

        ET.SubElement(
            ch_el,
            "Mute",
            {"id": track_mute_ids[track_name], "value": _fmt_bool(track.mute)},
        )
        ET.SubElement(
            ch_el,
            "Pan",
            {
                "id": track_pan_ids[track_name],
                "unit": "normalized",
                "min": "0",
                "max": "1",
                "value": _fmt_float(_pan_to_normalized(track.pan)),
            },
        )
        _export_sends(
            ch_el,
            track.sends,
            track_name,
            bus_ch_ids,
            ids,
            report,
            param_registry=export_param_registry,
            owner_kind="track",
            raw_owner_name=track_name,
        )
        total_gain_db = float(track.trim_db) + float(track.fader_db)
        if abs(float(track.trim_db)) > 1e-6:
            report.add_approximated(
                "mixer",
                f"{track_name}.trim_db",
                (
                    f"Pre-FX trim_db ({track.trim_db:+.2f} dB) and post-FX fader_db ({track.fader_db:+.2f} dB) "
                    f"merged into post-FX <Volume> ({total_gain_db:+.2f} dB)."
                ),
            )
        ET.SubElement(
            ch_el,
            "Volume",
            {
                "id": track_vol_ids[track_name],
                "unit": "decibel",
                "value": _fmt_float(total_gain_db),
            },
        )
        if abs(float(track.trim_db)) > 1e-9:
            sidecar_note = (
                f" Preserved separately in {_VIBEWHL_SIDECAR_PATH}."
                if include_vibewhl_sidecar
                else ""
            )
            report.add_approximated(
                "mixer",
                f"{track_name}.trim_db",
                (
                    f"Pre-FX trim_db ({track.trim_db:g} dB) folded with post-FX fader_db "
                    f"({track.fader_db:g} dB) into a single .dawproject v1.0 Volume for "
                    f"external DAWs.{sidecar_note}"
                ),
            )

        if abs(track.width - 1.0) > 1e-6:
            report.add_dropped(
                "mixer",
                f"{track_name}.width",
                f"Stereo M/S width ({track.width}) has no .dawproject v1.0 channel attribute.",
            )
        if track.phase_invert:
            report.add_dropped(
                "mixer",
                f"{track_name}.phase_invert",
                "Channel phase invert flag has no .dawproject v1.0 channel attribute.",
            )
        if abs(float(getattr(track, "delay_ms", 0.0))) > 1e-9:
            report.add_dropped(
                "mixer",
                f"{track_name}.delay_ms",
                f"Post-strip channel delay ({track.delay_ms:g} ms) has no .dawproject v1.0 channel attribute.",
            )
        if track.midi_fx is not None and len(track.midi_fx) > 0:
            report.add_dropped(
                "midi_fx",
                f"{track_name}.midi_fx",
                f"Track MidiFXChain ({len(track.midi_fx)} stage(s)) is not supported in .dawproject v1.0.",
            )
        if track.width_automation is not None and track.width_automation.points:
            report.add_dropped(
                "automation",
                f"{track_name}.width_automation",
                "Stereo width automation is not supported in .dawproject v1.0.",
            )
        if track.follow_chords:
            report.add_dropped(
                "track",
                f"{track_name}.follow_chords",
                "Track follow_chords mode is not supported in .dawproject v1.0.",
            )
        report.add_converted(f"track:{track_name}")

    # Session-level sidechains
    for sc in session.sidechains:
        report.add_dropped(
            "sidechain",
            f"{sc.trigger}->{sc.target}",
            f"SidechainRoute (threshold={sc.threshold_db}dB, ratio={sc.ratio}) is not supported in .dawproject v1.0.",
        )

    # Collect flattened AutomationClip and AutomationLane-backed ModulationRoute lanes
    # keyed by owner (owner_kind, owner_name) -> list of (param_id, unit, xform, is_bool, lane, label)
    extra_auto_lanes: dict[
        tuple[str, str],
        list[tuple[str, str, Any, bool, AutomationLane, str]],
    ] = defaultdict(list)

    def _try_register_export_lane(
        raw_target: str,
        lane: AutomationLane,
        *,
        default_owner_kind: str | None,
        default_owner: str | None,
        label: str,
        drop_category: str,
        drop_reason_prefix: str,
    ) -> bool:
        if not lane.points:
            return True
        try:
            okind, oname, cat, extra = session._resolve_target(
                raw_target,
                default_owner_kind=default_owner_kind,
                default_owner=default_owner,
                allow_faust_compile=False,
            )
        except ValueError:
            report.add_dropped(
                drop_category,
                label,
                f"{drop_reason_prefix} target '{raw_target}' could not be resolved for .dawproject export.",
            )
            return False
        reg_entry = export_param_registry.get((okind, oname, cat, extra))
        if reg_entry is None:
            report.add_dropped(
                drop_category,
                label,
                f"{drop_reason_prefix} target '{raw_target}' has no .dawproject v1.0 parameter equivalent.",
            )
            return False
        pid, punit, pxform = reg_entry
        is_bool = punit == "boolean"
        extra_auto_lanes[(okind, oname)].append(
            (pid, punit, pxform, is_bool, lane, label)
        )
        return True

    def _flatten_mod_route(
        mod: Any,
        *,
        default_owner_kind: str | None,
        default_owner: str | None,
        owner_prefix: str,
    ) -> None:
        if not getattr(mod, "enabled", True):
            return
        src = getattr(mod, "source", None)
        if not isinstance(src, AutomationLane):
            report.add_dropped(
                "modulation",
                f"{owner_prefix}->{mod.target}",
                "vibewhl ModulationRoute is not supported in .dawproject v1.0.",
            )
            return
        # Apply route depth/base/mode onto the AutomationLane breakpoints
        depth = float(getattr(mod, "depth", 1.0))
        mode = getattr(mod, "mode", None) or "replace"
        base_override = getattr(mod, "base", None)
        eff_lane = src
        if mode == "replace":
            if abs(depth - 1.0) > 1e-9:
                eff_lane = eff_lane.scale(depth)
        elif mode == "add":
            try:
                okind, oname, cat, extra = session._resolve_target(
                    mod.target,
                    default_owner_kind=default_owner_kind,
                    default_owner=default_owner,
                    allow_faust_compile=False,
                )
                base_val = (
                    float(base_override)
                    if base_override is not None
                    else session._target_base(okind, oname, cat, extra)
                )
                eff_lane = eff_lane.scale(depth).offset(base_val)
            except ValueError:
                pass
        elif mode == "multiply":
            try:
                okind, oname, cat, extra = session._resolve_target(
                    mod.target,
                    default_owner_kind=default_owner_kind,
                    default_owner=default_owner,
                    allow_faust_compile=False,
                )
                base_val = (
                    float(base_override)
                    if base_override is not None
                    else session._target_base(okind, oname, cat, extra)
                )
                eff_lane = eff_lane.scale(base_val * depth)
            except ValueError:
                pass
        min_v = getattr(mod, "min_value", None)
        max_v = getattr(mod, "max_value", None)
        if min_v is not None or max_v is not None:
            eff_lane = eff_lane.clamp(min_v, max_v)
        _try_register_export_lane(
            mod.target,
            eff_lane,
            default_owner_kind=default_owner_kind,
            default_owner=default_owner,
            label=f"{owner_prefix}->{mod.target}",
            drop_category="modulation",
            drop_reason_prefix="ModulationRoute",
        )

    for bus_name, bus in session.buses.items():
        for mod in bus.modulations:
            _flatten_mod_route(
                mod,
                default_owner_kind="bus",
                default_owner=bus_name,
                owner_prefix=f"bus:{bus_name}",
            )
    for track_name, track in session.tracks.items():
        for mod in track.modulations:
            _flatten_mod_route(
                mod,
                default_owner_kind="track",
                default_owner=track_name,
                owner_prefix=track_name,
            )
    for mod in session.modulations:
        _flatten_mod_route(
            mod,
            default_owner_kind=None,
            default_owner=None,
            owner_prefix="session",
        )

    # Flatten active AutomationClips across all tracks into extra_auto_lanes
    for track_name, track in session.tracks.items():
        for clip in session._merged_clips(track):
            if isinstance(clip, AutomationClip) and not clip.mute:
                resolved_lane = clip.resolve_lane(tl).shift(float(clip.start_beat))
                _try_register_export_lane(
                    clip.target,
                    resolved_lane,
                    default_owner_kind="track",
                    default_owner=track_name,
                    label=f"{track_name}:AutomationClip({clip.target})@{clip.start_beat}",
                    drop_category="automation",
                    drop_reason_prefix="AutomationClip",
                )

    # <Arrangement>
    arrangement_el = ET.SubElement(project_el, "Arrangement", {"id": ids.next("arr")})
    root_lanes_el = ET.SubElement(
        arrangement_el, "Lanes", {"id": ids.next("lanes"), "timeUnit": "beats"}
    )

    audio_entries: list[tuple[str, AudioBuffer]] = []
    used_audio_paths: set[str] = set()
    audio_counter = 0

    for track_name, track in session.tracks.items():
        merged_clips = session._merged_clips(track)
        track_offset_beats = (
            tl.samples_to_beats(track.offset_samples)
            if track.offset_samples > 0
            else 0.0
        )
        has_vol_auto = track.volume_automation is not None and bool(
            track.volume_automation.points
        )
        has_pan_auto = track.pan_automation is not None and bool(
            track.pan_automation.points
        )
        has_mute_auto = track.mute_automation is not None and bool(
            track.mute_automation.points
        )
        track_extra_lanes = extra_auto_lanes.get(("track", track_name), [])
        has_playable_clips = any(
            isinstance(c, (PatternClip, AudioClip)) for c in merged_clips
        )
        if (
            track.audio is None
            and not has_playable_clips
            and not has_vol_auto
            and not has_pan_auto
            and not has_mute_auto
            and not track_extra_lanes
        ):
            continue

        track_lanes_el = ET.SubElement(
            root_lanes_el,
            "Lanes",
            {
                "id": ids.next("lanes"),
                "track": track_ids[track_name],
                "timeUnit": "beats",
            },
        )

        if track.audio is not None or has_playable_clips:
            clips_el = ET.SubElement(
                track_lanes_el,
                "Clips",
                {"id": ids.next("clips"), "timeUnit": "beats"},
            )
            if track.audio is not None:
                audio_counter += 1
                arc_path = _safe_audio_filename(
                    f"{track_name}_audio", audio_counter, used_audio_paths
                )
                start_beat = track_offset_beats
                end_beat = tl.seconds_to_beats(
                    tl.beats_to_seconds(start_beat) + track.audio.duration_seconds
                )
                _export_audio_clip(
                    clips_el,
                    buf=track.audio,
                    name=track_name,
                    start_beat=start_beat,
                    duration_beats=max(0.0, end_beat - start_beat),
                    trim_start_sec=0.0,
                    trim_end_sec=track.audio.duration_seconds,
                    fade_in_ms=0.0,
                    fade_out_ms=0.0,
                    mute=False,
                    warp_markers=None,
                    audio_arc_path=arc_path,
                    audio_entries=audio_entries,
                    ids=ids,
                    report=report,
                )

            for clip in merged_clips:
                if isinstance(clip, PatternClip):
                    _export_pattern_clip(
                        clips_el,
                        clip,
                        track_name,
                        ids,
                        report,
                        start_beat_offset=track_offset_beats,
                        include_vibewhl_sidecar=include_vibewhl_sidecar,
                    )
                elif isinstance(clip, AudioClip):
                    assert isinstance(clip.source, AudioBuffer)
                    audio_counter += 1
                    arc_path = _safe_audio_filename(
                        track_name, audio_counter, used_audio_paths
                    )
                    dur_beats = clip.end_beat_for(tl) - float(clip.start_beat)
                    export_warps: list[tuple[float, float]] | None = None
                    warp_unit = "seconds"
                    if clip.beat_warp_markers and len(clip.beat_warp_markers) >= 2:
                        export_warps = list(clip.beat_warp_markers)
                        warp_unit = "beats"
                    elif clip.follow_tempo and clip.source_bpm is not None:
                        trimmed_sec = clip._trimmed_seconds
                        natural_beats = (
                            trimmed_sec
                            * (float(clip.source_bpm) / 60.0)
                            / float(clip.stretch_rate)
                        )
                        if trimmed_sec > 0.0 and natural_beats > 0.0:
                            export_warps = [(0.0, 0.0), (trimmed_sec, natural_beats)]
                            warp_unit = "beats"
                    elif clip.warp_markers and len(clip.warp_markers) >= 2:
                        export_warps = list(clip.warp_markers)
                        warp_unit = "seconds"
                    elif abs(float(clip.stretch_rate) - 1.0) > 1e-6:
                        trimmed_sec = clip._trimmed_seconds
                        stretched_sec = trimmed_sec / float(clip.stretch_rate)
                        start_sec = tl.beats_to_seconds(float(clip.start_beat))
                        stretched_beats = tl.seconds_to_beats(
                            start_sec + stretched_sec
                        ) - float(clip.start_beat)
                        if trimmed_sec > 0.0 and stretched_beats > 0.0:
                            export_warps = [(0.0, 0.0), (trimmed_sec, stretched_beats)]
                            warp_unit = "beats"
                    loop_start_sec: float | None = None
                    loop_end_sec: float | None = None
                    if clip.loop:
                        c_start_sec = tl.beats_to_seconds(float(clip.start_beat))
                        if clip.loop_start_beats is not None:
                            loop_start_sec = float(clip.trim_start_sec) + max(
                                0.0,
                                tl.beats_to_seconds(
                                    float(clip.start_beat)
                                    + float(clip.loop_start_beats)
                                )
                                - c_start_sec,
                            )
                        if clip.loop_end_beats is not None:
                            loop_end_sec = float(clip.trim_start_sec) + max(
                                0.0,
                                tl.beats_to_seconds(
                                    float(clip.start_beat) + float(clip.loop_end_beats)
                                )
                                - c_start_sec,
                            )
                    _export_audio_clip(
                        clips_el,
                        buf=clip.source,
                        name=f"{track_name}_clip_{audio_counter}",
                        start_beat=float(clip.start_beat) + track_offset_beats,
                        duration_beats=dur_beats,
                        trim_start_sec=float(clip.trim_start_sec),
                        trim_end_sec=clip.trim_end_sec,
                        fade_in_ms=float(clip.fade_in_ms),
                        fade_out_ms=float(clip.fade_out_ms),
                        mute=clip.mute,
                        warp_markers=export_warps,
                        warp_time_unit=warp_unit,
                        loop=bool(clip.loop),
                        loop_start_sec=loop_start_sec,
                        loop_end_sec=loop_end_sec,
                        audio_arc_path=arc_path,
                        audio_entries=audio_entries,
                        ids=ids,
                        report=report,
                    )
                    if clip.reverse:
                        report.add_dropped(
                            "clips",
                            f"{track_name}:AudioClip@{clip.start_beat}.reverse",
                            "AudioClip reverse flag is not supported in .dawproject v1.0.",
                        )
                    if bool(clip.phase_invert):
                        report.add_dropped(
                            "clips",
                            f"{track_name}:AudioClip@{clip.start_beat}.phase_invert",
                            "AudioClip phase_invert flag is not supported in .dawproject v1.0 XML.",
                        )
                    if clip.groove is not None:
                        report.add_dropped(
                            "groove",
                            f"{track_name}:AudioClip@{clip.start_beat}.groove",
                            "AudioClip non-destructive groove is not supported in .dawproject v1.0 XML.",
                        )
                    if abs(float(clip.gain_db)) > 1e-6 or abs(float(clip.pan)) > 1e-6:
                        report.add_dropped(
                            "clips",
                            f"{track_name}:AudioClip@{clip.start_beat}.gain_pan",
                            "Per-clip gain_db/pan offsets are not supported in .dawproject v1.0.",
                        )

        if has_vol_auto and track.volume_automation is not None:
            _export_automation_points(
                track_lanes_el,
                track.volume_automation,
                track_vol_ids[track_name],
                unit="decibel",
                ids=ids,
                owner_label=f"{track_name}.volume_automation",
                report=report,
            )
        if has_pan_auto and track.pan_automation is not None:
            _export_automation_points(
                track_lanes_el,
                track.pan_automation,
                track_pan_ids[track_name],
                unit="normalized",
                ids=ids,
                owner_label=f"{track_name}.pan_automation",
                report=report,
                value_transform=_pan_to_normalized,
            )
        if has_mute_auto and track.mute_automation is not None:
            _export_automation_points(
                track_lanes_el,
                track.mute_automation,
                track_mute_ids[track_name],
                unit="boolean",
                ids=ids,
                owner_label=f"{track_name}.mute_automation",
                report=report,
                is_boolean=True,
            )
        for pid, punit, pxform, is_bool, lane, lbl in track_extra_lanes:
            _export_automation_points(
                track_lanes_el,
                lane,
                pid,
                unit=punit,
                ids=ids,
                owner_label=lbl,
                report=report,
                value_transform=pxform,
                is_boolean=is_bool,
            )

    # Bus automation lanes
    for bus_name, bus in session.buses.items():
        has_vol = bus.volume_automation is not None and bool(
            bus.volume_automation.points
        )
        has_pan = bus.pan_automation is not None and bool(bus.pan_automation.points)
        has_mute = bus.mute_automation is not None and bool(bus.mute_automation.points)
        bus_extra_lanes = extra_auto_lanes.get(("bus", bus_name), [])
        if not has_vol and not has_pan and not has_mute and not bus_extra_lanes:
            continue
        bus_lanes_el = ET.SubElement(
            root_lanes_el,
            "Lanes",
            {
                "id": ids.next("lanes"),
                "track": bus_track_ids[bus_name],
                "timeUnit": "beats",
            },
        )
        if has_vol and bus.volume_automation is not None:
            _export_automation_points(
                bus_lanes_el,
                bus.volume_automation,
                bus_vol_ids[bus_name],
                unit="decibel",
                ids=ids,
                owner_label=f"bus:{bus_name}.volume_automation",
                report=report,
            )
        if has_pan and bus.pan_automation is not None:
            _export_automation_points(
                bus_lanes_el,
                bus.pan_automation,
                bus_pan_ids[bus_name],
                unit="normalized",
                ids=ids,
                owner_label=f"bus:{bus_name}.pan_automation",
                report=report,
                value_transform=_pan_to_normalized,
            )
        if has_mute and bus.mute_automation is not None:
            _export_automation_points(
                bus_lanes_el,
                bus.mute_automation,
                bus_mute_ids[bus_name],
                unit="boolean",
                ids=ids,
                owner_label=f"bus:{bus_name}.mute_automation",
                report=report,
                is_boolean=True,
            )
        for pid, punit, pxform, is_bool, lane, lbl in bus_extra_lanes:
            _export_automation_points(
                bus_lanes_el,
                lane,
                pid,
                unit=punit,
                ids=ids,
                owner_label=lbl,
                report=report,
                value_transform=pxform,
                is_boolean=is_bool,
            )

    # Master automation lanes (e.g. master gain or master_fx)
    master_extra_lanes = extra_auto_lanes.get(("master", "master"), [])
    if master_extra_lanes:
        master_lanes_el = ET.SubElement(
            root_lanes_el,
            "Lanes",
            {
                "id": ids.next("lanes"),
                "track": master_track_id,
                "timeUnit": "beats",
            },
        )
        for pid, punit, pxform, is_bool, lane, lbl in master_extra_lanes:
            _export_automation_points(
                master_lanes_el,
                lane,
                pid,
                unit=punit,
                ids=ids,
                owner_label=lbl,
                report=report,
                value_transform=pxform,
                is_boolean=is_bool,
            )

    # <Markers> (optional, only if sections exist — Project.xsd requires maxOccurs="unbounded" minOccurs=1)
    sections = session.playlist.sections.sections
    if sections:
        markers_el = ET.SubElement(
            arrangement_el, "Markers", {"id": ids.next("mkrs"), "timeUnit": "beats"}
        )
        for sec in sections:
            ET.SubElement(
                markers_el,
                "Marker",
                {"time": _fmt_float(sec.start_beat), "name": sec.name},
            )
            if sec.mute:
                if include_vibewhl_sidecar:
                    report.add_approximated(
                        "arrangement",
                        f"section:{sec.name}.mute",
                        (
                            "Section.mute is not supported in .dawproject v1.0 Marker "
                            f"elements for external DAWs; preserved in {_VIBEWHL_SIDECAR_PATH}."
                        ),
                    )
                else:
                    report.add_dropped(
                        "arrangement",
                        f"section:{sec.name}.mute",
                        "Section.mute is not supported in .dawproject v1.0 Marker elements.",
                    )
        report.add_converted(f"markers:{len(sections)}")

    chord_blocks = session.playlist.chord_lane.blocks
    if chord_blocks:
        if include_vibewhl_sidecar:
            report.add_approximated(
                "arrangement",
                f"chord_lane:{len(chord_blocks)}",
                (
                    "Playlist.chord_lane has no .dawproject v1.0 representation for "
                    f"external DAWs; preserved in {_VIBEWHL_SIDECAR_PATH}."
                ),
            )
        else:
            report.add_dropped(
                "arrangement",
                f"chord_lane:{len(chord_blocks)}",
                "Playlist.chord_lane is not supported in .dawproject v1.0.",
            )

    key_markers = session.playlist.key_map.markers
    if key_markers:
        if include_vibewhl_sidecar:
            report.add_approximated(
                "arrangement",
                f"key_map:{len(key_markers)}",
                (
                    "Playlist.key_map has no .dawproject v1.0 representation for "
                    f"external DAWs; preserved in {_VIBEWHL_SIDECAR_PATH}."
                ),
            )
        else:
            report.add_dropped(
                "arrangement",
                f"key_map:{len(key_markers)}",
                "Playlist.key_map is not supported in .dawproject v1.0.",
            )

    # <TempoAutomation>
    if session.tempo_points:
        tempo_auto_el = ET.SubElement(
            arrangement_el,
            "TempoAutomation",
            {"id": ids.next("tauto"), "timeUnit": "beats", "unit": "bpm"},
        )
        ET.SubElement(tempo_auto_el, "Target", {"parameter": tempo_id})
        pts = sorted(session.tempo_points, key=lambda p: float(p[0]))
        idx = 0
        while idx < len(pts):
            beat_i, bpm_i = float(pts[idx][0]), float(pts[idx][1])
            # Detect zero-length step pair (b, prev_bpm), (b, new_bpm)
            if idx + 1 < len(pts) and abs(float(pts[idx + 1][0]) - beat_i) < 1e-9:
                # Previous point held flat up to beat_i, then jump to pts[idx + 1]
                prev_children = tempo_auto_el.findall("RealPoint")
                if prev_children:
                    prev_children[-1].attrib["interpolation"] = "hold"
                next_bpm = float(pts[idx + 1][1])
                ET.SubElement(
                    tempo_auto_el,
                    "RealPoint",
                    {
                        "time": _fmt_float(beat_i),
                        "value": _fmt_float(next_bpm),
                        "interpolation": "linear",
                    },
                )
                idx += 2
            else:
                ET.SubElement(
                    tempo_auto_el,
                    "RealPoint",
                    {
                        "time": _fmt_float(beat_i),
                        "value": _fmt_float(bpm_i),
                        "interpolation": "linear",
                    },
                )
                idx += 1
        report.add_converted(f"tempo_automation:{len(pts)}_points")

    # <TimeSignatureAutomation>
    if tl.meter_map is not None and tl.meter_map.changes:
        ts_auto_el = ET.SubElement(
            arrangement_el,
            "TimeSignatureAutomation",
            {"id": ids.next("tsauto"), "timeUnit": "beats"},
        )
        ET.SubElement(ts_auto_el, "Target", {"parameter": ts_id})
        for mc in tl.meter_map.changes:
            beat = tl.meter_map.bar_start_beat(mc.bar)
            ET.SubElement(
                ts_auto_el,
                "TimeSignaturePoint",
                {
                    "time": _fmt_float(beat),
                    "numerator": str(int(mc.numerator)),
                    "denominator": str(int(mc.denominator)),
                },
            )
            if mc.accent_grouping != default_accent_grouping(
                mc.numerator, mc.denominator
            ):
                report.add_approximated(
                    "meter",
                    f"bar_{mc.bar}:{mc.label}",
                    f"Custom accent_grouping {mc.accent_grouping} is not representable in .dawproject TimeSignaturePoint.",
                )
        report.add_converted(f"meter_map:{len(tl.meter_map.changes)}_changes")

    metadata_el = _build_metadata_xml(session, metadata)

    # Package ZIP archive deterministically in memory via AudioBuffer.save_wav_file
    from vibewhl.core._archive_security import write_deterministic_zip

    zip_entries: list[tuple[str, bytes, int]] = [
        ("metadata.xml", _xml_to_bytes(metadata_el), zipfile.ZIP_DEFLATED),
        ("project.xml", _xml_to_bytes(project_el), zipfile.ZIP_DEFLATED),
    ]
    if include_vibewhl_sidecar:
        sidecar_bytes, sidecar_media = _build_vibewhl_sidecar_bundle(
            session, report=report
        )
        zip_entries.append((_VIBEWHL_SIDECAR_PATH, sidecar_bytes, zipfile.ZIP_DEFLATED))
        for media_rel, media_buf in sidecar_media:
            wav_io = io.BytesIO()
            media_buf.save_wav_file(wav_io, subtype="FLOAT", name=Path(media_rel).name)
            zip_entries.append((media_rel, wav_io.getvalue(), zipfile.ZIP_STORED))
        report.add_converted(f"sidecar:{_VIBEWHL_SIDECAR_PATH}")
    else:
        from vibewhl.assembly._dawproject_sidecar_v5 import (
            report_sidecar_v5_dropped_fields,
        )

        report_sidecar_v5_dropped_fields(session, report)
        if session.modulators or session.modulations:
            report.add_dropped(
                "modulations",
                "session",
                "Session modulators/modulations require include_vibewhl_sidecar=True to round-trip.",
            )
        for track in session.tracks.values():
            if getattr(track, "modulations", None):
                report.add_dropped(
                    "modulations",
                    f"track:{track.name}",
                    "Track modulations require include_vibewhl_sidecar=True to round-trip.",
                )
        for bus_name, bus in session.buses.items():
            if getattr(bus, "modulations", None):
                report.add_dropped(
                    "modulations",
                    f"bus:{bus_name}",
                    "Bus modulations require include_vibewhl_sidecar=True to round-trip.",
                )
    for arc_path, buf in audio_entries:
        subtype = "FLOAT" if buf.peak_dbfs() > 0.0 else "PCM_24"
        wav_io = io.BytesIO()
        buf.save_wav_file(wav_io, subtype=subtype, name=Path(arc_path).name)
        zip_entries.append((arc_path, wav_io.getvalue(), zipfile.ZIP_STORED))

    write_deterministic_zip(out_path, zip_entries)

    return report


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


def _validate_beat_bound(beat: float, context: str) -> float:
    if not math.isfinite(beat) or beat < 0.0 or beat > _MAX_TIMELINE_BEATS:
        raise ParameterValidationError(
            f"Imported timeline position ({beat} beats) in {context} exceeds "
            f"maximum allowed limit ({_MAX_TIMELINE_BEATS} beats)."
        )
    return beat


def _validate_seconds_bound(seconds: float, context: str) -> float:
    if not math.isfinite(seconds) or seconds < 0.0 or seconds > _MAX_SESSION_SECONDS:
        raise ParameterValidationError(
            f"Imported timestamp ({seconds}s) in {context} exceeds "
            f"maximum allowed limit ({_MAX_SESSION_SECONDS}s)."
        )
    return seconds


def _validate_bpm(bpm: float, context: str) -> float:
    if not math.isfinite(bpm) or bpm < _MIN_BPM or bpm > _MAX_BPM:
        raise ParameterValidationError(
            f"Imported BPM ({bpm}) in {context} is outside allowed range "
            f"[{_MIN_BPM}, {_MAX_BPM}]."
        )
    return bpm


def _parse_tempo_automation(
    tempo_auto_el: ET.Element | None,
    base_bpm: float,
    report: InterchangeReport,
) -> list[tuple[float, float]]:
    if tempo_auto_el is None:
        return []
    raw_pts: list[tuple[float, float, str]] = []
    for pt in tempo_auto_el.findall("RealPoint"):
        t = max(0.0, _parse_float(pt.attrib.get("time"), 0.0))
        _validate_beat_bound(t, "TempoAutomation")
        v = _parse_float(pt.attrib.get("value"), base_bpm)
        if v <= 0.0:
            continue
        _validate_bpm(v, "TempoAutomation")
        interp = pt.attrib.get("interpolation", "linear")
        raw_pts.append((t, v, interp))

    if not raw_pts:
        return []
    raw_pts.sort(key=lambda item: item[0])

    out: list[tuple[float, float]] = []
    for idx, (beat, bpm, _) in enumerate(raw_pts):
        if idx > 0 and raw_pts[idx - 1][2] == "hold" and beat > raw_pts[idx - 1][0]:
            prev_bpm = raw_pts[idx - 1][1]
            if abs(bpm - prev_bpm) > 1e-9:
                out.append((beat, prev_bpm))
        out.append((beat, bpm))

    report.add_converted(f"tempo_automation:{len(raw_pts)}_points")
    return out


def _parse_time_signature_automation(
    ts_auto_el: ET.Element | None,
    init_num: int,
    init_den: int,
    report: InterchangeReport,
) -> MeterMap | None:
    if ts_auto_el is None:
        if init_num != 4 or init_den != 4:
            return MeterMap.uniform(init_num, init_den)
        return None

    raw_pts: list[tuple[float, int, int]] = []
    for pt in ts_auto_el.findall("TimeSignaturePoint"):
        beat = max(0.0, _parse_float(pt.attrib.get("time"), 0.0))
        _validate_beat_bound(beat, "TimeSignatureAutomation")
        num = max(1, _parse_int(pt.attrib.get("numerator"), init_num))
        if num > _MAX_METER_NUMERATOR:
            raise ParameterValidationError(
                f"Time signature numerator ({num}) exceeds maximum allowed limit "
                f"({_MAX_METER_NUMERATOR})."
            )
        den = _parse_int(pt.attrib.get("denominator"), init_den)
        if den not in (1, 2, 4, 8, 16, 32):
            report.add_dropped(
                "meter",
                f"time_sig@{beat}:{num}/{den}",
                f"Unsupported time signature denominator {den} dropped.",
            )
            continue
        raw_pts.append((beat, num, den))

    if not raw_pts:
        if init_num != 4 or init_den != 4:
            return MeterMap.uniform(init_num, init_den)
        return None

    raw_pts.sort(key=lambda item: item[0])
    if raw_pts[0][0] > 1e-6:
        raw_pts.insert(0, (0.0, init_num, init_den))

    changes: list[MeterChange] = []
    cur_bar = 0
    cur_beat = 0.0
    active_bpb = raw_pts[0][1] * (4.0 / raw_pts[0][2])

    for idx, (beat, num, den) in enumerate(raw_pts):
        if idx == 0:
            changes.append(MeterChange(bar=0, numerator=num, denominator=den))
            cur_bar = 0
            cur_beat = beat
            active_bpb = num * (4.0 / den)
        else:
            delta = beat - cur_beat
            bars_elapsed = max(1, round(delta / active_bpb)) if delta > 1e-6 else 0
            if bars_elapsed == 0:
                # Overwrite same-bar entry
                changes[-1] = MeterChange(bar=cur_bar, numerator=num, denominator=den)
            else:
                cur_bar += bars_elapsed
                if cur_bar > _MAX_SESSION_BARS:
                    raise ParameterValidationError(
                        f"Time signature change bar ({cur_bar}) exceeds maximum "
                        f"allowed limit ({_MAX_SESSION_BARS} bars)."
                    )
                changes.append(MeterChange(bar=cur_bar, numerator=num, denominator=den))
            cur_beat = beat
            active_bpb = num * (4.0 / den)

    report.add_converted(f"meter_map:{len(changes)}_changes")
    return MeterMap(changes=tuple(changes))


def _time_to_beats(
    value: float,
    time_unit: str | None,
    timeline: Timeline,
    *,
    context: str = "timeline",
) -> float:
    if time_unit == "seconds":
        _validate_seconds_bound(value, context)
        beats = timeline.seconds_to_beats(value)
    else:
        beats = float(value)
    return _validate_beat_bound(beats, context)


def _parse_notes_and_expressions(
    container_el: ET.Element,
    clip_time_unit: str | None,
    timeline: Timeline,
) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
    notes: list[NoteEvent] = []
    ccs: list[CCEvent] = []
    bends: list[PitchBendEvent] = []

    def _walk(el: ET.Element, inherited_unit: str | None) -> None:
        unit = el.attrib.get("timeUnit") or inherited_unit or "beats"
        if el.tag == "Notes":
            for n_el in el.findall("Note"):
                t_raw = max(0.0, _parse_float(n_el.attrib.get("time"), 0.0))
                d_raw = _parse_float(n_el.attrib.get("duration"), 0.25)
                if unit == "seconds":
                    _validate_seconds_bound(t_raw, "Note.time")
                    _validate_seconds_bound(t_raw + max(1e-4, d_raw), "Note.end")
                    start_b = _validate_beat_bound(
                        timeline.seconds_to_beats(t_raw), "Note.time"
                    )
                    end_b = _validate_beat_bound(
                        timeline.seconds_to_beats(t_raw + max(1e-4, d_raw)), "Note.end"
                    )
                    dur_b = max(1e-4, end_b - start_b)
                else:
                    start_b = _validate_beat_bound(t_raw, "Note.time")
                    dur_b = max(1e-4, d_raw)
                    _validate_beat_bound(start_b + dur_b, "Note.end")
                key = max(0, min(127, _parse_int(n_el.attrib.get("key"), 60)))
                ch = max(0, min(15, _parse_int(n_el.attrib.get("channel"), 0)))
                vel_raw = _parse_float(n_el.attrib.get("vel"), 100.0 / 127.0)
                if vel_raw <= 1.0:
                    vel = max(0, min(127, round(vel_raw * 127.0)))
                else:
                    vel = max(0, min(127, round(vel_raw)))
                notes.append(
                    NoteEvent(
                        pitch=key,
                        start_beat=start_b,
                        duration_beats=dur_b,
                        velocity=vel,
                        channel=ch,
                    )
                )
        elif el.tag == "Points":
            target = el.find("Target")
            if target is None:
                return
            expr = target.attrib.get("expression", "")
            ch = max(0, min(15, _parse_int(target.attrib.get("channel"), 0)))
            if expr == "channelController":
                ctrl = max(0, min(127, _parse_int(target.attrib.get("controller"), 1)))
                for pt in el.findall("RealPoint"):
                    b = _time_to_beats(
                        max(0.0, _parse_float(pt.attrib.get("time"), 0.0)),
                        unit,
                        timeline,
                    )
                    v_raw = _parse_float(pt.attrib.get("value"), 0.0)
                    v = max(
                        0, min(127, round(v_raw * 127.0 if v_raw <= 1.0 else v_raw))
                    )
                    ccs.append(CCEvent(controller=ctrl, value=v, beat=b, channel=ch))
            elif expr == "pitchBend":
                pts_unit = el.attrib.get("unit", "semitones")
                for pt in el.findall("RealPoint"):
                    b = _time_to_beats(
                        max(0.0, _parse_float(pt.attrib.get("time"), 0.0)),
                        unit,
                        timeline,
                    )
                    v_raw = _parse_float(pt.attrib.get("value"), 0.0)
                    semi = v_raw * 2.0 if pts_unit == "normalized" else v_raw
                    bends.append(PitchBendEvent(semitones=semi, beat=b, channel=ch))
        elif el.tag == "Lanes":
            for child in list(el):
                _walk(child, unit)

    _walk(container_el, clip_time_unit)
    return notes, ccs, bends


def _default_placeholder_instrument() -> Any:
    """Default deterministic built-in Synth preset attached to imported note tracks lacking an instrument."""
    from vibewhl.instruments.faust_synths import Synth

    return Synth("epiano")


def import_dawproject(
    path: str | Path,
    placeholder_instrument: Callable[[], Any] | None = None,
) -> tuple[Session, InterchangeReport]:
    """Import a ``.dawproject`` v1.0 ZIP archive into a ``vibewhl.Session``.

    Validates all archive entry paths against directory traversal and absolute paths
    before reading, resamples embedded audio to canonical 48 kHz stereo float32 via
    ``AudioBuffer.load_wav``, attaches a fallback instrument (defaulting to a
    deterministic built-in ``Synth("epiano")`` preset) to imported tracks with live
    ``PatternClip`` notes and no instrument, and returns ``(session, report)``.
    """
    from vibewhl.assembly.session import Bus, SendRoute, Session, Track

    if placeholder_instrument is not None and not callable(placeholder_instrument):
        raise TypeValidationError(
            f"placeholder_instrument must be a callable factory or None, got {type(placeholder_instrument).__name__}"
        )
    inst_factory = (
        placeholder_instrument
        if placeholder_instrument is not None
        else _default_placeholder_instrument
    )

    archive_path = Path(path)
    if not archive_path.exists():
        raise AssetNotFoundError(f".dawproject archive not found: {archive_path}")

    report = InterchangeReport(format="dawproject", direction="import")

    try:
        zf_ctx = zipfile.ZipFile(archive_path, "r")
    except zipfile.BadZipFile as exc:
        raise ParameterValidationError(
            f"Invalid .dawproject ZIP archive: {archive_path}",
            code="invalid_argument",
        ) from exc

    with zf_ctx as zf:
        # Security guardrail: validate EVERY member path, symlink mode, count,
        # duplicate normalized path, and uncompressed size before reading anything
        infos = zf.infolist()
        if len(infos) > _MAX_ZIP_MEMBERS:
            raise ParameterValidationError(
                f"Archive '{archive_path}' contains too many entries "
                f"({len(infos)} > {_MAX_ZIP_MEMBERS})."
            )
        validated_members: dict[str, zipfile.ZipInfo] = {}
        declared_total_bytes = 0
        for info in infos:
            unix_mode = info.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise ParameterValidationError(
                    f"Symlink archive entry rejected for security: {info.filename!r}"
                )
            norm = _validate_zip_member_path(info.filename)
            if norm in validated_members:
                raise ParameterValidationError(
                    f"Duplicate normalized archive entry path rejected: {norm!r}"
                )
            if info.file_size > _MAX_ZIP_ENTRY_BYTES:
                raise ParameterValidationError(
                    f"Archive entry {info.filename!r} exceeds maximum allowed size "
                    f"({info.file_size} > {_MAX_ZIP_ENTRY_BYTES} bytes)."
                )
            declared_total_bytes += info.file_size
            if declared_total_bytes > _MAX_ZIP_TOTAL_BYTES:
                raise ParameterValidationError(
                    f"Archive '{archive_path}' cumulative uncompressed size exceeds "
                    f"maximum allowed limit ({_MAX_ZIP_TOTAL_BYTES} bytes)."
                )
            validated_members[norm] = info

        cumulative_bytes_read = 0

        def _safe_read(
            norm_key: str, *, max_bytes: int = _MAX_ZIP_ENTRY_BYTES
        ) -> bytes:
            nonlocal cumulative_bytes_read
            remaining = _MAX_ZIP_TOTAL_BYTES - cumulative_bytes_read
            raw = _read_zip_member_bounded(
                zf,
                validated_members[norm_key],
                max_bytes=max_bytes,
                total_budget_remaining=remaining,
            )
            cumulative_bytes_read += len(raw)
            return raw

        if "project.xml" not in validated_members:
            raise ParameterValidationError(
                f"Malformed .dawproject archive '{archive_path}': missing 'project.xml'."
            )

        title = "vibewhl session"
        if "metadata.xml" in validated_members:
            meta_bytes = _safe_read("metadata.xml", max_bytes=_MAX_XML_BYTES)
            try:
                meta_root = _parse_xml_bytes_safe(meta_bytes, context="metadata.xml")
                title_el = meta_root.find("Title")
                if title_el is not None and title_el.text and title_el.text.strip():
                    title = title_el.text.strip()
            except ET.ParseError:
                report.add_info(
                    "metadata",
                    "metadata.xml",
                    "Failed to parse metadata.xml; using default session title.",
                )

        try:
            proj_bytes = _safe_read("project.xml", max_bytes=_MAX_XML_BYTES)
            proj_root = _parse_xml_bytes_safe(proj_bytes, context="project.xml")
        except ET.ParseError as exc:
            raise ParameterValidationError(
                f"Malformed XML in 'project.xml' of '{archive_path}': {exc}"
            ) from exc

        if proj_root.tag != "Project":
            raise ParameterValidationError(
                f"Unexpected root element <{proj_root.tag}> in project.xml; expected <Project>."
            )

        # <Transport>
        bpm = 120.0
        init_num = 4
        init_den = 4
        transport_el = proj_root.find("Transport")
        if transport_el is not None:
            tempo_el = transport_el.find("Tempo")
            if tempo_el is not None:
                bpm = _validate_bpm(
                    _parse_float(tempo_el.attrib.get("value"), 120.0),
                    "Transport.Tempo",
                )
            ts_el = transport_el.find("TimeSignature")
            if ts_el is not None:
                init_num = max(1, _parse_int(ts_el.attrib.get("numerator"), 4))
                if init_num > _MAX_METER_NUMERATOR:
                    raise ParameterValidationError(
                        f"Transport time signature numerator ({init_num}) exceeds "
                        f"maximum allowed limit ({_MAX_METER_NUMERATOR})."
                    )
                cand_den = _parse_int(ts_el.attrib.get("denominator"), 4)
                if cand_den in (1, 2, 4, 8, 16, 32):
                    init_den = cand_den
        report.add_converted(f"transport:{bpm}bpm,{init_num}/{init_den}")

        arrangement_el = proj_root.find("Arrangement")
        tempo_points = _parse_tempo_automation(
            arrangement_el.find("TempoAutomation")
            if arrangement_el is not None
            else None,
            bpm,
            report,
        )
        meter_map = _parse_time_signature_automation(
            arrangement_el.find("TimeSignatureAutomation")
            if arrangement_el is not None
            else None,
            init_num,
            init_den,
            report,
        )

        beats_per_bar = (
            max(1, round(meter_map.changes[0].beats_per_bar))
            if meter_map is not None and meter_map.changes
            else init_num
        )
        session = Session(
            bpm=bpm,
            bars=8.0,
            beats_per_bar=beats_per_bar,
            title=title,
            tempo_points=tempo_points,
            meter_map=meter_map,
        )
        tl = session.timeline

        # <Structure>: first pass collects tracks/channels and IDs
        channel_id_to_target: dict[str, tuple[str, str]] = {}
        track_id_to_target: dict[str, tuple[str, str]] = {}
        param_id_to_meta: dict[str, tuple[Any, ...]] = {}
        pending_sends: list[
            tuple[str, str, list[tuple[str, float, bool, str | None, str | None]]]
        ] = []
        pending_destinations: list[tuple[str, str, str | None, str | None]] = []

        used_track_names: set[str] = set()
        used_bus_names: set[str] = set()

        def _unique_name(base: str, used: set[str]) -> str:
            cand = base.strip() or "Track"
            if cand not in used:
                used.add(cand)
                return cand
            idx = 2
            while f"{cand}_{idx}" in used:
                idx += 1
            out = f"{cand}_{idx}"
            used.add(out)
            return out

        def _register_channel_params(
            ch_el: ET.Element, kind: str, name: str
        ) -> tuple[float, float, bool, bool]:
            vol_db = 0.0
            pan_val = 0.0
            mute = False
            solo = _parse_bool(ch_el.attrib.get("solo"), False)

            vol_el = ch_el.find("Volume")
            if vol_el is not None:
                v_unit = vol_el.attrib.get("unit")
                vol_db = _volume_to_db(
                    _parse_float(
                        vol_el.attrib.get("value"), 0.0 if v_unit == "decibel" else 1.0
                    ),
                    v_unit,
                )
                if "id" in vol_el.attrib:
                    param_id_to_meta[vol_el.attrib["id"]] = (
                        kind,
                        name,
                        "volume",
                        v_unit,
                        None,
                        None,
                        None,
                    )

            pan_el = ch_el.find("Pan")
            if pan_el is not None:
                p_unit = pan_el.attrib.get("unit")
                p_min = (
                    _parse_float(pan_el.attrib.get("min"), 0.0)
                    if "min" in pan_el.attrib
                    else None
                )
                p_max = (
                    _parse_float(pan_el.attrib.get("max"), 1.0)
                    if "max" in pan_el.attrib
                    else None
                )
                pan_val = _normalized_to_pan(
                    _parse_float(
                        pan_el.attrib.get("value"), 0.5 if p_unit != "linear" else 0.0
                    ),
                    p_unit,
                    p_min,
                    p_max,
                )
                if "id" in pan_el.attrib:
                    param_id_to_meta[pan_el.attrib["id"]] = (
                        kind,
                        name,
                        "pan",
                        p_unit,
                        p_min,
                        p_max,
                        None,
                    )

            mute_el = ch_el.find("Mute")
            if mute_el is not None:
                mute = _parse_bool(mute_el.attrib.get("value"), False)
                if "id" in mute_el.attrib:
                    param_id_to_meta[mute_el.attrib["id"]] = (
                        kind,
                        name,
                        "mute",
                        "boolean",
                        None,
                        None,
                        None,
                    )

            sends_el = ch_el.find("Sends")
            if sends_el is not None:
                s_list: list[tuple[str, float, bool, str | None, str | None]] = []
                for s_el in sends_el.findall("Send"):
                    dest_ref = s_el.attrib.get("destination", "")
                    s_type = s_el.attrib.get("type", "post")
                    s_vol_el = s_el.find("Volume")
                    s_unit = (
                        s_vol_el.attrib.get("unit")
                        if s_vol_el is not None
                        else "decibel"
                    )
                    s_vol_id = (
                        s_vol_el.attrib.get("id") if s_vol_el is not None else None
                    )
                    s_db = _volume_to_db(
                        _parse_float(
                            s_vol_el.attrib.get("value")
                            if s_vol_el is not None
                            else None,
                            0.0 if s_unit == "decibel" else 1.0,
                        ),
                        s_unit,
                    )
                    if dest_ref:
                        s_list.append(
                            (dest_ref, s_db, s_type == "pre", s_vol_id, s_unit)
                        )
                if s_list:
                    pending_sends.append((kind, name, s_list))

            return vol_db, pan_val, mute, solo

        def _parse_channel_volume_db(ch_el: ET.Element) -> float | None:
            vol_el = ch_el.find("Volume")
            if vol_el is None:
                return None
            v_unit = vol_el.attrib.get("unit")
            return _volume_to_db(
                _parse_float(
                    vol_el.attrib.get("value"),
                    0.0 if v_unit == "decibel" else 1.0,
                ),
                v_unit,
            )

        def _visit_structure_node(
            el: ET.Element, parent_bus_name: str | None = None
        ) -> None:
            if el.tag == "Channel":
                ch_el = el
                ch_id = ch_el.attrib.get("id", "")
                role = ch_el.attrib.get("role", "regular")
                raw_name = ch_el.attrib.get("name", "Channel")
                if role == "master":
                    if ch_id:
                        channel_id_to_target[ch_id] = ("master", "master")
                    master_vol_db = _parse_channel_volume_db(ch_el)
                    if master_vol_db is not None:
                        session.master_gain_db = master_vol_db
                    m_vol_el = ch_el.find("Volume")
                    if m_vol_el is not None and "id" in m_vol_el.attrib:
                        param_id_to_meta[m_vol_el.attrib["id"]] = (
                            "master",
                            "master",
                            "volume",
                            m_vol_el.attrib.get("unit"),
                            None,
                            None,
                            None,
                        )
                    session.master_fx = _import_fx_chain(
                        ch_el.find("Devices"),
                        "master",
                        report,
                        param_registry=param_id_to_meta,
                        owner_kind="master",
                        raw_owner_name="master",
                    )
                    return
                if role in ("submix", "effect"):
                    bname = _unique_name(raw_name, used_bus_names)
                    vol_db, pan_val, mute, solo = _register_channel_params(
                        ch_el, "bus", bname
                    )
                    fx = _import_fx_chain(
                        ch_el.find("Devices"),
                        f"bus:{bname}",
                        report,
                        param_registry=param_id_to_meta,
                        owner_kind="bus",
                        raw_owner_name=bname,
                    )
                    session.buses[bname] = Bus(
                        name=bname,
                        fx=fx,
                        fader_db=vol_db,
                        pan=pan_val,
                        is_aux=(role == "effect"),
                        mute=mute,
                        solo=solo,
                    )
                    if ch_id:
                        channel_id_to_target[ch_id] = ("bus", bname)
                    pending_destinations.append(
                        ("bus", bname, ch_el.attrib.get("destination"), parent_bus_name)
                    )
                    report.add_converted(f"bus:{bname}({role})")
                return

            if el.tag != "Track":
                return

            t_id = el.attrib.get("id", "")
            track_ch_el = el.find("Channel")
            role = (
                track_ch_el.attrib.get("role", "regular")
                if track_ch_el is not None
                else "regular"
            )
            raw_name = (
                el.attrib.get("name")
                or (track_ch_el.attrib.get("name") if track_ch_el is not None else None)
                or "Track"
            )
            ch_id = track_ch_el.attrib.get("id", "") if track_ch_el is not None else ""

            if role == "master":
                if ch_id:
                    channel_id_to_target[ch_id] = ("master", "master")
                if t_id:
                    track_id_to_target[t_id] = ("master", "master")
                if track_ch_el is not None:
                    master_vol_db = _parse_channel_volume_db(track_ch_el)
                    if master_vol_db is not None:
                        session.master_gain_db = master_vol_db
                    m_vol_el = track_ch_el.find("Volume")
                    if m_vol_el is not None and "id" in m_vol_el.attrib:
                        param_id_to_meta[m_vol_el.attrib["id"]] = (
                            "master",
                            "master",
                            "volume",
                            m_vol_el.attrib.get("unit"),
                            None,
                            None,
                            None,
                        )
                    session.master_fx = _import_fx_chain(
                        track_ch_el.find("Devices"),
                        "master",
                        report,
                        param_registry=param_id_to_meta,
                        owner_kind="master",
                        raw_owner_name="master",
                    )
                for child_track in el.findall("Track"):
                    _visit_structure_node(child_track, parent_bus_name=None)
                return

            if role in ("submix", "effect"):
                bname = _unique_name(raw_name, used_bus_names)
                vol_db, pan_val, mute, solo = (
                    _register_channel_params(track_ch_el, "bus", bname)
                    if track_ch_el is not None
                    else (0.0, 0.0, False, False)
                )
                fx = (
                    _import_fx_chain(
                        track_ch_el.find("Devices"),
                        f"bus:{bname}",
                        report,
                        param_registry=param_id_to_meta,
                        owner_kind="bus",
                        raw_owner_name=bname,
                    )
                    if track_ch_el is not None
                    else None
                )
                session.buses[bname] = Bus(
                    name=bname,
                    fx=fx,
                    fader_db=vol_db,
                    pan=pan_val,
                    is_aux=(role == "effect"),
                    mute=mute,
                    solo=solo,
                )
                if ch_id:
                    channel_id_to_target[ch_id] = ("bus", bname)
                if t_id:
                    track_id_to_target[t_id] = ("bus", bname)
                pending_destinations.append(
                    (
                        "bus",
                        bname,
                        track_ch_el.attrib.get("destination")
                        if track_ch_el is not None
                        else None,
                        parent_bus_name,
                    )
                )
                report.add_converted(f"bus:{bname}({role})")
                for child_track in el.findall("Track"):
                    _visit_structure_node(child_track, parent_bus_name=bname)
                return

            # Regular track
            tname = _unique_name(raw_name, used_track_names)
            vol_db, pan_val, mute, solo = (
                _register_channel_params(track_ch_el, "track", tname)
                if track_ch_el is not None
                else (0.0, 0.0, False, False)
            )
            fx = (
                _import_fx_chain(
                    track_ch_el.find("Devices"),
                    tname,
                    report,
                    param_registry=param_id_to_meta,
                    owner_kind="track",
                    raw_owner_name=tname,
                )
                if track_ch_el is not None
                else None
            )
            session.tracks[tname] = Track(
                name=tname,
                fader_db=vol_db,
                pan=pan_val,
                fx=fx,
                mute=mute,
                solo=solo,
            )
            session.playlist.clips_by_track[tname] = []
            if ch_id:
                channel_id_to_target[ch_id] = ("track", tname)
            if t_id:
                track_id_to_target[t_id] = ("track", tname)
            pending_destinations.append(
                (
                    "track",
                    tname,
                    track_ch_el.attrib.get("destination")
                    if track_ch_el is not None
                    else None,
                    parent_bus_name,
                )
            )
            report.add_converted(f"track:{tname}")
            for child_track in el.findall("Track"):
                _visit_structure_node(child_track, parent_bus_name=parent_bus_name)

        structure_el = proj_root.find("Structure")
        if structure_el is not None:
            for child in list(structure_el):
                _visit_structure_node(child)

        # Resolve destinations and sends now that all channel IDs are registered
        for kind, name, dest_ref, fallback_bus in pending_destinations:
            resolved_bus: str | None = None
            if dest_ref and dest_ref in channel_id_to_target:
                d_kind, d_name = channel_id_to_target[dest_ref]
                if d_kind == "bus":
                    resolved_bus = d_name
                elif d_kind == "master":
                    resolved_bus = "master"
            elif fallback_bus:
                resolved_bus = fallback_bus

            if kind == "track":
                session.tracks[name].bus = resolved_bus or "master"
            elif kind == "bus" and resolved_bus and resolved_bus != "master":
                session.buses[name].output_bus = resolved_bus

        for kind, name, s_list in pending_sends:
            target_obj: Track | Bus = (
                session.tracks[name] if kind == "track" else session.buses[name]
            )
            routes: dict[str, SendRoute] = {}
            for dest_ref, s_db, pre_fader, s_vol_id, s_unit in s_list:
                if dest_ref in channel_id_to_target:
                    d_kind, d_name = channel_id_to_target[dest_ref]
                    if d_kind == "bus":
                        routes[d_name] = SendRoute(
                            target=d_name, gain_db=s_db, pre_fader=pre_fader
                        )
                        if s_vol_id:
                            param_id_to_meta[s_vol_id] = (
                                kind,
                                name,
                                "send",
                                s_unit,
                                None,
                                None,
                                d_name,
                            )
                        report.add_converted(
                            f"send:{name}->{d_name}({'pre' if pre_fader else 'post'})"
                        )
                        continue
                report.add_dropped(
                    "routing",
                    f"{name}->send:{dest_ref}",
                    "Send destination channel could not be resolved to a Bus.",
                )
            target_obj.sends = dict[str, float | SendRoute](routes)

        # <Arrangement>: Clips, Automation, Markers
        max_beat = 0.0
        cumulative_audio_samples = 0
        extracted_audio_cache: dict[str, AudioBuffer] = {}

        def _load_embedded_audio(
            file_el: ET.Element, context: str
        ) -> AudioBuffer | None:
            nonlocal cumulative_audio_samples
            if _parse_bool(file_el.attrib.get("external"), False):
                report.add_dropped(
                    "audio",
                    context,
                    f"External audio file reference '{file_el.attrib.get('path', '')}' rejected for security.",
                )
                return None
            raw_path = file_el.attrib.get("path", "")
            try:
                norm_path = _validate_zip_member_path(raw_path)
            except ValueError as exc:
                raise ParameterValidationError(
                    f"Unsafe audio file reference in project.xml ({context}): {exc}"
                ) from exc
            if norm_path in extracted_audio_cache:
                return extracted_audio_cache[norm_path]
            if norm_path not in validated_members:
                report.add_dropped(
                    "audio",
                    context,
                    f"Referenced audio file '{norm_path}' not found in .dawproject archive.",
                )
                return None
            remaining_samples = _MAX_AUDIO_TOTAL_SAMPLES - cumulative_audio_samples
            if remaining_samples <= 0:
                raise ParameterValidationError(
                    f"Archive '{archive_path}' cumulative decoded audio exceeds "
                    f"maximum allowed limit ({_MAX_AUDIO_TOTAL_SAMPLES} samples at "
                    f"{SAMPLE_RATE} Hz)."
                )
            per_clip_limit = min(_MAX_AUDIO_CLIP_SAMPLES, remaining_samples)
            buf = AudioBuffer.load_wav_bytes(
                _safe_read(norm_path),
                max_samples=per_clip_limit,
                name=Path(norm_path).name,
            )
            cumulative_audio_samples += buf.num_samples
            if cumulative_audio_samples > _MAX_AUDIO_TOTAL_SAMPLES:
                raise ParameterValidationError(
                    f"Archive '{archive_path}' cumulative decoded audio exceeds "
                    f"maximum allowed limit ({_MAX_AUDIO_TOTAL_SAMPLES} samples at "
                    f"{SAMPLE_RATE} Hz)."
                )
            extracted_audio_cache[norm_path] = buf
            return buf

        def _import_clip(
            clip_el: ET.Element,
            track_name: str,
            inherited_unit: str | None,
        ) -> None:
            nonlocal max_beat
            unit = inherited_unit or "beats"
            start_raw = max(0.0, _parse_float(clip_el.attrib.get("time"), 0.0))
            start_beat = _time_to_beats(
                start_raw, unit, tl, context=f"Clip({track_name}).time"
            )
            dur_attr = clip_el.attrib.get("duration")
            dur_beats: float | None = None
            if dur_attr is not None:
                d_raw = _parse_float(dur_attr, 0.0)
                if d_raw > 0.0:
                    if unit == "seconds":
                        _validate_seconds_bound(d_raw, f"Clip({track_name}).duration")
                        _validate_seconds_bound(
                            start_raw + d_raw, f"Clip({track_name}).end"
                        )
                        end_beat = _validate_beat_bound(
                            tl.seconds_to_beats(start_raw + d_raw),
                            f"Clip({track_name}).end",
                        )
                        dur_beats = max(1e-4, end_beat - start_beat)
                    else:
                        dur_beats = _validate_beat_bound(
                            d_raw, f"Clip({track_name}).duration"
                        )
                        _validate_beat_bound(
                            start_beat + dur_beats, f"Clip({track_name}).end"
                        )
            mute = not _parse_bool(clip_el.attrib.get("enable"), True)
            content_unit = clip_el.attrib.get("contentTimeUnit") or "beats"
            clip_name = clip_el.attrib.get("name", track_name)

            children = list(clip_el)
            if not children:
                return
            child = children[0]

            if child.tag in ("Notes", "Lanes"):
                notes, ccs, bends = _parse_notes_and_expressions(
                    child, content_unit, tl
                )
                if not notes and not ccs and not bends:
                    return
                play_start_attr = clip_el.attrib.get("playStart")
                play_stop_attr = clip_el.attrib.get("playStop")
                offset_beats = 0.0
                eff_len_beats = dur_beats
                if play_start_attr is not None:
                    ps_raw = max(0.0, _parse_float(play_start_attr, 0.0))
                    offset_beats = _time_to_beats(
                        ps_raw,
                        content_unit,
                        tl,
                        context=f"Clip({clip_name}).playStart",
                    )
                if play_stop_attr is not None:
                    pe_raw = max(0.0, _parse_float(play_stop_attr, 0.0))
                    pe_beats = _time_to_beats(
                        pe_raw,
                        content_unit,
                        tl,
                        context=f"Clip({clip_name}).playStop",
                    )
                    if pe_beats > offset_beats:
                        eff_len_beats = pe_beats - offset_beats
                pat_len: float | None = None
                if offset_beats <= 0.0 and play_stop_attr is None:
                    pat_len = dur_beats
                pat = Pattern(
                    notes=notes,
                    cc_events=ccs,
                    pitch_bends=bends,
                    name=clip_name,
                    length_beats=pat_len,
                )
                pclip = PatternClip(
                    pattern=pat,
                    start_beat=start_beat,
                    offset_beats=offset_beats,
                    length_beats=eff_len_beats,
                    mute=mute,
                )
                _validate_beat_bound(pclip.end_beat, f"PatternClip({track_name}).end")
                session.tracks[track_name].clips.append(pclip)
                session.playlist.clips_by_track[track_name].append(pclip)
                max_beat = max(max_beat, pclip.end_beat)
                report.add_converted(f"midi_clip:{track_name}@{start_beat}")
            elif child.tag in ("Audio", "Warps"):
                warp_markers: list[tuple[float, float]] | None = None
                beat_warp_markers: list[tuple[float, float]] | None = None
                follow_tempo = False
                if child.tag == "Warps":
                    audio_el = child.find("Audio")
                    warps = child.findall("Warp")
                    warp_time_unit = child.attrib.get("timeUnit", "seconds")
                    warp_content_unit = child.attrib.get("contentTimeUnit", "seconds")
                    parsed_warps: list[tuple[float, float]] = []
                    for w in warps:
                        c_time = _parse_float(w.attrib.get("contentTime"), 0.0)
                        d_time = _parse_float(w.attrib.get("time"), 0.0)
                        if warp_content_unit == "beats":
                            c_time = tl.beats_to_seconds(c_time)
                        d_sec = (
                            tl.beats_to_seconds(d_time)
                            if warp_time_unit == "beats"
                            else d_time
                        )
                        if (
                            c_time < 0.0
                            or d_time < 0.0
                            or c_time > _MAX_WARP_SECONDS
                            or d_sec > _MAX_WARP_SECONDS
                        ):
                            raise ParameterValidationError(
                                f"Warp marker ({c_time}s -> {d_time}) in clip "
                                f"'{clip_name}' exceeds maximum allowed warp duration "
                                f"({_MAX_WARP_SECONDS}s)."
                            )
                        parsed_warps.append((c_time, d_time))
                    if len(parsed_warps) >= 2:
                        if warp_time_unit == "beats":
                            beat_warp_markers = parsed_warps
                            follow_tempo = True
                        else:
                            warp_markers = parsed_warps
                else:
                    audio_el = child
                if audio_el is None:
                    return
                file_el = audio_el.find("File")
                if file_el is None:
                    return
                buf = _load_embedded_audio(file_el, f"{track_name}:{clip_name}")
                if buf is None:
                    return

                play_start = max(
                    0.0, _parse_float(clip_el.attrib.get("playStart"), 0.0)
                )
                _validate_seconds_bound(play_start, f"Clip({clip_name}).playStart")
                play_stop_attr = clip_el.attrib.get("playStop")
                play_stop: float | None = None
                if play_stop_attr is not None:
                    cand_stop = _parse_float(play_stop_attr, buf.duration_seconds)
                    _validate_seconds_bound(
                        max(0.0, cand_stop), f"Clip({clip_name}).playStop"
                    )
                    if cand_stop > play_start:
                        play_stop = cand_stop

                fade_unit = clip_el.attrib.get("fadeTimeUnit", "seconds")
                fin_raw = max(0.0, _parse_float(clip_el.attrib.get("fadeInTime"), 0.0))
                fout_raw = max(
                    0.0, _parse_float(clip_el.attrib.get("fadeOutTime"), 0.0)
                )
                if fade_unit == "beats":
                    _validate_beat_bound(fin_raw, f"Clip({clip_name}).fadeInTime")
                    _validate_beat_bound(fout_raw, f"Clip({clip_name}).fadeOutTime")
                    fin_ms = tl.beats_to_seconds(fin_raw) * 1000.0
                    fout_ms = tl.beats_to_seconds(fout_raw) * 1000.0
                else:
                    _validate_seconds_bound(fin_raw, f"Clip({clip_name}).fadeInTime")
                    _validate_seconds_bound(fout_raw, f"Clip({clip_name}).fadeOutTime")
                    fin_ms = fin_raw * 1000.0
                    fout_ms = fout_raw * 1000.0

                loop_start_attr = clip_el.attrib.get("loopStart")
                loop_end_attr = clip_el.attrib.get("loopEnd")
                loop_enabled = False
                loop_start_beats: float | None = None
                loop_end_beats: float | None = None
                if loop_start_attr is not None or loop_end_attr is not None:
                    ls_raw = max(
                        0.0,
                        _parse_float(loop_start_attr, play_start)
                        if loop_start_attr is not None
                        else play_start,
                    )
                    le_default = (
                        play_stop if play_stop is not None else buf.duration_seconds
                    )
                    le_raw = max(
                        0.0,
                        _parse_float(loop_end_attr, le_default)
                        if loop_end_attr is not None
                        else le_default,
                    )
                    if content_unit == "beats":
                        _validate_beat_bound(ls_raw, f"Clip({clip_name}).loopStart")
                        _validate_beat_bound(le_raw, f"Clip({clip_name}).loopEnd")
                        if le_raw > ls_raw:
                            loop_enabled = True
                            loop_start_beats = ls_raw
                            loop_end_beats = le_raw
                    else:
                        _validate_seconds_bound(ls_raw, f"Clip({clip_name}).loopStart")
                        _validate_seconds_bound(le_raw, f"Clip({clip_name}).loopEnd")
                        if le_raw > ls_raw:
                            loop_enabled = True
                            c_start_sec = tl.beats_to_seconds(start_beat)
                            ls_rel = max(0.0, ls_raw - play_start)
                            le_rel = max(ls_rel, le_raw - play_start)
                            loop_start_beats = max(
                                0.0,
                                tl.seconds_to_beats(c_start_sec + ls_rel) - start_beat,
                            )
                            loop_end_beats = max(
                                loop_start_beats,
                                tl.seconds_to_beats(c_start_sec + le_rel) - start_beat,
                            )

                aclip = AudioClip(
                    source=buf,
                    start_beat=start_beat,
                    trim_start_sec=play_start,
                    trim_end_sec=play_stop,
                    fade_in_ms=fin_ms,
                    fade_out_ms=fout_ms,
                    mute=mute,
                    length_beats=dur_beats,
                    loop=loop_enabled,
                    loop_start_beats=loop_start_beats,
                    loop_end_beats=loop_end_beats,
                    warp_markers=warp_markers,
                    beat_warp_markers=beat_warp_markers,
                    follow_tempo=follow_tempo,
                )
                clip_end_beat = _validate_beat_bound(
                    aclip.end_beat_for(tl), f"AudioClip({clip_name}).end"
                )
                session.tracks[track_name].clips.append(aclip)
                session.playlist.clips_by_track[track_name].append(aclip)
                max_beat = max(max_beat, clip_end_beat)
                report.add_converted(f"audio_clip:{track_name}@{start_beat}")

        def _import_points_lane(pts_el: ET.Element, inherited_unit: str | None) -> None:
            nonlocal max_beat
            from vibewhl.assembly._session_models import ModulationRoute

            target_el = pts_el.find("Target")
            if target_el is None:
                return
            param_ref = target_el.attrib.get("parameter")
            if not param_ref or param_ref not in param_id_to_meta:
                report.add_dropped(
                    "automation",
                    f"Points(parameter={param_ref})",
                    "Automation lane targets an unmapped parameter.",
                )
                return
            kind, owner_name, ptype, p_unit, p_min, p_max, extra = param_id_to_meta[
                param_ref
            ]
            lane_unit = pts_el.attrib.get("timeUnit") or inherited_unit or "beats"
            val_unit = pts_el.attrib.get("unit") or p_unit

            points: list[AutomationPoint] = []
            interps: set[str] = set()
            for bp in pts_el.findall("BoolPoint"):
                t_raw = max(0.0, _parse_float(bp.attrib.get("time"), 0.0))
                beat = _time_to_beats(t_raw, lane_unit, tl)
                bval = 1.0 if _parse_bool(bp.attrib.get("value"), False) else 0.0
                points.append(AutomationPoint(beat=beat, value=bval, curve="step"))
                interps.add("hold")
                max_beat = max(max_beat, beat)

            for rp in pts_el.findall("RealPoint"):
                t_raw = max(0.0, _parse_float(rp.attrib.get("time"), 0.0))
                beat = _time_to_beats(t_raw, lane_unit, tl)
                v_raw = _parse_float(rp.attrib.get("value"), 0.0)
                if ptype in ("volume", "send"):
                    val = _volume_to_db(v_raw, val_unit)
                elif ptype == "pan":
                    val = _normalized_to_pan(v_raw, val_unit, p_min, p_max)
                elif ptype == "mute":
                    val = 1.0 if v_raw >= 0.5 else 0.0
                elif ptype == "fx":
                    _st_idx, pname = extra
                    if pname in ("attack_ms", "release_ms") and val_unit == "seconds":
                        val = v_raw * 1000.0
                    else:
                        val = v_raw
                else:
                    val = v_raw
                interp_raw = (
                    (rp.attrib.get("interpolation") or "linear").strip().lower()
                )
                pt_curve: Literal["step", "linear"] = (
                    "step" if (interp_raw == "hold" or ptype == "mute") else "linear"
                )
                points.append(AutomationPoint(beat=beat, value=val, curve=pt_curve))
                interps.add("hold" if pt_curve == "step" else interp_raw)
                max_beat = max(max_beat, beat)

            if not points:
                return
            points.sort(key=lambda p: p.beat)
            curve: Literal["step", "linear"] = (
                "step" if interps == {"hold"} else "linear"
            )
            lane = AutomationLane(points=points, curve=curve)
            if ptype == "volume" and kind in ("track", "bus"):
                owner_obj: Track | Bus = (
                    session.tracks[owner_name]
                    if kind == "track"
                    else session.buses[owner_name]
                )
                owner_obj.volume_automation = lane
                report.add_converted(f"automation:{owner_name}.volume_automation")
            elif ptype == "volume" and kind == "master":
                session.modulations.append(
                    ModulationRoute(
                        target="master.gain_db",
                        source=lane,
                        depth=1.0,
                        mode="replace",
                    )
                )
                report.add_converted("automation:master.gain_db")
            elif ptype == "pan" and kind in ("track", "bus"):
                owner_obj = (
                    session.tracks[owner_name]
                    if kind == "track"
                    else session.buses[owner_name]
                )
                owner_obj.pan_automation = lane
                report.add_converted(f"automation:{owner_name}.pan_automation")
            elif ptype == "mute" and kind in ("track", "bus"):
                owner_obj = (
                    session.tracks[owner_name]
                    if kind == "track"
                    else session.buses[owner_name]
                )
                owner_obj.mute_automation = lane
                report.add_converted(f"automation:{owner_name}.mute_automation")
            elif ptype == "send" and kind in ("track", "bus"):
                dest_bus = str(extra)
                prefix = (
                    f"track:{owner_name}" if kind == "track" else f"bus:{owner_name}"
                )
                session.modulations.append(
                    ModulationRoute(
                        target=f"{prefix}.send:{dest_bus}",
                        source=lane,
                        depth=1.0,
                        mode="replace",
                    )
                )
                report.add_converted(f"automation:{prefix}.send:{dest_bus}")
            elif ptype == "fx":
                st_idx, pname = extra
                if kind == "master":
                    target_str = f"master.fx:{st_idx}.{pname}"
                elif kind == "bus":
                    target_str = f"bus:{owner_name}.fx:{st_idx}.{pname}"
                else:
                    target_str = f"track:{owner_name}.fx:{st_idx}.{pname}"
                session.modulations.append(
                    ModulationRoute(
                        target=target_str,
                        source=lane,
                        depth=1.0,
                        mode="replace",
                    )
                )
                report.add_converted(f"automation:{target_str}")

        def _walk_lanes(
            el: ET.Element,
            inherited_track: str | None,
            inherited_unit: str | None,
        ) -> None:
            nonlocal max_beat
            unit = el.attrib.get("timeUnit") or inherited_unit or "beats"
            trk_ref = el.attrib.get("track")
            cur_track = inherited_track
            if trk_ref and trk_ref in track_id_to_target:
                t_kind, t_name = track_id_to_target[trk_ref]
                if t_kind == "track":
                    cur_track = t_name

            if el.tag == "Lanes":
                for child in list(el):
                    _walk_lanes(child, cur_track, unit)
            elif el.tag == "Clips":
                if cur_track and cur_track in session.tracks:
                    for clip_el in el.findall("Clip"):
                        _import_clip(clip_el, cur_track, unit)
            elif el.tag == "Points":
                _import_points_lane(el, unit)
            elif el.tag == "Notes" and cur_track and cur_track in session.tracks:
                notes, ccs, bends = _parse_notes_and_expressions(el, unit, tl)
                if notes or ccs or bends:
                    pat = Pattern(notes=notes, cc_events=ccs, pitch_bends=bends)
                    pclip = PatternClip(pattern=pat, start_beat=0.0)
                    session.tracks[cur_track].clips.append(pclip)
                    session.playlist.clips_by_track[cur_track].append(pclip)
                    max_beat = max(max_beat, pclip.end_beat)

        if arrangement_el is not None:
            root_lanes = arrangement_el.find("Lanes")
            if root_lanes is not None:
                _walk_lanes(
                    root_lanes, None, root_lanes.attrib.get("timeUnit", "beats")
                )

            markers_el = arrangement_el.find("Markers")
            if markers_el is not None:
                m_unit = markers_el.attrib.get("timeUnit", "beats")
                raw_markers: list[tuple[float, str]] = []
                for m_el in markers_el.findall("Marker"):
                    m_beat = _time_to_beats(
                        max(0.0, _parse_float(m_el.attrib.get("time"), 0.0)),
                        m_unit,
                        tl,
                    )
                    raw_markers.append((m_beat, m_el.attrib.get("name", "Section")))
                raw_markers.sort(key=lambda item: item[0])
                used_sec_names: set[str] = set()
                for idx, (m_beat, m_name) in enumerate(raw_markers):
                    next_beat = (
                        raw_markers[idx + 1][0]
                        if idx + 1 < len(raw_markers)
                        else max(m_beat + beats_per_bar, max_beat)
                    )
                    sec_len = max(0.25, next_beat - m_beat)
                    sec_name = _unique_name(m_name, used_sec_names)
                    session.playlist.sections.add_section(
                        name=sec_name, start_beat=m_beat, length_beats=sec_len
                    )
                if raw_markers:
                    report.add_converted(f"markers:{len(raw_markers)}")

        # Compute session length in bars from imported content
        for sec in session.playlist.sections.sections:
            max_beat = max(max_beat, sec.end_beat)
        if tempo_points:
            max_beat = max(max_beat, max(b for b, _ in tempo_points))
        if meter_map is not None and meter_map.changes:
            last_mc = meter_map.changes[-1]
            max_beat = max(
                max_beat,
                meter_map.bar_start_beat(last_mc.bar) + last_mc.beats_per_bar,
            )
        _validate_beat_bound(max_beat, "Session.length")
        if max_beat > 0.0:
            if meter_map is not None:
                end_bar, rem = meter_map.beats_to_bar_beat(max_beat)
                session.bars = float(end_bar + (1 if rem > _BAR_BEAT_EPS else 0))
            else:
                effective_max_beat = max(0.0, max_beat - _BAR_BEAT_EPS)
                session.bars = float(
                    math.ceil(effective_max_beat / float(beats_per_bar))
                )
            session.bars = max(1.0, session.bars)
        if session.bars > _MAX_SESSION_BARS:
            raise ParameterValidationError(
                f"Imported session length ({session.bars} bars) exceeds maximum "
                f"allowed limit ({_MAX_SESSION_BARS} bars)."
            )
        effective_max_samples = min(
            _MAX_SESSION_SAMPLES, round(_MAX_SESSION_SECONDS * SAMPLE_RATE)
        )
        if session.total_samples > effective_max_samples:
            raise ParameterValidationError(
                f"Imported session duration ({session.total_samples} samples / "
                f"{session.total_samples / SAMPLE_RATE:.1f}s) exceeds maximum "
                f"allowed limit ({effective_max_samples} samples / "
                f"{effective_max_samples / SAMPLE_RATE:.1f}s)."
            )

        # Restore vibewhl sidecar extensions when present (bounded read + atomic validation)
        if _VIBEWHL_SIDECAR_PATH in validated_members:
            sidecar_bytes = _safe_read(
                _VIBEWHL_SIDECAR_PATH, max_bytes=_MAX_SIDECAR_BYTES
            )
            try:
                parsed_sidecar = _parse_vibewhl_sidecar(sidecar_bytes)
            except (ValueError, TypeError) as exc:
                report.add_dropped(
                    "sidecar",
                    _VIBEWHL_SIDECAR_PATH,
                    f"{exc} Falling back to standard project.xml import.",
                )
            else:
                for track_name, (trim_db, fader_db) in parsed_sidecar["tracks"].items():
                    if track_name in session.tracks:
                        session.tracks[track_name].trim_db = trim_db
                        session.tracks[track_name].fader_db = fader_db
                        report.add_converted(f"sidecar:track_gain:{track_name}")
                for bus_name, (trim_db, fader_db) in parsed_sidecar["buses"].items():
                    if bus_name in session.buses:
                        session.buses[bus_name].trim_db = trim_db
                        session.buses[bus_name].fader_db = fader_db
                        report.add_converted(f"sidecar:bus_gain:{bus_name}")
                if parsed_sidecar["sections"]:
                    session.playlist.sections.sections = list(
                        parsed_sidecar["sections"]
                    )
                    report.add_converted(
                        f"sidecar:sections:{len(parsed_sidecar['sections'])}"
                    )
                if parsed_sidecar["chord_blocks"]:
                    session.playlist.chord_lane.blocks = list(
                        parsed_sidecar["chord_blocks"]
                    )
                    report.add_converted(
                        f"sidecar:chord_lane:{len(parsed_sidecar['chord_blocks'])}"
                    )
                if parsed_sidecar["key_markers"]:
                    session.playlist.key_map.markers = list(
                        parsed_sidecar["key_markers"]
                    )
                    report.add_converted(
                        f"sidecar:key_map:{len(parsed_sidecar['key_markers'])}"
                    )
                sidecar_markers = parsed_sidecar.get("markers", [])
                if isinstance(sidecar_markers, list) and sidecar_markers:
                    from vibewhl.core.playlist import Marker

                    session.playlist.markers.markers = [
                        Marker(
                            beat=float(m["beat"]),
                            name=str(m.get("name", "Marker")),
                            color=str(m.get("color", "")),
                            comment=str(m.get("comment", "")),
                        )
                        for m in sidecar_markers
                        if isinstance(m, dict) and "beat" in m
                    ]
                    session.playlist.markers.markers.sort(key=lambda m: float(m.beat))
                    report.add_converted(
                        f"sidecar:markers:{len(session.playlist.markers.markers)}"
                    )
                if parsed_sidecar["bars"] is not None:
                    candidate_bars = float(parsed_sidecar["bars"])
                    if candidate_bars > _MAX_SESSION_BARS:
                        raise ParameterValidationError(
                            f"Sidecar session length ({candidate_bars} bars) exceeds maximum "
                            f"allowed limit ({_MAX_SESSION_BARS} bars)."
                        )
                    candidate_samples = session.timeline.bars_to_samples(candidate_bars)
                    if candidate_samples > effective_max_samples:
                        raise ParameterValidationError(
                            f"Sidecar session duration ({candidate_samples} samples / "
                            f"{candidate_samples / SAMPLE_RATE:.1f}s) exceeds maximum "
                            f"allowed limit ({effective_max_samples} samples / "
                            f"{effective_max_samples / SAMPLE_RATE:.1f}s)."
                        )
                    session.bars = candidate_bars
                    report.add_converted(f"sidecar:bars:{session.bars:g}")
                # Restore v2 sidecar extensions (vca_groups, take_lanes, send_options, fx_racks, drum_kit_multi_out)
                for vca_entry in parsed_sidecar.get("vca_groups", []):
                    if isinstance(vca_entry, dict) and vca_entry.get("name"):
                        members = [
                            m
                            for m in vca_entry.get("members", [])
                            if m in session.tracks or m in session.buses
                        ]
                        if members:
                            session.add_vca_group(
                                str(vca_entry["name"]),
                                members,
                                fader_db=float(vca_entry.get("fader_db", 0.0)),
                                mute=bool(vca_entry.get("mute", False)),
                                solo=bool(vca_entry.get("solo", False)),
                            )
                            report.add_converted(
                                f"sidecar:vca_group:{vca_entry['name']}"
                            )
                from vibewhl.core.comping import CompRegion, TakeLane

                def _rebase_sidecar_media_paths(obj: Any, media_root: Path) -> Any:
                    if isinstance(obj, str) and obj.startswith(_VIBEWHL_MEDIA_PREFIX):
                        candidate = (media_root / obj).resolve()
                        if candidate.is_relative_to(media_root) and candidate.is_file():
                            return str(candidate)
                        return obj
                    if isinstance(obj, dict):
                        return {
                            k: _rebase_sidecar_media_paths(v, media_root)
                            for k, v in obj.items()
                        }
                    if isinstance(obj, list):
                        return [_rebase_sidecar_media_paths(v, media_root) for v in obj]
                    return obj

                for t_name, tl_data in parsed_sidecar.get("take_lanes", {}).items():
                    if t_name in session.tracks and isinstance(tl_data, dict):
                        restored_takes: list[AudioClip | PatternClip] = []
                        for take_entry in tl_data.get("takes", []):
                            if not isinstance(take_entry, dict):
                                continue
                            if take_entry.get("kind") == "midi" and isinstance(
                                take_entry.get("pattern"), dict
                            ):
                                p_data = take_entry["pattern"]
                                pat = Pattern(
                                    name=str(p_data.get("name", "")),
                                    notes=[
                                        NoteEvent(**n)
                                        for n in p_data.get("notes", [])
                                        if isinstance(n, dict)
                                    ],
                                    cc_events=[
                                        CCEvent(**c)
                                        for c in p_data.get("cc_events", [])
                                        if isinstance(c, dict)
                                    ],
                                    pitch_bends=[
                                        PitchBendEvent(**pb)
                                        for pb in p_data.get("pitch_bends", [])
                                        if isinstance(pb, dict)
                                    ],
                                    length_beats=None
                                    if p_data.get("length_beats") is None
                                    else float(p_data["length_beats"]),
                                )
                                raw_km = str(take_entry.get("key_mode", "snap"))
                                km_val: Literal["snap", "transpose"] = (
                                    "transpose" if raw_km == "transpose" else "snap"
                                )
                                restored_takes.append(
                                    PatternClip(
                                        pattern=pat,
                                        start_beat=float(
                                            take_entry.get("start_beat", 0.0)
                                        ),
                                        length_beats=None
                                        if take_entry.get("length_beats") is None
                                        else float(take_entry["length_beats"]),
                                        offset_beats=float(
                                            take_entry.get("offset_beats", 0.0)
                                        ),
                                        transpose=int(take_entry.get("transpose", 0)),
                                        gain_db=float(take_entry.get("gain_db", 0.0)),
                                        mute=bool(take_entry.get("mute", False)),
                                        follow_chords=bool(
                                            take_entry.get("follow_chords", False)
                                        ),
                                        follow_key=bool(
                                            take_entry.get("follow_key", False)
                                        ),
                                        key_mode=km_val,
                                        seed=int(take_entry.get("seed", 0)),
                                        track_lane=take_entry.get("track_lane"),
                                    )
                                )
                                continue
                            m_path = take_entry.get("media_path")
                            if not isinstance(m_path, str) or not m_path.startswith(
                                _VIBEWHL_MEDIA_PREFIX
                            ):
                                continue
                            try:
                                norm_m_path = _validate_zip_member_path(m_path)
                            except ValueError:
                                continue
                            if norm_m_path not in validated_members:
                                continue
                            remaining_take_samples = (
                                _MAX_AUDIO_TOTAL_SAMPLES - cumulative_audio_samples
                            )
                            if remaining_take_samples <= 0:
                                raise ParameterValidationError(
                                    f"Archive '{archive_path}' cumulative decoded audio exceeds "
                                    f"maximum allowed limit ({_MAX_AUDIO_TOTAL_SAMPLES} samples at "
                                    f"{SAMPLE_RATE} Hz)."
                                )
                            take_limit = min(
                                _MAX_AUDIO_CLIP_SAMPLES, remaining_take_samples
                            )
                            take_buf = AudioBuffer.load_wav_bytes(
                                _safe_read(norm_m_path),
                                max_samples=take_limit,
                                name=Path(norm_m_path).name,
                            )
                            cumulative_audio_samples += take_buf.num_samples
                            raw_fc = str(take_entry.get("fade_curve", "cosine"))
                            fade_curve: Literal[
                                "cosine", "linear", "equal_power", "exp"
                            ] = (
                                raw_fc  # type: ignore[assignment]
                                if raw_fc in ("cosine", "linear", "equal_power", "exp")
                                else "cosine"
                            )
                            restored_takes.append(
                                AudioClip(
                                    source=take_buf,
                                    start_beat=float(take_entry.get("start_beat", 0.0)),
                                    length_beats=None
                                    if take_entry.get("length_beats") is None
                                    else float(take_entry["length_beats"]),
                                    trim_start_sec=float(
                                        take_entry.get("trim_start_sec", 0.0)
                                    ),
                                    trim_end_sec=None
                                    if take_entry.get("trim_end_sec") is None
                                    else float(take_entry["trim_end_sec"]),
                                    gain_db=float(take_entry.get("gain_db", 0.0)),
                                    pan=float(take_entry.get("pan", 0.0)),
                                    fade_in_ms=float(take_entry.get("fade_in_ms", 2.0)),
                                    fade_out_ms=float(
                                        take_entry.get("fade_out_ms", 4.0)
                                    ),
                                    fade_curve=fade_curve,
                                    mute=bool(take_entry.get("mute", False)),
                                    pitch_semitones=float(
                                        take_entry.get("pitch_semitones", 0.0)
                                    ),
                                    warp_mode=str(
                                        take_entry.get("warp_mode", "complex")
                                    ),
                                )
                            )
                        regions = [
                            CompRegion(
                                start_beat=float(cr["start_beat"]),
                                end_beat=float(cr["end_beat"]),
                                take_index=int(cr["take_index"]),
                                crossfade_ms=None
                                if cr.get("crossfade_ms") is None
                                else float(cr["crossfade_ms"]),
                                gain_db=float(cr.get("gain_db", 0.0)),
                                mute=bool(cr.get("mute", False)),
                            )
                            for cr in tl_data.get("comp_regions", [])
                            if isinstance(cr, dict)
                            and "start_beat" in cr
                            and "end_beat" in cr
                            and "take_index" in cr
                        ]
                        invalid_refs = [
                            cr.take_index
                            for cr in regions
                            if cr.take_index >= len(restored_takes)
                        ]
                        if regions and invalid_refs:
                            report.add_dropped(
                                "take_lane",
                                t_name,
                                (
                                    f"Quarantined TakeLane '{t_name}' from sidecar v{parsed_sidecar['schema_version']}: "
                                    f"comp_regions reference missing take indices {sorted(set(invalid_refs))} "
                                    f"(available takes: {len(restored_takes)})."
                                ),
                            )
                            continue
                        lane = TakeLane(
                            name=str(tl_data.get("name", t_name)),
                            takes=restored_takes,
                            comp_regions=regions,
                            default_crossfade_ms=float(
                                tl_data.get("default_crossfade_ms", 10.0)
                            ),
                            mute=bool(tl_data.get("mute", False)),
                        )
                        session.playlist.take_lanes[t_name] = lane
                        report.add_converted(f"sidecar:take_lanes:{t_name}")

                sidecar_instruments = parsed_sidecar.get("instruments", {})
                if isinstance(sidecar_instruments, dict) and sidecar_instruments:
                    with tempfile.TemporaryDirectory(
                        prefix="vibewhl-dawproject-media-"
                    ) as media_tmpdir:
                        media_root = Path(media_tmpdir).resolve()
                        for member_name in validated_members:
                            if member_name.startswith(
                                _VIBEWHL_MEDIA_PREFIX
                            ) and not member_name.endswith("/"):
                                dest = (media_root / member_name).resolve()
                                if not dest.is_relative_to(media_root):
                                    continue
                                dest.parent.mkdir(parents=True, exist_ok=True)
                                dest.write_bytes(_safe_read(member_name))
                        from vibewhl.assembly.presets import (
                            build_instrument_from_preset,
                        )
                        from vibewhl.core.presets import Preset

                        for t_name, p_dict in sidecar_instruments.items():
                            if t_name in session.tracks and isinstance(p_dict, dict):
                                try:
                                    rebased = _rebase_sidecar_media_paths(
                                        p_dict, media_root
                                    )
                                    restored_inst = build_instrument_from_preset(
                                        Preset.model_validate(rebased),
                                        allowed_root=media_root,
                                    )
                                    if hasattr(restored_inst, "_materialize_all_pads"):
                                        restored_inst._materialize_all_pads()
                                    session.tracks[t_name].instrument = restored_inst
                                    report.add_converted(f"sidecar:instrument:{t_name}")
                                except (
                                    ValueError,
                                    TypeError,
                                    KeyError,
                                    RuntimeError,
                                ) as exc:
                                    report.add_dropped(
                                        "instrument",
                                        t_name,
                                        f"Could not restore sidecar instrument for track '{t_name}': {exc}",
                                    )
                send_opts = parsed_sidecar.get("send_options", {})
                if isinstance(send_opts, dict):
                    for t_name, s_map in send_opts.get("tracks", {}).items():
                        if t_name in session.tracks and isinstance(s_map, dict):
                            t_sends = session.tracks[t_name].sends
                            if isinstance(t_sends, dict):
                                for s_tgt, opts in s_map.items():
                                    sr_obj = t_sends.get(s_tgt)
                                    if isinstance(
                                        sr_obj, _SessionSendRoute
                                    ) and isinstance(opts, dict):
                                        tap_val = opts.get("tap")
                                        if tap_val in (
                                            "pre_fx",
                                            "pre_fader",
                                            "post_fader",
                                        ):
                                            sr_obj.tap = tap_val
                                            sr_obj.pre_fader = tap_val in (
                                                "pre_fx",
                                                "pre_fader",
                                            )
                                        if "mute" in opts:
                                            sr_obj.mute = bool(opts["mute"])
                    for b_name, s_map in send_opts.get("buses", {}).items():
                        if b_name in session.buses and isinstance(s_map, dict):
                            b_sends = session.buses[b_name].sends
                            if isinstance(b_sends, dict):
                                for s_tgt, opts in s_map.items():
                                    sr_obj = b_sends.get(s_tgt)
                                    if isinstance(
                                        sr_obj, _SessionSendRoute
                                    ) and isinstance(opts, dict):
                                        tap_val = opts.get("tap")
                                        if tap_val in (
                                            "pre_fx",
                                            "pre_fader",
                                            "post_fader",
                                        ):
                                            sr_obj.tap = tap_val
                                            sr_obj.pre_fader = tap_val in (
                                                "pre_fx",
                                                "pre_fader",
                                            )
                                        if "mute" in opts:
                                            sr_obj.mute = bool(opts["mute"])
                fx_racks = parsed_sidecar.get("fx_racks", {})
                if isinstance(fx_racks, dict) and fx_racks:
                    from vibewhl.core.presets import Preset
                    from vibewhl.fx.presets import build_fx_chain_from_preset

                    for t_name, p_dict in fx_racks.get("tracks", {}).items():
                        if t_name in session.tracks and isinstance(p_dict, dict):
                            session.tracks[t_name].fx = build_fx_chain_from_preset(
                                Preset.model_validate(p_dict)
                            )
                            report.add_converted(f"sidecar:fx_rack:track:{t_name}")
                    for b_name, p_dict in fx_racks.get("buses", {}).items():
                        if b_name in session.buses and isinstance(p_dict, dict):
                            session.buses[b_name].fx = build_fx_chain_from_preset(
                                Preset.model_validate(p_dict)
                            )
                            report.add_converted(f"sidecar:fx_rack:bus:{b_name}")
                    if isinstance(fx_racks.get("master_fx"), dict):
                        session.master_fx = build_fx_chain_from_preset(
                            Preset.model_validate(fx_racks["master_fx"])
                        )
                        report.add_converted("sidecar:fx_rack:master_fx")
                    if isinstance(fx_racks.get("post_master_fx"), dict):
                        session.post_master_fx = build_fx_chain_from_preset(
                            Preset.model_validate(fx_racks["post_master_fx"])
                        )
                        report.add_converted("sidecar:fx_rack:post_master_fx")
                dk_mo = parsed_sidecar.get("drum_kit_multi_out", {})
                if isinstance(dk_mo, dict):
                    for t_name, pad_routes in dk_mo.items():
                        if t_name in session.tracks and isinstance(pad_routes, dict):
                            trk = session.tracks[t_name]
                            inst = trk.instrument
                            pad_cfgs = (
                                getattr(inst, "_pad_configs", None)
                                if inst is not None
                                else None
                            )
                            if isinstance(pad_cfgs, dict):
                                for note_s, p_info in pad_routes.items():
                                    pad_cfg = pad_cfgs.get(int(note_s))
                                    if pad_cfg is not None and isinstance(p_info, dict):
                                        pad_cfg.output_bus = (
                                            str(p_info.get("output_bus", "")) or None
                                        )
                                        if "gain_db" in p_info:
                                            pad_cfg.gain_db = float(p_info["gain_db"])
                                        if "pan" in p_info:
                                            pad_cfg.pan = float(p_info["pan"])
                                        if isinstance(p_info.get("sends"), dict):
                                            pad_cfg.sends = {
                                                str(k): float(v)
                                                for k, v in p_info["sends"].items()
                                            }
                            report.add_converted(f"sidecar:drum_kit_multi_out:{t_name}")
                midi_fx_sidecar = parsed_sidecar.get("midi_fx", {})
                if isinstance(midi_fx_sidecar, dict) and midi_fx_sidecar:
                    from vibewhl.core.presets import (
                        MidiFXStageSpec,
                        Preset,
                        _build_midi_fx_chain_from_specs,
                        build_midi_fx_rack_from_preset,
                    )

                    def _restore_mfx(m_info: dict[str, Any], label: str) -> Any:
                        if m_info.get("kind") == "midi_fx_rack" and isinstance(
                            m_info.get("preset"), dict
                        ):
                            return build_midi_fx_rack_from_preset(
                                Preset.model_validate(m_info["preset"])
                            )
                        specs = [
                            MidiFXStageSpec.model_validate(s)
                            for s in m_info.get("stages", [])
                        ]
                        return _build_midi_fx_chain_from_specs(
                            specs, label, seed=int(m_info.get("seed", 0))
                        )

                    for t_name, m_info in midi_fx_sidecar.get("tracks", {}).items():
                        if t_name in session.tracks and isinstance(m_info, dict):
                            session.tracks[t_name].midi_fx = _restore_mfx(
                                m_info, t_name
                            )
                            report.add_converted(f"sidecar:midi_fx:track:{t_name}")
                    for t_name, c_list in midi_fx_sidecar.get("clips", {}).items():
                        if t_name in session.tracks and isinstance(c_list, list):
                            trk_clips = [
                                c
                                for c in session.playlist.clips_by_track.get(t_name, [])
                                if isinstance(c, PatternClip)
                            ]
                            for c_info in c_list:
                                if not isinstance(c_info, dict):
                                    continue
                                start_b = float(c_info.get("start_beat", -1.0))
                                target_clip = next(
                                    (
                                        c
                                        for c in trk_clips
                                        if abs(float(c.start_beat) - start_b) < 1e-4
                                    ),
                                    None,
                                )
                                if target_clip is not None:
                                    target_clip.midi_fx = _restore_mfx(
                                        c_info, f"{t_name}:clip"
                                    )
                                    report.add_converted(
                                        f"sidecar:midi_fx:clip:{t_name}"
                                    )
                # Restore v4 AudioClip extensions, link_groups, and mix_snapshots
                pattern_clips_sidecar = parsed_sidecar.get("pattern_clips", {})
                if isinstance(pattern_clips_sidecar, dict) and pattern_clips_sidecar:
                    for t_name, pc_list in pattern_clips_sidecar.items():
                        if t_name not in session.tracks or not isinstance(
                            pc_list, list
                        ):
                            continue
                        trk_pat_clips = [
                            c
                            for c in session.playlist.clips_by_track.get(t_name, [])
                            if isinstance(c, PatternClip)
                        ]
                        for pc_info in pc_list:
                            if not isinstance(pc_info, dict):
                                continue
                            start_b = float(pc_info.get("start_beat", -1.0))
                            c_idx = pc_info.get("clip_index")
                            target_pc = None
                            if (
                                isinstance(c_idx, int)
                                and 0 <= c_idx < len(trk_pat_clips)
                                and abs(
                                    float(trk_pat_clips[c_idx].start_beat) - start_b
                                )
                                < 1e-4
                            ):
                                target_pc = trk_pat_clips[c_idx]
                            else:
                                target_pc = next(
                                    (
                                        c
                                        for c in trk_pat_clips
                                        if abs(float(c.start_beat) - start_b) < 1e-4
                                    ),
                                    None,
                                )
                            if target_pc is None:
                                continue
                            if "groove" in pc_info:
                                raw_pg = pc_info["groove"]
                                if raw_pg is None or isinstance(raw_pg, str):
                                    target_pc.groove = raw_pg
                                elif isinstance(raw_pg, dict):
                                    from vibewhl.assembly._session_groove import (
                                        deserialize_groove_template,
                                    )

                                    target_pc.groove = deserialize_groove_template(
                                        raw_pg,
                                        f"pattern_clips[{t_name!r}].groove",
                                    )
                            if "groove_amount" in pc_info:
                                target_pc.groove_amount = float(
                                    pc_info["groove_amount"]
                                )
                            if "groove_quantize" in pc_info:
                                target_pc.groove_quantize = float(
                                    pc_info["groove_quantize"]
                                )
                            report.add_converted(
                                f"sidecar:pattern_clip_groove:{t_name}"
                            )
                audio_clips_sidecar = parsed_sidecar.get("audio_clips", {})
                if isinstance(audio_clips_sidecar, dict) and audio_clips_sidecar:
                    from vibewhl.core.pitch_map import AudioPitchMap
                    from vibewhl.core.presets import Preset
                    from vibewhl.fx.presets import build_fx_chain_from_preset

                    for t_name, ac_list in audio_clips_sidecar.items():
                        if t_name not in session.tracks or not isinstance(
                            ac_list, list
                        ):
                            continue
                        trk_audio_clips = [
                            c
                            for c in session.playlist.clips_by_track.get(t_name, [])
                            if isinstance(c, AudioClip)
                        ]
                        for ac_info in ac_list:
                            if not isinstance(ac_info, dict):
                                continue
                            start_b = float(ac_info.get("start_beat", -1.0))
                            c_idx = ac_info.get("clip_index")
                            target_ac = None
                            if (
                                isinstance(c_idx, int)
                                and 0 <= c_idx < len(trk_audio_clips)
                                and abs(
                                    float(trk_audio_clips[c_idx].start_beat) - start_b
                                )
                                < 1e-4
                            ):
                                target_ac = trk_audio_clips[c_idx]
                            else:
                                target_ac = next(
                                    (
                                        c
                                        for c in trk_audio_clips
                                        if abs(float(c.start_beat) - start_b) < 1e-4
                                    ),
                                    None,
                                )
                            if target_ac is None:
                                continue
                            if "gain_db" in ac_info:
                                target_ac.gain_db = float(ac_info["gain_db"])
                            if "pan" in ac_info:
                                target_ac.pan = float(ac_info["pan"])
                            if "fade_curve" in ac_info:
                                raw_fc = str(ac_info["fade_curve"])
                                if raw_fc in ("cosine", "linear", "equal_power", "exp"):
                                    target_ac.fade_curve = raw_fc  # type: ignore[assignment]
                            if "fx_tail_sec" in ac_info:
                                target_ac.fx_tail_sec = float(ac_info["fx_tail_sec"])
                            if "phase_invert" in ac_info:
                                target_ac.phase_invert = bool(ac_info["phase_invert"])
                            if "groove" in ac_info:
                                raw_cg = ac_info["groove"]
                                if raw_cg is None or isinstance(raw_cg, str):
                                    target_ac.groove = raw_cg
                                elif isinstance(raw_cg, dict):
                                    from vibewhl.assembly._session_groove import (
                                        deserialize_groove_template,
                                    )

                                    target_ac.groove = deserialize_groove_template(
                                        raw_cg,
                                        f"audio_clips[{t_name!r}].groove",
                                    )
                            if "groove_timing_amount" in ac_info:
                                target_ac.groove_timing_amount = float(
                                    ac_info["groove_timing_amount"]
                                )
                            if "groove_velocity_amount" in ac_info:
                                target_ac.groove_velocity_amount = float(
                                    ac_info["groove_velocity_amount"]
                                )
                            if "groove_quantize_amount" in ac_info:
                                target_ac.groove_quantize_amount = float(
                                    ac_info["groove_quantize_amount"]
                                )
                            if isinstance(ac_info.get("pitch_map"), dict):
                                target_ac.pitch_map = AudioPitchMap.from_dict(
                                    ac_info["pitch_map"]
                                )
                            if isinstance(ac_info.get("fx"), dict):
                                target_ac.fx = build_fx_chain_from_preset(
                                    Preset.model_validate(ac_info["fx"])
                                )
                            if isinstance(ac_info.get("gain_envelope"), dict):
                                target_ac.gain_envelope = (
                                    _deserialize_sidecar_automation_lane(
                                        ac_info["gain_envelope"]
                                    )
                                )
                            if isinstance(ac_info.get("pan_envelope"), dict):
                                target_ac.pan_envelope = (
                                    _deserialize_sidecar_automation_lane(
                                        ac_info["pan_envelope"]
                                    )
                                )
                            if isinstance(ac_info.get("pitch_envelope"), dict):
                                target_ac.pitch_envelope = (
                                    _deserialize_sidecar_automation_lane(
                                        ac_info["pitch_envelope"]
                                    )
                                )
                            if isinstance(ac_info.get("fx_envelopes"), list):
                                restored_fx_envs: dict[int | str, dict[str, Any]] = {}
                                for item in ac_info["fx_envelopes"]:
                                    if (
                                        isinstance(item, dict)
                                        and isinstance(item.get("stage"), (int, str))
                                        and not isinstance(item.get("stage"), bool)
                                        and isinstance(item.get("params"), dict)
                                    ):
                                        p_restored = {
                                            str(
                                                pn
                                            ): _deserialize_sidecar_automation_lane(
                                                pdata
                                            )
                                            for pn, pdata in item["params"].items()
                                            if isinstance(pdata, dict)
                                        }
                                        if p_restored:
                                            restored_fx_envs[item["stage"]] = p_restored
                                if restored_fx_envs:
                                    target_ac.fx_envelopes = restored_fx_envs
                            report.add_converted(f"sidecar:audio_clip:{t_name}")
                for lg_entry in parsed_sidecar.get("link_groups", []):
                    if isinstance(lg_entry, dict) and lg_entry.get("name"):
                        from vibewhl.assembly._session_models import MixLinkGroup

                        members = [
                            str(m)
                            for m in lg_entry.get("members", [])
                            if str(m) in session.tracks or str(m) in session.buses
                        ]
                        lg_obj = MixLinkGroup(
                            name=str(lg_entry["name"]),
                            members=members,
                            link_pan=bool(lg_entry.get("link_pan", True)),
                            link_width=bool(lg_entry.get("link_width", True)),
                            link_phase=bool(lg_entry.get("link_phase", True)),
                            link_mute=bool(lg_entry.get("link_mute", True)),
                            link_solo=bool(lg_entry.get("link_solo", True)),
                            link_sends=bool(lg_entry.get("link_sends", True)),
                            link_comping=bool(lg_entry.get("link_comping", False)),
                            link_warp=bool(lg_entry.get("link_warp", False)),
                            enabled=bool(lg_entry.get("enabled", True)),
                        )
                        session.link_groups[lg_obj.name] = lg_obj
                        report.add_converted(f"sidecar:link_group:{lg_obj.name}")
                for snap_entry in parsed_sidecar.get("mix_snapshots", []):
                    if isinstance(snap_entry, dict) and snap_entry.get("name"):
                        from vibewhl.assembly._session_snapshots import MixSnapshot

                        snap_obj = MixSnapshot(
                            name=str(snap_entry["name"]),
                            tracks=copy.deepcopy(snap_entry.get("tracks", {})),
                            buses=copy.deepcopy(snap_entry.get("buses", {})),
                            vca_groups=copy.deepcopy(snap_entry.get("vca_groups", {})),
                            master=copy.deepcopy(snap_entry.get("master", {})),
                        )
                        session._mix_snapshots[snap_obj.name] = snap_obj
                        report.add_converted(f"sidecar:mix_snapshot:{snap_obj.name}")
                for mod_name, mod_obj in parsed_sidecar.get("modulators", {}).items():
                    session.modulators[str(mod_name)] = mod_obj
                    report.add_converted(f"sidecar:modulator:{mod_name}")
                for mod_name, reason in parsed_sidecar.get("dropped_modulators", []):
                    report.add_dropped("modulator", str(mod_name), str(reason))
                for route_label, reason in parsed_sidecar.get(
                    "dropped_modulation_routes", []
                ):
                    report.add_dropped("modulation", str(route_label), str(reason))
                sidecar_mod_routes = parsed_sidecar.get("modulations", [])
                if sidecar_mod_routes:
                    session.modulations.extend(sidecar_mod_routes)
                    report.add_converted(
                        f"sidecar:modulations:{len(sidecar_mod_routes)}"
                    )
                for t_name, r_list in parsed_sidecar.get(
                    "track_modulations", {}
                ).items():
                    if t_name in session.tracks and r_list:
                        session.tracks[t_name].modulations.extend(r_list)
                        report.add_converted(
                            f"sidecar:track_modulations:{t_name}:{len(r_list)}"
                        )
                for b_name, r_list in parsed_sidecar.get("bus_modulations", {}).items():
                    if b_name in session.buses and r_list:
                        session.buses[b_name].modulations.extend(r_list)
                        report.add_converted(
                            f"sidecar:bus_modulations:{b_name}:{len(r_list)}"
                        )
                from vibewhl.assembly._dawproject_sidecar_v5 import (
                    apply_sidecar_v5_extensions,
                )

                apply_sidecar_v5_extensions(session, parsed_sidecar, report)
                report.add_converted(f"sidecar:{_VIBEWHL_SIDECAR_PATH}")

        # Attach fallback placeholder instrument to tracks with live PatternClip notes
        total_beats = float(session.bars) * float(session.timeline.beats_per_bar)
        for track_name, track in session.tracks.items():
            if track.instrument is not None:
                continue
            clips = session._merged_clips(track)
            has_live_pattern_notes = any(
                isinstance(c, PatternClip)
                and not c.mute
                and not session.playlist.sections.is_muted_at(float(c.start_beat))
                and float(c.start_beat) < total_beats
                and bool(c.pattern.notes)
                for c in clips
            )
            if has_live_pattern_notes:
                inst = inst_factory()
                if inst is not None:
                    track.instrument = inst
                    inst_desc = type(inst).__name__
                    preset_name = getattr(inst, "preset", None) or getattr(
                        inst, "name", None
                    )
                    if preset_name:
                        inst_desc = f"{inst_desc}({preset_name})"
                    report.add_approximated(
                        "instrument",
                        f"{track_name}:{inst_desc}",
                        (
                            "No instrument was defined in .dawproject for note track; "
                            f"assigned fallback placeholder instrument {inst_desc}."
                        ),
                    )

    return session, report
