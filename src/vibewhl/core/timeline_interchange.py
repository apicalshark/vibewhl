"""Pure-Python timeline cue/marker interchange for CSV, CMX3600 EDL, FCPXML, SRT, and WebVTT.

Uses only the Python standard library (``csv``, ``io``, ``re``, ``xml.etree.ElementTree``)
plus ``vibewhl.core._archive_security.parse_xml_bytes_safe`` (ADR 0024) and
``InterchangeReport`` (ADR 0019 / 0025).
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from vibewhl.core._archive_security import parse_xml_bytes_safe
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.interchange import InterchangeReport

if TYPE_CHECKING:
    from vibewhl.core.playlist import MarkerLane, SectionsLane
    from vibewhl.core.timeline import Timeline

__all__ = [
    "TIMELINE_CUE_FORMATS",
    "TimelineCue",
    "apply_cues_to_lanes",
    "cues_from_lanes",
    "export_timeline_cues",
    "format_cues_csv",
    "format_cues_edl",
    "format_cues_fcpxml",
    "format_cues_otio",
    "format_cues_srt",
    "format_cues_vtt",
    "import_timeline_cues",
    "otio_check_depth",
    "otio_parse_rational_seconds",
    "otio_rational_time",
    "otio_serialize_cues_markers",
    "parse_cues_csv",
    "parse_cues_edl",
    "parse_cues_fcpxml",
    "parse_cues_otio",
    "parse_cues_srt",
    "parse_cues_vtt",
]

TimelineCueFormat = Literal["csv", "edl", "fcpxml", "otio", "srt", "vtt"]
TIMELINE_CUE_FORMATS: tuple[TimelineCueFormat, ...] = (
    "csv",
    "edl",
    "fcpxml",
    "otio",
    "srt",
    "vtt",
)

_EXT_TO_FORMAT: dict[str, TimelineCueFormat] = {
    ".csv": "csv",
    ".edl": "edl",
    ".fcpxml": "fcpxml",
    ".xml": "fcpxml",
    ".otio": "otio",
    ".srt": "srt",
    ".vtt": "vtt",
    ".webvtt": "vtt",
}

_MAX_OTIO_DEPTH = 64

_MAX_TIMELINE_XML_BYTES = 16 * 1024 * 1024
_MAX_TIMELINE_TEXT_BYTES = 16 * 1024 * 1024

_SRT_TIME_RE = re.compile(
    r"^\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_VTT_TIME_RE = re.compile(
    r"^\s*(?:(\d{1,3}):)?(\d{2}):(\d{2})\.(\d{1,3})\s*-->\s*(?:(\d{1,3}):)?(\d{2}):(\d{2})\.(\d{1,3})"
)
_EDL_EVENT_RE = re.compile(
    r"^\s*(\d{1,4})\s+(\S+)\s+(\S+)\s+(\S+)\s+"
    r"(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+"
    r"(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+(\d{2}:\d{2}:\d{2}[:;]\d{2})"
)
_EDL_LOC_RE = re.compile(
    r"^\s*\*\s*LOC:\s*(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+(\S+)\s*(.*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TimelineCue:
    """Normalized timeline marker or range cue for cross-NLE/DAW interchange."""

    start_seconds: float
    end_seconds: float | None = None
    label: str = ""
    kind: Literal["marker", "section", "chapter", "subtitle"] = "marker"
    notes: str = ""
    color: str = ""
    track: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.start_seconds, bool) or not isinstance(
            self.start_seconds, (int, float)
        ):
            raise TypeValidationError(
                f"TimelineCue.start_seconds must be a float, got {type(self.start_seconds).__name__}",
                parameter="start_seconds",
                expected_type="float",
                actual_type=type(self.start_seconds).__name__,
            )
        s = float(self.start_seconds)
        if not math.isfinite(s) or s < 0.0:
            raise ParameterValidationError(
                f"TimelineCue.start_seconds must be finite and >= 0, got {self.start_seconds!r}",
                parameter="start_seconds",
                value=self.start_seconds,
            )
        object.__setattr__(self, "start_seconds", s)

        if self.end_seconds is not None:
            if isinstance(self.end_seconds, bool) or not isinstance(
                self.end_seconds, (int, float)
            ):
                raise TypeValidationError(
                    f"TimelineCue.end_seconds must be a float or None, got {type(self.end_seconds).__name__}",
                    parameter="end_seconds",
                    expected_type="float | None",
                    actual_type=type(self.end_seconds).__name__,
                )
            e = float(self.end_seconds)
            if not math.isfinite(e) or e < s:
                raise ParameterValidationError(
                    f"TimelineCue.end_seconds ({e}) must be finite and >= start_seconds ({s})",
                    parameter="end_seconds",
                    value=self.end_seconds,
                )
            object.__setattr__(self, "end_seconds", e)


def _validate_fps(fps: float) -> float:
    if isinstance(fps, bool) or not isinstance(fps, (int, float)):
        raise TypeValidationError(
            f"fps must be a positive number, got {type(fps).__name__}",
            parameter="fps",
            expected_type="float",
            actual_type=type(fps).__name__,
        )
    f = float(fps)
    if not math.isfinite(f) or f <= 0.0 or f > 240.0:
        raise ParameterValidationError(
            f"fps must be finite and in (0, 240], got {fps!r}",
            parameter="fps",
            value=fps,
        )
    return f


def _resolve_cue_format(path: Path | None, fmt: str | None) -> TimelineCueFormat:
    if fmt is not None:
        norm = fmt.strip().lower().lstrip(".")
        if norm in ("webvtt", "vtt"):
            return "vtt"
        if norm == "xml":
            return "fcpxml"
        if norm in TIMELINE_CUE_FORMATS:
            return norm  # type: ignore[return-value]
        raise ParameterValidationError(
            f"Unsupported timeline cue format {fmt!r}; expected one of: {', '.join(TIMELINE_CUE_FORMATS)}.",
            parameter="format",
            value=fmt,
        )
    if path is not None:
        ext = path.suffix.lower()
        if ext in _EXT_TO_FORMAT:
            return _EXT_TO_FORMAT[ext]
        raise ParameterValidationError(
            f"Cannot infer timeline cue format from extension {ext!r}; "
            f"expected one of: {', '.join(sorted(_EXT_TO_FORMAT))}.",
            parameter="path",
            value=str(path),
        )
    raise ParameterValidationError(
        "Either path or format must be provided to resolve timeline cue format.",
        parameter="format",
    )


def _seconds_to_smpte(seconds: float, fps: float) -> str:
    fps_int = max(1, round(fps))
    total_frames = max(0, round(float(seconds) * fps_int))
    ff = total_frames % fps_int
    total_secs = total_frames // fps_int
    ss = total_secs % 60
    total_mins = total_secs // 60
    mm = total_mins % 60
    hh = total_mins // 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def _smpte_to_seconds(tc: str, fps: float) -> float:
    parts = re.split(r"[:;]", tc.strip())
    if len(parts) != 4:
        raise ParameterValidationError(
            f"Invalid SMPTE timecode {tc!r}", parameter="timecode", value=tc
        )
    hh, mm, ss, ff = (int(p) for p in parts)
    fps_int = max(1, round(fps))
    return float(hh * 3600 + mm * 60 + ss) + (float(ff) / float(fps_int))


def _seconds_to_sub_time(seconds: float, *, sep: str) -> str:
    total_ms = max(0, round(float(seconds) * 1000.0))
    hh, rem = divmod(total_ms, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d}{sep}{ms:03d}"


def _parse_rational_seconds(value: str) -> float:
    s = value.strip()
    if s.endswith("s"):
        s = s[:-1].strip()
    if "/" in s:
        return float(Fraction(s))
    return float(s)


def _format_rational_seconds(seconds: float, fps: float) -> str:
    fps_int = max(1, round(fps))
    frames = max(0, round(float(seconds) * fps_int))
    if frames == 0:
        return "0s"
    frac = Fraction(frames, fps_int)
    if frac.denominator == 1:
        return f"{frac.numerator}s"
    return f"{frac.numerator}/{frac.denominator}s"


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def format_cues_csv(
    cues: Sequence[TimelineCue],
    *,
    report: InterchangeReport | None = None,
) -> str:
    """Format ``TimelineCue`` items as UTF-8 CSV."""
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="csv", direction="export")
    )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        ["start_seconds", "end_seconds", "label", "kind", "notes", "color", "track"]
    )
    for cue in sorted(cues, key=lambda c: c.start_seconds):
        writer.writerow(
            [
                f"{cue.start_seconds:.6f}",
                "" if cue.end_seconds is None else f"{cue.end_seconds:.6f}",
                cue.label,
                cue.kind,
                cue.notes,
                cue.color,
                cue.track,
            ]
        )
        active_report.add_converted(
            f"cue:{cue.label or 'unnamed'}@{cue.start_seconds:.3f}s"
        )
    return buf.getvalue()


def parse_cues_csv(
    text: str,
    *,
    report: InterchangeReport | None = None,
) -> tuple[list[TimelineCue], InterchangeReport]:
    """Parse ``TimelineCue`` items from a CSV string."""
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="csv", direction="import")
    )
    cues: list[TimelineCue] = []
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        return cues, active_report
    norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f}
    start_col = norm_fields.get("start_seconds") or norm_fields.get("start")
    if start_col is None:
        raise ParameterValidationError(
            "CSV cue file must contain a 'start_seconds' or 'start' column.",
            parameter="csv",
        )
    end_col = norm_fields.get("end_seconds") or norm_fields.get("end")
    label_col = norm_fields.get("label") or norm_fields.get("name")
    kind_col = norm_fields.get("kind") or norm_fields.get("type")
    notes_col = norm_fields.get("notes") or norm_fields.get("comment")
    color_col = norm_fields.get("color")
    track_col = norm_fields.get("track")

    for row_idx, row in enumerate(reader, start=2):
        raw_start = (row.get(start_col) or "").strip()
        if not raw_start:
            continue
        try:
            start_s = float(raw_start)
        except ValueError:
            active_report.add_dropped(
                "cue", f"row:{row_idx}", f"Unparseable start_seconds {raw_start!r}."
            )
            continue
        end_s: float | None = None
        if end_col and (row.get(end_col) or "").strip():
            try:
                end_s = float((row.get(end_col) or "").strip())
            except ValueError:
                active_report.add_approximated(
                    "cue",
                    f"row:{row_idx}",
                    "Unparseable end_seconds ignored; imported as point marker.",
                )
        raw_kind = (
            ((row.get(kind_col) or "marker") if kind_col else "marker").strip().lower()
        )
        kind: Literal["marker", "section", "chapter", "subtitle"] = (
            raw_kind  # type: ignore[assignment]
            if raw_kind in ("marker", "section", "chapter", "subtitle")
            else "marker"
        )
        cue = TimelineCue(
            start_seconds=start_s,
            end_seconds=end_s,
            label=((row.get(label_col) or "") if label_col else "").strip(),
            kind=kind,
            notes=((row.get(notes_col) or "") if notes_col else "").strip(),
            color=((row.get(color_col) or "") if color_col else "").strip(),
            track=((row.get(track_col) or "") if track_col else "").strip(),
        )
        cues.append(cue)
        active_report.add_converted(
            f"cue:{cue.label or 'unnamed'}@{cue.start_seconds:.3f}s"
        )
    cues.sort(key=lambda c: c.start_seconds)
    return cues, active_report


# ---------------------------------------------------------------------------
# CMX3600 EDL
# ---------------------------------------------------------------------------


def format_cues_edl(
    cues: Sequence[TimelineCue],
    *,
    fps: float = 24.0,
    title: str = "VIBEWHL_TIMELINE",
    report: InterchangeReport | None = None,
) -> str:
    """Format ``TimelineCue`` items as a CMX3600 EDL."""
    eff_fps = _validate_fps(fps)
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="edl", direction="export")
    )
    lines: list[str] = [
        f"TITLE: {title or 'VIBEWHL_TIMELINE'}",
        "FCM: NON-DROP FRAME",
        "",
    ]
    ordered = sorted(cues, key=lambda c: c.start_seconds)
    for idx, cue in enumerate(ordered, start=1):
        start_tc = _seconds_to_smpte(cue.start_seconds, eff_fps)
        end_val = (
            cue.end_seconds
            if cue.end_seconds is not None and cue.end_seconds > cue.start_seconds
            else cue.start_seconds + (1.0 / eff_fps)
        )
        end_tc = _seconds_to_smpte(end_val, eff_fps)
        reel = (cue.track or "AX").strip().upper()[:8] or "AX"
        lines.append(
            f"{idx:03d}  {reel:<8s} AA/V  C        {start_tc} {end_tc} {start_tc} {end_tc}"
        )
        if cue.label:
            lines.append(f"* FROM CLIP NAME: {cue.label}")
        if cue.notes or cue.color:
            color = (cue.color or "BLUE").strip().upper()
            comment = cue.notes or cue.label
            lines.append(f"* LOC: {start_tc} {color} {comment}")
        lines.append("")
        active_report.add_converted(f"edl_event:{idx:03d}:{cue.label or 'unnamed'}")
    return "\n".join(lines)


def parse_cues_edl(
    text: str,
    *,
    fps: float = 24.0,
    report: InterchangeReport | None = None,
) -> tuple[list[TimelineCue], InterchangeReport]:
    """Parse ``TimelineCue`` items from a CMX3600 EDL string."""
    eff_fps = _validate_fps(fps)
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="edl", direction="import")
    )
    cues: list[TimelineCue] = []
    current_idx: int | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_ev = _EDL_EVENT_RE.match(line)
        if m_ev:
            reel = m_ev.group(2)
            rec_in = _smpte_to_seconds(m_ev.group(7), eff_fps)
            rec_out = _smpte_to_seconds(m_ev.group(8), eff_fps)
            end_s: float | None = (
                rec_out if rec_out > rec_in + (1.5 / eff_fps) else None
            )
            cues.append(
                TimelineCue(
                    start_seconds=rec_in,
                    end_seconds=end_s,
                    label=f"Event {m_ev.group(1)}",
                    kind="section" if end_s is not None else "marker",
                    track="" if reel == "AX" else reel,
                )
            )
            current_idx = len(cues) - 1
            active_report.add_converted(f"edl_event:{m_ev.group(1)}@{rec_in:.3f}s")
            continue

        if line.upper().startswith("* FROM CLIP NAME:") and current_idx is not None:
            clip_name = line.split(":", 1)[1].strip()
            prev = cues[current_idx]
            cues[current_idx] = TimelineCue(
                start_seconds=prev.start_seconds,
                end_seconds=prev.end_seconds,
                label=clip_name or prev.label,
                kind=prev.kind,
                notes=prev.notes,
                color=prev.color,
                track=prev.track,
            )
            continue

        m_loc = _EDL_LOC_RE.match(line)
        if m_loc and current_idx is not None:
            loc_color = m_loc.group(2).strip()
            loc_note = m_loc.group(3).strip()
            prev = cues[current_idx]
            cues[current_idx] = TimelineCue(
                start_seconds=prev.start_seconds,
                end_seconds=prev.end_seconds,
                label=prev.label,
                kind=prev.kind,
                notes=loc_note or prev.notes,
                color=loc_color,
                track=prev.track,
            )
            continue

    cues.sort(key=lambda c: c.start_seconds)
    return cues, active_report


# ---------------------------------------------------------------------------
# FCPXML
# ---------------------------------------------------------------------------


def format_cues_fcpxml(
    cues: Sequence[TimelineCue],
    *,
    fps: float = 24.0,
    title: str = "vibewhl Timeline",
    report: InterchangeReport | None = None,
) -> str:
    """Format ``TimelineCue`` items as pure-Python FCPXML 1.10."""
    eff_fps = _validate_fps(fps)
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="fcpxml", direction="export")
    )
    ordered = sorted(cues, key=lambda c: c.start_seconds)
    max_end = 1.0
    for c in ordered:
        end_v = c.end_seconds if c.end_seconds is not None else c.start_seconds + 1.0
        max_end = max(max_end, end_v)

    root = ET.Element("fcpxml", {"version": "1.10"})
    resources = ET.SubElement(root, "resources")
    fps_int = max(1, round(eff_fps))
    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat1080p{fps_int}",
            "frameDuration": f"1/{fps_int}s",
        },
    )
    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", {"name": title or "vibewhl Timeline"})
    project = ET.SubElement(event, "project", {"name": title or "vibewhl Timeline"})
    seq = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": _format_rational_seconds(max_end, eff_fps),
            "tcStart": "0s",
        },
    )
    spine = ET.SubElement(seq, "spine")
    gap = ET.SubElement(
        spine,
        "gap",
        {
            "name": "Timeline",
            "offset": "0s",
            "duration": _format_rational_seconds(max_end, eff_fps),
            "start": "0s",
        },
    )

    for cue in ordered:
        start_rat = _format_rational_seconds(cue.start_seconds, eff_fps)
        if cue.kind == "chapter":
            attrib = {
                "start": start_rat,
                "value": cue.label or "Chapter",
                "posterOffset": "0s",
            }
            if cue.notes:
                attrib["note"] = cue.notes
            ET.SubElement(gap, "chapter-marker", attrib)
        else:
            dur_s = (
                max(1.0 / eff_fps, cue.end_seconds - cue.start_seconds)
                if cue.end_seconds is not None and cue.end_seconds > cue.start_seconds
                else 1.0 / eff_fps
            )
            attrib = {
                "start": start_rat,
                "duration": _format_rational_seconds(dur_s, eff_fps),
                "value": cue.label or "Marker",
            }
            if cue.notes:
                attrib["note"] = cue.notes
            ET.SubElement(gap, "marker", attrib)
        active_report.add_converted(f"fcpxml:{cue.kind}:{cue.label or 'unnamed'}")

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"


def parse_cues_fcpxml(
    xml_input: str | bytes,
    *,
    report: InterchangeReport | None = None,
) -> tuple[list[TimelineCue], InterchangeReport]:
    """Parse ``TimelineCue`` items from FCPXML using ``parse_xml_bytes_safe`` (ADR 0024)."""
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="fcpxml", direction="import")
    )
    raw = xml_input.encode("utf-8") if isinstance(xml_input, str) else xml_input
    root = parse_xml_bytes_safe(
        raw,
        context="FCPXML",
        max_xml_bytes=_MAX_TIMELINE_XML_BYTES,
        error_cls=ParameterValidationError,
        reject_all_doctype=True,
        wrap_parse_error=True,
    )
    if root.tag.split("}")[-1] != "fcpxml":
        raise ParameterValidationError(
            f"Unsupported FCPXML root element <{root.tag}>; expected <fcpxml>.",
            parameter="fcpxml",
            value=root.tag,
        )

    cues: list[TimelineCue] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag not in ("marker", "chapter-marker"):
            continue
        start_attr = elem.attrib.get("start")
        if not start_attr:
            continue
        try:
            start_s = _parse_rational_seconds(start_attr)
        except (ValueError, ZeroDivisionError):
            active_report.add_dropped(
                "fcpxml", tag, f"Invalid rational start time {start_attr!r}."
            )
            continue
        dur_attr = elem.attrib.get("duration")
        end_s: float | None = None
        if dur_attr and tag == "marker":
            try:
                dur_s = _parse_rational_seconds(dur_attr)
                if dur_s > 0.05:
                    end_s = start_s + dur_s
            except (ValueError, ZeroDivisionError):
                pass
        label = elem.attrib.get("value", "").strip()
        notes = elem.attrib.get("note", "").strip()
        kind: Literal["marker", "section", "chapter", "subtitle"] = (
            "chapter"
            if tag == "chapter-marker"
            else ("section" if end_s is not None else "marker")
        )
        cues.append(
            TimelineCue(
                start_seconds=max(0.0, start_s),
                end_seconds=end_s,
                label=label,
                kind=kind,
                notes=notes,
            )
        )
        active_report.add_converted(
            f"fcpxml:{kind}:{label or 'unnamed'}@{start_s:.3f}s"
        )

    cues.sort(key=lambda c: c.start_seconds)
    return cues, active_report


# ---------------------------------------------------------------------------
# SRT
# ---------------------------------------------------------------------------


def format_cues_srt(
    cues: Sequence[TimelineCue],
    *,
    default_duration_seconds: float = 1.0,
    report: InterchangeReport | None = None,
) -> str:
    """Format ``TimelineCue`` items as SubRip (``.srt``)."""
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="srt", direction="export")
    )
    blocks: list[str] = []
    for idx, cue in enumerate(sorted(cues, key=lambda c: c.start_seconds), start=1):
        start_str = _seconds_to_sub_time(cue.start_seconds, sep=",")
        end_val = (
            cue.end_seconds
            if cue.end_seconds is not None and cue.end_seconds > cue.start_seconds
            else cue.start_seconds + max(0.1, float(default_duration_seconds))
        )
        end_str = _seconds_to_sub_time(end_val, sep=",")
        body = cue.label or cue.notes or f"Cue {idx}"
        blocks.append(f"{idx}\n{start_str} --> {end_str}\n{body}")
        active_report.add_converted(f"srt:{idx}:{body}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def parse_cues_srt(
    text: str,
    *,
    report: InterchangeReport | None = None,
) -> tuple[list[TimelineCue], InterchangeReport]:
    """Parse ``TimelineCue`` items from a SubRip (``.srt``) string."""
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="srt", direction="import")
    )
    cues: list[TimelineCue] = []
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        time_idx = 0
        if len(lines) >= 2 and lines[0].isdigit():
            time_idx = 1
        m = _SRT_TIME_RE.match(lines[time_idx])
        if not m:
            continue
        sh, sm, ss, sms, eh, em, es, ems = (int(g) for g in m.groups())
        start_s = sh * 3600 + sm * 60 + ss + sms / 1000.0
        end_s = eh * 3600 + em * 60 + es + ems / 1000.0
        label = " ".join(lines[time_idx + 1 :]).strip()
        cues.append(
            TimelineCue(
                start_seconds=start_s,
                end_seconds=max(start_s, end_s),
                label=label,
                kind="subtitle",
            )
        )
        active_report.add_converted(f"srt:{label or 'unnamed'}@{start_s:.3f}s")
    cues.sort(key=lambda c: c.start_seconds)
    return cues, active_report


# ---------------------------------------------------------------------------
# WebVTT
# ---------------------------------------------------------------------------


def format_cues_vtt(
    cues: Sequence[TimelineCue],
    *,
    default_duration_seconds: float = 1.0,
    report: InterchangeReport | None = None,
) -> str:
    """Format ``TimelineCue`` items as WebVTT (``.vtt``)."""
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="vtt", direction="export")
    )
    blocks: list[str] = ["WEBVTT"]
    for idx, cue in enumerate(sorted(cues, key=lambda c: c.start_seconds), start=1):
        start_str = _seconds_to_sub_time(cue.start_seconds, sep=".")
        end_val = (
            cue.end_seconds
            if cue.end_seconds is not None and cue.end_seconds > cue.start_seconds
            else cue.start_seconds + max(0.1, float(default_duration_seconds))
        )
        end_str = _seconds_to_sub_time(end_val, sep=".")
        body = cue.label or cue.notes or f"Cue {idx}"
        blocks.append(f"{start_str} --> {end_str}\n{body}")
        active_report.add_converted(f"vtt:{idx}:{body}")
    return "\n\n".join(blocks) + "\n"


def parse_cues_vtt(
    text: str,
    *,
    report: InterchangeReport | None = None,
) -> tuple[list[TimelineCue], InterchangeReport]:
    """Parse ``TimelineCue`` items from a WebVTT (``.vtt``) string."""
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="vtt", direction="import")
    )
    cues: list[TimelineCue] = []
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if (
            not lines
            or lines[0].upper().startswith("WEBVTT")
            or lines[0].upper().startswith("NOTE")
        ):
            continue
        time_idx = 0
        m = _VTT_TIME_RE.match(lines[0])
        if not m and len(lines) >= 2:
            m = _VTT_TIME_RE.match(lines[1])
            time_idx = 1
        if not m:
            continue
        sh_s, sm_s, ss_s, sms_s, eh_s, em_s, es_s, ems_s = m.groups()
        start_s = (
            (int(sh_s) if sh_s else 0) * 3600
            + int(sm_s) * 60
            + int(ss_s)
            + int(sms_s.ljust(3, "0")) / 1000.0
        )
        end_s = (
            (int(eh_s) if eh_s else 0) * 3600
            + int(em_s) * 60
            + int(es_s)
            + int(ems_s.ljust(3, "0")) / 1000.0
        )
        label = " ".join(lines[time_idx + 1 :]).strip()
        cues.append(
            TimelineCue(
                start_seconds=start_s,
                end_seconds=max(start_s, end_s),
                label=label,
                kind="subtitle",
            )
        )
        active_report.add_converted(f"vtt:{label or 'unnamed'}@{start_s:.3f}s")
    cues.sort(key=lambda c: c.start_seconds)
    return cues, active_report


# ---------------------------------------------------------------------------
# OpenTimelineIO (.otio) Cue Formatter & Parser
# ---------------------------------------------------------------------------


def otio_check_depth(
    obj: Any,
    *,
    max_depth: int = _MAX_OTIO_DEPTH,
    parameter: str = "raw",
) -> None:
    """Validate that a parsed OTIO JSON tree does not exceed ``max_depth``."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            raise ParameterValidationError(
                f"OTIO JSON nesting depth exceeds maximum allowed ({max_depth}).",
                parameter=parameter,
            )
        if isinstance(cur, dict):
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))


def otio_rational_time(seconds: float, fps: float) -> dict[str, Any]:
    """Serialize ``seconds`` at ``fps`` as an OpenTimelineIO ``RationalTime.1`` dict."""
    frac_rate = Fraction(fps).limit_denominator(1001)
    frac_val = Fraction(seconds).limit_denominator(1000000) * frac_rate
    return {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": float(frac_rate),
        "value": float(frac_val),
    }


def otio_parse_rational_seconds(rt: Any, default_fps: float = 24.0) -> float:
    """Parse an OpenTimelineIO ``RationalTime.1`` dict into floating-point seconds."""
    if not isinstance(rt, dict):
        return 0.0
    val = rt.get("value", 0.0)
    rate = rt.get("rate", default_fps)
    try:
        v_frac = Fraction(float(val)).limit_denominator(1000000)
        r_frac = Fraction(float(rate)).limit_denominator(1000000)
        if r_frac <= 0:
            return 0.0
        return float(v_frac / r_frac)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def otio_serialize_cues_markers(
    cues: Sequence[TimelineCue],
    *,
    fps: float = 24.0,
    report: InterchangeReport | None = None,
    report_prefix: str = "otio",
    sort_by_start: bool = True,
) -> list[dict[str, Any]]:
    """Serialize ``TimelineCue`` entries into OpenTimelineIO ``Marker.2`` dicts."""
    ordered = (
        sorted(cues, key=lambda c: c.start_seconds) if sort_by_start else list(cues)
    )
    markers_json: list[dict[str, Any]] = []
    for cue in ordered:
        dur_s = (
            max(0.0, cue.end_seconds - cue.start_seconds)
            if cue.end_seconds is not None
            else 0.0
        )
        markers_json.append(
            {
                "OTIO_SCHEMA": "Marker.2",
                "name": cue.label,
                "color": (cue.color or "GREEN").upper(),
                "comment": cue.notes,
                "marked_range": {
                    "OTIO_SCHEMA": "TimeRange.1",
                    "start_time": otio_rational_time(cue.start_seconds, fps),
                    "duration": otio_rational_time(dur_s, fps),
                },
                "metadata": {
                    "vibewhl": {
                        "kind": cue.kind,
                        "color": cue.color,
                    }
                },
            }
        )
        if report is not None:
            report.add_converted(
                f"{report_prefix}:{cue.label or 'unnamed'}@{cue.start_seconds:.3f}s"
            )
    return markers_json


_otio_check_depth = otio_check_depth
_otio_rational_time = otio_rational_time
_otio_parse_rational_seconds = otio_parse_rational_seconds


def format_cues_otio(
    cues: Sequence[TimelineCue],
    *,
    fps: float = 24.0,
    title: str = "vibewhl",
    report: InterchangeReport | None = None,
) -> str:
    """Serialize ``TimelineCue`` items into a pure-Python OpenTimelineIO ``.otio`` JSON string."""
    if not math.isfinite(fps) or fps <= 0.0:
        raise ParameterValidationError(
            f"fps must be finite and > 0, got {fps}", parameter="fps", value=fps
        )
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="otio", direction="export")
    )
    markers_json = otio_serialize_cues_markers(
        cues,
        fps=fps,
        report=active_report,
        report_prefix="otio",
        sort_by_start=True,
    )
    doc = {
        "OTIO_SCHEMA": "Timeline.1",
        "name": title or "vibewhl",
        "global_start_time": _otio_rational_time(0.0, fps),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": [],
            "markers": markers_json,
            "metadata": {},
        },
        "metadata": {"vibewhl": {"fps": float(fps)}},
    }
    return json.dumps(doc, indent=2) + "\n"


def parse_cues_otio(
    raw: str | bytes,
    *,
    fps: float = 24.0,
    report: InterchangeReport | None = None,
) -> tuple[list[TimelineCue], InterchangeReport]:
    """Parse ``TimelineCue`` items from an OpenTimelineIO ``.otio`` JSON document."""
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="otio", direction="import")
    )
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    if len(text.encode("utf-8")) > _MAX_TIMELINE_TEXT_BYTES:
        raise ParameterValidationError(
            f"OTIO payload exceeds {_MAX_TIMELINE_TEXT_BYTES} bytes.",
            parameter="raw",
        )
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ParameterValidationError(
            f"Invalid OTIO JSON: {exc}", parameter="raw"
        ) from exc
    if not isinstance(doc, dict):
        raise ParameterValidationError(
            "OTIO document root must be a JSON object.", parameter="raw"
        )
    _otio_check_depth(doc)

    cues: list[TimelineCue] = []

    def _collect_markers(node: Any, offset_s: float) -> None:
        if not isinstance(node, dict):
            return
        markers = node.get("markers")
        if isinstance(markers, list):
            for mk in markers:
                if not isinstance(mk, dict):
                    continue
                mr = mk.get("marked_range")
                start_s = offset_s
                dur_s = 0.0
                if isinstance(mr, dict):
                    start_s = offset_s + _otio_parse_rational_seconds(
                        mr.get("start_time"), fps
                    )
                    dur_s = _otio_parse_rational_seconds(mr.get("duration"), fps)
                meta = mk.get("metadata")
                v_meta = meta.get("vibewhl") if isinstance(meta, dict) else None
                raw_kind = (
                    str(v_meta.get("kind"))
                    if isinstance(v_meta, dict) and v_meta.get("kind")
                    else ("section" if dur_s > 0.0 else "marker")
                )
                kind: Literal["marker", "section", "chapter", "subtitle"]
                if raw_kind == "marker":
                    kind = "marker"
                elif raw_kind == "section":
                    kind = "section"
                elif raw_kind == "chapter":
                    kind = "chapter"
                elif raw_kind == "subtitle":
                    kind = "subtitle"
                else:
                    kind = "section" if dur_s > 0.0 else "marker"
                color = (
                    str(v_meta.get("color"))
                    if isinstance(v_meta, dict) and v_meta.get("color") is not None
                    else str(mk.get("color", ""))
                )
                label = str(mk.get("name", "") or "")
                notes = str(mk.get("comment", "") or "")
                cues.append(
                    TimelineCue(
                        start_seconds=max(0.0, start_s),
                        end_seconds=(start_s + dur_s if dur_s > 0.0 else None),
                        label=label,
                        kind=kind,
                        notes=notes,
                        color=color,
                    )
                )
                active_report.add_converted(f"otio:{label or 'unnamed'}@{start_s:.3f}s")
        children = node.get("children")
        if isinstance(children, list):
            schema = str(node.get("OTIO_SCHEMA", ""))
            child_offset = offset_s
            is_track = schema.startswith("Track.")
            for ch in children:
                _collect_markers(ch, child_offset)
                if is_track and isinstance(ch, dict):
                    sr = ch.get("source_range")
                    if isinstance(sr, dict):
                        child_offset += _otio_parse_rational_seconds(
                            sr.get("duration"), fps
                        )

    _collect_markers(doc, 0.0)
    if isinstance(doc.get("tracks"), dict):
        _collect_markers(doc["tracks"], 0.0)

    cues.sort(key=lambda c: c.start_seconds)
    return cues, active_report


# ---------------------------------------------------------------------------
# File I/O & Lane Helpers
# ---------------------------------------------------------------------------


def export_timeline_cues(
    cues: Sequence[TimelineCue],
    path: str | Path,
    *,
    format: str | None = None,
    fps: float = 24.0,
    title: str = "",
    report: InterchangeReport | None = None,
) -> InterchangeReport:
    """Export ``TimelineCue`` items to CSV, CMX3600 EDL, FCPXML, SRT, or WebVTT."""
    p = Path(path)
    fmt = _resolve_cue_format(p, format)
    active_report = (
        report
        if report is not None
        else InterchangeReport(format=fmt, direction="export")
    )
    if fmt == "csv":
        content = format_cues_csv(cues, report=active_report)
    elif fmt == "edl":
        content = format_cues_edl(
            cues, fps=fps, title=title or p.stem, report=active_report
        )
    elif fmt == "fcpxml":
        content = format_cues_fcpxml(
            cues, fps=fps, title=title or p.stem, report=active_report
        )
    elif fmt == "otio":
        content = format_cues_otio(
            cues, fps=fps, title=title or p.stem, report=active_report
        )
    elif fmt == "srt":
        content = format_cues_srt(cues, report=active_report)
    elif fmt == "vtt":
        content = format_cues_vtt(cues, report=active_report)
    else:
        raise ParameterValidationError(f"Unsupported timeline cue format: {fmt!r}")

    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return active_report


def import_timeline_cues(
    path: str | Path,
    *,
    format: str | None = None,
    fps: float = 24.0,
) -> tuple[list[TimelineCue], InterchangeReport]:
    """Import ``TimelineCue`` items from CSV, CMX3600 EDL, FCPXML, SRT, or WebVTT."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"Timeline cue file not found: {p}", path=str(p))
    if p.stat().st_size > _MAX_TIMELINE_TEXT_BYTES:
        raise ParameterValidationError(
            f"Timeline cue file exceeds {_MAX_TIMELINE_TEXT_BYTES} bytes: {p}",
            parameter="path",
            value=str(p),
        )
    fmt = _resolve_cue_format(p, format)
    if fmt == "fcpxml":
        return parse_cues_fcpxml(p.read_bytes())
    text = p.read_text(encoding="utf-8", errors="replace")
    if fmt == "csv":
        return parse_cues_csv(text)
    if fmt == "edl":
        return parse_cues_edl(text, fps=fps)
    if fmt == "otio":
        return parse_cues_otio(text, fps=fps)
    if fmt == "srt":
        return parse_cues_srt(text)
    if fmt == "vtt":
        return parse_cues_vtt(text)
    raise ParameterValidationError(f"Unsupported timeline cue format: {fmt!r}")


def cues_from_lanes(
    timeline: Timeline,
    *,
    markers: MarkerLane | None = None,
    sections: SectionsLane | None = None,
) -> list[TimelineCue]:
    """Convert ``MarkerLane`` and ``SectionsLane`` entries to ``TimelineCue`` items using ``timeline``."""
    out: list[TimelineCue] = []
    if sections is not None:
        for sec in sections.sections:
            start_s = float(timeline.beats_to_seconds(float(sec.start_beat)))
            end_s = float(timeline.beats_to_seconds(float(sec.end_beat)))
            out.append(
                TimelineCue(
                    start_seconds=max(0.0, start_s),
                    end_seconds=max(start_s, end_s),
                    label=str(sec.name),
                    kind="section",
                )
            )
    if markers is not None:
        for mk in markers.markers:
            start_s = float(timeline.beats_to_seconds(float(mk.beat)))
            out.append(
                TimelineCue(
                    start_seconds=max(0.0, start_s),
                    end_seconds=None,
                    label=str(mk.name),
                    kind="marker",
                    notes=str(mk.comment),
                    color=str(mk.color),
                )
            )
    out.sort(key=lambda c: c.start_seconds)
    return out


def apply_cues_to_lanes(
    cues: Sequence[TimelineCue],
    timeline: Timeline,
    *,
    markers: MarkerLane | None = None,
    sections: SectionsLane | None = None,
    replace: bool = False,
    report: InterchangeReport | None = None,
) -> InterchangeReport:
    """Apply ``TimelineCue`` items onto ``MarkerLane`` and/or ``SectionsLane`` using ``timeline``."""
    active_report = (
        report
        if report is not None
        else InterchangeReport(format="timeline_cues", direction="import")
    )
    if replace:
        if markers is not None:
            markers.markers.clear()
        if sections is not None:
            sections.sections.clear()

    existing_sec_names: set[str] = (
        {s.name for s in sections.sections} if sections is not None else set()
    )
    for idx, cue in enumerate(sorted(cues, key=lambda c: c.start_seconds), start=1):
        start_b = max(0.0, float(timeline.seconds_to_beats(cue.start_seconds)))
        is_ranged = (
            cue.kind in ("section", "subtitle")
            and cue.end_seconds is not None
            and cue.end_seconds > cue.start_seconds
        )
        if sections is not None and is_ranged:
            assert cue.end_seconds is not None
            end_b = float(timeline.seconds_to_beats(cue.end_seconds))
            length_b = max(0.01, end_b - start_b)
            base_name = cue.label.strip() or f"Section {idx}"
            unique_name = base_name
            suffix = 2
            while unique_name in existing_sec_names:
                unique_name = f"{base_name} ({suffix})"
                suffix += 1
            sections.add_section(unique_name, start_b, length_b)
            existing_sec_names.add(unique_name)
            active_report.add_converted(f"section:{unique_name}@{start_b:.3f}b")
        elif markers is not None:
            label = cue.label.strip() or f"Cue {idx}"
            markers.add(
                start_b,
                label,
                color=cue.color,
                comment=cue.notes,
            )
            if is_ranged:
                active_report.add_approximated(
                    "cue",
                    f"{cue.kind}:{label}@{start_b:.3f}b",
                    f"Ranged {cue.kind} cue collapsed to point marker because no SectionsLane was provided.",
                )
            else:
                active_report.add_converted(f"marker:{label}@{start_b:.3f}b")
        else:
            label = cue.label.strip() or f"Cue {idx}"
            active_report.add_dropped(
                "cue",
                f"{cue.kind}:{label}@{start_b:.3f}b",
                f"Cue dropped because no compatible target lane was provided for kind={cue.kind!r}.",
            )
    return active_report
