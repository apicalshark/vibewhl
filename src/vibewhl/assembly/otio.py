"""Pure-Python OpenTimelineIO (``.otio``) Session interchange.

Uses only the Python standard library (``json``, ``fractions.Fraction``) with
strict size, JSON nesting depth, and external media path traversal limits.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from vibewhl.assembly.session import Session
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import AssetNotFoundError, ParameterValidationError
from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.playlist import AudioClip, Clip, PatternClip
from vibewhl.core.timeline_interchange import (
    apply_cues_to_lanes,
    cues_from_lanes,
    parse_cues_otio,
)

__all__ = [
    "export_otio",
    "import_otio",
]

_MAX_OTIO_BYTES = 16 * 1024 * 1024
_MAX_OTIO_DEPTH = 64


def _rational_time(seconds: float, fps: float) -> dict[str, Any]:
    frac_rate = Fraction(fps).limit_denominator(1001)
    frac_val = Fraction(seconds).limit_denominator(1000000) * frac_rate
    return {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": float(frac_rate),
        "value": float(frac_val),
    }


def _parse_rational_seconds(rt: Any, default_fps: float = 24.0) -> float:
    if not isinstance(rt, dict):
        return 0.0
    try:
        v = Fraction(float(rt.get("value", 0.0))).limit_denominator(1000000)
        r = Fraction(float(rt.get("rate", default_fps))).limit_denominator(1000000)
        if r <= 0:
            return 0.0
        return float(v / r)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _validate_otio_depth(obj: Any, *, max_depth: int) -> None:
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            raise ParameterValidationError(
                f"OTIO JSON nesting depth exceeds maximum allowed ({max_depth}).",
                parameter="path",
            )
        if isinstance(cur, dict):
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))


def _resolve_media_url(
    target_url: str,
    *,
    root_dir: Path,
    allow_external_paths: bool,
) -> Path | None:
    if not target_url or not isinstance(target_url, str):
        return None
    if "\x00" in target_url:
        raise ParameterValidationError(
            "OTIO media reference contains NUL byte.",
            parameter="target_url",
        )
    parsed = urlparse(target_url)
    if parsed.scheme in ("http", "https", "ftp", "s3"):
        return None
    raw_path = unquote(parsed.path) if parsed.scheme == "file" else target_url
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = root_dir / candidate
    if candidate.is_symlink():
        raise ParameterValidationError(
            f"OTIO media reference must not be a symlink: {target_url!r}",
            parameter="target_url",
            value=target_url,
        )
    resolved = candidate.resolve()
    root_resolved = root_dir.resolve()
    if not allow_external_paths and not resolved.is_relative_to(root_resolved):
        raise ParameterValidationError(
            f"OTIO media reference escapes base directory: {target_url!r}",
            parameter="target_url",
            value=target_url,
        )
    return resolved


def export_otio(
    session: Session,
    path: str | Path,
    *,
    fps: float = 24.0,
    include_markers: bool = True,
    include_sections: bool = True,
) -> InterchangeReport:
    """Export a ``Session`` timeline, audio clips, and markers to OpenTimelineIO ``.otio``."""
    if not math.isfinite(fps) or fps <= 0.0:
        raise ParameterValidationError(
            f"fps must be finite and > 0, got {fps}",
            parameter="fps",
            value=fps,
        )
    out_path = Path(path)
    report = InterchangeReport(format="otio", direction="export")
    tl = session.timeline

    track_children: list[dict[str, Any]] = []
    for tname, track in session.tracks.items():
        items: list[dict[str, Any]] = []
        cursor_s = 0.0
        raw_clips = list(getattr(track, "clips", ()) or ())
        if not raw_clips and getattr(session, "playlist", None) is not None:
            raw_clips = list(session.playlist.clips_for(tname))
        clips_sorted: list[tuple[float, Any]] = [
            (float(c.start_beat), c) for c in raw_clips
        ]
        clips_sorted.sort(key=lambda pair: pair[0])

        track_audio = track.audio
        if (
            not clips_sorted
            and isinstance(track_audio, AudioBuffer)
            and track_audio.num_samples > 0
        ):
            dur_s = float(track_audio.num_samples) / float(SAMPLE_RATE)
            items.append(
                {
                    "OTIO_SCHEMA": "Clip.2",
                    "name": tname,
                    "media_reference": {
                        "OTIO_SCHEMA": "MissingReference.1",
                        "name": tname,
                        "metadata": {},
                    },
                    "source_range": {
                        "OTIO_SCHEMA": "TimeRange.1",
                        "start_time": _rational_time(0.0, fps),
                        "duration": _rational_time(dur_s, fps),
                    },
                    "markers": [],
                    "metadata": {"vibewhl": {"clip_type": "track_audio"}},
                }
            )
            cursor_s = dur_s
            report.add_approximated(
                "track_audio",
                tname,
                "In-memory Track.audio has no external file path; exported as MissingReference.1.",
            )

        for start_beat, clip in clips_sorted:
            start_s = max(0.0, float(tl.beats_to_seconds(start_beat)))
            if start_s > cursor_s + 1e-6:
                gap_s = start_s - cursor_s
                items.append(
                    {
                        "OTIO_SCHEMA": "Gap.1",
                        "name": "",
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": _rational_time(0.0, fps),
                            "duration": _rational_time(gap_s, fps),
                        },
                        "metadata": {},
                    }
                )
                cursor_s = start_s

            if isinstance(clip, AudioClip):
                trim_start_s = max(
                    0.0, float(getattr(clip, "trim_start_sec", 0.0) or 0.0)
                )
                trim_end_raw = getattr(clip, "trim_end_sec", None)
                if isinstance(clip.source, AudioBuffer):
                    avail_dur_s = float(clip.source.num_samples) / float(SAMPLE_RATE)
                    clip_label = tname
                else:
                    src_p = Path(clip.source)
                    clip_label = src_p.stem or tname
                    avail_dur_s = 0.0
                if trim_end_raw is not None:
                    dur_s = max(0.0, float(trim_end_raw) - trim_start_s)
                elif avail_dur_s > 0.0:
                    dur_s = max(0.0, avail_dur_s - trim_start_s)
                else:
                    dur_s = 0.0
                if clip.length_beats is not None:
                    dur_s = max(
                        0.0,
                        float(tl.beats_to_seconds(start_beat + clip.length_beats))
                        - start_s,
                    )
                src_path = clip.source_path or (
                    str(clip.source) if isinstance(clip.source, (str, Path)) else None
                )
                if src_path:
                    media_ref: dict[str, Any] = {
                        "OTIO_SCHEMA": "ExternalReference.1",
                        "target_url": str(src_path),
                        "available_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": _rational_time(0.0, fps),
                            "duration": _rational_time(
                                avail_dur_s
                                if avail_dur_s > 0.0
                                else (trim_start_s + dur_s),
                                fps,
                            ),
                        },
                        "metadata": {},
                    }
                else:
                    media_ref = {
                        "OTIO_SCHEMA": "MissingReference.1",
                        "name": clip_label,
                        "metadata": {},
                    }
                    report.add_approximated(
                        "audio_clip",
                        f"{tname}:{clip_label}",
                        "In-memory AudioClip has no source_path; exported as MissingReference.1.",
                    )
                if bool(getattr(clip, "phase_invert", False)):
                    report.add_dropped(
                        "clips",
                        f"{tname}:{clip_label}.phase_invert",
                        "Per-clip phase_invert is not supported natively in OpenTimelineIO.",
                    )
                vw_clip_meta: dict[str, Any] = {"clip_type": "audio"}
                if bool(getattr(clip, "phase_invert", False)):
                    vw_clip_meta["phase_invert"] = True
                items.append(
                    {
                        "OTIO_SCHEMA": "Clip.2",
                        "name": clip_label,
                        "media_reference": media_ref,
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": _rational_time(
                                trim_start_s,
                                fps,
                            ),
                            "duration": _rational_time(dur_s, fps),
                        },
                        "markers": [],
                        "metadata": {"vibewhl": vw_clip_meta},
                    }
                )
                cursor_s = max(cursor_s, start_s + dur_s)
                report.add_converted(f"audio_clip:{tname}:{clip_label}")
            elif isinstance(clip, PatternClip):
                dur_beats = float(getattr(clip, "length_beats", 4.0) or 4.0)
                dur_s = max(
                    0.0,
                    float(tl.beats_to_seconds(start_beat + dur_beats)) - start_s,
                )
                items.append(
                    {
                        "OTIO_SCHEMA": "Clip.2",
                        "name": getattr(clip, "name", None) or f"{tname}_pattern",
                        "media_reference": {
                            "OTIO_SCHEMA": "MissingReference.1",
                            "name": getattr(clip, "name", None) or f"{tname}_pattern",
                            "metadata": {},
                        },
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": _rational_time(0.0, fps),
                            "duration": _rational_time(dur_s, fps),
                        },
                        "markers": [],
                        "metadata": {
                            "vibewhl": {
                                "clip_type": "pattern",
                                "note_count": len(clip.pattern.notes),
                            }
                        },
                    }
                )
                cursor_s = max(cursor_s, start_s + dur_s)
                report.add_approximated(
                    "pattern_clip",
                    f"{tname}:{getattr(clip, 'name', '') or 'pattern'}",
                    "MIDI PatternClip exported as OTIO Clip with MissingReference.1.",
                )
            else:
                report.add_dropped(
                    "clip",
                    f"{tname}:{type(clip).__name__}",
                    f"Clip type {type(clip).__name__} is not representable in OTIO.",
                )

        # ADR 0025: record track-level features omitted by OTIO
        if track.fx is not None and bool(getattr(track.fx, "stages", None)):
            report.add_dropped(
                "effects",
                f"{tname}.fx",
                "Track insert FX chain is not representable in OTIO.",
            )
        if getattr(track, "sends", None):
            report.add_dropped(
                "sends",
                f"{tname}.sends",
                "Track sends are not representable in OTIO.",
            )
        if any(
            getattr(track, attr, None) is not None
            for attr in (
                "volume_automation",
                "pan_automation",
                "width_automation",
                "mute_automation",
            )
        ):
            report.add_dropped(
                "automation",
                f"{tname}.automation",
                "Track automation lanes are not representable in OTIO.",
            )
        if getattr(track, "modulations", None):
            report.add_dropped(
                "modulation",
                f"{tname}.modulations",
                "Track modulation routes are not representable in OTIO.",
            )

        track_children.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "name": tname,
                "kind": "Audio",
                "children": items,
                "markers": [],
                "metadata": {
                    "vibewhl": {
                        "fader_db": float(getattr(track, "fader_db", 0.0)),
                        "pan": float(getattr(track, "pan", 0.0)),
                        "mute": bool(getattr(track, "mute", False)),
                    }
                },
            }
        )
        report.add_converted(f"track:{tname}")

    cues = cues_from_lanes(
        tl,
        markers=session.playlist.markers if include_markers else None,
        sections=session.playlist.sections if include_sections else None,
    )
    markers_json: list[dict[str, Any]] = []
    for cue in cues:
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
                    "start_time": _rational_time(cue.start_seconds, fps),
                    "duration": _rational_time(dur_s, fps),
                },
                "metadata": {"vibewhl": {"kind": cue.kind, "color": cue.color}},
            }
        )
        report.add_converted(
            f"marker:{cue.label or 'unnamed'}@{cue.start_seconds:.3f}s"
        )

    # ADR 0025: record session-level features omitted by OTIO
    if getattr(session, "buses", None):
        report.add_dropped(
            "buses",
            "session.buses",
            f"Session buses ({len(session.buses)}) are not representable in OTIO.",
        )
    if getattr(session, "sidechains", None):
        report.add_dropped(
            "sidechains",
            "session.sidechains",
            f"Session sidechains ({len(session.sidechains)}) are not representable in OTIO.",
        )
    if getattr(session, "modulations", None) or getattr(session, "modulators", None):
        report.add_dropped(
            "modulation",
            "session.modulations",
            "Session modulators/modulations are not representable in OTIO.",
        )
    if getattr(session, "vca_groups", None):
        report.add_dropped(
            "mixer",
            "session.vca_groups",
            f"Session VCA groups ({len(session.vca_groups)}) are not representable in OTIO.",
        )
    if getattr(session, "link_groups", None):
        report.add_dropped(
            "mixer",
            "session.link_groups",
            f"Session link groups ({len(session.link_groups)}) are not representable in OTIO.",
        )
    if getattr(session, "folders", None):
        report.add_dropped(
            "folders",
            "session.folders",
            f"Session folders ({len(session.folders)}) are not representable in OTIO.",
        )
    if session.master_fx is not None and bool(
        getattr(session.master_fx, "stages", None)
    ):
        report.add_dropped(
            "effects",
            "session.master_fx",
            "Session master_fx chain is not representable in OTIO.",
        )

    doc = {
        "OTIO_SCHEMA": "Timeline.1",
        "name": getattr(session, "title", None) or "vibewhl",
        "global_start_time": _rational_time(0.0, fps),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": track_children,
            "markers": markers_json,
            "metadata": {},
        },
        "metadata": {
            "vibewhl": {
                "bpm": float(session.bpm),
                "bars": float(session.bars),
                "beats_per_bar": int(getattr(session, "beats_per_bar", 4) or 4),
                "sample_rate": SAMPLE_RATE,
                "fps": float(fps),
            }
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return report


def import_otio(
    path: str | Path,
    *,
    bpm: float | None = None,
    base_dir: str | Path | None = None,
    max_bytes: int = _MAX_OTIO_BYTES,
    max_depth: int = _MAX_OTIO_DEPTH,
    allow_external_paths: bool = False,
) -> tuple[Session, InterchangeReport]:
    """Import an OpenTimelineIO ``.otio`` document into a ``Session``."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"OTIO file not found: {p}", path=str(p))
    if p.stat().st_size > max_bytes:
        raise ParameterValidationError(
            f"OTIO file exceeds maximum size ({max_bytes} bytes): {p}",
            parameter="path",
            value=str(p),
        )
    raw_bytes = p.read_bytes()
    if len(raw_bytes) > max_bytes:
        raise ParameterValidationError(
            f"OTIO file exceeds maximum size ({max_bytes} bytes): {p}",
            parameter="path",
            value=str(p),
        )
    text = raw_bytes.decode("utf-8", errors="replace")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ParameterValidationError(
            f"Invalid OTIO JSON in {p}: {exc}", parameter="path", value=str(p)
        ) from exc
    if not isinstance(doc, dict):
        raise ParameterValidationError(
            "OTIO document root must be a JSON object.",
            parameter="path",
            value=str(p),
        )
    _validate_otio_depth(doc, max_depth=max_depth)

    report = InterchangeReport(format="otio", direction="import")
    meta = doc.get("metadata")
    v_meta = meta.get("vibewhl") if isinstance(meta, dict) else {}
    if not isinstance(v_meta, dict):
        v_meta = {}
    eff_bpm = float(bpm if bpm is not None else v_meta.get("bpm", 120.0))
    eff_fps = float(v_meta.get("fps", 24.0))
    eff_bars = float(v_meta.get("bars", 8.0))
    eff_bpb = max(1, int(v_meta.get("beats_per_bar", 4)))
    eff_title = str(doc.get("name") or "Untitled")
    session = Session(
        bpm=eff_bpm,
        bars=max(1.0, eff_bars),
        beats_per_bar=eff_bpb,
        title=eff_title,
    )

    root_dir = Path(base_dir) if base_dir is not None else p.parent
    max_end_beat = 0.0

    tracks_node = doc.get("tracks")
    track_list = (
        tracks_node.get("children", [])
        if isinstance(tracks_node, dict)
        and isinstance(tracks_node.get("children"), list)
        else []
    )
    for idx, tnode in enumerate(track_list, start=1):
        if not isinstance(tnode, dict):
            continue
        kind = str(tnode.get("kind", "Audio"))
        if kind.lower() != "audio":
            report.add_dropped(
                "track",
                str(tnode.get("name", f"track_{idx}")),
                f"Non-audio OTIO track kind={kind!r} skipped.",
            )
            continue
        tname = str(tnode.get("name", "") or f"track_{idx}")
        track_clips: list[Clip] = []
        cursor_s = 0.0
        for item in tnode.get("children", []):
            if not isinstance(item, dict):
                continue
            schema = str(item.get("OTIO_SCHEMA", ""))
            sr = item.get("source_range")
            dur_s = (
                _parse_rational_seconds(sr.get("duration"), eff_fps)
                if isinstance(sr, dict)
                else 0.0
            )
            if schema.startswith("Gap."):
                cursor_s += max(0.0, dur_s)
                continue
            if schema.startswith("Clip."):
                mref = item.get("media_reference")
                start_beat = float(session.timeline.seconds_to_beats(cursor_s))
                end_beat = float(
                    session.timeline.seconds_to_beats(cursor_s + max(0.0, dur_s))
                )
                max_end_beat = max(max_end_beat, end_beat)
                if (
                    isinstance(mref, dict)
                    and str(mref.get("OTIO_SCHEMA", "")).startswith(
                        "ExternalReference."
                    )
                    and mref.get("target_url")
                ):
                    resolved = _resolve_media_url(
                        str(mref["target_url"]),
                        root_dir=root_dir,
                        allow_external_paths=allow_external_paths,
                    )
                    if resolved is not None and resolved.is_file():
                        trim_start_s = (
                            max(
                                0.0,
                                _parse_rational_seconds(sr.get("start_time"), eff_fps),
                            )
                            if isinstance(sr, dict) and sr.get("start_time") is not None
                            else 0.0
                        )
                        trim_end_s = trim_start_s + dur_s if dur_s > 0.0 else None
                        vw_meta = (
                            item.get("metadata", {}).get("vibewhl", {})
                            if isinstance(item.get("metadata"), dict)
                            else {}
                        )
                        clip_phase_inv = bool(
                            isinstance(vw_meta, dict)
                            and vw_meta.get("phase_invert", False)
                        )
                        track_clips.append(
                            AudioClip(
                                source=resolved,
                                start_beat=start_beat,
                                trim_start_sec=trim_start_s,
                                trim_end_sec=trim_end_s,
                                phase_invert=clip_phase_inv,
                            )
                        )
                        report.add_converted(f"audio_clip:{tname}:{resolved.name}")
                    else:
                        report.add_dropped(
                            "audio_clip",
                            f"{tname}:{item.get('name', '')}",
                            f"External media file not found: {mref.get('target_url')}",
                        )
                else:
                    report.add_approximated(
                        "clip",
                        f"{tname}:{item.get('name', '')}",
                        "Clip without ExternalReference.1 imported as empty placeholder.",
                    )
                cursor_s += max(0.0, dur_s)
            else:
                report.add_dropped(
                    "timeline_item",
                    f"{tname}:{item.get('name', schema or 'unknown')}",
                    f"Unsupported OTIO timeline item schema {schema!r} skipped.",
                )

        t_meta = tnode.get("metadata")
        tv_meta = t_meta.get("vibewhl") if isinstance(t_meta, dict) else {}
        if not isinstance(tv_meta, dict):
            tv_meta = {}
        if track_clips:
            session.add_track(
                tname,
                clips=track_clips,
                fader_db=float(tv_meta.get("fader_db", 0.0)),
                pan=float(tv_meta.get("pan", 0.0)),
                mute=bool(tv_meta.get("mute", False)),
                overwrite=True,
            )
        else:
            session.add_track(
                tname,
                audio=AudioBuffer.silence(0),
                fader_db=float(tv_meta.get("fader_db", 0.0)),
                pan=float(tv_meta.get("pan", 0.0)),
                mute=bool(tv_meta.get("mute", False)),
                overwrite=True,
            )
        report.add_converted(f"track:{tname}")

    if max_end_beat > 0.0:
        needed_bars = max(
            eff_bars, math.ceil(max_end_beat / float(session.beats_per_bar))
        )
        session.bars = float(needed_bars)

    cues, _ = parse_cues_otio(text, fps=eff_fps)
    if cues:
        apply_cues_to_lanes(
            cues,
            session.timeline,
            markers=session.playlist.markers,
            sections=session.playlist.sections,
            report=report,
        )

    return session, report
