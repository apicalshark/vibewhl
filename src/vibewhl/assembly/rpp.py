"""Pure-Python bidirectional REAPER ``.rpp`` ASCII project import and export.

Parses and serializes REAPER ``<REAPER_PROJECT ...>`` chunk trees using only the
Python standard library plus existing ``vibewhl`` primitives—zero external
parsers, zero VST/CLAP hosting, and strict security bounds on untrusted files.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip, PatternClip
from vibewhl.core.routing_types import SendRoute, _normalize_sends
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.theory.meter import MeterChange, MeterMap

if TYPE_CHECKING:
    from vibewhl.assembly.session import Bus, Session, Track

__all__ = [
    "RPP_NOTE_FIELD_COVERAGE",
    "RPP_SESSION_FIELD_COVERAGE",
    "RPP_TRACK_FIELD_COVERAGE",
    "export_rpp",
    "import_rpp",
]

# Explicit ADR 0025 interchange field-coverage manifests for REAPER .rpp export.
# Enforced by automated contract tests in tests/test_architecture_contracts.py.
RPP_SESSION_FIELD_COVERAGE: dict[str, str] = {
    "bpm": "rpp",
    "bars": "rpp",
    "beats_per_bar": "rpp",
    "title": "rpp",
    "tempo_points": "rpp",
    "meter_map": "rpp",
    "tuning": "dropped",
    "tracks": "rpp",
    "buses": "rpp",
    "vca_groups": "dropped",
    "link_groups": "dropped",
    "folders": "rpp",
    "grooves": "dropped",
    "groove_track": "dropped",
    "mix_variants": "dropped",
    "render_matrix": "dropped",
    "sidechains": "dropped",
    "master_fx": "dropped",
    "master_gain_db": "dropped",
    "master_width": "dropped",
    "pan_law": "dropped",
    "modulations": "dropped",
    "modulators": "dropped",
    "post_master_fx": "dropped",
    "playlist": "rpp",
    "cache_dir": "transient",
    "delay_compensation": "dropped",
    "_render_midi_cache": "transient",
    "_render_trim_leading_samples": "transient",
    "_mix_snapshots": "dropped",
    "_control_room": "dropped",
    "_cue_mixes": "dropped",
    "_listen_config": "dropped",
    "_reference_audio": "transient",
    "_reference_name": "transient",
    "_mute_overrides": "transient",
    "_last_validated_freeze_fingerprints": "transient",
    "_spatial_placements": "dropped",
}

RPP_TRACK_FIELD_COVERAGE: dict[str, str] = {
    "name": "rpp",
    "audio": "rpp",
    "trim_db": "rpp",
    "pan": "rpp",
    "pan_mode": "dropped",
    "pan_law": "dropped",
    "pan_l": "dropped",
    "pan_r": "dropped",
    "width": "dropped",
    "phase_invert": "dropped",
    "offset_samples": "rpp",
    "delay_ms": "dropped",
    "fx": "dropped",
    "bus": "rpp",
    "sends": "rpp",
    "volume_automation": "rpp",
    "pan_automation": "rpp",
    "mute": "rpp",
    "solo": "rpp",
    "solo_safe": "dropped",
    "width_automation": "dropped",
    "mute_automation": "dropped",
    "modulations": "dropped",
    "instrument": "dropped",
    "clips": "rpp",
    "follow_chords": "dropped",
    "follow_key": "dropped",
    "key_mode": "dropped",
    "fader_db": "rpp",
    "midi_fx": "dropped",
    "articulation_map": "dropped",
    "tuning": "dropped",
    "overlap_mode": "dropped",
    "folder": "rpp",
    "groove": "dropped",
    "groove_sync": "dropped",
    "groove_timing_amount": "dropped",
    "groove_velocity_amount": "dropped",
    "_playlist": "transient",
    "freeze_state": "transient",
}

RPP_NOTE_FIELD_COVERAGE: dict[str, str] = {
    "pitch": "rpp",
    "start_beat": "rpp",
    "duration_beats": "rpp",
    "velocity": "rpp",
    "channel": "rpp",
    "fine_pitch_cents": "dropped",
    "pan": "dropped",
    "slide": "dropped",
    "porta": "dropped",
    "chance": "dropped",
    "velocity_range": "dropped",
    "mod_x": "dropped",
    "mod_y": "dropped",
    "expression": "dropped",
    "articulation": "dropped",
}

# Security limits matching dawproject.py
_MAX_RPP_BYTES = 16 * 1024 * 1024  # 16 MiB
_MAX_RPP_DEPTH = 32
_MAX_RPP_TRACKS = 512
_MAX_RPP_ITEMS = 8192
_MAX_AUDIO_CLIP_SAMPLES = SAMPLE_RATE * 1800  # 30 min at 48 kHz
_MAX_AUDIO_TOTAL_SAMPLES = SAMPLE_RATE * 3600  # 60 min cumulative decoded PCM
_MAX_SESSION_SECONDS = 7200.0
_MIN_BPM = 10.0
_MAX_BPM = 999.0
_MAX_METER_NUMERATOR = 64
_DEFAULT_PPQ = 960

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


# ---------------------------------------------------------------------------
# Internal ASCII chunk tree representation
# ---------------------------------------------------------------------------


@dataclass
class _RppChunk:
    """One ``<TAG ...> ... >`` node in a REAPER ``.rpp`` ASCII tree."""

    tag: str
    args: list[str] = field(default_factory=list)
    props: list[tuple[str, list[str]]] = field(default_factory=list)
    children: list[_RppChunk] = field(default_factory=list)

    def first_prop(self, key: str) -> list[str] | None:
        for k, vals in self.props:
            if k == key:
                return vals
        return None

    def all_props(self, key: str) -> list[list[str]]:
        return [vals for k, vals in self.props if k == key]

    def children_named(self, tag: str) -> list[_RppChunk]:
        return [c for c in self.children if c.tag == tag]


def _tokenize_rpp_line(line: str) -> list[str]:
    """Tokenize a single RPP line supporting REAPER quotes (`\"`, `'`, `` ` ``)."""
    s = line.strip()
    if not s:
        return []
    tokens: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            break
        ch = s[i]
        if ch in ('"', "'", "`"):
            quote = ch
            i += 1
            start = i
            while i < n and s[i] != quote:
                i += 1
            tokens.append(s[start:i])
            if i < n:
                i += 1
        else:
            start = i
            while i < n and not s[i].isspace():
                i += 1
            tokens.append(s[start:i])
    return tokens


def _quote_rpp(text: str) -> str:
    """Quote a string safely for REAPER RPP lines."""
    cleaned = str(text).replace("\r", " ").replace("\n", " ")
    if not cleaned:
        return '""'
    if '"' not in cleaned:
        return f'"{cleaned}"'
    if "'" not in cleaned:
        return f"'{cleaned}'"
    escaped = cleaned.replace("`", "'")
    return f"`{escaped}`"


def _parse_rpp_tree(text: str) -> _RppChunk:
    """Parse REAPER ASCII chunk tree with strict nesting depth enforcement."""
    stack: list[_RppChunk] = []
    root: _RppChunk | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == ">":
            if not stack:
                raise ParameterValidationError(
                    "Malformed RPP file: unexpected closing '>' without open chunk.",
                    parameter="rpp",
                )
            closed = stack.pop()
            if not stack:
                root = closed
            continue
        if line.startswith("<"):
            if len(stack) >= _MAX_RPP_DEPTH:
                raise ParameterValidationError(
                    f"RPP chunk nesting exceeds maximum depth of {_MAX_RPP_DEPTH}.",
                    parameter="rpp",
                    value=len(stack) + 1,
                )
            tokens = _tokenize_rpp_line(line[1:])
            if not tokens:
                raise ParameterValidationError(
                    "Malformed RPP file: empty chunk header '<'.",
                    parameter="rpp",
                )
            node = _RppChunk(tag=tokens[0].upper(), args=tokens[1:])
            if stack:
                stack[-1].children.append(node)
            stack.append(node)
            continue

        if not stack:
            continue
        tokens = _tokenize_rpp_line(line)
        if tokens:
            stack[-1].props.append((tokens[0].upper(), tokens[1:]))

    if stack:
        raise ParameterValidationError(
            f"Malformed RPP file: unclosed chunk <{stack[-1].tag}>.",
            parameter="rpp",
        )
    if root is None or root.tag != "REAPER_PROJECT":
        raise ParameterValidationError(
            "Invalid RPP file: root chunk must be <REAPER_PROJECT>.",
            parameter="rpp",
        )
    return root


# ---------------------------------------------------------------------------
# Numeric & path helpers
# ---------------------------------------------------------------------------


def _fmt_float(value: float) -> str:
    v = float(value)
    if not math.isfinite(v) or abs(v) < 1e-12:
        return "0"
    return f"{v:.6f}".rstrip("0").rstrip(".")


def _parse_float(raw: str | None, default: float = 0.0) -> float:
    if raw is None:
        return default
    try:
        v = float(raw)
        return v if math.isfinite(v) else default
    except ValueError:
        return default


def _parse_int(raw: str | None, default: int = 0) -> int:
    if raw is None:
        return default
    try:
        return round(float(raw))
    except ValueError:
        return default


def _db_to_linear(db: float) -> float:
    if not math.isfinite(db) or db <= -120.0:
        return 0.0
    return float(10.0 ** (db / 20.0))


def _linear_to_db(gain: float) -> float:
    if not math.isfinite(gain) or gain <= 1e-6:
        return -96.0
    return max(-96.0, min(24.0, float(20.0 * math.log10(gain))))


def _safe_filename(name: str, fallback: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name.strip()).strip("._")
    return cleaned or fallback


def _validate_and_resolve_media_path(project_dir: Path, raw_ref: str) -> Path:
    """Resolve a relative WAV reference strictly inside ``project_dir`` (no symlinks)."""
    ref = raw_ref.strip()
    if not ref:
        raise ParameterValidationError(
            "Empty media file path in RPP <SOURCE WAVE>.",
            parameter="file",
            value=raw_ref,
        )
    if "\x00" in ref:
        raise ParameterValidationError(
            "NUL byte in RPP media file path.",
            parameter="file",
            value=raw_ref,
        )
    norm = ref.replace("\\", "/")
    if norm.startswith("/") or _WINDOWS_DRIVE_RE.match(norm):
        raise ParameterValidationError(
            f"Absolute media path is not allowed in RPP import: {raw_ref!r}",
            parameter="file",
            value=raw_ref,
        )
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ParameterValidationError(
            f"Directory traversal in RPP media path is not allowed: {raw_ref!r}",
            parameter="file",
            value=raw_ref,
        )

    root_resolved = project_dir.resolve()
    cur = project_dir
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ParameterValidationError(
                f"Symlink media path is not allowed in RPP import: {raw_ref!r}",
                parameter="file",
                value=raw_ref,
            )
    resolved = cur.resolve()
    if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
        raise ParameterValidationError(
            f"RPP media path escapes project directory: {raw_ref!r}",
            parameter="file",
            value=raw_ref,
        )
    if not resolved.exists():
        raise AssetNotFoundError(
            f"Referenced RPP media file not found: {resolved}",
            path=str(resolved),
        )
    return resolved


# ---------------------------------------------------------------------------
# MIDI chunk encode / decode
# ---------------------------------------------------------------------------


def _encode_midi_source_lines(
    pattern: Pattern,
    *,
    ppq: int = _DEFAULT_PPQ,
    clip_length_beats: float | None = None,
) -> list[str]:
    """Serialize a ``Pattern`` into REAPER ``<SOURCE MIDI>`` event lines."""
    events: list[tuple[int, int, int, int, int]] = []
    # Tuple: (tick, sort_order, status, data1, data2)
    for note in pattern.notes:
        start_tick = max(0, round(float(note.start_beat) * ppq))
        dur_ticks = max(1, round(float(note.duration_beats) * ppq))
        pitch = max(0, min(127, int(note.pitch)))
        vel = max(1, min(127, int(note.velocity)))
        ch = max(0, min(15, int(getattr(note, "channel", 0))))
        events.append((start_tick, 2, 0x90 | ch, pitch, vel))
        events.append((start_tick + dur_ticks, 1, 0x80 | ch, pitch, 0))

    for cc in getattr(pattern, "cc_events", ()):
        tick = max(0, round(float(cc.beat) * ppq))
        ch = max(0, min(15, int(getattr(cc, "channel", 0))))
        events.append(
            (
                tick,
                0,
                0xB0 | ch,
                max(0, min(127, int(cc.controller))),
                max(0, min(127, int(cc.value))),
            )
        )

    for pb in getattr(pattern, "pitch_bends", ()):
        tick = max(0, round(float(pb.beat) * ppq))
        ch = max(0, min(15, int(getattr(pb, "channel", 0))))
        raw14 = max(0, min(16383, round((float(pb.semitones) / 2.0) * 8192.0) + 8192))
        events.append((tick, 0, 0xE0 | ch, raw14 & 0x7F, (raw14 >> 7) & 0x7F))

    events.sort(key=lambda e: (e[0], e[1]))
    end_tick = max(
        events[-1][0] if events else 0,
        round((clip_length_beats or pattern.length_beats or 4.0) * ppq),
    )

    lines = [
        f"HASDATA 1 {ppq} QN",
        "CCINTERP 32",
    ]
    prev_tick = 0
    for tick, _order, status, d1, d2 in events:
        delta = max(0, tick - prev_tick)
        prev_tick = tick
        lines.append(f"E {delta} {status:02x} {d1:02x} {d2:02x}")
    # End-of-track marker (B0 7B 00 = All Notes Off, standard REAPER convention)
    tail_delta = max(0, end_tick - prev_tick)
    lines.append(f"E {tail_delta} b0 7b 00")
    return lines


def _decode_midi_source_chunk(
    midi_chunk: _RppChunk,
    *,
    fallback_length_beats: float,
) -> Pattern:
    """Parse a REAPER ``<SOURCE MIDI>`` chunk into a ``Pattern``."""
    ppq = _DEFAULT_PPQ
    hasdata = midi_chunk.first_prop("HASDATA")
    if hasdata and len(hasdata) >= 2:
        parsed_ppq = _parse_int(hasdata[1], _DEFAULT_PPQ)
        if parsed_ppq > 0:
            ppq = parsed_ppq

    notes: list[NoteEvent] = []
    cc_events: list[CCEvent] = []
    pb_events: list[PitchBendEvent] = []
    active: dict[tuple[int, int], list[tuple[int, int]]] = {}

    cur_tick = 0
    for key, vals in midi_chunk.props:
        if key not in ("E", "EM") or len(vals) < 3:
            continue
        delta = max(0, _parse_int(vals[0], 0))
        cur_tick += delta
        try:
            status = int(vals[1], 16)
            d1 = int(vals[2], 16)
            d2 = int(vals[3], 16) if len(vals) >= 4 else 0
        except ValueError:
            continue

        msg_type = status & 0xF0
        ch = status & 0x0F
        if msg_type == 0x90 and d2 > 0:
            active.setdefault((ch, d1), []).append((cur_tick, d2))
        elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
            stack = active.get((ch, d1))
            if stack:
                start_tick, vel = stack.pop(0)
                dur_beats = max(1.0 / ppq, (cur_tick - start_tick) / ppq)
                notes.append(
                    NoteEvent(
                        pitch=max(0, min(127, d1)),
                        start_beat=start_tick / ppq,
                        duration_beats=dur_beats,
                        velocity=max(1, min(127, vel)),
                        channel=ch,
                    )
                )
        elif msg_type == 0xB0:
            # Skip REAPER's synthetic All Notes Off (CC 123) end-of-item marker
            if d1 == 123 and d2 == 0:
                continue
            cc_events.append(
                CCEvent(
                    beat=cur_tick / ppq,
                    controller=max(0, min(127, d1)),
                    value=max(0, min(127, d2)),
                    channel=ch,
                )
            )
        elif msg_type == 0xE0:
            val14 = ((d2 & 0x7F) << 7) | (d1 & 0x7F)
            semitones = max(-2.0, min(2.0, ((val14 - 8192) / 8192.0) * 2.0))
            pb_events.append(
                PitchBendEvent(
                    beat=cur_tick / ppq,
                    semitones=semitones,
                    channel=ch,
                )
            )

    # Close any hanging note-ons at item end
    end_beats = max(fallback_length_beats, cur_tick / ppq if cur_tick > 0 else 0.0)
    for (ch, pitch), pending in active.items():
        for start_tick, vel in pending:
            start_beat = start_tick / ppq
            dur = max(0.25, end_beats - start_beat)
            notes.append(
                NoteEvent(
                    pitch=max(0, min(127, pitch)),
                    start_beat=start_beat,
                    duration_beats=dur,
                    velocity=max(1, min(127, vel)),
                    channel=ch,
                )
            )

    notes.sort(key=lambda n: (n.start_beat, n.pitch))
    length_beats = max(
        fallback_length_beats,
        max((n.start_beat + n.duration_beats for n in notes), default=0.0),
        0.25,
    )
    return Pattern(
        notes=notes,
        length_beats=length_beats,
        cc_events=cc_events,
        pitch_bends=pb_events,
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _emit_envelope_chunk(
    tag: str,
    lane: AutomationLane,
    timeline: Timeline,
    *,
    is_volume: bool,
) -> list[str]:
    """Serialize an ``AutomationLane`` into ``<VOLENV2>`` or ``<PANENV2>`` lines."""
    lines = [
        f"  <{tag}",
        "    ACT 1 -1",
        "    VIS 1 1 1",
    ]
    for pt in lane.points:
        t_sec = timeline.beats_to_seconds(float(pt.beat))
        val = _db_to_linear(float(pt.value)) if is_volume else float(pt.value)
        shape = 1 if pt.curve == "step" else 0
        lines.append(f"    PT {_fmt_float(t_sec)} {_fmt_float(val)} {shape}")
    lines.append("  >")
    return lines


def export_rpp(
    session: Session,
    path: str | Path,
) -> InterchangeReport:
    """Export a ``Session`` to a REAPER ``.rpp`` ASCII project file.

    Audio clips and pre-rendered track buffers are written as WAV files into a
    sibling ``<stem>_media/`` directory referenced by relative paths.

    Returns an ``InterchangeReport(format="rpp", direction="export", ...)``.
    """
    from vibewhl.assembly.session import Session as _Session

    if not isinstance(session, _Session):
        raise TypeValidationError(
            "export_rpp expects a Session instance.",
            expected_type="Session",
            actual_type=type(session).__name__,
        )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = InterchangeReport(format="rpp", direction="export")

    timeline = session.timeline
    bpm = float(timeline.bpm)
    meter_map = timeline.meter_map
    if meter_map is not None and meter_map.changes:
        init_num = int(meter_map.changes[0].numerator)
        init_den = int(meter_map.changes[0].denominator)
    else:
        init_num = int(timeline.beats_per_bar)
        init_den = 4

    lines: list[str] = [
        '<REAPER_PROJECT 0.1 "7.0/vibewhl" 0',
        f"  SAMPLERATE {int(SAMPLE_RATE)} 0 0",
        f"  TEMPO {_fmt_float(bpm)} {init_num} {init_den}",
    ]
    report.add_converted(f"tempo:{bpm:g}bpm ({init_num}/{init_den})")

    # Tempo / meter envelope
    tempo_points = list(timeline.tempo_points)
    meter_changes = list(meter_map.changes) if meter_map is not None else []
    if len(tempo_points) > 1 or len(meter_changes) > 1:
        lines.append("  <TEMPOENVEX")
        lines.append("    ACT 1 -1")
        # Build ordered points preserving linear (shape=0) vs square/step (shape=1).
        # In Timeline.tempo_points, duplicate beat positions [(b, bpm_prev), (b, bpm_new)]
        # encode a step jump at beat b (meaning the preceding segment had shape=1).
        sorted_tp = sorted(tempo_points, key=lambda x: x[0])
        step_target_beats: set[float] = set()
        dedup_tp: list[tuple[float, float]] = []
        for bp, pt_bpm in sorted_tp:
            bf = float(bp)
            if dedup_tp and abs(dedup_tp[-1][0] - bf) <= 1e-9:
                step_target_beats.add(dedup_tp[-1][0])
                dedup_tp[-1] = (dedup_tp[-1][0], float(pt_bpm))
            else:
                dedup_tp.append((bf, float(pt_bpm)))

        # Merge tempo points and meter changes by beat
        env_beats: dict[float, tuple[float, int]] = {}
        for bf, pt_bpm in dedup_tp:
            env_beats[bf] = (pt_bpm, 0)
        for mc in meter_changes:
            b_pos = float(timeline.bars_to_beats(mc.bar))
            ts_packed = (int(mc.denominator) << 16) | int(mc.numerator)
            fallback_bpm = next(
                (float(pt_b) for bp, pt_b in reversed(dedup_tp) if float(bp) <= b_pos),
                bpm,
            )
            cur_bpm = env_beats.get(b_pos, (fallback_bpm, 0))[0]
            env_beats[b_pos] = (cur_bpm, ts_packed)
        ordered_beats = sorted(env_beats)
        for idx_pt, b_pos in enumerate(ordered_beats):
            pt_bpm, ts_packed = env_beats[b_pos]
            t_sec = timeline.beats_to_seconds(b_pos)
            # Shape: 0 = linear ramp to next point, 1 = square/step hold
            if idx_pt + 1 < len(ordered_beats):
                next_b = ordered_beats[idx_pt + 1]
                next_bpm = env_beats[next_b][0]
                is_step = next_b in step_target_beats or abs(next_bpm - pt_bpm) <= 1e-9
                shape = 1 if is_step else 0
            else:
                shape = 1
            lines.append(
                f"    PT {_fmt_float(t_sec)} {_fmt_float(pt_bpm)} {shape} {ts_packed}"
            )
        lines.append("  >")
        report.add_converted(f"tempo_envelope:{len(env_beats)} points")

    # Paired regions (sections, flags bit 0 = 1) and point markers (flags bit 0 = 0)
    sections_list = list(session.playlist.sections.sections)
    next_marker_id = 1
    for section in sections_list:
        start_sec = timeline.beats_to_seconds(float(section.start_beat))
        end_sec = timeline.beats_to_seconds(float(section.end_beat))
        reg_id = next_marker_id
        next_marker_id += 1
        lines.append(
            f"  MARKER {reg_id} {_fmt_float(start_sec)} {_quote_rpp(section.name)} 1 0 1 R"
        )
        lines.append(f'  MARKER {reg_id} {_fmt_float(end_sec)} "" 1 0 1 R')
    if sections_list:
        report.add_converted(f"sections:{len(sections_list)}")

    markers_lane = getattr(session.playlist, "markers", None)
    markers_list = list(getattr(markers_lane, "markers", ()))
    for marker in markers_list:
        t_sec = timeline.beats_to_seconds(float(marker.beat))
        m_id = next_marker_id
        next_marker_id += 1
        lines.append(
            f"  MARKER {m_id} {_fmt_float(t_sec)} {_quote_rpp(marker.name)} 0 0 1 R"
        )
    if markers_list:
        report.add_converted(f"markers:{len(markers_list)}")

    # Audit Session-level non-default settings unsupported by standard .rpp
    if session.master_fx is not None and len(session.master_fx) > 0:
        report.add_dropped(
            "fx",
            "master:fx_chain",
            f"Master FXChain ({len(session.master_fx)} stage(s)) is not serialized to .rpp.",
        )
    if session.post_master_fx is not None and len(session.post_master_fx) > 0:
        report.add_dropped(
            "fx",
            "master:post_master_fx",
            f"Post-master FXChain ({len(session.post_master_fx)} stage(s)) is not serialized to .rpp.",
        )
    if abs(float(session.master_gain_db)) > 1e-9:
        report.add_dropped(
            "mix",
            "master:master_gain_db",
            f"Master gain ({session.master_gain_db:g} dB) is not serialized to .rpp.",
        )
    if abs(float(session.master_width) - 1.0) > 1e-9:
        report.add_dropped(
            "mix",
            "master:master_width",
            f"Master stereo width ({session.master_width:g}) is not serialized to .rpp.",
        )
    if session.pan_law != "-3db_compensated":
        report.add_dropped(
            "mix",
            "master:pan_law",
            f"Session pan_law ({session.pan_law!r}) is not serialized to .rpp.",
        )
    if session.sidechains:
        report.add_dropped(
            "routing",
            "session:sidechains",
            f"{len(session.sidechains)} sidechain route(s) are not serialized to .rpp.",
        )
    if session.modulations:
        report.add_dropped(
            "modulation",
            "session:modulations",
            f"{len(session.modulations)} session modulation route(s) are not serialized to .rpp.",
        )
    if session.vca_groups:
        report.add_dropped(
            "mix",
            "session:vca_groups",
            f"{len(session.vca_groups)} VCA group(s) are not serialized to .rpp.",
        )
    if session.link_groups:
        report.add_dropped(
            "mix",
            "session:link_groups",
            f"{len(session.link_groups)} mix link group(s) are not serialized to .rpp.",
        )
    if session.tuning is not None:
        report.add_dropped(
            "tuning",
            "session:tuning",
            "Microtonal session tuning is not serialized to .rpp.",
        )
    if session.grooves:
        report.add_dropped(
            "groove",
            "session:grooves",
            f"Session Groove Pool ({len(session.grooves)} template(s)) is not serialized to .rpp.",
        )
    if session.groove_track is not None:
        report.add_dropped(
            "groove",
            "session:groove_track",
            f"Session groove_track ({session.groove_track!r}) is not serialized to .rpp.",
        )
    if session.mix_variants:
        report.add_dropped(
            "mix",
            "session:mix_variants",
            f"{len(session.mix_variants)} mix variant(s) are not serialized to .rpp.",
        )
    if session.render_matrix:
        report.add_dropped(
            "render",
            "session:render_matrix",
            f"{len(session.render_matrix)} render matrix entry(s) are not serialized to .rpp.",
        )
    if session.modulators:
        report.add_dropped(
            "modulation",
            "session:modulators",
            f"{len(session.modulators)} session modulator(s) are not serialized to .rpp.",
        )
    if not session.delay_compensation:
        report.add_dropped(
            "mix",
            "session:delay_compensation",
            "delay_compensation=False setting is not serialized to .rpp.",
        )
    if getattr(session, "_mix_snapshots", None):
        report.add_dropped(
            "mix",
            "session:mix_snapshots",
            f"{len(session._mix_snapshots)} mix snapshot(s) are not serialized to .rpp.",
        )
    ctrl_room = getattr(session, "_control_room", None)
    if ctrl_room is not None and (
        getattr(ctrl_room, "enabled", False)
        or getattr(ctrl_room, "dim_enabled", False)
        or getattr(ctrl_room, "mono_check", False)
        or getattr(ctrl_room, "monitor_level_db", 0.0) != 0.0
    ):
        report.add_dropped(
            "monitor",
            "session:control_room",
            "Control room monitoring settings are not serialized to .rpp.",
        )
    if getattr(session, "_cue_mixes", None):
        report.add_dropped(
            "monitor",
            "session:cue_mixes",
            f"{len(session._cue_mixes)} cue mix(es) are not serialized to .rpp.",
        )
    listen_cfg = getattr(session, "_listen_config", None)
    if listen_cfg is not None and (
        getattr(listen_cfg, "active_targets", None)
        or getattr(listen_cfg, "mode", "afl") != "afl"
        or abs(float(getattr(listen_cfg, "dim_db", -20.0)) + 20.0) > 1e-6
    ):
        report.add_dropped(
            "monitor",
            "session:listen_config",
            "Listen bus configuration is not serialized to .rpp.",
        )
    if getattr(session, "_spatial_placements", None):
        report.add_dropped(
            "spatial",
            "session:spatial_placements",
            f"{len(session._spatial_placements)} spatial placement(s) are not serialized to .rpp.",
        )
    if session.playlist.chord_lane.blocks:
        report.add_dropped(
            "harmony",
            "session:chord_lane",
            f"Playlist chord_lane ({len(session.playlist.chord_lane.blocks)} block(s)) is not serialized to .rpp.",
        )
    if session.playlist.key_map.markers:
        report.add_dropped(
            "harmony",
            "session:key_map",
            f"Playlist key_map ({len(session.playlist.key_map.markers)} marker(s)) is not serialized to .rpp.",
        )

    from vibewhl.assembly._session_folders import sync_summing_folders

    sync_summing_folders(session)

    # Partition buses into submix folders (tracks route into them via track.bus)
    # and aux/return buses (tracks send to them via sends, or is_aux=True).
    bus_children: dict[str, list[Track]] = {bname: [] for bname in session.buses}
    root_tracks: list[Track] = []
    for track in session.tracks.values():
        if track.bus != "master" and track.bus in bus_children:
            bus_children[track.bus].append(track)
        else:
            root_tracks.append(track)

    folder_buses: list[Bus] = []
    aux_buses: list[Bus] = []
    for bname, bus in session.buses.items():
        if bus_children[bname] and not bus.is_aux:
            folder_buses.append(bus)
        else:
            aux_buses.append(bus)

    # Group root tracks that belong to organizational FolderTracks (kind == "organizational")
    org_folder_children: dict[str, list[Track]] = {}
    ungrouped_root_tracks: list[Track] = []
    for rt in root_tracks:
        fname = getattr(rt, "folder", None)
        fld = session.folders.get(fname) if fname else None
        if fld is not None and fld.kind == "organizational":
            org_folder_children.setdefault(fld.name, []).append(rt)
        else:
            ungrouped_root_tracks.append(rt)

    # Report organizational folders that could not be represented directly as REAPER folders
    for fname, fld in session.folders.items():
        if fld.kind == "organizational" and fname not in org_folder_children:
            report.add_dropped(
                "folders",
                f"folder:{fname}",
                f"Organizational folder {fname!r} has no master-routed child tracks to emit as a REAPER folder.",
            )

    # Build ordered RPP track list so we know 0-based track indices for AUXRECV.
    # Each entry: (kind, obj, isbus_code, isbus_delta)
    ordered_entries: list[tuple[str, Any, int, int]] = []
    for fb in folder_buses:
        children = bus_children[fb.name]
        ordered_entries.append(("bus", fb, 1, 1))
        for c_idx, child in enumerate(children):
            is_last = c_idx == len(children) - 1
            ordered_entries.append(
                ("track", child, 2 if is_last else 0, -1 if is_last else 0)
            )
    for fname, children in org_folder_children.items():
        fld = session.folders[fname]
        ordered_entries.append(("folder", fld, 1, 1))
        for c_idx, child in enumerate(children):
            is_last = c_idx == len(children) - 1
            ordered_entries.append(
                ("track", child, 2 if is_last else 0, -1 if is_last else 0)
            )
    for rt in ungrouped_root_tracks:
        ordered_entries.append(("track", rt, 0, 0))
    for ab in aux_buses:
        ordered_entries.append(("bus", ab, 0, 0))

    # Map source track/bus name -> 0-based RPP track index
    name_to_rpp_idx: dict[str, int] = {}
    for rpp_idx, (kind, obj, _ib, _delta) in enumerate(ordered_entries):
        if kind == "track":
            name_to_rpp_idx[f"track:{obj.name}"] = rpp_idx
        elif kind == "bus":
            name_to_rpp_idx[f"bus:{obj.name}"] = rpp_idx
        else:
            name_to_rpp_idx[f"folder:{obj.name}"] = rpp_idx

    # Collect AUXRECV lines keyed by destination bus name
    auxrecvs_by_bus: dict[str, list[tuple[int, SendRoute]]] = {}
    for kind, obj, _ib, _delta in ordered_entries:
        if kind == "folder":
            continue
        src_key = f"{kind}:{obj.name}"
        src_idx = name_to_rpp_idx[src_key]
        routes = _normalize_sends(obj.sends)
        for route in routes.values():
            if route.target in session.buses:
                auxrecvs_by_bus.setdefault(route.target, []).append((src_idx, route))

    media_dir = out_path.parent / f"{out_path.stem}_media"
    media_counter = 0

    def _write_wav_asset(buf: AudioBuffer, label: str) -> str:
        nonlocal media_counter
        media_counter += 1
        media_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{media_counter:03d}_{_safe_filename(label, 'clip')}.wav"
        wav_path = media_dir / fname
        buf.save_wav(wav_path, subtype="FLOAT")
        return f"{media_dir.name}/{fname}"

    for kind, obj, isbus_code, isbus_delta in ordered_entries:
        lines.append("  <TRACK")
        lines.append(f"    NAME {_quote_rpp(obj.name)}")
        if kind == "folder":
            vol_lin = _db_to_linear(float(obj.gain_db))
            lines.append(
                f"    VOLPAN {_fmt_float(vol_lin)} {_fmt_float(obj.pan)} -1 -1 1"
            )
            mute_i = 1 if obj.muted else 0
            solo_i = 1 if obj.solo else 0
            lines.append(f"    MUTESOLO {mute_i} {solo_i} 0")
            lines.append(f"    ISBUS {isbus_code} {isbus_delta}")
            if obj.fx is not None and len(obj.fx) > 0:
                report.add_dropped(
                    "fx",
                    f"folder:{obj.name}.fx",
                    "Folder FX chains are not serialized into REAPER <FXCHAIN> chunks.",
                )
            report.add_converted(f"folder:{obj.name}")
            lines.append("  >")
            continue
        vol_lin = _db_to_linear(float(obj.fader_db) + float(obj.trim_db))
        lines.append(f"    VOLPAN {_fmt_float(vol_lin)} {_fmt_float(obj.pan)} -1 -1 1")
        mute_i = 1 if obj.mute else 0
        solo_i = 1 if obj.solo else 0
        lines.append(f"    MUTESOLO {mute_i} {solo_i} 0")
        lines.append(f"    ISBUS {isbus_code} {isbus_delta}")

        # Sends targeting this bus become AUXRECV on the destination bus track
        if kind == "bus":
            for src_idx, route in auxrecvs_by_bus.get(obj.name, []):
                if route.tap == "pre_fx":
                    mode = 1
                elif route.tap == "pre_fader" or route.pre_fader:
                    mode = 3
                else:
                    mode = 0
                send_lin = _db_to_linear(route.gain_db)
                send_pan = 0.0 if route.pan is None else float(route.pan)
                send_mute = 1 if route.mute else 0
                lines.append(
                    f"    AUXRECV {src_idx} {mode} {_fmt_float(send_lin)} "
                    f"{_fmt_float(send_pan)} {send_mute} 0 0 0 0 -1:U 0"
                )
            report.add_converted(f"bus:{obj.name}")

        # Automation envelopes
        if obj.volume_automation is not None and obj.volume_automation.points:
            lines.extend(
                _emit_envelope_chunk(
                    "VOLENV2", obj.volume_automation, timeline, is_volume=True
                )
            )
            report.add_converted(f"automation:{obj.name}.volume")
        if obj.pan_automation is not None and obj.pan_automation.points:
            lines.extend(
                _emit_envelope_chunk(
                    "PANENV2", obj.pan_automation, timeline, is_volume=False
                )
            )
            report.add_converted(f"automation:{obj.name}.pan")

        # Report unsupported FX chains and non-default strip settings transparently
        if obj.fx is not None and len(obj.fx) > 0:
            report.add_dropped(
                "fx",
                f"fx:{obj.name}",
                "Track/bus FX chains are not serialized into REAPER <FXCHAIN> chunks.",
            )
        if kind == "bus" and obj.output_bus not in (None, "master"):
            report.add_dropped(
                "routing",
                f"bus:{obj.name}.output_bus",
                f"Nested bus routing ({obj.name} -> {obj.output_bus}) is not serialized to .rpp.",
            )
        if (
            obj.pan_mode != "balance"
            or abs(float(obj.pan_l) + 1.0) > 1e-9
            or abs(float(obj.pan_r) - 1.0) > 1e-9
        ):
            report.add_approximated(
                "mix",
                f"{kind}:{obj.name}.pan_mode",
                f"Dual-pan settings (pan_mode={obj.pan_mode!r}, pan_l={obj.pan_l:g}, pan_r={obj.pan_r:g}) approximated as single pan in .rpp.",
            )
        if obj.pan_law is not None:
            report.add_dropped(
                "mix",
                f"{kind}:{obj.name}.pan_law",
                f"Per-{kind} pan_law ({obj.pan_law!r}) is not serialized to .rpp.",
            )
        if abs(float(obj.width) - 1.0) > 1e-9:
            report.add_dropped(
                "mix",
                f"{kind}:{obj.name}.width",
                f"Stereo width ({obj.width:g}) is not serialized to .rpp.",
            )
        if obj.phase_invert:
            report.add_dropped(
                "mix",
                f"{kind}:{obj.name}.phase_invert",
                "Phase inversion is not serialized to .rpp.",
            )
        if abs(float(obj.delay_ms)) > 1e-9:
            report.add_dropped(
                "mix",
                f"{kind}:{obj.name}.delay_ms",
                f"Track/bus delay ({obj.delay_ms:g} ms) is not serialized to .rpp.",
            )
        if obj.solo_safe:
            report.add_dropped(
                "mix",
                f"{kind}:{obj.name}.solo_safe",
                "solo_safe flag is not serialized to .rpp.",
            )
        if obj.width_automation is not None and obj.width_automation.points:
            report.add_dropped(
                "automation",
                f"{kind}:{obj.name}.width_automation",
                "Width automation curve is not serialized to .rpp.",
            )
        if obj.mute_automation is not None and obj.mute_automation.points:
            report.add_dropped(
                "automation",
                f"{kind}:{obj.name}.mute_automation",
                "Mute automation curve is not serialized to .rpp.",
            )
        if obj.modulations:
            report.add_dropped(
                "modulation",
                f"{kind}:{obj.name}.modulations",
                f"{len(obj.modulations)} modulation route(s) are not serialized to .rpp.",
            )
        if kind == "track":
            if obj.instrument is not None:
                report.add_dropped(
                    "instrument",
                    f"track:{obj.name}.instrument",
                    f"Track instrument ({type(obj.instrument).__name__}) is not serialized to .rpp.",
                )
            if obj.midi_fx is not None and len(getattr(obj.midi_fx, "stages", ())) > 0:
                report.add_dropped(
                    "midi_fx",
                    f"track:{obj.name}.midi_fx",
                    "Track MIDI FX chain is not serialized to .rpp.",
                )
            if obj.articulation_map is not None:
                report.add_dropped(
                    "articulations",
                    f"track:{obj.name}.articulation_map",
                    "Track articulation_map is not serialized to .rpp.",
                )
            if obj.tuning is not None:
                report.add_dropped(
                    "tuning",
                    f"track:{obj.name}.tuning",
                    "Track microtonal tuning is not serialized to .rpp.",
                )
            if obj.follow_chords or obj.follow_key or obj.key_mode != "snap":
                report.add_dropped(
                    "harmony",
                    f"track:{obj.name}.follow",
                    "Track follow_chords/follow_key/key_mode settings are not serialized to .rpp.",
                )
            if obj.overlap_mode != "crossfade":
                report.add_dropped(
                    "clips",
                    f"track:{obj.name}.overlap_mode",
                    f"Track overlap_mode ({obj.overlap_mode!r}) is not serialized to .rpp.",
                )
            if (
                obj.groove is not None
                or bool(obj.groove_sync)
                or abs(float(obj.groove_timing_amount) - 1.0) > 1e-6
                or abs(float(obj.groove_velocity_amount) - 1.0) > 1e-6
            ):
                report.add_dropped(
                    "groove",
                    f"track:{obj.name}.groove",
                    "Track groove settings are not serialized to .rpp.",
                )

        if kind == "track":
            track_obj: Track = obj
            # Pre-rendered track audio buffer
            if track_obj.audio is not None and track_obj.audio.num_samples > 0:
                rel_wav = _write_wav_asset(track_obj.audio, track_obj.name)
                pos_sec = max(0.0, float(track_obj.offset_samples) / SAMPLE_RATE)
                dur_sec = track_obj.audio.duration_seconds
                lines.extend(
                    [
                        "    <ITEM",
                        f"      POSITION {_fmt_float(pos_sec)}",
                        f"      LENGTH {_fmt_float(dur_sec)}",
                        "      SOFFS 0",
                        f"      NAME {_quote_rpp(track_obj.name)}",
                        "      <SOURCE WAVE",
                        f"        FILE {_quote_rpp(rel_wav)}",
                        "      >",
                        "    >",
                    ]
                )
                report.add_converted(f"audio_track:{track_obj.name}")

            # Playlist clips
            for clip_idx, clip in enumerate(track_obj.clips):
                pos_sec = timeline.beats_to_seconds(float(clip.start_beat))
                if isinstance(clip, AudioClip):
                    src_buf = (
                        clip.source
                        if isinstance(clip.source, AudioBuffer)
                        else AudioBuffer.load_wav(clip.source)
                    )
                    dur_beats = (
                        float(clip.length_beats)
                        if clip.length_beats is not None
                        else timeline.seconds_to_beats(src_buf.duration_seconds)
                    )
                    end_sec = timeline.beats_to_seconds(
                        float(clip.start_beat) + dur_beats
                    )
                    dur_sec = max(0.001, end_sec - pos_sec)
                    soffs_sec = max(0.0, float(clip.trim_start_sec))
                    label = f"{track_obj.name}_audio_{clip_idx}"
                    rel_wav = _write_wav_asset(src_buf, label)
                    clip_gain = _db_to_linear(float(clip.gain_db))
                    lines.extend(
                        [
                            "    <ITEM",
                            f"      POSITION {_fmt_float(pos_sec)}",
                            f"      LENGTH {_fmt_float(dur_sec)}",
                            f"      SOFFS {_fmt_float(soffs_sec)}",
                            f"      VOLPAN {_fmt_float(clip_gain)} 0 1 -1",
                            f"      NAME {_quote_rpp(label)}",
                            "      <SOURCE WAVE",
                            f"        FILE {_quote_rpp(rel_wav)}",
                            "      >",
                            "    >",
                        ]
                    )
                    report.add_converted(f"audio_clip:{track_obj.name}/{label}")
                    _audit_audio_clip_rpp_losses(
                        clip, f"{track_obj.name}/{label}", report
                    )
                elif isinstance(clip, PatternClip):
                    clip_beats = (
                        float(clip.length_beats)
                        if clip.length_beats is not None
                        else float(clip.pattern.length_beats or 4.0)
                    )
                    end_sec = timeline.beats_to_seconds(
                        float(clip.start_beat) + clip_beats
                    )
                    dur_sec = max(0.001, end_sec - pos_sec)
                    label = f"{track_obj.name}_midi_{clip_idx}"
                    midi_lines = _encode_midi_source_lines(
                        clip.pattern, clip_length_beats=clip_beats
                    )
                    lines.extend(
                        [
                            "    <ITEM",
                            f"      POSITION {_fmt_float(pos_sec)}",
                            f"      LENGTH {_fmt_float(dur_sec)}",
                            "      SOFFS 0",
                            f"      NAME {_quote_rpp(label)}",
                            "      <SOURCE MIDI",
                            *[f"        {ml}" for ml in midi_lines],
                            "      >",
                            "    >",
                        ]
                    )
                    report.add_converted(f"midi_clip:{track_obj.name}/{label}")
                    _audit_pattern_clip_rpp_losses(
                        clip, f"{track_obj.name}/{label}", report
                    )

            report.add_converted(f"track:{track_obj.name}")

        lines.append("  >")

    lines.append(">")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _audit_audio_clip_rpp_losses(
    clip: AudioClip, label: str, report: InterchangeReport
) -> None:
    """Record non-default AudioClip DSP/edit fields not represented in .rpp export."""
    dropped: list[str] = []
    if abs(float(clip.pan)) > 1e-9:
        dropped.append(f"pan={clip.pan:g}")
    if (
        abs(float(clip.fade_in_ms) - 2.0) > 1e-9
        or abs(float(clip.fade_out_ms) - 4.0) > 1e-9
    ):
        dropped.append(f"fades=({clip.fade_in_ms:g}ms/{clip.fade_out_ms:g}ms)")
    if not clip.declick or clip.fade_curve != "cosine":
        dropped.append(f"declick={clip.declick}/fade_curve={clip.fade_curve!r}")
    if abs(float(clip.stretch_rate) - 1.0) > 1e-9:
        dropped.append(f"stretch_rate={clip.stretch_rate:g}")
    if clip.reverse:
        dropped.append("reverse=True")
    if clip.warp_markers or clip.beat_warp_markers:
        dropped.append("warp_markers")
    if clip.mute:
        dropped.append("mute=True")
    if clip.loop:
        dropped.append("loop=True")
    if (
        abs(float(clip.pitch_semitones)) > 1e-9
        or abs(float(clip.transpose_semitones)) > 1e-9
        or abs(float(clip.detune_cents)) > 1e-9
        or clip.formant_shift is not None
    ):
        dropped.append("pitch/formant")
    if clip.fx is not None:
        dropped.append("clip_fx")
    if (
        clip.gain_envelope is not None
        or clip.pan_envelope is not None
        or clip.pitch_envelope is not None
        or clip.fx_envelopes
        or clip.pitch_map is not None
    ):
        dropped.append("clip_envelopes")
    if clip.phase_invert:
        dropped.append("phase_invert=True")
    if (
        clip.groove is not None
        or abs(float(clip.groove_timing_amount) - 1.0) > 1e-6
        or abs(float(clip.groove_velocity_amount) - 1.0) > 1e-6
        or abs(float(clip.groove_quantize_amount) - 1.0) > 1e-6
    ):
        dropped.append("groove")
    if dropped:
        report.add_dropped(
            "clip_dsp",
            f"audio_clip:{label}",
            f"AudioClip DSP/edit settings not serialized to .rpp: {', '.join(dropped)}.",
        )


def _audit_pattern_clip_rpp_losses(
    clip: PatternClip, label: str, report: InterchangeReport
) -> None:
    """Record non-default PatternClip transform/DSP fields not represented in .rpp export."""
    dropped: list[str] = []
    if abs(float(clip.offset_beats)) > 1e-9:
        dropped.append(f"offset_beats={clip.offset_beats:g}")
    if int(clip.transpose) != 0:
        dropped.append(f"transpose={clip.transpose}")
    if abs(float(clip.gain_db)) > 1e-9:
        dropped.append(f"gain_db={clip.gain_db:g}")
    if clip.mute:
        dropped.append("mute=True")
    if clip.follow_chords or clip.follow_key:
        dropped.append("follow_chords/follow_key")
    if (
        clip.groove is not None
        or abs(float(clip.groove_amount) - 1.0) > 1e-6
        or abs(float(clip.groove_quantize)) > 1e-6
    ):
        dropped.append("groove")
    if clip.midi_fx is not None and len(getattr(clip.midi_fx, "stages", ())) > 0:
        dropped.append("midi_fx")
    if dropped:
        report.add_dropped(
            "clip_dsp",
            f"midi_clip:{label}",
            f"PatternClip transform/DSP settings not serialized to .rpp: {', '.join(dropped)}.",
        )
    # Audit per-note expressive fields not representable in standard MIDI chunks
    note_dropped: set[str] = set()
    for n in clip.pattern.notes:
        if abs(float(n.fine_pitch_cents)) > 1e-6:
            note_dropped.add("fine_pitch_cents")
        if abs(float(n.pan)) > 1e-6:
            note_dropped.add("pan")
        if n.slide:
            note_dropped.add("slide")
        if n.porta:
            note_dropped.add("porta")
        if abs(float(n.chance) - 1.0) > 1e-6:
            note_dropped.add("chance")
        if int(n.velocity_range) != 0:
            note_dropped.add("velocity_range")
        if abs(float(n.mod_x) - 0.5) > 1e-6:
            note_dropped.add("mod_x")
        if abs(float(n.mod_y) - 0.5) > 1e-6:
            note_dropped.add("mod_y")
        if n.expression is not None:
            note_dropped.add("expression")
        if n.articulation is not None:
            note_dropped.add("articulation")
    if note_dropped:
        report.add_dropped(
            "notes",
            f"midi_clip:{label}.notes",
            f"Per-note expressive fields not serialized to .rpp MIDI: {', '.join(sorted(note_dropped))}.",
        )


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


def _default_placeholder_instrument() -> Any:
    from vibewhl.instruments import Synth

    return Synth("epiano")


def _parse_envelope_chunk(
    env_chunk: _RppChunk,
    timeline: Timeline,
    *,
    is_volume: bool,
) -> AutomationLane | None:
    points: list[AutomationPoint] = []
    for vals in env_chunk.all_props("PT"):
        if len(vals) < 2:
            continue
        t_sec = max(0.0, _parse_float(vals[0], 0.0))
        raw_val = _parse_float(vals[1], 1.0 if is_volume else 0.0)
        shape = _parse_int(vals[2], 0) if len(vals) >= 3 else 0
        beat = max(0.0, float(timeline.seconds_to_beats(t_sec)))
        val = _linear_to_db(raw_val) if is_volume else max(-1.0, min(1.0, raw_val))
        curve: Literal["step", "linear"] = "step" if shape == 1 else "linear"
        points.append(AutomationPoint(beat=beat, value=val, curve=curve))
    if not points:
        return None
    points.sort(key=lambda p: p.beat)
    return AutomationLane(points=points)


def import_rpp(
    path: str | Path,
    *,
    placeholder_instrument: Callable[[], Any] | None = None,
) -> tuple[Session, InterchangeReport]:
    """Import a REAPER ``.rpp`` ASCII project file into a ``Session``.

    Returns ``(session, InterchangeReport(format="rpp", direction="import", ...))``.
    Enforces strict file-size, chunk-depth, track/item count, decoded PCM sample,
    and relative media path containment bounds.
    """
    from vibewhl.assembly.session import Session, Track

    in_path = Path(path)
    if not in_path.exists():
        raise AssetNotFoundError(
            f"RPP project file not found: {in_path}",
            path=str(in_path),
        )
    if in_path.is_symlink():
        raise ParameterValidationError(
            f"Symlink RPP file is not allowed: {in_path}",
            parameter="path",
            value=str(in_path),
        )

    size_bytes = in_path.stat().st_size
    if size_bytes > _MAX_RPP_BYTES:
        raise ParameterValidationError(
            f"RPP file size ({size_bytes} bytes) exceeds maximum allowed ({_MAX_RPP_BYTES} bytes).",
            parameter="path",
            value=size_bytes,
        )

    raw_text = in_path.read_text(encoding="utf-8", errors="replace")
    root = _parse_rpp_tree(raw_text)
    report = InterchangeReport(format="rpp", direction="import")

    # Project tempo & time signature
    bpm = 120.0
    num = 4
    den = 4
    tempo_prop = root.first_prop("TEMPO")
    if tempo_prop:
        bpm = _parse_float(tempo_prop[0], 120.0)
        if len(tempo_prop) >= 2:
            num = _parse_int(tempo_prop[1], 4)
        if len(tempo_prop) >= 3:
            den = _parse_int(tempo_prop[2], 4)
    if not (_MIN_BPM <= bpm <= _MAX_BPM):
        raise ParameterValidationError(
            f"RPP tempo {bpm} BPM is outside allowed range [{_MIN_BPM}, {_MAX_BPM}].",
            parameter="bpm",
            value=bpm,
        )
    num = max(1, min(_MAX_METER_NUMERATOR, num))
    den = den if den in (1, 2, 4, 8, 16, 32) else 4

    # Build initial timeline (then refine with TEMPOENVEX if present)
    tempo_points: list[tuple[float, float]] = [(0.0, bpm)]
    meter_changes: dict[int, MeterChange] = {
        0: MeterChange(bar=0, numerator=num, denominator=den)
    }

    for env in root.children_named("TEMPOENVEX"):
        pts_raw = env.all_props("PT")
        if not pts_raw:
            continue
        parsed_pts: list[tuple[float, float, int, int]] = []
        for vals in pts_raw:
            if len(vals) < 2:
                continue
            t_sec = max(0.0, min(_MAX_SESSION_SECONDS, _parse_float(vals[0], 0.0)))
            pt_bpm = _parse_float(vals[1], bpm)
            if not (_MIN_BPM <= pt_bpm <= _MAX_BPM):
                continue
            shape = _parse_int(vals[2], 1) if len(vals) >= 3 else 1
            if shape not in (0, 1):
                report.add_approximated(
                    "tempo",
                    f"TEMPOENVEX:PT@{t_sec:.3f}s",
                    f"Unsupported TEMPOENVEX curve shape {shape}; approximated as linear (0).",
                )
                shape = 0
            ts_packed = _parse_int(vals[3], 0) if len(vals) >= 4 else 0
            parsed_pts.append((t_sec, pt_bpm, shape, ts_packed))
        parsed_pts.sort(key=lambda x: x[0])
        if parsed_pts:
            tempo_points = []
            cur_beat = 0.0
            prev_t = 0.0
            prev_bpm = parsed_pts[0][1]
            prev_shape = parsed_pts[0][2]
            bpm = prev_bpm
            cur_bar_idx = 0
            last_meter_beat = 0.0
            cur_bpb = float(num) * (4.0 / float(den))
            for idx_pt, (t_sec, pt_bpm, shape, ts_packed) in enumerate(parsed_pts):
                if idx_pt > 0 and t_sec > prev_t:
                    dt = t_sec - prev_t
                    if prev_shape == 0:
                        # Linear tempo ramp in time: integral of bpm(t)/60 dt
                        cur_beat += dt * (prev_bpm + pt_bpm) / 120.0
                    else:
                        # Square/step hold at prev_bpm until t_sec
                        cur_beat += dt * (prev_bpm / 60.0)
                        if abs(pt_bpm - prev_bpm) > 1e-6:
                            tempo_points.append((cur_beat, prev_bpm))
                tempo_points.append((cur_beat, pt_bpm))
                if ts_packed > 0:
                    ts_num = max(1, min(_MAX_METER_NUMERATOR, ts_packed & 0xFFFF))
                    ts_den = (ts_packed >> 16) & 0xFFFF
                    if ts_den in (1, 2, 4, 8, 16, 32):
                        delta_beats = max(0.0, cur_beat - last_meter_beat)
                        bar_idx = max(
                            0, cur_bar_idx + round(delta_beats / max(1e-6, cur_bpb))
                        )
                        meter_changes[bar_idx] = MeterChange(
                            bar=bar_idx, numerator=ts_num, denominator=ts_den
                        )
                        cur_bar_idx = bar_idx
                        last_meter_beat = cur_beat
                        cur_bpb = float(ts_num) * (4.0 / float(ts_den))
                prev_t = t_sec
                prev_bpm = pt_bpm
                prev_shape = shape
            report.add_converted(f"tempo_envelope:{len(tempo_points)} points")

    ordered_mc = tuple(meter_changes[b] for b in sorted(meter_changes))
    meter_map = MeterMap(changes=ordered_mc)
    session = Session(
        bpm=bpm,
        beats_per_bar=ordered_mc[0].numerator,
        tempo_points=tempo_points,
        meter_map=meter_map,
    )
    timeline = session.timeline
    report.add_converted(
        f"tempo:{bpm:g}bpm ({ordered_mc[0].numerator}/{ordered_mc[0].denominator})"
    )

    # Markers and Regions (both top-level MARKER properties and <MARKER> child chunks).
    # REAPER flags bit 0 == 1 denotes a paired region (start/end sharing the same id);
    # bit 0 == 0 denotes a point marker.
    raw_markers: list[tuple[str, float, str, int]] = []
    for mvals in root.all_props("MARKER"):
        if len(mvals) >= 3:
            m_id = str(mvals[0])
            m_sec = max(0.0, min(_MAX_SESSION_SECONDS, _parse_float(mvals[1], 0.0)))
            m_name = mvals[2]
            m_flags = _parse_int(mvals[3], 0) if len(mvals) >= 4 else 0
            raw_markers.append((m_id, m_sec, m_name, m_flags))
    for mchunk in root.children_named("MARKER"):
        if len(mchunk.args) >= 3:
            m_id = str(mchunk.args[0])
            m_sec = max(
                0.0, min(_MAX_SESSION_SECONDS, _parse_float(mchunk.args[1], 0.0))
            )
            m_name = mchunk.args[2]
            m_flags = _parse_int(mchunk.args[3], 0) if len(mchunk.args) >= 4 else 0
            raw_markers.append((m_id, m_sec, m_name, m_flags))

    region_groups: dict[str, list[tuple[float, str]]] = {}
    point_markers: list[tuple[float, str]] = []
    for m_id, m_sec, m_name, m_flags in raw_markers:
        if (m_flags & 1) != 0:
            region_groups.setdefault(m_id, []).append((m_sec, m_name))
        else:
            point_markers.append((m_sec, m_name or f"Marker {m_id}"))

    converted_sections = 0
    for reg_id, entries in region_groups.items():
        entries.sort(key=lambda x: x[0])
        reg_name = next((nm for _, nm in entries if nm), f"Region {reg_id}")
        if len(entries) >= 2:
            start_b = float(timeline.seconds_to_beats(entries[0][0]))
            end_b = float(timeline.seconds_to_beats(entries[-1][0]))
            length_b = max(0.01, end_b - start_b)
            if len(entries) > 2:
                report.add_approximated(
                    "region",
                    f"region:{reg_id}:{reg_name}",
                    f"REAPER region {reg_id} had {len(entries)} endpoints; used outermost bounds.",
                )
            session.playlist.sections.add_section(reg_name, start_b, length_b)
            converted_sections += 1
        else:
            # Unpaired region boundary: fall back to a point marker and report approximation
            m_sec = entries[0][0]
            beat_pos = float(timeline.seconds_to_beats(m_sec))
            session.playlist.markers.add(beat_pos, reg_name)
            report.add_approximated(
                "region",
                f"region:{reg_id}:{reg_name}",
                f"Unpaired REAPER region {reg_id} ({reg_name!r}) imported as a point marker.",
            )
    if converted_sections:
        report.add_converted(f"sections:{converted_sections}")

    point_markers.sort(key=lambda x: x[0])
    for m_sec, m_name in point_markers:
        beat_pos = float(timeline.seconds_to_beats(m_sec))
        session.playlist.markers.add(beat_pos, m_name)
    if point_markers:
        report.add_converted(f"markers:{len(point_markers)}")
        # Legacy fallback: if an older RPP only had point markers and zero regions,
        # also populate sections only? No — keep markers in MarkerLane cleanly,
        # and if callers rely on legacy single-marker sections, report nothing unexpected.

    # Report unknown top-level chunks
    known_root_chunks = {"TRACK", "TEMPOENVEX", "MARKER"}
    for child in root.children:
        if child.tag not in known_root_chunks:
            report.add_dropped(
                "chunk",
                f"chunk:<{child.tag}>",
                f"Unsupported top-level RPP chunk <{child.tag}> ignored.",
            )

    track_chunks = root.children_named("TRACK")
    if len(track_chunks) > _MAX_RPP_TRACKS:
        raise ParameterValidationError(
            f"RPP track count ({len(track_chunks)}) exceeds maximum allowed ({_MAX_RPP_TRACKS}).",
            parameter="tracks",
            value=len(track_chunks),
        )

    # First pass: inspect track names, folder structure (ISBUS), and AUXRECV targets
    parsed_names: list[str] = []
    used_names: set[str] = set()
    is_folder: list[bool] = []
    parent_folder_name: list[str | None] = []
    folder_stack: list[str] = []
    has_auxrecv: list[bool] = []

    for idx, tchunk in enumerate(track_chunks):
        name_prop = tchunk.first_prop("NAME")
        raw_name = (
            name_prop[0].strip()
            if name_prop and name_prop[0].strip()
            else f"Track_{idx + 1}"
        )
        unique_name = raw_name
        suffix = 2
        while unique_name in used_names:
            unique_name = f"{raw_name}_{suffix}"
            suffix += 1
        used_names.add(unique_name)
        parsed_names.append(unique_name)

        isbus_prop = tchunk.first_prop("ISBUS")
        ib_type = (
            _parse_int(isbus_prop[0], 0) if isbus_prop and len(isbus_prop) >= 1 else 0
        )
        ib_delta = (
            _parse_int(isbus_prop[1], 0) if isbus_prop and len(isbus_prop) >= 2 else 0
        )

        parent_folder_name.append(folder_stack[-1] if folder_stack else None)
        if ib_type == 1 and ib_delta > 0:
            is_folder.append(True)
            folder_stack.append(unique_name)
        else:
            is_folder.append(False)
            if ib_type == 2 and ib_delta < 0:
                pop_count = min(len(folder_stack), abs(ib_delta))
                for _ in range(pop_count):
                    folder_stack.pop()

        has_auxrecv.append(bool(tchunk.all_props("AUXRECV")))

    # Decide which RPP tracks become Session Buses vs Tracks:
    # - Folder tracks (`is_folder[i]`) -> Bus(is_aux=False)
    # - Tracks with AUXRECV and no <ITEM> children -> Bus(is_aux=True)
    is_bus_idx: list[bool] = [
        is_folder[i] or (has_auxrecv[i] and not track_chunks[i].children_named("ITEM"))
        for i in range(len(track_chunks))
    ]

    # Pre-create Buses so tracks can reference them by name
    for idx, tchunk in enumerate(track_chunks):
        if not is_bus_idx[idx]:
            continue
        bname = parsed_names[idx]
        volpan = tchunk.first_prop("VOLPAN")
        fader_db = _linear_to_db(_parse_float(volpan[0], 1.0)) if volpan else 0.0
        pan = (
            max(-1.0, min(1.0, _parse_float(volpan[1], 0.0)))
            if volpan and len(volpan) >= 2
            else 0.0
        )
        mutesolo = tchunk.first_prop("MUTESOLO")
        mute = bool(_parse_int(mutesolo[0], 0)) if mutesolo else False
        solo = (
            bool(_parse_int(mutesolo[1], 0))
            if mutesolo and len(mutesolo) >= 2
            else False
        )

        vol_env = None
        for vc in tchunk.children_named("VOLENV2"):
            vol_env = _parse_envelope_chunk(vc, timeline, is_volume=True)
        pan_env = None
        for pc in tchunk.children_named("PANENV2"):
            pan_env = _parse_envelope_chunk(pc, timeline, is_volume=False)

        out_bus = parent_folder_name[idx]
        bus_obj = session.add_bus(
            bname,
            fader_db=fader_db,
            pan=pan,
            mute=mute,
            solo=solo,
            output_bus=out_bus,
            volume_automation=vol_env,
            pan_automation=pan_env,
        )
        bus_obj.is_aux = not is_folder[idx]
        if is_folder[idx]:
            from vibewhl.assembly._session_models import FolderTrack

            session.folders[bname] = FolderTrack(
                name=bname,
                kind="summing",
                parent=parent_folder_name[idx]
                if parent_folder_name[idx] in session.folders
                else None,
                bus=bname,
                gain_db=fader_db,
                pan=pan,
                muted=mute,
                solo=solo,
            )
        report.add_converted(f"bus:{bname}")

    # Create Tracks & parse items
    total_items = 0
    total_decoded_samples = 0
    inst_factory = placeholder_instrument or _default_placeholder_instrument

    for idx, tchunk in enumerate(track_chunks):
        tname = parsed_names[idx]

        # Report unsupported track-level chunks (<FXCHAIN>, etc.)
        known_track_chunks = {"ITEM", "VOLENV2", "PANENV2"}
        for child in tchunk.children:
            if child.tag == "FXCHAIN":
                report.add_dropped(
                    "fxchain",
                    f"fxchain:{tname}",
                    "REAPER <FXCHAIN> plugins are not imported.",
                )
            elif child.tag not in known_track_chunks:
                report.add_dropped(
                    "chunk",
                    f"chunk:{tname}/<{child.tag}>",
                    f"Unsupported track chunk <{child.tag}> ignored.",
                )

        if is_bus_idx[idx]:
            continue

        volpan = tchunk.first_prop("VOLPAN")
        fader_db = _linear_to_db(_parse_float(volpan[0], 1.0)) if volpan else 0.0
        pan = (
            max(-1.0, min(1.0, _parse_float(volpan[1], 0.0)))
            if volpan and len(volpan) >= 2
            else 0.0
        )
        mutesolo = tchunk.first_prop("MUTESOLO")
        mute = bool(_parse_int(mutesolo[0], 0)) if mutesolo else False
        solo = (
            bool(_parse_int(mutesolo[1], 0))
            if mutesolo and len(mutesolo) >= 2
            else False
        )

        vol_env = None
        for vc in tchunk.children_named("VOLENV2"):
            vol_env = _parse_envelope_chunk(vc, timeline, is_volume=True)
            if vol_env is not None:
                report.add_converted(f"automation:{tname}.volume")
        pan_env = None
        for pc in tchunk.children_named("PANENV2"):
            pan_env = _parse_envelope_chunk(pc, timeline, is_volume=False)
            if pan_env is not None:
                report.add_converted(f"automation:{tname}.pan")

        clips: list[Any] = []
        has_midi = False

        for item_idx, item in enumerate(tchunk.children_named("ITEM")):
            total_items += 1
            if total_items > _MAX_RPP_ITEMS:
                raise ParameterValidationError(
                    f"RPP item count exceeds maximum allowed ({_MAX_RPP_ITEMS}).",
                    parameter="items",
                    value=total_items,
                )

            pos_prop = item.first_prop("POSITION")
            len_prop = item.first_prop("LENGTH")
            soffs_prop = item.first_prop("SOFFS")
            iname_prop = item.first_prop("NAME")
            ivolpan = item.first_prop("VOLPAN")

            pos_sec = max(
                0.0,
                min(
                    _MAX_SESSION_SECONDS,
                    _parse_float(pos_prop[0] if pos_prop else None, 0.0),
                ),
            )
            dur_sec = max(
                0.001,
                min(
                    _MAX_SESSION_SECONDS,
                    _parse_float(len_prop[0] if len_prop else None, 1.0),
                ),
            )
            soffs_sec = max(
                0.0, _parse_float(soffs_prop[0] if soffs_prop else None, 0.0)
            )
            clip_label = (
                iname_prop[0]
                if iname_prop and iname_prop[0]
                else f"{tname}_item_{item_idx + 1}"
            )
            clip_gain_db = (
                _linear_to_db(_parse_float(ivolpan[0], 1.0)) if ivolpan else 0.0
            )

            start_beat = float(timeline.seconds_to_beats(pos_sec))
            end_beat = float(timeline.seconds_to_beats(pos_sec + dur_sec))
            dur_beats = max(0.01, end_beat - start_beat)

            sources = item.children_named("SOURCE")
            if not sources:
                report.add_dropped(
                    "item",
                    f"item:{tname}/{clip_label}",
                    "Item has no <SOURCE> chunk.",
                )
                continue

            src = sources[0]
            src_kind = src.args[0].upper() if src.args else ""
            if src_kind == "WAVE":
                file_prop = src.first_prop("FILE")
                if not file_prop or not file_prop[0]:
                    report.add_dropped(
                        "item",
                        f"item:{tname}/{clip_label}",
                        "<SOURCE WAVE> missing FILE property.",
                    )
                    continue
                wav_path = _validate_and_resolve_media_path(
                    in_path.parent, file_prop[0]
                )
                remaining_samples = _MAX_AUDIO_TOTAL_SAMPLES - total_decoded_samples
                if remaining_samples <= 0:
                    raise ParameterValidationError(
                        f"Cumulative decoded audio samples exceed maximum limit ({_MAX_AUDIO_TOTAL_SAMPLES}).",
                        parameter="total_audio_samples",
                        value=total_decoded_samples,
                    )
                per_clip_limit = min(_MAX_AUDIO_CLIP_SAMPLES, remaining_samples)
                buf = AudioBuffer.load_wav(wav_path, max_samples=per_clip_limit)
                if buf.num_samples > _MAX_AUDIO_CLIP_SAMPLES:
                    raise ParameterValidationError(
                        f"Audio clip {wav_path.name!r} exceeds maximum sample limit ({_MAX_AUDIO_CLIP_SAMPLES}).",
                        parameter="audio_samples",
                        value=buf.num_samples,
                    )
                total_decoded_samples += buf.num_samples
                if total_decoded_samples > _MAX_AUDIO_TOTAL_SAMPLES:
                    raise ParameterValidationError(
                        f"Cumulative decoded audio samples exceed maximum limit ({_MAX_AUDIO_TOTAL_SAMPLES}).",
                        parameter="total_audio_samples",
                        value=total_decoded_samples,
                    )
                clips.append(
                    AudioClip(
                        source=buf,
                        start_beat=start_beat,
                        trim_start_sec=soffs_sec,
                        length_beats=dur_beats,
                        gain_db=clip_gain_db,
                    )
                )
                report.add_converted(f"audio_clip:{tname}/{clip_label}")
            elif src_kind == "MIDI":
                pattern = _decode_midi_source_chunk(
                    src, fallback_length_beats=dur_beats
                )
                clips.append(
                    PatternClip(
                        pattern=pattern,
                        start_beat=start_beat,
                        length_beats=dur_beats,
                    )
                )
                has_midi = True
                report.add_converted(f"midi_clip:{tname}/{clip_label}")
            else:
                report.add_dropped(
                    "source",
                    f"source:{tname}/{clip_label} ({src_kind or 'unknown'})",
                    f"Unsupported REAPER <SOURCE {src_kind}> media type.",
                )

        bus_target = parent_folder_name[idx] or "master"
        inst = inst_factory() if has_midi else None
        if has_midi:
            report.add_approximated(
                "instrument",
                f"instrument:{tname}",
                "Assigned placeholder instrument for imported RPP MIDI track.",
            )

        if clips or inst is not None:
            session.add_track(
                tname,
                instrument=inst,
                clips=clips,
                fader_db=fader_db,
                pan=pan,
                mute=mute,
                solo=solo,
                bus=bus_target,
                volume_automation=vol_env,
                pan_automation=pan_env,
            )
        else:
            session.tracks[tname] = Track(
                name=tname,
                fader_db=fader_db,
                pan=pan,
                mute=mute,
                solo=solo,
                bus=bus_target,
                volume_automation=vol_env,
                pan_automation=pan_env,
            )
        report.add_converted(f"track:{tname}")

    # Second pass: wire AUXRECV sends onto source tracks/buses
    for dest_idx, tchunk in enumerate(track_chunks):
        aux_lines = tchunk.all_props("AUXRECV")
        if not aux_lines:
            continue
        dest_name = parsed_names[dest_idx]
        target_bus_name = dest_name
        if dest_name not in session.buses:
            if dest_name in session.tracks:
                aux_name = f"{dest_name} (Aux)"
                suffix = 2
                while aux_name in session.tracks or aux_name in session.buses:
                    aux_name = f"{dest_name} (Aux {suffix})"
                    suffix += 1
                aux_bus = session.add_bus(aux_name)
                aux_bus.is_aux = True
                target_bus_name = aux_name
                report.add_approximated(
                    "routing",
                    f"auxrecv:{dest_name}",
                    f"Track '{dest_name}' contains items and AUXRECV sends; routed sends to separate aux bus '{aux_name}'.",
                )
            else:
                aux_bus = session.add_bus(dest_name)
                aux_bus.is_aux = True
        for vals in aux_lines:
            if len(vals) < 3:
                continue
            src_idx = _parse_int(vals[0], -1)
            if not (0 <= src_idx < len(parsed_names)):
                continue
            mode = _parse_int(vals[1], 0)
            send_gain_db = _linear_to_db(_parse_float(vals[2], 1.0))
            send_pan = (
                max(-1.0, min(1.0, _parse_float(vals[3], 0.0)))
                if len(vals) >= 4
                else 0.0
            )
            send_mute = bool(_parse_int(vals[4], 0)) if len(vals) >= 5 else False
            if mode == 1:
                tap: Any = "pre_fx"
            elif mode == 3:
                tap = "pre_fader"
            else:
                tap = "post_fader"
            route = SendRoute(
                target=target_bus_name,
                gain_db=send_gain_db,
                tap=tap,
                mute=send_mute,
                pan=send_pan,
            )
            src_name = parsed_names[src_idx]
            if src_name in session.tracks:
                src_obj: Any = session.tracks[src_name]
            elif src_name in session.buses:
                src_obj = session.buses[src_name]
            else:
                continue
            if isinstance(src_obj.sends, list):
                src_obj.sends.append(route)
            else:
                src_obj.sends[target_bus_name] = route
            report.add_converted(f"send:{src_name}->{target_bus_name}")

    # Derive session.bars from imported clips, audio, markers, tempo points, and meter changes
    max_end_beat = 0.0
    for tp_beat, _ in session.tempo_points:
        max_end_beat = max(max_end_beat, float(tp_beat))
    for mc in meter_map.changes:
        max_end_beat = max(max_end_beat, float(timeline._bars_to_beats(mc.bar + 1)))
    for sec in session.playlist.sections.sections:
        max_end_beat = max(
            max_end_beat, float(sec.start_beat) + max(0.0, float(sec.length_beats))
        )
    for tr in session.tracks.values():
        if tr.audio is not None and tr.audio.num_samples > 0:
            end_sec = (
                max(0, int(tr.offset_samples)) + tr.audio.num_samples
            ) / SAMPLE_RATE
            max_end_beat = max(max_end_beat, float(timeline.seconds_to_beats(end_sec)))
        for clip in tr.clips:
            if isinstance(clip, AudioClip):
                if clip.length_beats is not None:
                    dur_b = float(clip.length_beats)
                elif isinstance(clip.source, AudioBuffer):
                    dur_b = float(
                        timeline.seconds_to_beats(clip.source.duration_seconds)
                    )
                else:
                    dur_b = 0.0
                max_end_beat = max(
                    max_end_beat, float(clip.start_beat) + max(0.0, dur_b)
                )
            elif isinstance(clip, PatternClip):
                dur_b = (
                    float(clip.length_beats)
                    if clip.length_beats is not None
                    else float(clip.pattern.length_beats or 0.0)
                )
                max_end_beat = max(
                    max_end_beat, float(clip.start_beat) + max(0.0, dur_b)
                )

    max_allowed_beats = float(timeline.seconds_to_beats(_MAX_SESSION_SECONDS))
    clamped_beat = min(max_end_beat, max_allowed_beats)
    if clamped_beat > 0.0:
        if len(meter_map.changes) > 1:
            bars_est = 1
            while timeline._bars_to_beats(float(bars_est)) < clamped_beat - 1e-6:
                bars_est += 1
            session.bars = float(bars_est)
        else:
            bpb = max(1e-6, float(timeline._bars_to_beats(1.0)))
            session.bars = float(max(1, math.ceil((clamped_beat - 1e-6) / bpb)))

    return session, report
