"""Reusable Pattern container: timed NoteEvents plus CC/pitch-bend lanes.

Clean-room implementation of the ADR 0008 hybrid arrangement model:
transforms (transpose/shift/repeat/slice/merge/humanize/quantize) are pure
value transforms returning new Patterns; the source Pattern is unchanged
(shared-vs-owned at placement time is expressed via PatternClip + clone()).
"""

from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vibewhl.core._midi_helpers import resolve_key
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    VibewhlDeprecationWarning,
)
from vibewhl.core.timeline import (
    AftertouchEvent,
    CCEvent,
    NoteEvent,
    PitchBendEvent,
    PolyAftertouchEvent,
)
from vibewhl.theory.harmony import Key

_NOTE_FIELDS = {
    "pitch",
    "start_beat",
    "duration_beats",
    "velocity",
    "channel",
    "fine_pitch_cents",
    "pan",
    "slide",
    "porta",
    "chance",
    "velocity_range",
    "mod_x",
    "mod_y",
    "expression",
    "articulation",
}


def _euclidean_bits(pulses: int, steps: int) -> list[int]:
    """Maximally-even rhythm via group-size recursion (Björklund/Toussaint math).

    First hit is at step 0 (before `rotation` is applied by the caller).
    For (k, n) with q, r = divmod(n, k): group sizes are q or q+1, and the
    large-group order is the sub-pattern E(r, k) -- the Euclidean algorithm
    applied recursively to group sizes.
    """
    if pulses <= 0:
        return [0] * steps
    if pulses >= steps:
        return [1] * steps
    q, r = divmod(steps, pulses)
    if r == 0:
        return ([1] + [0] * (q - 1)) * pulses
    sub = _euclidean_bits(r, pulses)
    out = [0] * steps
    pos = 0
    for bit in sub:
        out[pos] = 1
        pos += q + 1 if bit else q
    return out


def slice_notes_to_window(
    notes: list[NoteEvent], start_beat: float, end_beat: float
) -> list[NoteEvent]:
    """Notes overlapping ``[start_beat, end_beat)``, trimmed and rebased to 0."""
    if end_beat <= start_beat:
        return []
    out: list[NoteEvent] = []
    for n in notes:
        n_end = n.start_beat + n.duration_beats
        if n_end <= start_beat or n.start_beat >= end_beat:
            continue
        new_start = max(n.start_beat, start_beat)
        new_end = min(n_end, end_beat)
        if new_end - new_start <= 0:
            continue
        update: dict[str, Any] = {
            "start_beat": new_start - start_beat,
            "duration_beats": new_end - new_start,
        }
        if n.expression is not None:
            from vibewhl.core.timeline import NoteExpression

            offset_start = new_start - n.start_beat
            offset_end = new_end - n.start_beat

            def crop_curve(
                points: list[tuple[float, float]], curve_start: float, curve_end: float
            ) -> list[tuple[float, float]]:
                if not points:
                    return []
                ordered = sorted((float(x), float(y)) for x, y in points)
                xs = np.asarray([x for x, _ in ordered])
                ys = np.asarray([y for _, y in ordered])
                inside = [
                    (x - curve_start, y)
                    for x, y in ordered
                    if curve_start < x < curve_end
                ]
                boundaries = [
                    (0.0, float(np.interp(curve_start, xs, ys))),
                    (curve_end - curve_start, float(np.interp(curve_end, xs, ys))),
                ]
                return [boundaries[0], *inside, boundaries[1]]

            update["expression"] = NoteExpression(
                pitch=crop_curve(n.expression.pitch, offset_start, offset_end),
                timbre=crop_curve(n.expression.timbre, offset_start, offset_end),
                pressure=crop_curve(n.expression.pressure, offset_start, offset_end),
            )
        out.append(n.model_copy(deep=True, update=update))
    out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
    return out


def _coerce_pitch(pitch: int | str) -> int:
    if isinstance(pitch, str):
        from vibewhl.theory.harmony import note_to_midi

        return note_to_midi(pitch)
    return int(pitch)


@dataclass
class Pattern:
    """A reusable container of NoteEvents (and CC / pitch-bend lanes) for one or more Tracks."""

    notes: list[NoteEvent] = field(default_factory=list)
    name: str = ""
    cc_events: list[CCEvent] = field(default_factory=list)
    pitch_bends: list[PitchBendEvent] = field(default_factory=list)
    aftertouch_events: list[AftertouchEvent] = field(default_factory=list)
    polytouch_events: list[PolyAftertouchEvent] = field(default_factory=list)
    length_beats: float | None = None
    tracks: dict[str, list[NoteEvent]] = field(default_factory=dict)

    @property
    def is_multitrack(self) -> bool:
        return bool(self.tracks)

    @property
    def track_names(self) -> tuple[str, ...]:
        return tuple(self.tracks.keys())

    def __len__(self) -> int:
        return len(self.notes) + sum(len(v) for v in self.tracks.values())

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.sorted_notes())

    @property
    def end_beat(self) -> float:
        """Explicit length if set, else the last note end (0.0 when empty)."""
        if self.length_beats is not None:
            return float(self.length_beats)
        event_ends = [n.start_beat + n.duration_beats for n in self.notes]
        for lane in self.tracks.values():
            event_ends.extend(n.start_beat + n.duration_beats for n in lane)
        event_ends.extend(e.beat for e in self.cc_events)
        event_ends.extend(e.beat for e in self.pitch_bends)
        event_ends.extend(e.beat for e in self.aftertouch_events)
        event_ends.extend(e.beat for e in self.polytouch_events)
        return max(event_ends, default=0.0)

    # Duration alias (musical length of this pattern in beats).
    @property
    def duration_beats(self) -> float:
        return self.end_beat

    def effective_length(self, beats_per_bar: int = 4) -> float:
        """Length rounded up to whole bars when no explicit length is set."""
        if self.length_beats is not None:
            return float(self.length_beats)
        end = self.end_beat
        if end <= 0 or beats_per_bar <= 0:
            return end
        bars = -(-end // beats_per_bar)  # ceil without floats surprises at exact bars
        return (
            float(bars * beats_per_bar)
            if abs(bars * beats_per_bar - end) > 1e-9
            else end
        )

    def sorted_notes(self) -> list[NoteEvent]:
        return sorted(self.notes, key=lambda e: (e.start_beat, e.pitch, e.channel))

    def clone(self) -> Pattern:
        """Deep copy (notes, lanes, and name) -- placements that own their notes use this."""
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this pattern and its nested events to a JSON-safe dictionary."""
        return {
            "name": str(self.name),
            "length_beats": (
                float(self.length_beats) if self.length_beats is not None else None
            ),
            "notes": [n.model_dump() for n in self.notes],
            "cc_events": [e.model_dump() for e in self.cc_events],
            "pitch_bends": [e.model_dump() for e in self.pitch_bends],
            "aftertouch_events": [e.model_dump() for e in self.aftertouch_events],
            "polytouch_events": [e.model_dump() for e in self.polytouch_events],
            "tracks": {
                str(tname): [n.model_dump() for n in lane]
                for tname, lane in self.tracks.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Pattern:
        """Reconstruct a :class:`Pattern` from a serialized dictionary."""
        notes = [
            n if isinstance(n, NoteEvent) else NoteEvent.model_validate(n)
            for n in (data.get("notes") or [])
        ]
        cc_events = [
            e if isinstance(e, CCEvent) else CCEvent.model_validate(e)
            for e in (data.get("cc_events") or [])
        ]
        pitch_bends = [
            e if isinstance(e, PitchBendEvent) else PitchBendEvent.model_validate(e)
            for e in (data.get("pitch_bends") or [])
        ]
        aftertouch_events = [
            e if isinstance(e, AftertouchEvent) else AftertouchEvent.model_validate(e)
            for e in (data.get("aftertouch_events") or [])
        ]
        polytouch_events = [
            e
            if isinstance(e, PolyAftertouchEvent)
            else PolyAftertouchEvent.model_validate(e)
            for e in (data.get("polytouch_events") or [])
        ]
        raw_tracks = data.get("tracks") or {}
        tracks: dict[str, list[NoteEvent]] = {
            str(tname): [
                n if isinstance(n, NoteEvent) else NoteEvent.model_validate(n)
                for n in (lane or [])
            ]
            for tname, lane in raw_tracks.items()
        }
        raw_len = data.get("length_beats")
        return cls(
            notes=notes,
            name=str(data.get("name", "")),
            cc_events=cc_events,
            pitch_bends=pitch_bends,
            aftertouch_events=aftertouch_events,
            polytouch_events=polytouch_events,
            length_beats=float(raw_len) if raw_len is not None else None,
            tracks=tracks,
        )

    def to_json(self, *, compact: bool = False) -> str:
        """Serialize this pattern to a JSON string."""
        import json

        if compact:
            return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)

    # -- builders ---------------------------------------------------------
    def add_note(
        self,
        note_or_pitch: NoteEvent | int | str,
        start_beat: float | None = None,
        duration_beats: float | None = None,
        velocity: int = 100,
        channel: int = 0,
        *,
        track: str | None = None,
        **kwargs: Any,
    ) -> Pattern:
        """Append a note. Accepts a NoteEvent, or ``(pitch, start_beat, duration_beats, ...)``.

        ``pitch`` may be a MIDI int or a note name (``"C4"``). Pass ``track="name"``
        to store the note in a named multi-track lane. Extra kwargs
        (``fine_pitch_cents``, ``pan``, ``chance``, ...) pass to NoteEvent.
        ``start=``/``beat=`` are accepted as aliases for ``start_beat``.
        Returns ``self`` for chaining.
        """
        if isinstance(note_or_pitch, NoteEvent):
            if start_beat is not None or duration_beats is not None or kwargs:
                raise TypeValidationError(
                    "add_note(NoteEvent) takes no extra timing/field arguments"
                )
            note = note_or_pitch.model_copy(deep=True)
        else:
            if "start" in kwargs:
                if start_beat is not None:
                    raise TypeValidationError(
                        "add_note(): pass either start_beat or start, not both"
                    )
                start_beat = kwargs.pop("start")
            if "beat" in kwargs:
                if start_beat is not None:
                    raise TypeValidationError(
                        "add_note(): pass either start_beat or beat, not both"
                    )
                start_beat = kwargs.pop("beat")
            if start_beat is None or duration_beats is None:
                raise TypeValidationError(
                    "add_note(pitch, ...) requires start_beat and duration_beats"
                )
            unknown = set(kwargs) - _NOTE_FIELDS
            if unknown:
                raise TypeValidationError(
                    f"add_note(): unknown NoteEvent fields {sorted(unknown)}"
                )
            note = NoteEvent(
                pitch=_coerce_pitch(note_or_pitch),
                start_beat=float(start_beat),
                duration_beats=float(duration_beats),
                velocity=velocity,
                channel=channel,
                **kwargs,
            )
        target_list = (
            self.tracks.setdefault(str(track), []) if track is not None else self.notes
        )
        target_list.append(note)
        target_list.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return self

    def add_notes(self, notes: list[NoteEvent], *, track: str | None = None) -> Pattern:
        target_list = (
            self.tracks.setdefault(str(track), []) if track is not None else self.notes
        )
        for n in notes:
            target_list.append(n.model_copy(deep=True))
        target_list.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return self

    def set_track(
        self, track_name: str, notes_or_pattern: list[NoteEvent] | Pattern
    ) -> Pattern:
        """Attach a named multi-track lane from a list of NoteEvents or a Pattern."""
        src = (
            notes_or_pattern.sorted_notes()
            if isinstance(notes_or_pattern, Pattern)
            else notes_or_pattern
        )
        lane = [n.model_copy(deep=True) for n in src]
        lane.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        self.tracks[str(track_name)] = lane
        return self

    def for_track(self, track_name: str) -> Pattern:
        """Extract a single-track Pattern for ``track_name``."""
        if self.tracks:
            lane = [
                n.model_copy(deep=True) for n in self.tracks.get(str(track_name), [])
            ]
        else:
            lane = [n.model_copy(deep=True) for n in self.notes]
        return Pattern(
            notes=lane,
            name=f"{self.name}:{track_name}" if self.name else str(track_name),
            cc_events=[e.model_copy(deep=True) for e in self.cc_events],
            pitch_bends=[e.model_copy(deep=True) for e in self.pitch_bends],
            length_beats=self.length_beats,
        )

    def add_cc(
        self,
        event_or_controller: CCEvent | int,
        value: int | None = None,
        beat: float | None = None,
        channel: int = 0,
    ) -> Pattern:
        """Append a CCEvent (event object or ``(controller, value, beat)``). Returns self."""
        if isinstance(event_or_controller, CCEvent):
            ev = event_or_controller.model_copy(deep=True)
        else:
            if value is None or beat is None:
                raise TypeValidationError(
                    "add_cc(controller, ...) requires value and beat"
                )
            ev = CCEvent(
                controller=int(event_or_controller),
                value=int(value),
                beat=float(beat),
                channel=channel,
            )
        self.cc_events.append(ev)
        self.cc_events.sort(key=lambda e: e.beat)
        return self

    add_cc_event = add_cc

    def add_pitch_bend(
        self,
        event_or_semitones: PitchBendEvent | float,
        beat: float | None = None,
        channel: int = 0,
        bend_range: float = 2.0,
    ) -> Pattern:
        """Append a PitchBendEvent (event object or ``(semitones, beat)``). Returns self."""
        if isinstance(event_or_semitones, PitchBendEvent):
            ev = event_or_semitones.model_copy(deep=True)
        else:
            if beat is None:
                raise TypeValidationError(
                    "add_pitch_bend(semitones, ...) requires beat"
                )
            ev = PitchBendEvent(
                semitones=float(event_or_semitones),
                beat=float(beat),
                channel=channel,
                bend_range=bend_range,
            )
        self.pitch_bends.append(ev)
        self.pitch_bends.sort(key=lambda e: e.beat)
        return self

    add_pitch_bend_event = add_pitch_bend

    def add_aftertouch(
        self,
        event_or_value: AftertouchEvent | int,
        beat: float | None = None,
        channel: int = 0,
    ) -> Pattern:
        """Append an AftertouchEvent (event object or ``(value, beat)``). Returns self."""
        if isinstance(event_or_value, AftertouchEvent):
            ev = event_or_value.model_copy(deep=True)
        else:
            if beat is None:
                raise TypeValidationError("add_aftertouch(value, ...) requires beat")
            ev = AftertouchEvent(
                value=int(event_or_value),
                beat=float(beat),
                channel=channel,
            )
        self.aftertouch_events.append(ev)
        self.aftertouch_events.sort(key=lambda e: e.beat)
        return self

    add_aftertouch_event = add_aftertouch

    def add_polytouch(
        self,
        event_or_pitch: PolyAftertouchEvent | int | str,
        value: int | None = None,
        beat: float | None = None,
        channel: int = 0,
    ) -> Pattern:
        """Append a PolyAftertouchEvent (event object or ``(pitch, value, beat)``). Returns self."""
        if isinstance(event_or_pitch, PolyAftertouchEvent):
            ev = event_or_pitch.model_copy(deep=True)
        else:
            if value is None or beat is None:
                raise TypeValidationError(
                    "add_polytouch(pitch, ...) requires value and beat"
                )
            ev = PolyAftertouchEvent(
                note=_coerce_pitch(event_or_pitch),
                value=int(value),
                beat=float(beat),
                channel=channel,
            )
        self.polytouch_events.append(ev)
        self.polytouch_events.sort(key=lambda e: e.beat)
        return self

    add_polytouch_event = add_polytouch

    # -- transforms (pure: return new Patterns) ----------------------------
    def _spawn(
        self,
        notes=None,
        cc_events=None,
        pitch_bends=None,
        aftertouch_events=None,
        polytouch_events=None,
        length_beats="keep",
        tracks=None,
    ) -> Pattern:  # type: ignore[no-untyped-def]
        return Pattern(
            notes=list(self.notes) if notes is None else notes,
            name=self.name,
            cc_events=list(self.cc_events) if cc_events is None else cc_events,
            pitch_bends=list(self.pitch_bends) if pitch_bends is None else pitch_bends,
            aftertouch_events=(
                list(self.aftertouch_events)
                if aftertouch_events is None
                else aftertouch_events
            ),
            polytouch_events=(
                list(self.polytouch_events)
                if polytouch_events is None
                else polytouch_events
            ),
            length_beats=self.length_beats if length_beats == "keep" else length_beats,
            tracks={k: list(v) for k, v in self.tracks.items()}
            if tracks is None
            else tracks,
        )

    @staticmethod
    def _apply_where(
        src: list[NoteEvent],
        where: Callable[[NoteEvent], bool] | None,
        fn: Callable[[list[NoteEvent]], list[NoteEvent]],
    ) -> list[NoteEvent]:
        if where is None:
            return fn(src)
        if not callable(where):
            raise TypeValidationError(
                f"where predicate must be callable or None, got {type(where).__name__}"
            )
        matched = [n for n in src if where(n)]
        unmatched = [n.model_copy(deep=True) for n in src if not where(n)]
        transformed = fn(matched) if matched else []
        out = transformed + unmatched
        out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return out

    def transform(
        self,
        fn: Callable[[NoteEvent], NoteEvent | Sequence[NoteEvent] | None],
        *,
        where: Callable[[NoteEvent], bool] | None = None,
    ) -> Pattern:
        """Apply ``fn`` to each matching note (or all notes if ``where`` is None).

        ``fn`` may return a single ``NoteEvent``, a sequence of ``NoteEvent``s,
        or ``None`` (to drop the note). Non-matching notes pass through untouched.
        """
        if not callable(fn):
            raise TypeValidationError(
                f"transform() fn must be callable, got {type(fn).__name__}"
            )
        if where is not None and not callable(where):
            raise TypeValidationError(
                f"where predicate must be callable or None, got {type(where).__name__}"
            )

        def _tx_one(src: list[NoteEvent]) -> list[NoteEvent]:
            out: list[NoteEvent] = []
            for n in src:
                res = fn(n)
                if res is None:
                    continue
                if isinstance(res, NoteEvent):
                    out.append(res.model_copy(deep=True))
                elif isinstance(res, Sequence) and not isinstance(res, (str, bytes)):
                    for idx, e in enumerate(res):
                        if not isinstance(e, NoteEvent):
                            raise TypeValidationError(
                                f"transform() callback sequence element [{idx}] must be NoteEvent, "
                                f"got {type(e).__name__}",
                                parameter="fn",
                                expected_type="NoteEvent | Sequence[NoteEvent] | None",
                                actual_type=type(e).__name__,
                            )
                        out.append(e.model_copy(deep=True))
                else:
                    raise TypeValidationError(
                        f"transform() callback must return NoteEvent, Sequence[NoteEvent], or None, "
                        f"got {type(res).__name__}",
                        parameter="fn",
                        expected_type="NoteEvent | Sequence[NoteEvent] | None",
                        actual_type=type(res).__name__,
                    )
            return out

        return self._spawn(
            notes=self._apply_where(self.notes, where, _tx_one),
            tracks={
                k: self._apply_where(v, where, _tx_one) for k, v in self.tracks.items()
            },
        )

    def transpose(
        self,
        semitones: int = 0,
        *,
        where: Callable[[NoteEvent], bool] | None = None,
        **kwargs: Any,
    ) -> Pattern:
        """Shift matching (or all) pitches by `semitones` (aliases: semitone/amount/steps)."""
        if kwargs:
            unknown = set(kwargs) - {"semitone", "amount", "steps"}
            if unknown:
                raise TypeValidationError(
                    f"transpose(): unknown arguments {sorted(unknown)}"
                )
            semitones = int(next(iter(kwargs.values())))
        semis = int(semitones)

        def _tx(src: list[NoteEvent]) -> list[NoteEvent]:
            out: list[NoteEvent] = []
            for n in src:
                new_pitch = n.pitch + semis
                if not 0 <= new_pitch <= 127:
                    raise ParameterValidationError(
                        f"transpose({semis:+d}) pushes pitch {n.pitch} out of 0..127"
                    )
                out.append(n.model_copy(deep=True, update={"pitch": new_pitch}))
            return out

        if where is None:
            poly: list[PolyAftertouchEvent] = []
            for pe in self.polytouch_events:
                new_pitch = pe.note + semis
                if not 0 <= new_pitch <= 127:
                    raise ParameterValidationError(
                        f"transpose({semis:+d}) pushes polytouch pitch {pe.note} out of 0..127"
                    )
                poly.append(pe.model_copy(deep=True, update={"note": new_pitch}))
        else:
            poly = [pe.model_copy(deep=True) for pe in self.polytouch_events]

        return self._spawn(
            notes=self._apply_where(self.notes, where, _tx),
            tracks={
                k: self._apply_where(v, where, _tx) for k, v in self.tracks.items()
            },
            polytouch_events=poly,
        )

    def shift(
        self,
        beats: float = 0.0,
        *,
        where: Callable[[NoteEvent], bool] | None = None,
        **kwargs: Any,
    ) -> Pattern:
        """Move matching notes (or all events when ``where`` is None) by `beats`."""
        if kwargs:
            unknown = set(kwargs) - {"offset_beats", "offset"}
            if unknown:
                raise TypeValidationError(
                    f"shift(): unknown arguments {sorted(unknown)}"
                )
            beats = float(next(iter(kwargs.values())))
        delta = float(beats)

        def _sh(src: list[NoteEvent]) -> list[NoteEvent]:
            out: list[NoteEvent] = []
            for n in src:
                new_start = n.start_beat + delta
                if new_start < 0.0:
                    raise ParameterValidationError(
                        f"shift({delta:+g}) moves note at beat {n.start_beat} below 0"
                    )
                out.append(n.model_copy(deep=True, update={"start_beat": new_start}))
            return out

        notes = self._apply_where(self.notes, where, _sh)
        tracks = {k: self._apply_where(v, where, _sh) for k, v in self.tracks.items()}
        if where is not None:
            return self._spawn(notes=notes, tracks=tracks)
        cc: list[CCEvent] = []
        for e in self.cc_events:
            new_beat = e.beat + delta
            if new_beat < 0.0:
                raise ParameterValidationError(
                    f"shift({delta:+g}) moves CC event at beat {e.beat} below 0"
                )
            cc.append(e.model_copy(deep=True, update={"beat": new_beat}))
        bends: list[PitchBendEvent] = []
        for pb in self.pitch_bends:
            new_beat = pb.beat + delta
            if new_beat < 0.0:
                raise ParameterValidationError(
                    f"shift({delta:+g}) moves pitch bend at beat {pb.beat} below 0"
                )
            bends.append(pb.model_copy(deep=True, update={"beat": new_beat}))
        at_events: list[AftertouchEvent] = []
        for at in self.aftertouch_events:
            new_beat = at.beat + delta
            if new_beat < 0.0:
                raise ParameterValidationError(
                    f"shift({delta:+g}) moves aftertouch at beat {at.beat} below 0"
                )
            at_events.append(at.model_copy(deep=True, update={"beat": new_beat}))
        poly_events: list[PolyAftertouchEvent] = []
        for pe in self.polytouch_events:
            new_beat = pe.beat + delta
            if new_beat < 0.0:
                raise ParameterValidationError(
                    f"shift({delta:+g}) moves polytouch at beat {pe.beat} below 0"
                )
            poly_events.append(pe.model_copy(deep=True, update={"beat": new_beat}))
        length = None if self.length_beats is None else self.length_beats + delta
        if length is not None and length < 0.0:
            raise ParameterValidationError(
                f"shift({delta:+g}) makes length_beats negative ({length})"
            )
        return self._spawn(
            notes=notes,
            cc_events=cc,
            pitch_bends=bends,
            aftertouch_events=at_events,
            polytouch_events=poly_events,
            length_beats=length,
            tracks=tracks,
        )

    def repeat(self, times: int, *, gap_beats: float = 0.0) -> Pattern:
        """Tile this pattern `times` times in total (original first), `gap_beats` between copies."""
        if times < 1:
            raise ParameterValidationError(
                f"repeat(times) requires times >= 1, got {times}"
            )
        span = self.end_beat + float(gap_beats)
        notes: list[NoteEvent] = []
        tracks: dict[str, list[NoteEvent]] = {k: [] for k in self.tracks}
        cc: list[CCEvent] = []
        bends: list[PitchBendEvent] = []
        at_events: list[AftertouchEvent] = []
        poly_events: list[PolyAftertouchEvent] = []
        for i in range(int(times)):
            off = i * span
            notes.extend(
                n.model_copy(deep=True, update={"start_beat": n.start_beat + off})
                for n in self.notes
            )
            for k, lane in self.tracks.items():
                tracks[k].extend(
                    n.model_copy(deep=True, update={"start_beat": n.start_beat + off})
                    for n in lane
                )
            cc.extend(
                e.model_copy(deep=True, update={"beat": e.beat + off})
                for e in self.cc_events
            )
            bends.extend(
                e.model_copy(deep=True, update={"beat": e.beat + off})
                for e in self.pitch_bends
            )
            at_events.extend(
                e.model_copy(deep=True, update={"beat": e.beat + off})
                for e in self.aftertouch_events
            )
            poly_events.extend(
                e.model_copy(deep=True, update={"beat": e.beat + off})
                for e in self.polytouch_events
            )
        length = (
            None
            if self.length_beats is None
            else times * self.length_beats + (times - 1) * float(gap_beats)
        )
        for lane in tracks.values():
            lane.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        out = self._spawn(
            notes=notes,
            cc_events=cc,
            pitch_bends=bends,
            aftertouch_events=at_events,
            polytouch_events=poly_events,
            length_beats=length,
            tracks=tracks,
        )
        out.notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return out

    def slice(self, start_beat: float, end_beat: float) -> Pattern:
        """Extract ``[start_beat, end_beat)`` as a new Pattern rebased to beat 0 (notes trimmed)."""
        notes = slice_notes_to_window(self.notes, float(start_beat), float(end_beat))
        tracks = {
            k: slice_notes_to_window(v, float(start_beat), float(end_beat))
            for k, v in self.tracks.items()
        }
        cc = [
            e.model_copy(deep=True, update={"beat": e.beat - float(start_beat)})
            for e in self.cc_events
            if float(start_beat) <= e.beat < float(end_beat)
        ]
        bends = [
            e.model_copy(deep=True, update={"beat": e.beat - float(start_beat)})
            for e in self.pitch_bends
            if float(start_beat) <= e.beat < float(end_beat)
        ]
        at_events = [
            e.model_copy(deep=True, update={"beat": e.beat - float(start_beat)})
            for e in self.aftertouch_events
            if float(start_beat) <= e.beat < float(end_beat)
        ]
        poly_events = [
            e.model_copy(deep=True, update={"beat": e.beat - float(start_beat)})
            for e in self.polytouch_events
            if float(start_beat) <= e.beat < float(end_beat)
        ]
        return Pattern(
            notes=notes,
            name=self.name,
            cc_events=cc,
            pitch_bends=bends,
            aftertouch_events=at_events,
            polytouch_events=poly_events,
            length_beats=max(0.0, float(end_beat) - float(start_beat)),
            tracks=tracks,
        )

    def merge(self, other: Pattern, *more: Pattern) -> Pattern:
        """Union of this pattern's events with `other` (and any further Patterns)."""
        notes = [n.model_copy(deep=True) for n in self.notes]
        tracks: dict[str, list[NoteEvent]] = {
            k: [n.model_copy(deep=True) for n in v] for k, v in self.tracks.items()
        }
        cc = [e.model_copy(deep=True) for e in self.cc_events]
        bends = [e.model_copy(deep=True) for e in self.pitch_bends]
        at_events = [e.model_copy(deep=True) for e in self.aftertouch_events]
        poly_events = [e.model_copy(deep=True) for e in self.polytouch_events]
        for pat in (other, *more):
            if not isinstance(pat, Pattern):
                raise TypeValidationError(
                    f"merge() expected Pattern, got {type(pat).__name__}"
                )
            notes.extend(n.model_copy(deep=True) for n in pat.notes)
            for k, lane in pat.tracks.items():
                tracks.setdefault(k, []).extend(n.model_copy(deep=True) for n in lane)
            cc.extend(e.model_copy(deep=True) for e in pat.cc_events)
            bends.extend(e.model_copy(deep=True) for e in pat.pitch_bends)
            at_events.extend(e.model_copy(deep=True) for e in pat.aftertouch_events)
            poly_events.extend(e.model_copy(deep=True) for e in pat.polytouch_events)
        notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        for lane in tracks.values():
            lane.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        cc.sort(key=lambda e: e.beat)
        bends.sort(key=lambda e: e.beat)
        at_events.sort(key=lambda e: e.beat)
        poly_events.sort(key=lambda e: e.beat)
        pats = (self, other, *more)
        if any(p.length_beats is not None for p in pats):
            length: float | None = max(
                p.length_beats if p.length_beats is not None else p.end_beat
                for p in pats
            )
        else:
            length = None
        return self._spawn(
            notes=notes,
            cc_events=cc,
            pitch_bends=bends,
            aftertouch_events=at_events,
            polytouch_events=poly_events,
            length_beats=length,
            tracks=tracks,
        )

    def humanize(
        self,
        *,
        seed: int = 42,
        timing_beats: float = 0.015,
        velocity_range: int = 8,
        duration_jitter_beats: float = 0.0,
        preserve_chords: bool = False,
        chord_window_beats: float = 0.02,
        where: Callable[[NoteEvent], bool] | None = None,
        **kwargs: Any,
    ) -> Pattern:
        """Deterministic micro-timing/velocity humanization (expression fields preserved).

        Aliases: ``timing_jitter_beats``/``timing_jitter`` for `timing_beats`,
        ``vel_jitter``/``velocity_jitter`` for `velocity_range`.
        """
        if "timing_jitter_beats" in kwargs:
            warnings.warn(
                "Pattern.humanize() argument 'timing_jitter_beats' is deprecated; use 'timing_beats' instead.",
                VibewhlDeprecationWarning,
                stacklevel=2,
            )
            timing_beats = float(kwargs.pop("timing_jitter_beats"))
        if "timing_jitter" in kwargs:
            warnings.warn(
                "Pattern.humanize() argument 'timing_jitter' is deprecated; use 'timing_beats' instead.",
                VibewhlDeprecationWarning,
                stacklevel=2,
            )
            timing_beats = float(kwargs.pop("timing_jitter"))
        if "vel_jitter" in kwargs:
            warnings.warn(
                "Pattern.humanize() argument 'vel_jitter' is deprecated; use 'velocity_range' instead.",
                VibewhlDeprecationWarning,
                stacklevel=2,
            )
            velocity_range = int(kwargs.pop("vel_jitter"))
        if "velocity_jitter" in kwargs:
            warnings.warn(
                "Pattern.humanize() argument 'velocity_jitter' is deprecated; use 'velocity_range' instead.",
                VibewhlDeprecationWarning,
                stacklevel=2,
            )
            velocity_range = int(kwargs.pop("velocity_jitter"))
        if kwargs:
            raise TypeValidationError(f"humanize(): unknown arguments {sorted(kwargs)}")

        from vibewhl.theory.groove import humanize_notes_grouped

        def _hum(src: list[NoteEvent], s_off: int = 0) -> list[NoteEvent]:
            return humanize_notes_grouped(
                src,
                timing_beats=timing_beats,
                velocity_range=velocity_range,
                duration_jitter_beats=duration_jitter_beats,
                preserve_chords=preserve_chords,
                chord_window_beats=chord_window_beats,
                seed=int(seed) + s_off,
            )

        def _make_hum(s_off: int) -> Callable[[list[NoteEvent]], list[NoteEvent]]:
            def _fn(src: list[NoteEvent]) -> list[NoteEvent]:
                return _hum(src, s_off)

            return _fn

        return self._spawn(
            notes=self._apply_where(self.notes, where, _make_hum(0)),
            tracks={
                k: self._apply_where(v, where, _make_hum(idx + 1))
                for idx, (k, v) in enumerate(self.tracks.items())
            },
        )

    def quantize(
        self,
        step_beats: float = 0.25,
        *,
        grid_beats: float | None = None,
        grid: float | None = None,
        strength: float = 1.0,
        swing: float = 0.0,
        quantize_end: bool = False,
        sensitivity: float = 1.0,
        where: Callable[[NoteEvent], bool] | None = None,
    ) -> Pattern:
        """Snap note onsets (and optionally ends) to the nearest `step_beats` grid with swing and sensitivity."""
        step = float(
            grid_beats
            if grid_beats is not None
            else grid
            if grid is not None
            else step_beats
        )
        if step <= 0:
            raise ParameterValidationError(f"quantize step must be > 0, got {step}")

        from vibewhl.theory.groove import quantize_notes

        def _q(src: list[NoteEvent]) -> list[NoteEvent]:
            return quantize_notes(
                src,
                grid_beats=step,
                strength=strength,
                swing=swing,
                quantize_end=quantize_end,
                sensitivity=sensitivity,
            )

        return self._spawn(
            notes=self._apply_where(self.notes, where, _q),
            tracks={k: self._apply_where(v, where, _q) for k, v in self.tracks.items()},
        )

    def resolve_chance(self, seed: int = 0) -> Pattern:
        """Resolve seeded per-note `chance` filtering and `velocity_range` jitter.

        Deterministic for a given seed and note order. Notes with
        ``chance == 1.0`` and ``velocity_range == 0`` always pass unchanged.
        """
        rng = np.random.default_rng(seed)

        def _res(src: list[NoteEvent]) -> list[NoteEvent]:
            out: list[NoteEvent] = []
            for n in sorted(src, key=lambda e: (e.start_beat, e.pitch, e.channel)):
                if n.chance < 1.0 and float(rng.random()) >= n.chance:
                    continue
                vel = n.velocity
                if n.velocity_range > 0:
                    vel = int(
                        np.clip(
                            vel
                            + int(
                                rng.integers(-n.velocity_range, n.velocity_range + 1)
                            ),
                            1,
                            127,
                        )
                    )
                if vel != n.velocity:
                    out.append(n.model_copy(deep=True, update={"velocity": vel}))
                else:
                    out.append(n.model_copy(deep=True))
            return out

        return self._spawn(
            notes=_res(self.notes),
            tracks={k: _res(v) for k, v in self.tracks.items()},
        )

    # -- Ableton Live 12 / FL Studio style MIDI transformations -------------

    @staticmethod
    def _coerce_key(key: Key | str, mode: str = "major") -> Key:
        return resolve_key(key, mode)

    @staticmethod
    def _scale_pitches_for_key(k: Key) -> list[int]:
        pcs = set(k.pitch_classes)
        return [p for p in range(128) if (p % 12) in pcs]

    @staticmethod
    def _diatonic_shift_pitch(pitch: int, steps: int, scale_pitches: list[int]) -> int:
        if not scale_pitches:
            return max(0, min(127, int(pitch) + int(steps)))
        idx = min(
            range(len(scale_pitches)),
            key=lambda i: (abs(scale_pitches[i] - pitch), scale_pitches[i]),
        )
        new_idx = max(0, min(len(scale_pitches) - 1, idx + int(steps)))
        return int(scale_pitches[new_idx])

    def transpose_diatonic(
        self,
        steps: int,
        key: Key | str,
        *,
        mode: str = "major",
        where: Callable[[NoteEvent], bool] | None = None,
    ) -> Pattern:
        """Shift note pitches by ``steps`` scale degrees within ``key``."""
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise TypeValidationError(
                f"transpose_diatonic steps must be int, got {steps!r}"
            )
        resolved_key = self._coerce_key(key, mode)
        scale_pitches = self._scale_pitches_for_key(resolved_key)

        def _shift(src: list[NoteEvent]) -> list[NoteEvent]:
            return [
                n.model_copy(
                    deep=True,
                    update={
                        "pitch": self._diatonic_shift_pitch(
                            n.pitch, steps, scale_pitches
                        )
                    },
                )
                for n in src
            ]

        return self._spawn(
            notes=self._apply_where(self.notes, where, _shift),
            tracks={
                k: self._apply_where(v, where, _shift) for k, v in self.tracks.items()
            },
        )

    def invert(
        self,
        axis: int | None = None,
        *,
        key: Key | str | None = None,
        mode: str = "major",
        where: Callable[[NoteEvent], bool] | None = None,
    ) -> Pattern:
        """Reflect note pitches around ``axis`` (chromatically, or diatonically if ``key`` is given)."""
        if axis is not None and (
            isinstance(axis, bool) or not isinstance(axis, int) or not 0 <= axis <= 127
        ):
            raise ParameterValidationError(
                f"invert axis must be int in 0..127 or None, got {axis!r}"
            )
        scale_pitches = (
            self._scale_pitches_for_key(self._coerce_key(key, mode))
            if key is not None
            else None
        )

        def _inv(src: list[NoteEvent]) -> list[NoteEvent]:
            if not src:
                return []
            pivot = (
                int(axis)
                if axis is not None
                else round(
                    0.5 * (min(n.pitch for n in src) + max(n.pitch for n in src))
                )
            )
            out: list[NoteEvent] = []
            if scale_pitches is not None:
                pivot_idx = min(
                    range(len(scale_pitches)),
                    key=lambda i: (abs(scale_pitches[i] - pivot), scale_pitches[i]),
                )
                for n in src:
                    n_idx = min(
                        range(len(scale_pitches)),
                        key=lambda i: (
                            abs(scale_pitches[i] - n.pitch),
                            scale_pitches[i],
                        ),
                    )
                    reflected_idx = max(
                        0, min(len(scale_pitches) - 1, 2 * pivot_idx - n_idx)
                    )
                    out.append(
                        n.model_copy(
                            deep=True,
                            update={"pitch": int(scale_pitches[reflected_idx])},
                        )
                    )
            else:
                for n in src:
                    new_pitch = max(0, min(127, 2 * pivot - n.pitch))
                    out.append(
                        n.model_copy(deep=True, update={"pitch": int(new_pitch)})
                    )
            return out

        return self._spawn(
            notes=self._apply_where(self.notes, where, _inv),
            tracks={
                k: self._apply_where(v, where, _inv) for k, v in self.tracks.items()
            },
        )

    def reverse(self, *, include_cc: bool = True) -> Pattern:
        """Mirror note timings (and optionally CC/pitch-bend events) within the pattern span."""
        span = float(self.end_beat)
        if span <= 0.0:
            return self.clone()

        def _rev_notes(src: list[NoteEvent]) -> list[NoteEvent]:
            out: list[NoteEvent] = []
            for n in src:
                new_start = max(
                    0.0, span - (float(n.start_beat) + float(n.duration_beats))
                )
                out.append(
                    n.model_copy(deep=True, update={"start_beat": float(new_start)})
                )
            out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
            return out

        if include_cc:
            rev_cc = sorted(
                (
                    e.model_copy(
                        deep=True, update={"beat": max(0.0, span - float(e.beat))}
                    )
                    for e in self.cc_events
                ),
                key=lambda e: (e.beat, e.channel, e.controller),
            )
            rev_bends = sorted(
                (
                    e.model_copy(
                        deep=True, update={"beat": max(0.0, span - float(e.beat))}
                    )
                    for e in self.pitch_bends
                ),
                key=lambda e: (e.beat, e.channel),
            )
            rev_at = sorted(
                (
                    e.model_copy(
                        deep=True, update={"beat": max(0.0, span - float(e.beat))}
                    )
                    for e in self.aftertouch_events
                ),
                key=lambda e: (e.beat, e.channel),
            )
            rev_poly = sorted(
                (
                    e.model_copy(
                        deep=True, update={"beat": max(0.0, span - float(e.beat))}
                    )
                    for e in self.polytouch_events
                ),
                key=lambda e: (e.beat, e.channel, e.note),
            )
        else:
            rev_cc = [e.model_copy(deep=True) for e in self.cc_events]
            rev_bends = [e.model_copy(deep=True) for e in self.pitch_bends]
            rev_at = [e.model_copy(deep=True) for e in self.aftertouch_events]
            rev_poly = [e.model_copy(deep=True) for e in self.polytouch_events]

        return self._spawn(
            notes=_rev_notes(self.notes),
            tracks={k: _rev_notes(v) for k, v in self.tracks.items()},
            cc_events=rev_cc,
            pitch_bends=rev_bends,
            aftertouch_events=rev_at,
            polytouch_events=rev_poly,
        )

    def legato(
        self,
        *,
        overlap_beats: float = 0.0,
        max_gap_beats: float | None = None,
        where: Callable[[NoteEvent], bool] | None = None,
    ) -> Pattern:
        """Extend each note's duration to the next note onset (plus ``overlap_beats``)."""
        ov = float(overlap_beats)
        if not math.isfinite(ov):
            raise ParameterValidationError(
                f"legato overlap_beats must be finite, got {overlap_beats!r}"
            )
        if max_gap_beats is not None:
            mg = float(max_gap_beats)
            if not math.isfinite(mg) or mg < 0.0:
                raise ParameterValidationError(
                    f"legato max_gap_beats must be >= 0 or None, got {max_gap_beats!r}"
                )
        else:
            mg = None

        def _leg(src: list[NoteEvent]) -> list[NoteEvent]:
            if not src:
                return []
            ordered = sorted(src, key=lambda e: (e.start_beat, e.pitch, e.channel))
            # Collect unique onset times so simultaneous chord notes extend to the next chord onset
            onsets = sorted({float(n.start_beat) for n in ordered})
            out: list[NoteEvent] = []
            for n in ordered:
                cur_start = float(n.start_beat)
                next_onset: float | None = None
                for t in onsets:
                    if t > cur_start + 1e-9:
                        next_onset = t
                        break
                if next_onset is None:
                    out.append(n.model_copy(deep=True))
                    continue
                gap = next_onset - (cur_start + float(n.duration_beats))
                if mg is not None and gap > mg + 1e-9:
                    out.append(n.model_copy(deep=True))
                    continue
                new_dur = max(1e-6, (next_onset - cur_start) + ov)
                out.append(
                    n.model_copy(deep=True, update={"duration_beats": float(new_dur)})
                )
            return out

        return self._spawn(
            notes=self._apply_where(self.notes, where, _leg),
            tracks={
                k: self._apply_where(v, where, _leg) for k, v in self.tracks.items()
            },
        )

    def stretch(
        self,
        factor: float,
        *,
        include_cc: bool = True,
        where: Callable[[NoteEvent], bool] | None = None,
    ) -> Pattern:
        """Linearly scale note start times, durations, and pattern length by ``factor``."""
        f = float(factor)
        if not math.isfinite(f) or f <= 0.0:
            raise ParameterValidationError(
                f"stretch factor must be > 0, got {factor!r}"
            )

        def _st(src: list[NoteEvent]) -> list[NoteEvent]:
            return [
                n.model_copy(
                    deep=True,
                    update={
                        "start_beat": max(0.0, float(n.start_beat) * f),
                        "duration_beats": max(1e-6, float(n.duration_beats) * f),
                    },
                )
                for n in src
            ]

        cc = (
            [
                e.model_copy(deep=True, update={"beat": max(0.0, float(e.beat) * f)})
                for e in self.cc_events
            ]
            if include_cc
            else [e.model_copy(deep=True) for e in self.cc_events]
        )
        bends = (
            [
                e.model_copy(deep=True, update={"beat": max(0.0, float(e.beat) * f)})
                for e in self.pitch_bends
            ]
            if include_cc
            else [e.model_copy(deep=True) for e in self.pitch_bends]
        )
        at_events = (
            [
                e.model_copy(deep=True, update={"beat": max(0.0, float(e.beat) * f)})
                for e in self.aftertouch_events
            ]
            if include_cc
            else [e.model_copy(deep=True) for e in self.aftertouch_events]
        )
        poly_events = (
            [
                e.model_copy(deep=True, update={"beat": max(0.0, float(e.beat) * f)})
                for e in self.polytouch_events
            ]
            if include_cc
            else [e.model_copy(deep=True) for e in self.polytouch_events]
        )
        new_len = (
            float(self.length_beats) * f if self.length_beats is not None else None
        )
        if where is not None:
            return self._spawn(
                notes=self._apply_where(self.notes, where, _st),
                tracks={
                    k: self._apply_where(v, where, _st) for k, v in self.tracks.items()
                },
            )
        return self._spawn(
            notes=_st(self.notes),
            tracks={k: _st(v) for k, v in self.tracks.items()},
            length_beats=new_len,
            cc_events=cc,
            pitch_bends=bends,
            aftertouch_events=at_events,
            polytouch_events=poly_events,
        )

    def ramp(
        self,
        *,
        target: Literal["velocity", "duration", "cc"] = "velocity",
        start_value: float,
        end_value: float,
        start_beat: float | None = None,
        end_beat: float | None = None,
        curve: Literal["linear", "exp", "log", "sine"] = "linear",
        cc: int | None = None,
        steps: int | None = None,
        channel: int = 0,
        where: Callable[[NoteEvent], bool] | None = None,
    ) -> Pattern:
        """Apply a crescendo/decrescendo ramp to note velocities, durations, or CC events."""
        t_norm = str(target).strip().lower()
        if t_norm not in ("velocity", "duration", "cc"):
            raise ParameterValidationError(
                f"ramp() target must be 'velocity', 'duration', or 'cc', got {target!r}"
            )
        c_norm = str(curve).strip().lower()
        if c_norm not in ("linear", "exp", "log", "sine"):
            raise ParameterValidationError(
                f"ramp() curve must be 'linear', 'exp', 'log', or 'sine', got {curve!r}"
            )
        sv = float(start_value)
        ev = float(end_value)
        if not (math.isfinite(sv) and math.isfinite(ev)):
            raise ParameterValidationError(
                f"ramp() start_value and end_value must be finite, got ({start_value!r}, {end_value!r})"
            )
        sb = 0.0 if start_beat is None else float(start_beat)
        eb = float(self.end_beat) if end_beat is None else float(end_beat)
        if not (math.isfinite(sb) and math.isfinite(eb)) or sb < 0.0:
            raise ParameterValidationError(
                f"ramp() beat bounds must be finite and >= 0, got [{sb}, {eb}]"
            )
        if end_beat is not None and eb < sb:
            raise ParameterValidationError(
                f"ramp() end_beat ({eb}) must be >= start_beat ({sb})"
            )
        span = max(1e-9, eb - sb)

        def _eval_curve(u: float) -> float:
            u_c = max(0.0, min(1.0, u))
            if c_norm == "exp":
                shaped = u_c * u_c
            elif c_norm == "log":
                shaped = math.sqrt(u_c)
            elif c_norm == "sine":
                shaped = 0.5 - 0.5 * math.cos(math.pi * u_c)
            else:
                shaped = u_c
            return sv + shaped * (ev - sv)

        if t_norm == "cc":
            if cc is None or isinstance(cc, bool) or not (0 <= int(cc) <= 127):
                raise ParameterValidationError(
                    f"ramp(target='cc') requires cc in 0..127, got {cc!r}"
                )
            ch = int(channel)
            if isinstance(channel, bool) or not (0 <= ch <= 15):
                raise ParameterValidationError(
                    f"ramp() channel must be in 0..15, got {channel!r}"
                )
            n_steps = 16 if steps is None else int(steps)
            if isinstance(steps, bool) or n_steps < 2:
                raise ParameterValidationError(
                    f"ramp(target='cc') steps must be >= 2, got {steps!r}"
                )
            new_cc = [e.model_copy(deep=True) for e in self.cc_events]
            for i in range(n_steps):
                u = i / float(n_steps - 1)
                beat_pos = sb + u * (eb - sb)
                val = int(max(0, min(127, round(_eval_curve(u)))))
                new_cc.append(
                    CCEvent(
                        controller=int(cc),
                        value=val,
                        beat=float(beat_pos),
                        channel=ch,
                    )
                )
            new_cc.sort(key=lambda e: (e.beat, e.channel, e.controller))
            return self._spawn(cc_events=new_cc)

        def _ramp_notes(src: list[NoteEvent]) -> list[NoteEvent]:
            out: list[NoteEvent] = []
            for n in src:
                b = float(n.start_beat)
                if sb - 1e-9 <= b <= eb + 1e-9:
                    u = (b - sb) / span if eb > sb + 1e-9 else 0.0
                    val = _eval_curve(u)
                    if t_norm == "velocity":
                        out.append(
                            n.model_copy(
                                deep=True,
                                update={"velocity": int(max(1, min(127, round(val))))},
                            )
                        )
                    else:
                        out.append(
                            n.model_copy(
                                deep=True,
                                update={"duration_beats": float(max(1e-4, val))},
                            )
                        )
                else:
                    out.append(n.model_copy(deep=True))
            return out

        return self._spawn(
            notes=self._apply_where(self.notes, where, _ramp_notes),
            tracks={
                k: self._apply_where(v, where, _ramp_notes)
                for k, v in self.tracks.items()
            },
        )

    def flam(
        self,
        *,
        offset_beats: float = 0.0625,
        velocity_ratio: float = 0.65,
        duration_beats: float | None = None,
        pitch_offset: int = 0,
        before: bool = True,
        where: Callable[[NoteEvent], bool] | None = None,
    ) -> Pattern:
        """Add grace notes (flams) before or after each matching note."""
        off = float(offset_beats)
        if not math.isfinite(off) or off <= 0.0:
            raise ParameterValidationError(
                f"flam() offset_beats must be > 0, got {offset_beats!r}"
            )
        vr = float(velocity_ratio)
        if not math.isfinite(vr) or vr <= 0.0 or vr > 2.0:
            raise ParameterValidationError(
                f"flam() velocity_ratio must be in (0, 2.0], got {velocity_ratio!r}"
            )
        if duration_beats is not None:
            gdur = float(duration_beats)
            if not math.isfinite(gdur) or gdur <= 0.0:
                raise ParameterValidationError(
                    f"flam() duration_beats must be > 0, got {duration_beats!r}"
                )
        else:
            gdur = None
        if isinstance(pitch_offset, bool) or not isinstance(pitch_offset, int):
            raise TypeValidationError(
                f"flam() pitch_offset must be int, got {pitch_offset!r}"
            )

        def _flam_notes(src: list[NoteEvent]) -> list[NoteEvent]:
            out: list[NoteEvent] = []
            for n in src:
                grace_start = (
                    max(0.0, float(n.start_beat) - off)
                    if before
                    else float(n.start_beat) + off
                )
                grace_vel = int(max(1, min(127, round(n.velocity * vr))))
                grace_pitch = int(max(0, min(127, n.pitch + pitch_offset)))
                grace_dur = (
                    gdur
                    if gdur is not None
                    else max(1e-4, min(off, float(n.duration_beats)))
                )
                out.append(
                    n.model_copy(
                        deep=True,
                        update={
                            "pitch": grace_pitch,
                            "start_beat": float(grace_start),
                            "duration_beats": float(grace_dur),
                            "velocity": grace_vel,
                        },
                    )
                )
                out.append(n.model_copy(deep=True))
            out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
            return out

        return self._spawn(
            notes=self._apply_where(self.notes, where, _flam_notes),
            tracks={
                k: self._apply_where(v, where, _flam_notes)
                for k, v in self.tracks.items()
            },
        )

    def chop(
        self,
        *,
        divisions: int | None = None,
        step_beats: float | None = None,
        gate: float = 1.0,
        where: Callable[[NoteEvent], bool] | None = None,
    ) -> Pattern:
        """Subdivide each matching note into equal rhythmic slices by ``divisions`` or ``step_beats``."""
        if (divisions is None) == (step_beats is None):
            raise ParameterValidationError(
                "chop() requires exactly one of divisions or step_beats"
            )
        if divisions is not None and (
            isinstance(divisions, bool)
            or not isinstance(divisions, int)
            or divisions < 1
        ):
            raise ParameterValidationError(
                f"chop() divisions must be an int >= 1, got {divisions!r}"
            )
        if step_beats is not None:
            sb_val = float(step_beats)
            if not math.isfinite(sb_val) or sb_val <= 0.0:
                raise ParameterValidationError(
                    f"chop() step_beats must be > 0, got {step_beats!r}"
                )
        else:
            sb_val = 0.0
        g_val = float(gate)
        if not math.isfinite(g_val) or g_val <= 0.0 or g_val > 1.0:
            raise ParameterValidationError(
                f"chop() gate must be in (0.0, 1.0], got {gate!r}"
            )

        def _chop_notes(src: list[NoteEvent]) -> list[NoteEvent]:
            out: list[NoteEvent] = []
            for n in src:
                dur = float(n.duration_beats)
                start = float(n.start_beat)
                if divisions is not None:
                    piece = dur / float(divisions)
                    slice_dur = max(1e-4, piece * g_val)
                    for i in range(divisions):
                        out.append(
                            n.model_copy(
                                deep=True,
                                update={
                                    "start_beat": start + i * piece,
                                    "duration_beats": slice_dur,
                                },
                            )
                        )
                else:
                    cursor = 0.0
                    while cursor < dur - 1e-9:
                        rem = min(sb_val, dur - cursor)
                        out.append(
                            n.model_copy(
                                deep=True,
                                update={
                                    "start_beat": start + cursor,
                                    "duration_beats": max(1e-4, rem * g_val),
                                },
                            )
                        )
                        cursor += sb_val
            out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
            return out

        return self._spawn(
            notes=self._apply_where(self.notes, where, _chop_notes),
            tracks={
                k: self._apply_where(v, where, _chop_notes)
                for k, v in self.tracks.items()
            },
        )

    def overlap_trim(
        self,
        *,
        mode: Literal["same_pitch", "polyphonic"] = "same_pitch",
        min_duration_beats: float = 0.01,
        gap_beats: float = 0.0,
        where: Callable[[NoteEvent], bool] | None = None,
    ) -> Pattern:
        """Trim overlapping notes cleanly (per-pitch or polyphonic voice-stealing cleanup)."""
        m_norm = str(mode).strip().lower()
        if m_norm not in ("same_pitch", "polyphonic"):
            raise ParameterValidationError(
                f"overlap_trim() mode must be 'same_pitch' or 'polyphonic', got {mode!r}"
            )
        min_d = float(min_duration_beats)
        if not math.isfinite(min_d) or min_d <= 0.0:
            raise ParameterValidationError(
                f"overlap_trim() min_duration_beats must be > 0, got {min_duration_beats!r}"
            )
        gap = float(gap_beats)
        if not math.isfinite(gap) or gap < 0.0:
            raise ParameterValidationError(
                f"overlap_trim() gap_beats must be >= 0, got {gap_beats!r}"
            )

        def _trim_notes(src: list[NoteEvent]) -> list[NoteEvent]:
            if not src:
                return []
            ordered = sorted(src, key=lambda e: (e.start_beat, e.pitch, e.channel))
            if m_norm == "same_pitch":
                groups: dict[tuple[int, int], list[NoteEvent]] = {}
                for n in ordered:
                    groups.setdefault((n.channel, n.pitch), []).append(n)
                out: list[NoteEvent] = []
                for grp in groups.values():
                    for idx, n in enumerate(grp):
                        if idx + 1 < len(grp):
                            next_start = float(grp[idx + 1].start_beat)
                            cur_end = float(n.start_beat) + float(n.duration_beats)
                            limit_end = next_start - gap
                            if cur_end > limit_end:
                                new_dur = max(min_d, limit_end - float(n.start_beat))
                                out.append(
                                    n.model_copy(
                                        deep=True,
                                        update={"duration_beats": float(new_dur)},
                                    )
                                )
                                continue
                        out.append(n.model_copy(deep=True))
                out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
                return out

            # polyphonic: trim any note extending past the next distinct onset
            onsets = sorted({float(n.start_beat) for n in ordered})
            out = []
            for n in ordered:
                cur_start = float(n.start_beat)
                next_onset: float | None = None
                for t in onsets:
                    if t > cur_start + 1e-9:
                        next_onset = t
                        break
                if next_onset is not None:
                    limit_end = next_onset - gap
                    if cur_start + float(n.duration_beats) > limit_end:
                        new_dur = max(min_d, limit_end - cur_start)
                        out.append(
                            n.model_copy(
                                deep=True, update={"duration_beats": float(new_dur)}
                            )
                        )
                        continue
                out.append(n.model_copy(deep=True))
            out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
            return out

        return self._spawn(
            notes=self._apply_where(self.notes, where, _trim_notes),
            tracks={
                k: self._apply_where(v, where, _trim_notes)
                for k, v in self.tracks.items()
            },
        )

    def time_warp(
        self,
        curve: Callable[[float], float] | Sequence[tuple[float, float]],
        *,
        include_cc: bool = True,
    ) -> Pattern:
        """Remap note timings through a monotonic normalized warp curve ``[0, 1] -> [0, 1]``."""
        span = float(self.end_beat)
        if span <= 0.0:
            return self.clone()

        if callable(curve):
            warp_fn = curve
        else:
            pts = sorted((float(x), float(y)) for x, y in curve)
            if len(pts) < 2:
                raise ParameterValidationError(
                    "time_warp breakpoint curve requires at least 2 points"
                )
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in pts):
                raise ParameterValidationError("time_warp curve points must be finite")
            if any(xs[i + 1] <= xs[i] for i in range(len(xs) - 1)):
                raise ParameterValidationError(
                    "time_warp curve x coordinates must be strictly increasing"
                )
            if any(ys[i + 1] < ys[i] for i in range(len(ys) - 1)):
                raise ParameterValidationError(
                    "time_warp curve y coordinates must be non-decreasing"
                )

            def warp_fn(u: float) -> float:
                return float(np.interp(u, xs, ys))

        # Quick monotonicity sanity check on [0, 1]
        probes = [warp_fn(i / 8.0) for i in range(9)]
        if any(not math.isfinite(v) for v in probes):
            raise ParameterValidationError("time_warp curve returned non-finite value")
        if any(probes[i + 1] < probes[i] - 1e-9 for i in range(len(probes) - 1)):
            raise ParameterValidationError(
                "time_warp curve must be monotonically non-decreasing"
            )

        def _map_beat(b: float) -> float:
            u = max(0.0, min(1.0, float(b) / span))
            return max(0.0, float(warp_fn(u)) * span)

        def _warp_notes(src: list[NoteEvent]) -> list[NoteEvent]:
            out: list[NoteEvent] = []
            for n in src:
                s0 = _map_beat(float(n.start_beat))
                s1 = _map_beat(float(n.start_beat) + float(n.duration_beats))
                dur = max(1e-6, s1 - s0)
                out.append(
                    n.model_copy(
                        deep=True,
                        update={"start_beat": float(s0), "duration_beats": float(dur)},
                    )
                )
            out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
            return out

        cc = (
            sorted(
                (
                    e.model_copy(deep=True, update={"beat": _map_beat(float(e.beat))})
                    for e in self.cc_events
                ),
                key=lambda e: (e.beat, e.channel, e.controller),
            )
            if include_cc
            else [e.model_copy(deep=True) for e in self.cc_events]
        )
        bends = (
            sorted(
                (
                    e.model_copy(deep=True, update={"beat": _map_beat(float(e.beat))})
                    for e in self.pitch_bends
                ),
                key=lambda e: (e.beat, e.channel),
            )
            if include_cc
            else [e.model_copy(deep=True) for e in self.pitch_bends]
        )
        at_events = (
            sorted(
                (
                    e.model_copy(deep=True, update={"beat": _map_beat(float(e.beat))})
                    for e in self.aftertouch_events
                ),
                key=lambda e: (e.beat, e.channel),
            )
            if include_cc
            else [e.model_copy(deep=True) for e in self.aftertouch_events]
        )
        poly_events = (
            sorted(
                (
                    e.model_copy(deep=True, update={"beat": _map_beat(float(e.beat))})
                    for e in self.polytouch_events
                ),
                key=lambda e: (e.beat, e.channel, e.note),
            )
            if include_cc
            else [e.model_copy(deep=True) for e in self.polytouch_events]
        )
        return self._spawn(
            notes=_warp_notes(self.notes),
            tracks={k: _warp_notes(v) for k, v in self.tracks.items()},
            cc_events=cc,
            pitch_bends=bends,
            aftertouch_events=at_events,
            polytouch_events=poly_events,
        )

    def strum(
        self,
        spread_beats: float,
        *,
        direction: Literal["up", "down", "alternate", "random"] = "up",
        velocity_curve: float = 1.0,
        chord_window_beats: float = 1e-4,
        seed: int = 0,
    ) -> Pattern:
        """Stagger simultaneous chord notes in time and velocity."""
        spread = float(spread_beats)
        if not math.isfinite(spread) or spread < 0.0:
            raise ParameterValidationError(
                f"strum spread_beats must be >= 0, got {spread_beats!r}"
            )
        if direction not in ("up", "down", "alternate", "random"):
            raise ParameterValidationError(
                f"Unknown strum direction {direction!r}. Valid: up, down, alternate, random"
            )
        vc = float(velocity_curve)
        if not math.isfinite(vc) or vc <= 0.0:
            raise ParameterValidationError(
                f"strum velocity_curve must be > 0, got {velocity_curve!r}"
            )
        win = max(0.0, float(chord_window_beats))
        rng = np.random.default_rng(int(seed))

        def _strum_lane(src: list[NoteEvent]) -> list[NoteEvent]:
            if not src:
                return []
            ordered = sorted(src, key=lambda e: (e.start_beat, e.pitch, e.channel))
            # Group simultaneous notes within chord_window_beats
            groups: list[list[NoteEvent]] = []
            for n in ordered:
                if (
                    groups
                    and abs(float(n.start_beat) - float(groups[-1][0].start_beat))
                    <= win
                ):
                    groups[-1].append(n)
                else:
                    groups.append([n])

            out: list[NoteEvent] = []
            for g_idx, grp in enumerate(groups):
                if len(grp) == 1:
                    out.append(grp[0].model_copy(deep=True))
                    continue
                if direction == "up":
                    seq = sorted(grp, key=lambda e: e.pitch)
                elif direction == "down":
                    seq = sorted(grp, key=lambda e: -e.pitch)
                elif direction == "alternate":
                    seq = sorted(
                        grp, key=lambda e: e.pitch if g_idx % 2 == 0 else -e.pitch
                    )
                else:
                    perm = rng.permutation(len(grp))
                    seq = [grp[int(i)] for i in perm]

                count = len(seq)
                for idx, n in enumerate(seq):
                    frac = idx / (count - 1)
                    offset = spread * frac
                    new_start = max(0.0, float(n.start_beat) + offset)
                    new_dur = max(1e-6, float(n.duration_beats) - offset)
                    vel_scale = 1.0 + (vc - 1.0) * frac
                    new_vel = max(1, min(127, round(float(n.velocity) * vel_scale)))
                    out.append(
                        n.model_copy(
                            deep=True,
                            update={
                                "start_beat": float(new_start),
                                "duration_beats": float(new_dur),
                                "velocity": int(new_vel),
                            },
                        )
                    )
            out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
            return out

        return self._spawn(
            notes=_strum_lane(self.notes),
            tracks={k: _strum_lane(v) for k, v in self.tracks.items()},
        )

    def ornament(
        self,
        kind: Literal[
            "grace", "trill", "mordent", "upper_mordent", "lower_mordent", "turn"
        ] = "grace",
        *,
        key: Key | str | None = None,
        mode: str = "major",
        step_beats: float = 0.0625,
        interval: int = 1,
        velocity_scale: float = 0.75,
    ) -> Pattern:
        """Add deterministic melodic ornaments (grace notes, trills, mordents, turns)."""
        valid_kinds = (
            "grace",
            "trill",
            "mordent",
            "upper_mordent",
            "lower_mordent",
            "turn",
        )
        if kind not in valid_kinds:
            raise ParameterValidationError(
                f"Unknown ornament kind {kind!r}. Valid: {', '.join(valid_kinds)}"
            )
        step = float(step_beats)
        if not math.isfinite(step) or step <= 0.0:
            raise ParameterValidationError(
                f"ornament step_beats must be > 0, got {step_beats!r}"
            )
        vscale = float(velocity_scale)
        if not math.isfinite(vscale) or vscale <= 0.0:
            raise ParameterValidationError(
                f"ornament velocity_scale must be > 0, got {velocity_scale!r}"
            )
        scale_pitches = (
            self._scale_pitches_for_key(self._coerce_key(key, mode))
            if key is not None
            else None
        )

        def _neighbor(pitch: int, delta: int) -> int:
            if scale_pitches is not None:
                return self._diatonic_shift_pitch(pitch, delta, scale_pitches)
            return max(0, min(127, int(pitch) + int(delta)))

        def _orn_lane(src: list[NoteEvent]) -> list[NoteEvent]:
            out: list[NoteEvent] = []
            for n in src:
                start = float(n.start_beat)
                dur = float(n.duration_beats)
                orn_vel = max(1, min(127, round(float(n.velocity) * vscale)))
                upper = _neighbor(n.pitch, abs(int(interval)))
                lower = _neighbor(n.pitch, -abs(int(interval)))
                if kind == "grace":
                    g_dur = min(step, max(1e-4, dur * 0.5))
                    g_start = max(0.0, start - g_dur)
                    grace_pitch = _neighbor(n.pitch, -int(interval))
                    out.append(
                        n.model_copy(
                            deep=True,
                            update={
                                "pitch": grace_pitch,
                                "start_beat": float(g_start),
                                "duration_beats": float(g_dur * 0.95),
                                "velocity": int(orn_vel),
                            },
                        )
                    )
                    out.append(n.model_copy(deep=True))
                elif kind == "trill":
                    t = start
                    end = start + dur
                    toggle = False
                    while t < end - 1e-9:
                        seg = min(step, end - t)
                        out.append(
                            n.model_copy(
                                deep=True,
                                update={
                                    "pitch": upper if toggle else n.pitch,
                                    "start_beat": float(t),
                                    "duration_beats": float(max(1e-6, seg * 0.95)),
                                    "velocity": int(orn_vel if toggle else n.velocity),
                                },
                            )
                        )
                        t += step
                        toggle = not toggle
                elif kind in ("mordent", "upper_mordent", "lower_mordent"):
                    neighbor = lower if kind == "lower_mordent" else upper
                    seg = min(step, dur / 3.0)
                    rem = max(1e-6, dur - 2.0 * seg)
                    out.append(
                        n.model_copy(
                            deep=True,
                            update={
                                "pitch": n.pitch,
                                "start_beat": float(start),
                                "duration_beats": float(max(1e-6, seg * 0.95)),
                                "velocity": int(n.velocity),
                            },
                        )
                    )
                    out.append(
                        n.model_copy(
                            deep=True,
                            update={
                                "pitch": neighbor,
                                "start_beat": float(start + seg),
                                "duration_beats": float(max(1e-6, seg * 0.95)),
                                "velocity": int(orn_vel),
                            },
                        )
                    )
                    out.append(
                        n.model_copy(
                            deep=True,
                            update={
                                "pitch": n.pitch,
                                "start_beat": float(start + 2.0 * seg),
                                "duration_beats": float(rem),
                                "velocity": int(n.velocity),
                            },
                        )
                    )
                else:  # turn: upper -> main -> lower -> main
                    seg = min(step, dur / 4.0)
                    rem = max(1e-6, dur - 3.0 * seg)
                    pitches = (upper, n.pitch, lower, n.pitch)
                    for idx, p in enumerate(pitches):
                        d = rem if idx == 3 else max(1e-6, seg * 0.95)
                        out.append(
                            n.model_copy(
                                deep=True,
                                update={
                                    "pitch": int(p),
                                    "start_beat": float(start + idx * seg),
                                    "duration_beats": float(d),
                                    "velocity": int(
                                        n.velocity if idx == 3 else orn_vel
                                    ),
                                },
                            )
                        )
            out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
            return out

        return self._spawn(
            notes=_orn_lane(self.notes),
            tracks={k: _orn_lane(v) for k, v in self.tracks.items()},
        )

    def recombine(
        self,
        mode: Literal["pitch", "rhythm", "velocity", "all"] = "pitch",
        *,
        seed: int = 0,
    ) -> Pattern:
        """Deterministically permute pitch, rhythm, or velocity sequences across notes."""
        if mode not in ("pitch", "rhythm", "velocity", "all"):
            raise ParameterValidationError(
                f"Unknown recombine mode {mode!r}. Valid: pitch, rhythm, velocity, all"
            )
        rng = np.random.default_rng(int(seed))

        def _rec(src: list[NoteEvent]) -> list[NoteEvent]:
            n_notes = len(src)
            if n_notes <= 1:
                return [e.model_copy(deep=True) for e in src]
            ordered = sorted(src, key=lambda e: (e.start_beat, e.pitch, e.channel))
            pitches = [e.pitch for e in ordered]
            rhythms = [(float(e.start_beat), float(e.duration_beats)) for e in ordered]
            vels = [e.velocity for e in ordered]

            if mode in ("pitch", "all"):
                perm = rng.permutation(n_notes)
                pitches = [pitches[int(i)] for i in perm]
            if mode in ("rhythm", "all"):
                perm = rng.permutation(n_notes)
                rhythms = [rhythms[int(i)] for i in perm]
            if mode in ("velocity", "all"):
                perm = rng.permutation(n_notes)
                vels = [vels[int(i)] for i in perm]

            out = [
                e.model_copy(
                    deep=True,
                    update={
                        "pitch": max(0, min(127, int(pitches[i]))),
                        "start_beat": max(0.0, float(rhythms[i][0])),
                        "duration_beats": max(1e-6, float(rhythms[i][1])),
                        "velocity": max(1, min(127, int(vels[i]))),
                    },
                )
                for i, e in enumerate(ordered)
            ]
            out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
            return out

        return self._spawn(
            notes=_rec(self.notes),
            tracks={k: _rec(v) for k, v in self.tracks.items()},
        )

    # -- generators ---------------------------------------------------------
    @classmethod
    def _from_lane_cells(
        cls,
        cells: list[Any],
        *,
        step_beats: float,
        lane_pitch: int,
        default_velocity: int,
        duration_beats: float | None,
        start_beat: float,
        velocities: list[Any] | None,
        pans: list[Any] | None,
        chances: list[Any] | None,
    ) -> list[NoteEvent]:
        dur = float(duration_beats) if duration_beats is not None else float(step_beats)
        out: list[NoteEvent] = []
        for i, cell in enumerate(cells):
            if cell is None or cell is False or cell in ("", ".", "-", "0"):
                continue
            extra: dict[str, Any]
            if cell is True:
                pitch, vel, extra = lane_pitch, default_velocity, {}
            elif isinstance(cell, str):
                if cell in ("x", "X") or cell.isdigit() and int(cell) > 0:
                    pitch, vel, extra = lane_pitch, default_velocity, {}
                else:
                    raise ParameterValidationError(
                        f"from_steps(): unknown step cell {cell!r}"
                    )
            elif isinstance(cell, dict):
                data = dict(cell)
                pitch = _coerce_pitch(data.pop("pitch", lane_pitch))
                vel = int(data.pop("velocity", default_velocity))
                extra = {
                    k: v
                    for k, v in data.items()
                    if k in _NOTE_FIELDS and k not in ("pitch", "velocity")
                }
                unknown = set(data) - set(extra) - {"pitch", "velocity"}
                if unknown:
                    raise TypeValidationError(
                        f"from_steps(): unknown note fields in cell {sorted(unknown)}"
                    )
            elif isinstance(cell, (tuple, list)):
                if len(cell) == 2:
                    pitch, vel = _coerce_pitch(cell[0]), int(cell[1])
                    extra = {}
                elif len(cell) == 3:
                    pitch, vel = _coerce_pitch(cell[0]), int(cell[1])
                    extra = {"pan": float(cell[2])}
                else:
                    raise ParameterValidationError(
                        f"from_steps(): tuple cell must be (pitch, velocity[, pan]), got {cell!r}"
                    )
            elif isinstance(cell, (int, float)) and not isinstance(cell, bool):
                if int(cell) == 0:
                    continue
                pitch, vel, extra = int(cell), default_velocity, {}
            else:
                raise TypeValidationError(
                    f"from_steps(): unsupported step cell {cell!r}"
                )
            if velocities is not None:
                vel = int(velocities[i])
            if pans is not None:
                extra.setdefault("pan", float(pans[i]))
            if chances is not None:
                extra.setdefault("chance", float(chances[i]))
            note_dur = float(extra.pop("duration_beats", dur))
            out.append(
                NoteEvent(
                    pitch=pitch,
                    start_beat=float(start_beat) + i * float(step_beats),
                    duration_beats=note_dur,
                    velocity=vel,
                    **extra,
                )
            )
        return out

    @classmethod
    def from_steps(
        cls,
        grid: Any,
        step_beats: float = 0.25,
        *,
        pitch: int | str = 60,
        velocity: int = 100,
        duration_beats: float | None = None,
        start_beat: float = 0.0,
        rotation: int = 0,
        pitches: list[Any] | None = None,
        velocities: list[Any] | None = None,
        pans: list[Any] | None = None,
        chances: list[Any] | None = None,
        name: str = "",
    ) -> Pattern:
        """Build a Pattern from a step grid.

        Accepted grids: a string (``"x..x"``, one lane at `pitch`); a flat
        list of steps (``60``/``None``/``0`` rests, ``(pitch, velocity)``
        tuples, or dicts); or a list of lanes (each a list or string of
        steps). Per-step `velocities`/`pans`/`chances` lanes (flat grids)
        and per-lane `pitches` (multi-lane grids) are supported. `rotation`
        rotates every lane left by that many steps.
        """
        if step_beats <= 0:
            raise ParameterValidationError(
                f"from_steps step_beats must be > 0, got {step_beats}"
            )
        if isinstance(grid, str):
            lanes: list[Any] = [list(grid)]
        elif isinstance(grid, (list, tuple)):
            lanes = list(grid)
        else:
            raise TypeValidationError(
                f"from_steps(): grid must be str or sequence, got {type(grid).__name__}"
            )
        if (
            lanes
            and all(isinstance(row, (list, str)) for row in lanes)
            and any(isinstance(row, list) or len(row) > 1 for row in lanes)
        ):
            rows: list[list[Any]] = [list(row) for row in lanes]
        else:
            rows = [list(lanes)]
        notes: list[NoteEvent] = []
        for r, row in enumerate(rows):
            if rotation:
                k = int(rotation) % len(row) if row else 0
                row = row[k:] + row[:k]
            lane_pitch = (
                _coerce_pitch(pitches[r])
                if pitches is not None
                else _coerce_pitch(pitch)
            )
            single = len(rows) == 1
            notes.extend(
                cls._from_lane_cells(
                    row,
                    step_beats=float(step_beats),
                    lane_pitch=lane_pitch,
                    default_velocity=int(velocity),
                    duration_beats=duration_beats,
                    start_beat=float(start_beat),
                    velocities=velocities if single else None,
                    pans=pans if single else None,
                    chances=chances if single else None,
                )
            )
        notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        grid_length = float(start_beat) + max(
            (len(row) for row in rows), default=0
        ) * float(step_beats)
        return cls(
            notes=notes,
            name=name,
            length_beats=max(
                grid_length,
                max((e.start_beat + e.duration_beats for e in notes), default=0.0),
            ),
        )

    @classmethod
    def euclidean(
        cls,
        pulses: int,
        steps: int,
        *,
        pitch: int | str = 60,
        step_beats: float = 0.25,
        rotation: int = 0,
        velocity: int = 100,
        duration_beats: float | None = None,
        start_beat: float = 0.0,
        velocities: list[Any] | None = None,
        pans: list[Any] | None = None,
        chances: list[Any] | None = None,
        name: str = "",
    ) -> Pattern:
        """Maximally-even Euclidean rhythm: `pulses` hits distributed over `steps` steps."""
        if steps < 1:
            raise ParameterValidationError(f"euclidean steps must be >= 1, got {steps}")
        if not 0 <= pulses <= steps:
            raise ParameterValidationError(
                f"euclidean pulses must be within 0..steps, got {pulses}/{steps}"
            )
        bits = _euclidean_bits(int(pulses), int(steps))
        if rotation:
            k = int(rotation) % len(bits)
            bits = bits[k:] + bits[:k]
        # A note at MIDI pitch 0 is still a hit. Dict cells distinguish it
        # from numeric zero, which remains the step-grid rest marker.
        cells: list[Any] = [
            None if b == 0 else {"pitch": _coerce_pitch(pitch)} for b in bits
        ]
        return cls.from_steps(
            cells,
            step_beats=step_beats,
            pitch=pitch,
            velocity=velocity,
            duration_beats=duration_beats,
            start_beat=start_beat,
            velocities=velocities,
            pans=pans,
            chances=chances,
            name=name,
        )

    def split_by_pitch(
        self,
        *,
        pitch_names: Mapping[int, str] | None = None,
        include_controllers: bool = True,
        track: str | None = None,
    ) -> dict[int, Pattern]:
        """Split this pattern into one ``Pattern`` per unique MIDI pitch (ascending).

        All emitted events are deep-copied, ``length_beats`` is preserved, and
        when ``include_controllers=True`` CC and pitch-bend events are copied to
        pitches whose notes use matching MIDI channels. Default pitch labels use
        ``midi_to_note`` from ``vibewhl.theory.harmony``.
        """
        from vibewhl.theory.harmony import midi_to_note

        if track is not None:
            if track not in self.tracks:
                raise LookupValidationError(
                    f"Pattern has no track {track!r}; available: {sorted(self.tracks)}"
                )
            source_notes = self.tracks[track]
        else:
            source_notes = self.notes

        grouped: dict[int, list[NoteEvent]] = {}
        for note in source_notes:
            grouped.setdefault(int(note.pitch), []).append(note)

        result: dict[int, Pattern] = {}
        for pitch in sorted(grouped):
            notes_copy = sorted(
                (n.model_copy(deep=True) for n in grouped[pitch]),
                key=lambda e: (e.start_beat, e.pitch, e.channel),
            )
            channels = {n.channel for n in notes_copy}
            if include_controllers:
                cc_copy = [
                    e.model_copy(deep=True)
                    for e in self.cc_events
                    if e.channel in channels
                ]
                pb_copy = [
                    e.model_copy(deep=True)
                    for e in self.pitch_bends
                    if e.channel in channels
                ]
                at_copy = [
                    e.model_copy(deep=True)
                    for e in self.aftertouch_events
                    if e.channel in channels
                ]
                poly_copy = [
                    e.model_copy(deep=True)
                    for e in self.polytouch_events
                    if e.note == pitch and e.channel in channels
                ]
            else:
                cc_copy = []
                pb_copy = []
                at_copy = []
                poly_copy = []
            label = (
                str(pitch_names[pitch])
                if pitch_names is not None and pitch in pitch_names
                else midi_to_note(pitch)
            )
            sub_name = f"{self.name}_{label}" if self.name else label
            result[pitch] = Pattern(
                notes=notes_copy,
                name=sub_name,
                cc_events=cc_copy,
                pitch_bends=pb_copy,
                aftertouch_events=at_copy,
                polytouch_events=poly_copy,
                length_beats=self.length_beats,
            )
        return result

    def split_by_channel(
        self,
        *,
        track: str | None = None,
    ) -> dict[int, Pattern]:
        """Split this pattern into one ``Pattern`` per MIDI channel (ascending).

        All emitted notes, CC events, and pitch-bend events are deep-copied and
        routed to their matching MIDI channel with ``length_beats`` preserved.
        """
        if track is not None:
            if track not in self.tracks:
                raise LookupValidationError(
                    f"Pattern has no track {track!r}; available: {sorted(self.tracks)}"
                )
            source_notes = self.tracks[track]
        else:
            source_notes = self.notes

        channels: set[int] = {int(n.channel) for n in source_notes}
        if track is None:
            channels.update(int(e.channel) for e in self.cc_events)
            channels.update(int(e.channel) for e in self.pitch_bends)
            channels.update(int(e.channel) for e in self.aftertouch_events)
            channels.update(int(e.channel) for e in self.polytouch_events)

        result: dict[int, Pattern] = {}
        for ch in sorted(channels):
            notes_copy = sorted(
                (n.model_copy(deep=True) for n in source_notes if n.channel == ch),
                key=lambda e: (e.start_beat, e.pitch, e.channel),
            )
            cc_copy = [
                e.model_copy(deep=True) for e in self.cc_events if e.channel == ch
            ]
            pb_copy = [
                e.model_copy(deep=True) for e in self.pitch_bends if e.channel == ch
            ]
            at_copy = [
                e.model_copy(deep=True)
                for e in self.aftertouch_events
                if e.channel == ch
            ]
            poly_copy = [
                e.model_copy(deep=True)
                for e in self.polytouch_events
                if e.channel == ch
            ]
            label = f"ch{ch + 1}"
            sub_name = f"{self.name}_{label}" if self.name else label
            result[ch] = Pattern(
                notes=notes_copy,
                name=sub_name,
                cc_events=cc_copy,
                pitch_bends=pb_copy,
                aftertouch_events=at_copy,
                polytouch_events=poly_copy,
                length_beats=self.length_beats,
            )
        return result

    def to_chord_lane(
        self,
        *,
        beat_resolution: float = 1.0,
        track: str | None = None,
        qualities: Sequence[str] | None = None,
        min_notes: int = 2,
    ) -> Any:
        """Non-destructively extract a :class:`~vibewhl.core.playlist.ChordLane` from this pattern."""
        from vibewhl.core._hooks import get_pattern_to_chord_lane_handler

        return get_pattern_to_chord_lane_handler()(
            self,
            beat_resolution=beat_resolution,
            track=track,
            qualities=qualities,
            min_notes=min_notes,
        )

    def apply_articulation_map(
        self,
        articulation_map: Any,
        *,
        clear_articulation: bool = False,
    ) -> Pattern:
        """Return a new :class:`Pattern` with ``articulation_map`` realized into keyswitches, CC switches, and note transforms."""
        new_notes, new_cc = articulation_map.realize_events(
            self.notes,
            self.cc_events,
            clear_articulation=clear_articulation,
        )
        return Pattern(
            notes=new_notes,
            name=self.name,
            cc_events=new_cc,
            pitch_bends=[pb.model_copy(deep=True) for pb in self.pitch_bends],
            aftertouch_events=[e.model_copy(deep=True) for e in self.aftertouch_events],
            polytouch_events=[e.model_copy(deep=True) for e in self.polytouch_events],
            length_beats=self.length_beats,
        )

    @classmethod
    def from_audio(
        cls,
        source: Any,
        *,
        mode: str = "melody",
        timeline: Any | None = None,
        bpm: float | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> Pattern:
        """Transcribe an ``AudioBuffer`` or audio file path into a ``Pattern``."""
        from vibewhl.core._hooks import get_audio_to_midi_handler

        audio_to_midi = get_audio_to_midi_handler()
        return audio_to_midi(
            source,
            mode=mode,  # type: ignore[arg-type]
            timeline=timeline,
            bpm=bpm,
            name=name,
            **kwargs,
        )
