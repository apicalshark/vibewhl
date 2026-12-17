"""Reusable Pattern container: timed NoteEvents plus CC/pitch-bend lanes.

Clean-room implementation of the ADR 0008 hybrid arrangement model:
transforms (transpose/shift/repeat/slice/merge/humanize/quantize) are pure
value transforms returning new Patterns; the source Pattern is unchanged
(shared-vs-owned at placement time is expressed via PatternClip + clone()).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent

_NOTE_FIELDS = {
    "pitch", "start_beat", "duration_beats", "velocity", "channel",
    "fine_pitch_cents", "pan", "slide", "porta", "chance",
    "velocity_range", "mod_x", "mod_y", "expression",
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
                inside = [(x - curve_start, y) for x, y in ordered if curve_start < x < curve_end]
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
    length_beats: float | None = None

    def __len__(self) -> int:
        return len(self.notes)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.sorted_notes())

    @property
    def end_beat(self) -> float:
        """Explicit length if set, else the last note end (0.0 when empty)."""
        if self.length_beats is not None:
            return float(self.length_beats)
        event_ends = [n.start_beat + n.duration_beats for n in self.notes]
        event_ends.extend(e.beat for e in self.cc_events)
        event_ends.extend(e.beat for e in self.pitch_bends)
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
        return float(bars * beats_per_bar) if abs(bars * beats_per_bar - end) > 1e-9 else end

    def sorted_notes(self) -> list[NoteEvent]:
        return sorted(self.notes, key=lambda e: (e.start_beat, e.pitch, e.channel))

    def clone(self) -> Pattern:
        """Deep copy (notes, lanes, and name) -- placements that own their notes use this."""
        return copy.deepcopy(self)

    # -- builders ---------------------------------------------------------
    def add_note(
        self,
        note_or_pitch: NoteEvent | int | str,
        start_beat: float | None = None,
        duration_beats: float | None = None,
        velocity: int = 100,
        channel: int = 0,
        **kwargs: Any,
    ) -> Pattern:
        """Append a note. Accepts a NoteEvent, or ``(pitch, start_beat, duration_beats, ...)``.

        ``pitch`` may be a MIDI int or a note name (``"C4"``). Extra kwargs
        (``fine_pitch_cents``, ``pan``, ``chance``, ...) pass to NoteEvent.
        ``start=``/``beat=`` are accepted as aliases for ``start_beat``.
        Returns ``self`` for chaining.
        """
        if isinstance(note_or_pitch, NoteEvent):
            if start_beat is not None or duration_beats is not None or kwargs:
                raise TypeError("add_note(NoteEvent) takes no extra timing/field arguments")
            note = note_or_pitch.model_copy(deep=True)
        else:
            if "start" in kwargs:
                if start_beat is not None:
                    raise TypeError("add_note(): pass either start_beat or start, not both")
                start_beat = kwargs.pop("start")
            if "beat" in kwargs:
                if start_beat is not None:
                    raise TypeError("add_note(): pass either start_beat or beat, not both")
                start_beat = kwargs.pop("beat")
            if start_beat is None or duration_beats is None:
                raise TypeError("add_note(pitch, ...) requires start_beat and duration_beats")
            unknown = set(kwargs) - _NOTE_FIELDS
            if unknown:
                raise TypeError(f"add_note(): unknown NoteEvent fields {sorted(unknown)}")
            note = NoteEvent(
                pitch=_coerce_pitch(note_or_pitch),
                start_beat=float(start_beat),
                duration_beats=float(duration_beats),
                velocity=velocity,
                channel=channel,
                **kwargs,
            )
        self.notes.append(note)
        self.notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return self

    def add_notes(self, notes: list[NoteEvent]) -> Pattern:
        for n in notes:
            self.notes.append(n.model_copy(deep=True))
        self.notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return self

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
                raise TypeError("add_cc(controller, ...) requires value and beat")
            ev = CCEvent(controller=int(event_or_controller), value=int(value), beat=float(beat), channel=channel)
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
                raise TypeError("add_pitch_bend(semitones, ...) requires beat")
            ev = PitchBendEvent(
                semitones=float(event_or_semitones), beat=float(beat), channel=channel, bend_range=bend_range
            )
        self.pitch_bends.append(ev)
        self.pitch_bends.sort(key=lambda e: e.beat)
        return self

    add_pitch_bend_event = add_pitch_bend

    # -- transforms (pure: return new Patterns) ----------------------------
    def _spawn(self, notes=None, cc_events=None, pitch_bends=None, length_beats="keep") -> Pattern:  # type: ignore[no-untyped-def]
        return Pattern(
            notes=list(self.notes) if notes is None else notes,
            name=self.name,
            cc_events=list(self.cc_events) if cc_events is None else cc_events,
            pitch_bends=list(self.pitch_bends) if pitch_bends is None else pitch_bends,
            length_beats=self.length_beats if length_beats == "keep" else length_beats,
        )

    def transpose(self, semitones: int = 0, **kwargs: Any) -> Pattern:
        """Shift every pitch by `semitones` (aliases: semitone/amount/steps)."""
        if kwargs:
            unknown = set(kwargs) - {"semitone", "amount", "steps"}
            if unknown:
                raise TypeError(f"transpose(): unknown arguments {sorted(unknown)}")
            semitones = int(next(iter(kwargs.values())))
        semis = int(semitones)
        notes: list[NoteEvent] = []
        for n in self.notes:
            new_pitch = n.pitch + semis
            if not 0 <= new_pitch <= 127:
                raise ValueError(f"transpose({semis:+d}) pushes pitch {n.pitch} out of 0..127")
            notes.append(n.model_copy(deep=True, update={"pitch": new_pitch}))
        return self._spawn(notes=notes)

    def shift(self, beats: float = 0.0, **kwargs: Any) -> Pattern:
        """Move every event by `beats` (alias: offset_beats). Notes landing < 0 raise."""
        if kwargs:
            unknown = set(kwargs) - {"offset_beats", "offset"}
            if unknown:
                raise TypeError(f"shift(): unknown arguments {sorted(unknown)}")
            beats = float(next(iter(kwargs.values())))
        delta = float(beats)
        notes: list[NoteEvent] = []
        for n in self.notes:
            new_start = n.start_beat + delta
            if new_start < 0.0:
                raise ValueError(f"shift({delta:+g}) moves note at beat {n.start_beat} below 0")
            notes.append(n.model_copy(deep=True, update={"start_beat": new_start}))
        cc: list[CCEvent] = []
        for e in self.cc_events:
            new_beat = e.beat + delta
            if new_beat < 0.0:
                raise ValueError(f"shift({delta:+g}) moves CC event at beat {e.beat} below 0")
            cc.append(e.model_copy(deep=True, update={"beat": new_beat}))
        bends: list[PitchBendEvent] = []
        for e in self.pitch_bends:
            new_beat = e.beat + delta
            if new_beat < 0.0:
                raise ValueError(f"shift({delta:+g}) moves pitch bend at beat {e.beat} below 0")
            bends.append(e.model_copy(deep=True, update={"beat": new_beat}))
        length = None if self.length_beats is None else self.length_beats + delta
        if length is not None and length < 0.0:
            raise ValueError(f"shift({delta:+g}) makes length_beats negative ({length})")
        return self._spawn(notes=notes, cc_events=cc, pitch_bends=bends, length_beats=length)

    def repeat(self, times: int, *, gap_beats: float = 0.0) -> Pattern:
        """Tile this pattern `times` times in total (original first), `gap_beats` between copies."""
        if times < 1:
            raise ValueError(f"repeat(times) requires times >= 1, got {times}")
        span = self.end_beat + float(gap_beats)
        notes: list[NoteEvent] = []
        cc: list[CCEvent] = []
        bends: list[PitchBendEvent] = []
        for i in range(int(times)):
            off = i * span
            notes.extend(
                n.model_copy(deep=True, update={"start_beat": n.start_beat + off}) for n in self.notes
            )
            cc.extend(e.model_copy(deep=True, update={"beat": e.beat + off}) for e in self.cc_events)
            bends.extend(e.model_copy(deep=True, update={"beat": e.beat + off}) for e in self.pitch_bends)
        length = None if self.length_beats is None else times * self.length_beats + (times - 1) * float(gap_beats)
        out = self._spawn(notes=notes, cc_events=cc, pitch_bends=bends, length_beats=length)
        out.notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return out

    def slice(self, start_beat: float, end_beat: float) -> Pattern:
        """Extract ``[start_beat, end_beat)`` as a new Pattern rebased to beat 0 (notes trimmed)."""
        notes = slice_notes_to_window(self.notes, float(start_beat), float(end_beat))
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
        return Pattern(
            notes=notes,
            name=self.name,
            cc_events=cc,
            pitch_bends=bends,
            length_beats=max(0.0, float(end_beat) - float(start_beat)),
        )

    def merge(self, other: Pattern, *more: Pattern) -> Pattern:
        """Union of this pattern's events with `other` (and any further Patterns)."""
        notes = [n.model_copy(deep=True) for n in self.notes]
        cc = [e.model_copy(deep=True) for e in self.cc_events]
        bends = [e.model_copy(deep=True) for e in self.pitch_bends]
        for pat in (other, *more):
            if not isinstance(pat, Pattern):
                raise TypeError(f"merge() expected Pattern, got {type(pat).__name__}")
            notes.extend(n.model_copy(deep=True) for n in pat.notes)
            cc.extend(e.model_copy(deep=True) for e in pat.cc_events)
            bends.extend(e.model_copy(deep=True) for e in pat.pitch_bends)
        notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        cc.sort(key=lambda e: e.beat)
        bends.sort(key=lambda e: e.beat)
        pats = (self, other, *more)
        if any(p.length_beats is not None for p in pats):
            length: float | None = max(
                p.length_beats if p.length_beats is not None else p.end_beat for p in pats
            )
        else:
            length = None
        return self._spawn(notes=notes, cc_events=cc, pitch_bends=bends, length_beats=length)

    def humanize(
        self,
        *,
        seed: int = 42,
        timing_beats: float = 0.015,
        velocity_range: int = 8,
        **kwargs: Any,
    ) -> Pattern:
        """Deterministic micro-timing/velocity humanization (expression fields preserved).

        Aliases: ``timing_jitter_beats``/``timing_jitter`` for `timing_beats`,
        ``vel_jitter``/``velocity_jitter`` for `velocity_range`.
        """
        if "timing_jitter_beats" in kwargs:
            timing_beats = float(kwargs.pop("timing_jitter_beats"))
        if "timing_jitter" in kwargs:
            timing_beats = float(kwargs.pop("timing_jitter"))
        if "vel_jitter" in kwargs:
            velocity_range = int(kwargs.pop("vel_jitter"))
        if "velocity_jitter" in kwargs:
            velocity_range = int(kwargs.pop("velocity_jitter"))
        if kwargs:
            raise TypeError(f"humanize(): unknown arguments {sorted(kwargs)}")
        rng = np.random.default_rng(seed)
        notes: list[NoteEvent] = []
        for n in self.notes:
            dt = float(rng.uniform(-timing_beats, timing_beats)) if timing_beats > 0 else 0.0
            dv = int(rng.integers(-velocity_range, velocity_range + 1)) if velocity_range > 0 else 0
            notes.append(
                n.model_copy(
                    deep=True,
                    update={
                        "start_beat": max(0.0, n.start_beat + dt),
                        "velocity": int(np.clip(n.velocity + dv, 1, 127)),
                    },
                )
            )
        return self._spawn(notes=notes)

    def quantize(
        self,
        step_beats: float = 0.25,
        *,
        grid_beats: float | None = None,
        grid: float | None = None,
        strength: float = 1.0,
    ) -> Pattern:
        """Snap note onsets to the nearest `step_beats` grid (aliases: grid_beats/grid)."""
        step = float(grid_beats if grid_beats is not None else grid if grid is not None else step_beats)
        if step <= 0:
            raise ValueError(f"quantize step must be > 0, got {step}")
        s = float(np.clip(strength, 0.0, 1.0))
        notes: list[NoteEvent] = []
        for n in self.notes:
            snapped = round(n.start_beat / step) * step
            new_start = max(0.0, n.start_beat + (snapped - n.start_beat) * s)
            notes.append(n.model_copy(deep=True, update={"start_beat": float(new_start)}))
        notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return self._spawn(notes=notes)

    def resolve_chance(self, seed: int = 0) -> Pattern:
        """Resolve seeded per-note `chance` filtering and `velocity_range` jitter.

        Deterministic for a given seed and note order. Notes with
        ``chance == 1.0`` and ``velocity_range == 0`` always pass unchanged.
        """
        rng = np.random.default_rng(seed)
        notes: list[NoteEvent] = []
        for n in self.sorted_notes():
            if n.chance < 1.0 and float(rng.random()) >= n.chance:
                continue
            vel = n.velocity
            if n.velocity_range > 0:
                vel = int(np.clip(vel + int(rng.integers(-n.velocity_range, n.velocity_range + 1)), 1, 127))
            if vel != n.velocity:
                notes.append(n.model_copy(deep=True, update={"velocity": vel}))
            else:
                notes.append(n.model_copy(deep=True))
        return self._spawn(notes=notes)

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
            if cell is True:
                pitch, vel, extra = lane_pitch, default_velocity, {}
            elif isinstance(cell, str):
                if cell in ("x", "X") or cell.isdigit() and int(cell) > 0:
                    pitch, vel, extra = lane_pitch, default_velocity, {}
                else:
                    raise ValueError(f"from_steps(): unknown step cell {cell!r}")
            elif isinstance(cell, dict):
                data = dict(cell)
                pitch = _coerce_pitch(data.pop("pitch", lane_pitch))
                vel = int(data.pop("velocity", default_velocity))
                extra = {k: v for k, v in data.items() if k in _NOTE_FIELDS and k not in ("pitch", "velocity")}
                unknown = set(data) - set(extra) - {"pitch", "velocity"}
                if unknown:
                    raise TypeError(f"from_steps(): unknown note fields in cell {sorted(unknown)}")
            elif isinstance(cell, (tuple, list)):
                if len(cell) == 2:
                    pitch, vel = _coerce_pitch(cell[0]), int(cell[1])
                    extra = {}
                elif len(cell) == 3:
                    pitch, vel = _coerce_pitch(cell[0]), int(cell[1])
                    extra = {"pan": float(cell[2])}
                else:
                    raise ValueError(f"from_steps(): tuple cell must be (pitch, velocity[, pan]), got {cell!r}")
            elif isinstance(cell, (int, float)) and not isinstance(cell, bool):
                if int(cell) == 0:
                    continue
                pitch, vel, extra = int(cell), default_velocity, {}
            else:
                raise TypeError(f"from_steps(): unsupported step cell {cell!r}")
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
            raise ValueError(f"from_steps step_beats must be > 0, got {step_beats}")
        if isinstance(grid, str):
            lanes: list[Any] = [list(grid)]
        elif isinstance(grid, (list, tuple)):
            lanes = list(grid)
        else:
            raise TypeError(f"from_steps(): grid must be str or sequence, got {type(grid).__name__}")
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
            lane_pitch = _coerce_pitch(pitches[r]) if pitches is not None else _coerce_pitch(pitch)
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
        grid_length = float(start_beat) + max((len(row) for row in rows), default=0) * float(step_beats)
        return cls(notes=notes, name=name, length_beats=max(grid_length, max((e.start_beat + e.duration_beats for e in notes), default=0.0)))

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
            raise ValueError(f"euclidean steps must be >= 1, got {steps}")
        if not 0 <= pulses <= steps:
            raise ValueError(f"euclidean pulses must be within 0..steps, got {pulses}/{steps}")
        bits = _euclidean_bits(int(pulses), int(steps))
        if rotation:
            k = int(rotation) % len(bits)
            bits = bits[k:] + bits[:k]
        # A note at MIDI pitch 0 is still a hit. Dict cells distinguish it
        # from numeric zero, which remains the step-grid rest marker.
        cells: list[Any] = [None if b == 0 else {"pitch": _coerce_pitch(pitch)} for b in bits]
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
