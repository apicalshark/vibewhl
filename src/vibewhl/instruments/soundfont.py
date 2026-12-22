"""SoundFont2 (.sf2) multi-channel renderer.

Automatically uses C-speed `fluidsynth` (`pyfluidsynth` + `libfluidsynth`) when
available (~50x faster, 7th-order sinc interpolation, handles 235 MB studio
SoundFonts in <0.5s), and falls back seamlessly to vendored pure-Python
`py-meltysynth` when `libfluidsynth` is not present.
"""

from __future__ import annotations

import ctypes
import logging
from array import array
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from vibewhl.assets import DEFAULT_SOUNDFONT, ensure_soundfont
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._vendor import meltysynth as ms

try:
    import fluidsynth as _fs  # type: ignore[import-untyped]

    _HAS_FLUIDSYNTH = True
except (ImportError, OSError):
    _fs = None
    _HAS_FLUIDSYNTH = False

_LOG = logging.getLogger(__name__)
_CTYPES_ERRORS = (AttributeError, ctypes.ArgumentError, OSError, TypeError, ValueError)


@lru_cache(maxsize=4)
def _load_meltysynth_cached(resolved_path: str) -> ms.SoundFont:
    return ms.SoundFont.from_file(resolved_path)


class SoundFont:
    """Deterministic multi-channel SoundFont2 instrument and drum renderer."""

    def __init__(
        self,
        sf2_path: str | Path,
        *,
        backend: str = "auto",
    ) -> None:
        self.sf2_path = Path(sf2_path).expanduser().resolve()
        if not self.sf2_path.exists():
            raise FileNotFoundError(f"SoundFont file not found: {self.sf2_path}")
        if backend not in ("auto", "fluidsynth", "meltysynth"):
            raise ValueError(f"Unknown SoundFont backend '{backend}'")
        if backend == "auto":
            self.backend = "fluidsynth" if _HAS_FLUIDSYNTH else "meltysynth"
        else:
            self.backend = backend
        self._sf: ms.SoundFont | None = None

    @classmethod
    def default(cls, name: str = DEFAULT_SOUNDFONT) -> SoundFont:
        """Load an auto-cached General MIDI SoundFont by registry name."""
        return cls(ensure_soundfont(name))

    def _build_events(
        self,
        notes: Sequence[NoteEvent],
        tl: Timeline,
        total_samples: int,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
    ) -> list[tuple[int, int, str, int, int, int]]:
        events: list[tuple[int, int, str, int, int, int]] = []
        # Priority order at identical sample: 0=noteoff, 1=cc/bend, 2=noteon
        for note in notes:
            s_on = tl.beats_to_samples(note.start_beat)
            s_off = max(s_on + 1, tl.beats_to_samples(note.start_beat + note.duration_beats))
            if s_on < total_samples:
                events.append((s_on, 2, "on", note.channel, note.pitch, note.velocity))
            if s_off <= total_samples:
                events.append((s_off, 0, "off", note.channel, note.pitch, 0))
        if cc_events:
            for cc in cc_events:
                s = tl.beats_to_samples(cc.beat)
                if 0 <= s < total_samples:
                    events.append((s, 1, "cc", cc.channel, cc.controller, cc.value))
        if pitch_bends:
            for pb in pitch_bends:
                s = tl.beats_to_samples(pb.beat)
                if 0 <= s < total_samples:
                    norm = float(np.clip(pb.semitones / pb.bend_range, -1.0, 1.0))
                    bend_val = round(norm * 8191)
                    events.append((s, 1, "bend", pb.channel, bend_val, 0))
        events.sort(key=lambda e: (e[0], e[1]))
        return events

    def _render_fluidsynth(
        self,
        events: list[tuple[int, int, str, int, int, int]],
        total_samples: int,
        programs: dict[int, int] | None,
        banks: dict[int, int] | None,
        gain: float,
        bend_ranges: dict[int, float] | None = None,
    ) -> AudioBuffer:
        synth = _fs.Synth(gain=float(gain), samplerate=float(SAMPLE_RATE))
        try:
            synth.setting("synth.reverb.active", 0)
            synth.setting("synth.chorus.active", 0)
            synth.setting("synth.polyphony", 256)
            sfid = synth.sfload(str(self.sf2_path))
            if sfid < 0:
                raise RuntimeError(f"FluidSynth failed to load {self.sf2_path}")

            fl = getattr(_fs, "_fl", None)
            synth_ptr = getattr(synth, "synth", None)

            # Request 7th-order windowed-sinc interpolation (FLUID_INTERP_7THORDER = 7) across all channels
            if fl is not None and synth_ptr is not None and hasattr(fl, "fluid_synth_set_interp_method"):
                try:
                    fl.fluid_synth_set_interp_method.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                    ]
                    fl.fluid_synth_set_interp_method.restype = ctypes.c_int
                    fl.fluid_synth_set_interp_method(synth_ptr, -1, 7)
                except _CTYPES_ERRORS as exc:
                    _LOG.debug("FluidSynth 7th-order sinc setup skipped: %s", exc)

            # Configure drum channel (ch 9 -> bank 128) and melodic programs
            used_channels = {e[3] for e in events}
            if programs:
                used_channels.update(programs.keys())
            for ch in used_channels:
                default_bank = 128 if ch == 9 else 0
                bank = int((banks or {}).get(ch, default_bank))
                prog = int((programs or {}).get(ch, 0))
                synth.program_select(int(ch), sfid, bank, prog)

            # Configure per-channel pitch-bend sensitivity when non-default bend_range is used
            if (
                bend_ranges
                and fl is not None
                and synth_ptr is not None
                and hasattr(fl, "fluid_synth_pitch_wheel_sens")
            ):
                try:
                    fl.fluid_synth_pitch_wheel_sens.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                    ]
                    fl.fluid_synth_pitch_wheel_sens.restype = ctypes.c_int
                    for ch, br in bend_ranges.items():
                        fl.fluid_synth_pitch_wheel_sens(
                            synth_ptr, int(ch), int(np.clip(round(br), 1, 72))
                        )
                except _CTYPES_ERRORS as exc:
                    _LOG.debug("FluidSynth pitch_wheel_sens setup skipped: %s", exc)

            left = np.zeros(total_samples, dtype=np.float32)
            right = np.zeros(total_samples, dtype=np.float32)

            write_float = None
            if fl is not None and synth_ptr is not None and hasattr(fl, "fluid_synth_write_float"):
                try:
                    write_float = fl.fluid_synth_write_float
                    write_float.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                    ]
                    write_float.restype = ctypes.c_int
                except _CTYPES_ERRORS as exc:
                    _LOG.debug("FluidSynth write_float unavailable, falling back to int16: %s", exc)
                    write_float = None

            def _render_span(start: int, end: int) -> None:
                chunk = end - start
                if chunk <= 0:
                    return
                if write_float is not None:
                    l_buf = np.empty(chunk, dtype=np.float32)
                    r_buf = np.empty(chunk, dtype=np.float32)
                    res = write_float(
                        synth_ptr,
                        int(chunk),
                        l_buf.ctypes.data,
                        0,
                        1,
                        r_buf.ctypes.data,
                        0,
                        1,
                    )
                    if res == 0:
                        left[start:end] = l_buf
                        right[start:end] = r_buf
                        return
                # Fallback: get_samples returns int16 stereo interleaved
                raw = synth.get_samples(chunk)
                stereo = raw.astype(np.float32).reshape(-1, 2) * (1.0 / 32768.0)
                left[start:end] = stereo[:chunk, 0]
                right[start:end] = stereo[:chunk, 1]

            cursor = 0
            for sample_idx, _, kind, ch, pitch, vel in events:
                clamped = min(sample_idx, total_samples)
                if clamped > cursor:
                    _render_span(cursor, clamped)
                    cursor = clamped
                if kind == "on":
                    synth.noteon(ch, pitch, vel)
                elif kind == "off":
                    synth.noteoff(ch, pitch)
                elif kind == "cc":
                    synth.cc(ch, pitch, vel)
                elif kind == "bend":
                    synth.pitch_bend(ch, pitch)

            if cursor < total_samples:
                _render_span(cursor, total_samples)

            return AudioBuffer(np.vstack([left, right]))
        finally:
            synth.delete()

    def _render_meltysynth(
        self,
        events: list[tuple[int, int, str, int, int, int]],
        total_samples: int,
        programs: dict[int, int] | None,
        banks: dict[int, int] | None = None,
        gain: float = 0.65,
        bend_ranges: dict[int, float] | None = None,
    ) -> AudioBuffer:
        if self._sf is None:
            self._sf = _load_meltysynth_cached(str(self.sf2_path))

        settings = ms.SynthesizerSettings(SAMPLE_RATE)
        settings.enable_reverb_and_chorus = False
        synth = ms.Synthesizer(self._sf, settings)

        if banks:
            for ch, bank in banks.items():
                bank_val = int(bank)
                # MeltySynth percussion channel (9) adds 128 internally when set_bank is called
                if int(ch) == 9 and bank_val >= 128:
                    bank_val -= 128
                synth.process_midi_message(int(ch), 0xB0, 0x00, int(np.clip(bank_val, 0, 127)))

        if programs:
            for ch, prog in programs.items():
                synth.process_midi_message(int(ch), 0xC0, int(prog), 0)

        if bend_ranges:
            for ch, br in bend_ranges.items():
                if abs(br - 2.0) > 1e-4:
                    semis = int(np.clip(int(br), 0, 127))
                    cents = int(np.clip(round((br - semis) * 100.0), 0, 127))
                    # RPN 0,0 = Pitch Bend Sensitivity
                    synth.process_midi_message(int(ch), 0xB0, 101, 0)
                    synth.process_midi_message(int(ch), 0xB0, 100, 0)
                    synth.process_midi_message(int(ch), 0xB0, 6, semis)
                    synth.process_midi_message(int(ch), 0xB0, 38, cents)

        left = np.zeros(total_samples, dtype=np.float32)
        right = np.zeros(total_samples, dtype=np.float32)

        def _render_span(start: int, end: int) -> None:
            chunk = end - start
            if chunk <= 0:
                return
            l_arr = array("f", bytes(4 * chunk))
            r_arr = array("f", bytes(4 * chunk))
            synth.render(l_arr, r_arr)
            left[start:end] = np.frombuffer(l_arr, dtype=np.float32)
            right[start:end] = np.frombuffer(r_arr, dtype=np.float32)

        cursor = 0
        for sample_idx, _, kind, ch, pitch, vel in events:
            clamped = min(sample_idx, total_samples)
            if clamped > cursor:
                _render_span(cursor, clamped)
                cursor = clamped
            if kind == "on":
                synth.note_on(ch, pitch, vel)
            elif kind == "off":
                synth.note_off(ch, pitch)
            elif kind == "cc":
                synth.process_midi_message(ch, 0xB0, pitch, vel)
            elif kind == "bend":
                val14 = int(np.clip(pitch + 8192, 0, 16383))
                synth.process_midi_message(ch, 0xE0, val14 & 0x7F, (val14 >> 7) & 0x7F)

        if cursor < total_samples:
            _render_span(cursor, total_samples)

        stereo = np.vstack([left, right]) * np.float32(gain)
        return AudioBuffer(stereo)

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        programs: dict[int, int] | None = None,
        banks: dict[int, int] | None = None,
        gain: float = 0.65,
        tail_seconds: float = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
    ) -> AudioBuffer:
        """Render `notes` to a canonical (2, N) float32 @ 48 kHz AudioBuffer."""
        tl = timeline or Timeline()

        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_beat = max(n.start_beat + n.duration_beats for n in notes)
            if cc_events:
                ped_ups = [c.beat for c in cc_events if c.controller == 64 and c.value < 64]
                if ped_ups:
                    end_beat = max(end_beat, max(ped_ups))
            total_sec = tl.beats_to_seconds(end_beat) + float(tail_seconds)
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0:
            return AudioBuffer.silence(0)

        bend_ranges: dict[int, float] = {}
        if pitch_bends:
            for pb in pitch_bends:
                bend_ranges[int(pb.channel)] = float(pb.bend_range)

        events = self._build_events(
            notes,
            tl,
            total_samples,
            cc_events=cc_events,
            pitch_bends=pitch_bends,
        )
        if self.backend == "fluidsynth" and _HAS_FLUIDSYNTH:
            return self._render_fluidsynth(
                events, total_samples, programs, banks, gain, bend_ranges=bend_ranges or None
            )
        return self._render_meltysynth(
            events, total_samples, programs, banks=banks, gain=gain, bend_ranges=bend_ranges or None
        )
