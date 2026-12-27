"""SoundFont2 (.sf2) multi-channel renderer.

Uses vendored pure-Python `py-meltysynth` by default for deterministic,
zero-system-library rendering across all hosts. Optional C-speed `fluidsynth`
acceleration (`--extra fluidsynth` + host `libfluidsynth`) is available via
explicit opt-in (`backend="fluidsynth"` or `backend="auto"`).
"""

from __future__ import annotations

import copy
import ctypes
import logging
import threading
import weakref
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

import numpy as np

from vibewhl.assets import DEFAULT_SOUNDFONT, ensure_soundfont
from vibewhl.core._asset_resolver import AssetReference, resolve_asset_path
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import DSPExecutionError
from vibewhl.core.params import Param
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import hz_to_semitone_offset, resolve_note_hz
from vibewhl.instruments._vendor import meltysynth as ms
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    ParameterSpec,
    apply_note_expression_post,
    build_note_expression_curves,
    has_note_expression,
)

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

try:
    import fluidsynth as _fs  # type: ignore[import-untyped]

    _HAS_FLUIDSYNTH = True
except (ImportError, OSError):
    _fs = None
    _HAS_FLUIDSYNTH = False

_FLUIDSYNTH_BLOCK_SIZE = 64
_LOG = logging.getLogger(__name__)
_CTYPES_ERRORS = (AttributeError, ctypes.ArgumentError, OSError, TypeError, ValueError)
INTERP_7THORDER = 7


def _delete_fluidsynth(synth: Any) -> None:
    """Release a native FluidSynth handle without holding a reference to SoundFont."""
    synth.delete()


@lru_cache(maxsize=4)
def _load_meltysynth_cached(resolved_path: str) -> ms.SoundFont:
    return ms.SoundFont.from_file(resolved_path)


_MELTYSYNTH_CHUNK_SAMPLES = 4096


def _render_meltysynth_core(
    sf: ms.SoundFont,
    events: list[tuple[int, int, str, int, int, int]],
    total_samples: int,
    programs: dict[int, int] | None,
    *,
    banks: dict[int, int] | None = None,
    gain: float = 0.65,
    bend_ranges: dict[int, float] | None = None,
) -> np.ndarray:
    """Render MIDI events via py-meltysynth with silence fast-forwarding and chunk reuse."""
    settings = ms.SynthesizerSettings(SAMPLE_RATE)
    settings.enable_reverb_and_chorus = False
    synth = ms.Synthesizer(sf, settings)

    used_channels: set[int] = set()
    if programs:
        used_channels.update(int(ch) for ch in programs)
    if banks:
        used_channels.update(int(ch) for ch in banks)
    for ch in sorted(used_channels):
        if banks and ch in banks:
            bank_val = int(banks[ch])
            # MeltySynth percussion channel (9) adds 128 internally when bank select is processed
            if ch == 9 and bank_val >= 128:
                bank_val -= 128
            synth.process_midi_message(ch, 0xB0, 0x00, int(np.clip(bank_val, 0, 127)))
            synth.process_midi_message(ch, 0xB0, 32, 0)
        prog = int((programs or {}).get(ch, 0))
        synth.process_midi_message(ch, 0xC0, prog, 0)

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
        if end <= start or getattr(synth, "active_voice_count", 1) == 0:
            return
        pos = start
        while pos < end:
            if getattr(synth, "active_voice_count", 1) == 0:
                break
            chunk = min(_MELTYSYNTH_CHUNK_SAMPLES, end - pos)
            synth.render(left[pos : pos + chunk], right[pos : pos + chunk])
            pos += chunk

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

    stereo = np.vstack([left, right])
    if abs(gain - 1.0) > 1e-7:
        stereo *= np.float32(gain)
    return stereo


def _render_soundfont_process_worker(
    sf2_path_str: str,
    programs: dict[int, int] | None,
    banks: dict[int, int] | None,
    gain: float,
    notes: list[NoteEvent],
    render_kwargs: dict[str, Any],
) -> np.ndarray:
    """Top-level pickleable worker for multi-process MeltySynth rendering."""
    sf_inst = SoundFont(
        sf2_path_str,
        backend="meltysynth",
        programs=programs,
        banks=banks,
        gain=gain,
    )
    return sf_inst.render(notes, **render_kwargs).data


class SoundFont(ExpressiveInstrumentMixin):
    """Deterministic multi-channel SoundFont2 instrument and drum renderer."""

    def __init__(
        self,
        sf2_path: str | Path,
        *,
        backend: Literal["auto", "fluidsynth", "meltysynth"] = "meltysynth",
        programs: dict[int, int] | None = None,
        banks: dict[int, int] | None = None,
        gain: float = 0.65,
    ) -> None:
        self.source_path: str = str(sf2_path)
        from vibewhl.core._hooks import get_asset_resolver_handlers

        resolve_asset, _, _ = get_asset_resolver_handlers()
        resolved_sf2 = resolve_asset(
            sf2_path,
            asset_type="sf2",
            source_surface="SoundFont",
            must_exist=True,
        )
        self.sf2_path = (
            resolved_sf2.resolve()
            if resolved_sf2 is not None
            else Path(sf2_path).expanduser()
        )
        if backend not in ("auto", "fluidsynth", "meltysynth"):
            raise ValueError(f"Unknown SoundFont backend '{backend}'")
        if backend == "auto":
            self.backend = "fluidsynth" if _HAS_FLUIDSYNTH else "meltysynth"
        elif backend == "fluidsynth":
            if not _HAS_FLUIDSYNTH:
                raise DSPExecutionError(
                    "SoundFont backend='fluidsynth' requires the optional 'fluidsynth' extra "
                    "(e.g. 'uv sync --extra fluidsynth') and a host libfluidsynth shared library. "
                    "Use the default backend='meltysynth' for deterministic zero-system-lib rendering."
                )
            self.backend = "fluidsynth"
        else:
            self.backend = backend
        self.programs: dict[int, int] = {
            int(k): int(v) for k, v in (programs or {}).items()
        }
        self.banks: dict[int, int] = {int(k): int(v) for k, v in (banks or {}).items()}
        self.gain: float = float(gain)
        self._sf: ms.SoundFont | None = None
        self._fs_lock = threading.Lock()
        self._fs_synth: Any | None = None
        self._fs_sfid: int | None = None
        self._fs_finalizer: weakref.finalize | None = None
        self._fs_block_offset: int = 0
        self._fs_dirty: bool = False

    def inspect(self) -> dict[str, Any]:
        """Return read-only structural metadata for SoundFont without loading audio."""
        return {
            "sf2_path": str(self.sf2_path),
            "backend": str(self.backend),
            "gain": float(self.gain),
            "programs": {str(k): int(v) for k, v in sorted(self.programs.items())},
            "banks": {str(k): int(v) for k, v in sorted(self.banks.items())},
        }

    def clone(self) -> SoundFont:
        """Return an independent copy of this SoundFont without sharing native handles."""
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> SoundFont:
        cls = type(self)
        cloned = cls.__new__(cls)
        memo[id(self)] = cloned
        cloned.source_path = getattr(self, "source_path", str(self.sf2_path))
        cloned.sf2_path = Path(self.sf2_path)
        cloned.backend = self.backend
        cloned.programs = {int(k): int(v) for k, v in self.programs.items()}
        cloned.banks = {int(k): int(v) for k, v in self.banks.items()}
        cloned.gain = float(self.gain)
        cloned._sf = (
            _load_meltysynth_cached(str(cloned.sf2_path))
            if self._sf is not None
            else None
        )
        cloned._fs_lock = threading.Lock()
        cloned._fs_synth = None
        cloned._fs_sfid = None
        cloned._fs_finalizer = None
        cloned._fs_block_offset = 0
        cloned._fs_dirty = False
        return cloned

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Release any cached native FluidSynth instance held by this SoundFont."""
        with self._fs_lock:
            self._close_fluidsynth_locked()

    def _close_fluidsynth_locked(self) -> None:
        finalizer = self._fs_finalizer
        synth = self._fs_synth
        self._fs_finalizer = None
        self._fs_synth = None
        self._fs_sfid = None
        self._fs_block_offset = 0
        self._fs_dirty = False
        if finalizer is not None:
            finalizer()
        elif synth is not None:
            _delete_fluidsynth(synth)

    def _get_or_create_fluidsynth_locked(self, gain: float) -> tuple[Any, int]:
        if self._fs_synth is not None and self._fs_sfid is not None:
            return self._fs_synth, self._fs_sfid

        synth = _fs.Synth(gain=float(gain), samplerate=float(SAMPLE_RATE))
        try:
            synth.setting("synth.reverb.active", 0)
            synth.setting("synth.chorus.active", 0)
            synth.setting("synth.polyphony", 256)
            sfid = synth.sfload(str(self.sf2_path))
            if sfid < 0:
                raise DSPExecutionError(f"FluidSynth failed to load {self.sf2_path}")
        except Exception:
            synth.delete()
            raise

        self._fs_synth = synth
        self._fs_sfid = sfid
        self._fs_block_offset = 0
        self._fs_dirty = False
        self._fs_finalizer = weakref.finalize(self, _delete_fluidsynth, synth)
        return synth, sfid

    @classmethod
    def default(
        cls,
        name: str = DEFAULT_SOUNDFONT,
        *,
        backend: Literal["auto", "fluidsynth", "meltysynth"] = "meltysynth",
    ) -> SoundFont:
        """Load an auto-cached General MIDI SoundFont by registry name."""
        return cls(ensure_soundfont(name), backend=backend)

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 0.65, min_value=0.0, max_value=None),
            "expression": ParameterSpec(
                "expression", 1.0, min_value=0.0, max_value=1.0
            ),
            "modulation": ParameterSpec(
                "modulation", 0.0, min_value=0.0, max_value=1.0
            ),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                SAMPLE_RATE * 0.45,
                min_value=25.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        specs = self.default_parameter_specs()
        specs["gain"] = ParameterSpec("gain", self.gain, min_value=0.0, max_value=None)
        return specs

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this SoundFont configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        params: dict[str, Any] = {
            "backend": self.backend,
            "gain": self.gain,
        }
        if self.programs:
            params["programs"] = {
                str(k): int(v) for k, v in sorted(self.programs.items())
            }
        if self.banks:
            params["banks"] = {str(k): int(v) for k, v in sorted(self.banks.items())}
        return Preset(
            name=name or self.sf2_path.stem,
            kind="soundfont",
            tags=list(tags or []),
            instrument=str(self.sf2_path),
            params=params,
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
    ) -> SoundFont:
        """Reconstruct a ``SoundFont`` from a ``Preset`` preserving programs, banks, gain, and backend."""
        from vibewhl.assets import SOUNDFONT_REGISTRY
        from vibewhl.instruments._preset_helpers import (
            resolve_file_backed_preset_source,
        )

        validated_path, is_bundled = resolve_file_backed_preset_source(
            preset,
            fallback_keys=("path", "sf2_path", "source"),
            missing_message=(
                f"SoundFont preset '{preset.name}' requires `instrument` (path to .sf2) or params['path']."
            ),
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
        sf2_target: str | Path = (
            ensure_soundfont(validated_path)
            if (is_bundled and validated_path in SOUNDFONT_REGISTRY)
            else validated_path
        )
        raw_programs = preset.params.get("programs") or {}
        raw_banks = preset.params.get("banks") or {}
        programs = (
            {int(k): int(v) for k, v in raw_programs.items()}
            if isinstance(raw_programs, Mapping)
            else {}
        )
        banks = (
            {int(k): int(v) for k, v in raw_banks.items()}
            if isinstance(raw_banks, Mapping)
            else {}
        )
        return cls(
            sf2_target,
            backend=str(preset.params.get("backend", "meltysynth")),  # type: ignore[arg-type]
            programs=programs or None,
            banks=banks or None,
            gain=float(preset.params.get("gain", 0.65)),
        )

    def _build_events(
        self,
        notes: Sequence[NoteEvent],
        tl: Timeline,
        total_samples: int,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        aftertouch_events: Sequence[Any] | None = None,
        polytouch_events: Sequence[Any] | None = None,
    ) -> list[tuple[int, int, str, int, int, int]]:
        events: list[tuple[int, int, str, int, int, int]] = []
        # Priority order at identical sample: 0=noteoff, 1=cc/bend/pressure, 2=noteon
        for note in notes:
            s_on = tl.beats_to_samples(note.start_beat)
            s_off = max(
                s_on + 1, tl.beats_to_samples(note.start_beat + note.duration_beats)
            )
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
        if aftertouch_events:
            for at in aftertouch_events:
                s = tl.beats_to_samples(at.beat)
                if 0 <= s < total_samples:
                    events.append(
                        (s, 1, "aftertouch", int(at.channel), int(at.value), 0)
                    )
        if polytouch_events:
            for pe in polytouch_events:
                s = tl.beats_to_samples(pe.beat)
                if 0 <= s < total_samples:
                    events.append(
                        (
                            s,
                            1,
                            "polytouch",
                            int(pe.channel),
                            int(pe.pitch),
                            int(pe.value),
                        )
                    )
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
        with self._fs_lock:
            try:
                synth, sfid = self._get_or_create_fluidsynth_locked(gain)
                if hasattr(synth, "system_reset"):
                    synth.system_reset()
                if self._fs_dirty:
                    if hasattr(synth, "all_sounds_off"):
                        synth.all_sounds_off(-1)
                    flush = (
                        (_FLUIDSYNTH_BLOCK_SIZE - self._fs_block_offset)
                        % _FLUIDSYNTH_BLOCK_SIZE
                    ) + _FLUIDSYNTH_BLOCK_SIZE
                    synth.get_samples(flush)
                    self._fs_block_offset = 0
                    self._fs_dirty = False

                synth.setting("synth.gain", float(gain))
                synth.setting("synth.reverb.active", 0)
                synth.setting("synth.chorus.active", 0)
                synth.setting("synth.polyphony", 256)

                fl = getattr(_fs, "_fl", None)
                synth_ptr = getattr(synth, "synth", None)
                interp_method = int(getattr(_fs, "INTERP_7THORDER", INTERP_7THORDER))

                # Configure 7th-order windowed-sinc interpolation (INTERP_7THORDER = 7) across all channels
                if hasattr(synth, "set_interp_method"):
                    try:
                        synth.set_interp_method(-1, interp_method)
                    except _CTYPES_ERRORS as exc:
                        _LOG.debug("FluidSynth set_interp_method skipped: %s", exc)
                elif (
                    fl is not None
                    and synth_ptr is not None
                    and hasattr(fl, "fluid_synth_set_interp_method")
                ):
                    try:
                        fl.fluid_synth_set_interp_method.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_int,
                            ctypes.c_int,
                        ]
                        fl.fluid_synth_set_interp_method.restype = ctypes.c_int
                        fl.fluid_synth_set_interp_method(synth_ptr, -1, interp_method)
                    except _CTYPES_ERRORS as exc:
                        _LOG.debug("FluidSynth 7th-order sinc setup skipped: %s", exc)

                # Configure drum channel (ch 9 -> bank 128) and melodic programs
                used_channels = {e[3] for e in events}
                if programs:
                    used_channels.update(programs.keys())
                if banks:
                    used_channels.update(banks.keys())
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
                if (
                    fl is not None
                    and synth_ptr is not None
                    and hasattr(fl, "fluid_synth_write_float")
                ):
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
                        _LOG.debug(
                            "FluidSynth write_float unavailable, falling back to int16: %s",
                            exc,
                        )
                        write_float = None

                self._fs_dirty = True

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
                            self._fs_block_offset = (
                                self._fs_block_offset + chunk
                            ) % _FLUIDSYNTH_BLOCK_SIZE
                            left[start:end] = l_buf
                            right[start:end] = r_buf
                            return
                    # Fallback: get_samples returns int16 stereo interleaved
                    raw = synth.get_samples(chunk)
                    self._fs_block_offset = (
                        self._fs_block_offset + chunk
                    ) % _FLUIDSYNTH_BLOCK_SIZE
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
                    elif kind == "aftertouch":
                        if hasattr(synth, "channel_pressure"):
                            synth.channel_pressure(ch, pitch)
                        elif (
                            fl is not None
                            and synth_ptr is not None
                            and hasattr(fl, "fluid_synth_channel_pressure")
                        ):
                            fl.fluid_synth_channel_pressure(
                                synth_ptr, int(ch), int(pitch)
                            )
                    elif kind == "polytouch":
                        if hasattr(synth, "key_pressure"):
                            synth.key_pressure(ch, pitch, vel)
                        elif (
                            fl is not None
                            and synth_ptr is not None
                            and hasattr(fl, "fluid_synth_key_pressure")
                        ):
                            fl.fluid_synth_key_pressure(
                                synth_ptr, int(ch), int(pitch), int(vel)
                            )

                if cursor < total_samples:
                    _render_span(cursor, total_samples)

                return AudioBuffer(np.vstack([left, right]))
            except Exception:
                self._close_fluidsynth_locked()
                raise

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

        stereo = _render_meltysynth_core(
            self._sf,
            events,
            total_samples,
            programs,
            banks=banks,
            gain=gain,
            bend_ranges=bend_ranges,
        )
        return AudioBuffer(stereo)

    def _render_backend(
        self,
        events: list[tuple[int, int, str, int, int, int]],
        total_samples: int,
        programs: dict[int, int] | None,
        banks: dict[int, int] | None,
        gain: float,
        bend_ranges: dict[int, float] | None = None,
    ) -> AudioBuffer:
        if self.backend == "fluidsynth":
            if not _HAS_FLUIDSYNTH:
                raise DSPExecutionError(
                    "SoundFont backend='fluidsynth' requires the optional 'fluidsynth' extra "
                    "(e.g. 'uv sync --extra fluidsynth') and a host libfluidsynth shared library. "
                    "Use the default backend='meltysynth' for deterministic zero-system-lib rendering."
                )
            return self._render_fluidsynth(
                events, total_samples, programs, banks, gain, bend_ranges=bend_ranges
            )
        return self._render_meltysynth(
            events,
            total_samples,
            programs,
            banks=banks,
            gain=gain,
            bend_ranges=bend_ranges,
        )

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Optional render length in beats"),
        ] = None,
        duration_seconds: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Optional render length in seconds"),
        ] = None,
        programs: dict[int, int] | None = None,
        banks: dict[int, int] | None = None,
        gain: Annotated[
            float | None,
            Param(min=0.0, unit="gain", description="Linear output gain multiplier"),
        ] = None,
        tail_seconds: Annotated[
            float,
            Param(
                min=0.0,
                unit="s",
                description="Extra decay tail appended after the last note",
            ),
        ] = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        aftertouch_events: Sequence[Any] | None = None,
        polytouch_events: Sequence[Any] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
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
                ped_ups = [
                    c.beat for c in cc_events if c.controller == 64 and c.value < 64
                ]
                if ped_ups:
                    end_beat = max(end_beat, max(ped_ups))
            total_sec = tl.beats_to_seconds(end_beat) + float(tail_seconds)
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0:
            return AudioBuffer.silence(0)

        eff_programs = {**self.programs, **(programs or {})} or None
        eff_banks = {**self.banks, **(banks or {})} or None
        eff_gain = self.gain if gain is None else float(gain)

        bend_ranges: dict[int, float] = {}
        if pitch_bends:
            for pb in pitch_bends:
                bend_ranges[int(pb.channel)] = float(pb.bend_range)

        auto = self._evaluate_param_automation(
            param_automation, tl, total_samples, aliases={"cutoff": "cutoff_hz"}
        )

        # Convert modulation automation into CC1 events if present
        eff_cc: list[CCEvent] = list(cc_events or [])
        if "modulation" in auto:
            mod_arr = auto["modulation"]
            step = max(1, total_samples // 64)
            channels = sorted({int(n.channel) for n in notes}) if notes else [0]
            for idx in range(0, total_samples, step):
                beat = tl.samples_to_beats(idx)
                val = int(np.clip(round(float(mod_arr[idx]) * 127.0), 0, 127))
                for ch in channels:
                    eff_cc.append(
                        CCEvent(controller=1, value=val, beat=beat, channel=ch)
                    )

        # Handle per-note expressions (NoteExpression, slide, porta, mod_x, mod_y)
        # via isolated per-note render passes and post-voice DSP, leaving neutral notes untouched.
        if (aftertouch_events or polytouch_events) and self.backend != "fluidsynth":
            from vibewhl.core.playlist import project_aftertouch_to_notes

            notes = project_aftertouch_to_notes(
                notes,
                aftertouch_events=aftertouch_events,
                polytouch_events=polytouch_events,
            )
        has_expr = any(has_note_expression(n) for n in notes)
        if has_expr and notes:
            acc = np.zeros((2, total_samples), dtype=np.float32)
            sorted_notes = sorted(notes, key=lambda n: (n.start_beat, n.pitch))
            plain_notes: list[NoteEvent] = []
            expr_entries: list[tuple[NoteEvent, float | None]] = []
            prev_pitch_by_ch: dict[int, float] = {}
            for n in sorted_notes:
                ch = int(n.channel)
                if has_note_expression(n):
                    expr_entries.append((n, prev_pitch_by_ch.get(ch)))
                else:
                    plain_notes.append(n)
                prev_pitch_by_ch[ch] = float(n.pitch)

            if plain_notes:
                plain_events = self._build_events(
                    plain_notes,
                    tl,
                    total_samples,
                    cc_events=eff_cc or None,
                    pitch_bends=pitch_bends,
                    aftertouch_events=aftertouch_events,
                    polytouch_events=polytouch_events,
                )
                acc += self._render_backend(
                    plain_events,
                    total_samples,
                    eff_programs,
                    eff_banks,
                    eff_gain,
                    bend_ranges=bend_ranges or None,
                ).data

            for enote, prev_p in expr_entries:
                start_idx = tl.beats_to_samples(enote.start_beat)
                if start_idx >= total_samples:
                    continue
                single_events = self._build_events(
                    [enote],
                    tl,
                    total_samples,
                    cc_events=eff_cc or None,
                    pitch_bends=pitch_bends,
                    aftertouch_events=aftertouch_events,
                    polytouch_events=polytouch_events,
                )
                rendered = self._render_backend(
                    single_events,
                    total_samples,
                    eff_programs,
                    eff_banks,
                    eff_gain,
                    bend_ranges=bend_ranges or None,
                ).data
                seg = rendered[:, start_idx:total_samples]
                seg_len = seg.shape[1]
                (
                    expr_pb,
                    expr_timbre,
                    expr_pres,
                    mod_x_off,
                    mod_y_off,
                ) = build_note_expression_curves(
                    enote,
                    prev_pitch=prev_p,
                    start_idx=start_idx,
                    voice_len=seg_len,
                    tl=tl,
                )
                seg = apply_note_expression_post(
                    seg,
                    pitch_semis=expr_pb,
                    timbre_curve=expr_timbre,
                    pressure_curve=expr_pres,
                    mod_x_offset=mod_x_off,
                    mod_y_offset=mod_y_off,
                    resample_pitch=True,
                )
                acc[:, start_idx : start_idx + seg.shape[1]] += seg
            stereo = acc
        elif (
            tuning is not None or any(abs(n.fine_pitch_cents) > 1e-4 for n in notes)
        ) and notes:
            groups: dict[float, list[NoteEvent]] = {}
            for note in notes:
                target_hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
                total_offset = hz_to_semitone_offset(target_hz, note.pitch)
                semi_shift = round(total_offset)
                frac_semis = round(total_offset - semi_shift, 4)
                shifted_pitch = int(np.clip(note.pitch + semi_shift, 0, 127))
                adj_note = (
                    note.model_copy(
                        update={"pitch": shifted_pitch, "fine_pitch_cents": 0.0}
                    )
                    if shifted_pitch != note.pitch
                    else note
                )
                groups.setdefault(frac_semis, []).append(adj_note)

            acc = np.zeros((2, total_samples), dtype=np.float32)
            base_pbs = list(pitch_bends or [])
            for frac_semis, grp_notes in groups.items():
                if abs(frac_semis) > 1e-4:
                    grp_channels = sorted({int(n.channel) for n in grp_notes})
                    if base_pbs:
                        grp_pbs = [
                            pb.model_copy(
                                update={"semitones": float(pb.semitones) + frac_semis}
                            )
                            for pb in base_pbs
                        ]
                        covered_ch = {int(pb.channel) for pb in base_pbs}
                        for ch in grp_channels:
                            if ch not in covered_ch:
                                grp_pbs.append(
                                    PitchBendEvent(
                                        semitones=frac_semis, beat=0.0, channel=ch
                                    )
                                )
                    else:
                        grp_pbs = [
                            PitchBendEvent(semitones=frac_semis, beat=0.0, channel=ch)
                            for ch in grp_channels
                        ]
                else:
                    grp_pbs = base_pbs
                events = self._build_events(
                    grp_notes,
                    tl,
                    total_samples,
                    cc_events=eff_cc or None,
                    pitch_bends=grp_pbs or None,
                )
                acc += self._render_backend(
                    events,
                    total_samples,
                    eff_programs,
                    eff_banks,
                    eff_gain,
                    bend_ranges=bend_ranges or None,
                ).data
            stereo = acc
        else:
            events = self._build_events(
                notes,
                tl,
                total_samples,
                cc_events=eff_cc or None,
                pitch_bends=pitch_bends,
                aftertouch_events=aftertouch_events,
                polytouch_events=polytouch_events,
            )
            stereo = self._render_backend(
                events,
                total_samples,
                eff_programs,
                eff_banks,
                eff_gain,
                bend_ranges=bend_ranges or None,
            ).data

        if "gain" in auto and eff_gain > 1e-9:
            stereo = (
                stereo * (auto["gain"] / np.float32(eff_gain))[np.newaxis, :]
            ).astype(np.float32)
        if "expression" in auto:
            stereo = (stereo * auto["expression"][np.newaxis, :]).astype(np.float32)
        if "cutoff_hz" in auto:
            stereo = self._apply_block_lowpass(stereo, auto["cutoff_hz"])

        return AudioBuffer(stereo)

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield the SoundFont (.sf2) file reference."""
        orig = getattr(self, "source_path", None) or str(getattr(self, "sf2_path", ""))
        sf2_path = getattr(self, "sf2_path", None)
        resolved_sf2 = (
            Path(sf2_path).resolve()
            if sf2_path is not None and Path(sf2_path).is_file()
            else resolve_asset_path(
                orig, asset_type="sf2", source_surface="SoundFont", must_exist=False
            )
        )
        yield AssetReference(
            original_path=str(orig),
            asset_type="sf2",
            source_surface="SoundFont",
            resolved_path=resolved_sf2,
        )
