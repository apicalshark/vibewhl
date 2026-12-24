"""Pure-Python preset, patch, wavetable, and MIDI loaders for Aquanode Soundscapes.

Supports four public-domain / open preset formats without any binary plugin dependencies:
- **DX7 ``.syx``**: 32-voice bulk dump (4,104 bytes) and single-voice dump (163 bytes)
- **Vital ``.vital``**: JSON presets with base64-encoded PCM wavetable frames
- **LinPlug Alpha 3 ``.fxp``**: Standard VST2 ``CcnK`` (``FxCk`` & ``FPCh``) preset files
- **MIDI ``.mid`` / ``.MID``**: Standard MIDI patterns loaded into ``NoteEvent`` & ``Timeline``
"""

from __future__ import annotations

import base64
import io
import json
import math
import struct
import wave
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core.errors import (
    AssetNotFoundError,
    CorruptAudioError,
    ParameterValidationError,
)
from vibewhl.core.midi_io import import_midi
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments._wavetable_bank import WavetableBank
from vibewhl.instruments.wavetable import build_bandlimited_mipmaps

# ------------------------------------------------------------------ DX7 .syx parser


@dataclass(frozen=True)
class DX7Operator:
    """Single Yamaha DX7 FM operator configuration."""

    eg_rates: tuple[int, int, int, int] = (99, 75, 50, 50)
    eg_levels: tuple[int, int, int, int] = (99, 85, 70, 0)
    kbd_lev_scl_brk_pt: int = 39
    kbd_lev_scl_l_depth: int = 0
    kbd_lev_scl_r_depth: int = 0
    kbd_lev_scl_l_curve: int = 0
    kbd_lev_scl_r_curve: int = 0
    kbd_rate_scaling: int = 0
    amp_mod_sens: int = 0
    key_vel_sens: int = 2
    output_level: int = 99
    osc_mode: int = 0  # 0 = ratio, 1 = fixed frequency
    freq_coarse: int = 1
    freq_fine: int = 0
    detune: int = 0  # -7 .. +7 (DX7 stored as 0..14 with center 7)

    @property
    def frequency_ratio(self) -> float:
        """Return effective frequency ratio (for ratio mode) or Hz base (for fixed mode)."""
        coarse = 0.5 if self.freq_coarse == 0 else float(self.freq_coarse)
        fine_mult = 1.0 + (float(self.freq_fine) / 100.0)
        if self.osc_mode == 1:
            # Fixed frequency mode: 10 ** (coarse % 4) * (1 + fine/100) Hz
            decade = 10.0 ** float(self.freq_coarse % 4)
            return decade * fine_mult
        return coarse * fine_mult


@dataclass(frozen=True)
class DX7Patch:
    """Structured Yamaha DX7 6-operator patch (operators ordered OP1..OP6)."""

    name: str
    algorithm: int  # 1..32
    feedback: int = 0  # 0..7
    osc_sync: bool = True
    lfo_speed: int = 35
    lfo_delay: int = 0
    lfo_pmd: int = 0
    lfo_amd: int = 0
    lfo_sync: bool = False
    lfo_wave: int = 0
    pitch_mod_sens: int = 3
    transpose: int = 24  # 24 = C3 (0 semitone shift)
    pitch_eg_rates: tuple[int, int, int, int] = (99, 99, 99, 99)
    pitch_eg_levels: tuple[int, int, int, int] = (50, 50, 50, 50)
    operators: tuple[DX7Operator, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not (1 <= int(self.algorithm) <= 32):
            raise ParameterValidationError(
                f"DX7 algorithm must be in 1..32, got {self.algorithm!r}"
            )
        if len(self.operators) != 6:
            raise ParameterValidationError(
                f"DX7Patch requires exactly 6 operators, got {len(self.operators)}"
            )


def _decode_dx7_name(raw: bytes) -> str:
    chars = [chr(b) if 32 <= b < 127 else " " for b in raw[:10]]
    return "".join(chars).strip() or "INIT VOICE"


def _unpack_dx7_packed_voice(voice_bytes: bytes) -> DX7Patch:
    """Decode one 128-byte packed voice from a 32-voice DX7 bulk dump."""
    if len(voice_bytes) != 128:
        raise CorruptAudioError(
            f"Expected 128 bytes for packed DX7 voice, got {len(voice_bytes)}"
        )
    # Packed voices store OP6 first (offset 0) down to OP1 (offset 85).
    ops_op6_to_op1: list[DX7Operator] = []
    for idx in range(6):
        off = idx * 17
        b = voice_bytes[off : off + 17]
        eg_rates = (
            min(99, b[0] & 0x7F),
            min(99, b[1] & 0x7F),
            min(99, b[2] & 0x7F),
            min(99, b[3] & 0x7F),
        )
        eg_levels = (
            min(99, b[4] & 0x7F),
            min(99, b[5] & 0x7F),
            min(99, b[6] & 0x7F),
            min(99, b[7] & 0x7F),
        )
        brk_pt = min(99, b[8] & 0x7F)
        l_depth = min(99, b[9] & 0x7F)
        r_depth = min(99, b[10] & 0x7F)
        l_curve = b[11] & 0x03
        r_curve = (b[11] >> 2) & 0x03
        rate_scl = b[12] & 0x07
        detune_raw = (b[12] >> 3) & 0x0F
        detune = max(-7, min(7, detune_raw - 7))
        amp_mod_sens = b[13] & 0x03
        key_vel_sens = (b[13] >> 2) & 0x07
        out_level = min(99, b[14] & 0x7F)
        osc_mode = b[15] & 0x01
        freq_coarse = (b[15] >> 1) & 0x1F
        freq_fine = min(99, b[16] & 0x7F)
        ops_op6_to_op1.append(
            DX7Operator(
                eg_rates=eg_rates,
                eg_levels=eg_levels,
                kbd_lev_scl_brk_pt=brk_pt,
                kbd_lev_scl_l_depth=l_depth,
                kbd_lev_scl_r_depth=r_depth,
                kbd_lev_scl_l_curve=l_curve,
                kbd_lev_scl_r_curve=r_curve,
                kbd_rate_scaling=rate_scl,
                amp_mod_sens=amp_mod_sens,
                key_vel_sens=key_vel_sens,
                output_level=out_level,
                osc_mode=osc_mode,
                freq_coarse=freq_coarse,
                freq_fine=freq_fine,
                detune=detune,
            )
        )
    # Reverse so operators[0] == OP1 .. operators[5] == OP6
    operators = tuple(reversed(ops_op6_to_op1))

    g = voice_bytes[102:128]
    pitch_eg_rates = (
        min(99, g[0] & 0x7F),
        min(99, g[1] & 0x7F),
        min(99, g[2] & 0x7F),
        min(99, g[3] & 0x7F),
    )
    pitch_eg_levels = (
        min(99, g[4] & 0x7F),
        min(99, g[5] & 0x7F),
        min(99, g[6] & 0x7F),
        min(99, g[7] & 0x7F),
    )
    algorithm = (g[8] & 0x1F) + 1
    feedback = g[9] & 0x07
    osc_sync = bool((g[9] >> 3) & 0x01)
    lfo_speed = min(99, g[10] & 0x7F)
    lfo_delay = min(99, g[11] & 0x7F)
    lfo_pmd = min(99, g[12] & 0x7F)
    lfo_amd = min(99, g[13] & 0x7F)
    lfo_sync = bool(g[14] & 0x01)
    lfo_wave = min(5, (g[14] >> 1) & 0x07)
    pitch_mod_sens = (g[14] >> 4) & 0x07
    transpose = min(48, g[15] & 0x7F)
    name = _decode_dx7_name(g[16:26])

    return DX7Patch(
        name=name,
        algorithm=algorithm,
        feedback=feedback,
        osc_sync=osc_sync,
        lfo_speed=lfo_speed,
        lfo_delay=lfo_delay,
        lfo_pmd=lfo_pmd,
        lfo_amd=lfo_amd,
        lfo_sync=lfo_sync,
        lfo_wave=lfo_wave,
        pitch_mod_sens=pitch_mod_sens,
        transpose=transpose,
        pitch_eg_rates=pitch_eg_rates,
        pitch_eg_levels=pitch_eg_levels,
        operators=operators,
    )


def _unpack_dx7_single_voice(voice_bytes: bytes) -> DX7Patch:
    """Decode one 155-byte unpacked voice from a single-voice DX7 SysEx dump."""
    if len(voice_bytes) != 155:
        raise CorruptAudioError(
            f"Expected 155 bytes for unpacked DX7 voice, got {len(voice_bytes)}"
        )
    ops_op6_to_op1: list[DX7Operator] = []
    for idx in range(6):
        off = idx * 21
        b = voice_bytes[off : off + 21]
        eg_rates = (
            min(99, b[0] & 0x7F),
            min(99, b[1] & 0x7F),
            min(99, b[2] & 0x7F),
            min(99, b[3] & 0x7F),
        )
        eg_levels = (
            min(99, b[4] & 0x7F),
            min(99, b[5] & 0x7F),
            min(99, b[6] & 0x7F),
            min(99, b[7] & 0x7F),
        )
        ops_op6_to_op1.append(
            DX7Operator(
                eg_rates=eg_rates,
                eg_levels=eg_levels,
                kbd_lev_scl_brk_pt=min(99, b[8] & 0x7F),
                kbd_lev_scl_l_depth=min(99, b[9] & 0x7F),
                kbd_lev_scl_r_depth=min(99, b[10] & 0x7F),
                kbd_lev_scl_l_curve=b[11] & 0x03,
                kbd_lev_scl_r_curve=b[12] & 0x03,
                kbd_rate_scaling=b[13] & 0x07,
                amp_mod_sens=b[14] & 0x03,
                key_vel_sens=b[15] & 0x07,
                output_level=min(99, b[16] & 0x7F),
                osc_mode=b[17] & 0x01,
                freq_coarse=b[18] & 0x1F,
                freq_fine=min(99, b[19] & 0x7F),
                detune=max(-7, min(7, (b[20] & 0x0F) - 7)),
            )
        )
    operators = tuple(reversed(ops_op6_to_op1))

    g = voice_bytes[126:155]
    pitch_eg_rates = (
        min(99, g[0] & 0x7F),
        min(99, g[1] & 0x7F),
        min(99, g[2] & 0x7F),
        min(99, g[3] & 0x7F),
    )
    pitch_eg_levels = (
        min(99, g[4] & 0x7F),
        min(99, g[5] & 0x7F),
        min(99, g[6] & 0x7F),
        min(99, g[7] & 0x7F),
    )
    algorithm = (g[8] & 0x1F) + 1
    feedback = g[9] & 0x07
    osc_sync = bool(g[10] & 0x01)
    lfo_speed = min(99, g[11] & 0x7F)
    lfo_delay = min(99, g[12] & 0x7F)
    lfo_pmd = min(99, g[13] & 0x7F)
    lfo_amd = min(99, g[14] & 0x7F)
    lfo_sync = bool(g[15] & 0x01)
    lfo_wave = min(5, g[16] & 0x07)
    pitch_mod_sens = g[17] & 0x07
    transpose = min(48, g[18] & 0x7F)
    name = _decode_dx7_name(g[19:29])

    return DX7Patch(
        name=name,
        algorithm=algorithm,
        feedback=feedback,
        osc_sync=osc_sync,
        lfo_speed=lfo_speed,
        lfo_delay=lfo_delay,
        lfo_pmd=lfo_pmd,
        lfo_amd=lfo_amd,
        lfo_sync=lfo_sync,
        lfo_wave=lfo_wave,
        pitch_mod_sens=pitch_mod_sens,
        transpose=transpose,
        pitch_eg_rates=pitch_eg_rates,
        pitch_eg_levels=pitch_eg_levels,
        operators=operators,
    )


def _dx7_checksum(payload: bytes) -> int:
    return (-sum(payload)) & 0x7F


def parse_dx7_sysex(
    data: bytes,
    *,
    verify_checksum: bool = False,
) -> list[DX7Patch]:
    """Parse Yamaha DX7 32-voice bulk dump (4,104B) or 1-voice dump (163B) SysEx bytes.

    Also accepts headerless 4,096-byte (32 packed voices), 155-byte (1 unpacked voice),
    or 128-byte (1 packed voice) payloads.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ParameterValidationError(
            f"parse_dx7_sysex expects bytes, got {type(data).__name__}"
        )
    raw = bytes(data)
    if not raw:
        raise CorruptAudioError("DX7 SysEx payload is empty.")

    # Standard SysEx framing: F0 43 <sub/ch> <format> <len_hi> <len_lo> <payload> <chk> F7
    if raw[0] == 0xF0 and raw[-1] == 0xF7:
        if len(raw) >= 4104 and raw[1] == 0x43 and raw[3] == 0x09:
            payload = raw[6 : 6 + 4096]
            if verify_checksum:
                expected = _dx7_checksum(payload)
                actual = raw[6 + 4096] & 0x7F
                if actual != expected:
                    raise CorruptAudioError(
                        f"DX7 32-voice SysEx checksum mismatch: expected 0x{expected:02X}, got 0x{actual:02X}"
                    )
            return [
                _unpack_dx7_packed_voice(payload[i * 128 : (i + 1) * 128])
                for i in range(32)
            ]
        if len(raw) >= 163 and raw[1] == 0x43 and raw[3] == 0x00:
            payload = raw[6 : 6 + 155]
            if verify_checksum:
                expected = _dx7_checksum(payload)
                actual = raw[6 + 155] & 0x7F
                if actual != expected:
                    raise CorruptAudioError(
                        f"DX7 1-voice SysEx checksum mismatch: expected 0x{expected:02X}, got 0x{actual:02X}"
                    )
            return [_unpack_dx7_single_voice(payload)]
        raise CorruptAudioError(
            f"Unsupported DX7 SysEx message (len={len(raw)}, header={raw[:6].hex()})."
        )

    if len(raw) == 4096:
        return [
            _unpack_dx7_packed_voice(raw[i * 128 : (i + 1) * 128]) for i in range(32)
        ]
    if len(raw) == 155:
        return [_unpack_dx7_single_voice(raw)]
    if len(raw) == 128:
        return [_unpack_dx7_packed_voice(raw)]

    raise CorruptAudioError(
        f"Unrecognized DX7 SysEx format (len={len(raw)} bytes; expected 4104 or 163)."
    )


def load_dx7_bank(
    path: str | Path,
    *,
    verify_checksum: bool = False,
) -> list[DX7Patch]:
    """Load a DX7 ``.syx`` file from disk into a list of :class:`DX7Patch` objects."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"DX7 .syx file not found: {p}", path=str(p))
    return parse_dx7_sysex(p.read_bytes(), verify_checksum=verify_checksum)


# ------------------------------------------------------------------ Vital .vital parser


@dataclass(frozen=True)
class VitalWavetable:
    """Decoded wavetable extracted from a ``.vital`` JSON preset."""

    name: str
    frames: np.ndarray  # shape (n_frames, frame_size), dtype float32
    sample_rate: int = 44100


@dataclass(frozen=True)
class VitalPreset:
    """Parsed Vital ``.vital`` synthesizer preset."""

    name: str
    author: str = ""
    comments: str = ""
    preset_style: str = ""
    settings: dict[str, Any] = field(default_factory=dict)
    wavetables: tuple[VitalWavetable, ...] = field(default_factory=tuple)
    modulations: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def _decode_vital_wave_data(b64_data: str, *, frame_size: int = 2048) -> np.ndarray:
    """Decode base64-encoded PCM float32/int16 or WAV bytes into a 1D float32 array."""
    try:
        raw = base64.b64decode(b64_data)
    except (ValueError, TypeError) as exc:
        raise CorruptAudioError(
            f"Invalid base64 wavetable payload in .vital preset: {exc}"
        ) from exc
    if not raw:
        return np.zeros(frame_size, dtype=np.float32)

    # Check if embedded WAV container (RIFF....WAVE)
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                pcm = wf.readframes(wf.getnframes())
            if sampwidth == 2:
                arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            elif sampwidth == 4:
                arr = np.frombuffer(pcm, dtype="<i4").astype(np.float32) / 2147483648.0
            else:
                arr = (
                    np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0
                ) / 128.0
            if n_channels > 1 and arr.size >= n_channels:
                arr = arr.reshape(-1, n_channels).mean(axis=1).astype(np.float32)
            return arr
        except (wave.Error, ValueError):
            pass

    if len(raw) % 4 == 0:
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        if np.all(np.isfinite(arr)) and float(np.max(np.abs(arr))) <= 1e4:
            return arr
    if len(raw) % 2 == 0:
        return (np.frombuffer(raw, dtype="<i2").astype(np.float32)) / 32768.0
    return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0


def _extract_vital_wavetables_from_raw(
    raw_tables: Any, *, frame_size: int = 2048
) -> tuple[VitalWavetable, ...]:
    if not isinstance(raw_tables, list):
        return ()
    out: list[VitalWavetable] = []
    for idx, entry in enumerate(raw_tables):
        if not isinstance(entry, Mapping):
            continue
        wt_name = str(entry.get("name") or f"vital_wt_{idx + 1}")
        frames_list: list[np.ndarray] = []

        # Standard Vital structure: groups -> components -> keyframes -> wave_data
        groups = entry.get("groups")
        if isinstance(groups, list):
            for group in groups:
                if not isinstance(group, Mapping):
                    continue
                components = group.get("components")
                if not isinstance(components, list):
                    continue
                for comp in components:
                    if not isinstance(comp, Mapping):
                        continue
                    keyframes = comp.get("keyframes")
                    if isinstance(keyframes, list):
                        for kf in keyframes:
                            if isinstance(kf, Mapping) and isinstance(
                                kf.get("wave_data"), str
                            ):
                                wave_arr = _decode_vital_wave_data(
                                    kf["wave_data"], frame_size=frame_size
                                )
                                if wave_arr.size >= 2:
                                    frames_list.append(wave_arr)
                    if isinstance(comp.get("audio_file"), str) and comp["audio_file"]:
                        audio_arr = _decode_vital_wave_data(
                            comp["audio_file"], frame_size=frame_size
                        )
                        if audio_arr.size >= frame_size:
                            n_f = audio_arr.size // frame_size
                            for fi in range(n_f):
                                frames_list.append(
                                    audio_arr[fi * frame_size : (fi + 1) * frame_size]
                                )
                        elif audio_arr.size >= 2:
                            frames_list.append(audio_arr)

        # Direct shorthand `wave_data` or `frames` list
        if not frames_list and isinstance(entry.get("wave_data"), str):
            wave_arr = _decode_vital_wave_data(
                entry["wave_data"], frame_size=frame_size
            )
            if wave_arr.size >= 2:
                frames_list.append(wave_arr)

        if frames_list:
            normalized: list[np.ndarray] = []
            x_new = np.linspace(0.0, 1.0, frame_size, endpoint=False)
            for f_arr in frames_list:
                if f_arr.size == frame_size:
                    frame = f_arr.astype(np.float32, copy=True)
                else:
                    x_old = np.linspace(0.0, 1.0, f_arr.size, endpoint=False)
                    frame = np.interp(x_new, x_old, f_arr, period=1.0).astype(
                        np.float32
                    )
                frame = np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0)
                peak = float(np.max(np.abs(frame)))
                if peak > 1e-8:
                    frame = frame / np.float32(peak)
                normalized.append(frame)
            stacked = np.stack(normalized, axis=0).astype(np.float32)
            out.append(VitalWavetable(name=wt_name, frames=stacked))
    return tuple(out)


def parse_vital_preset(
    data: str | bytes | Mapping[str, Any],
    *,
    name: str | None = None,
    frame_size: int = 2048,
) -> VitalPreset:
    """Parse a Vital ``.vital`` JSON string, bytes, or dict into a :class:`VitalPreset`."""
    if isinstance(data, Mapping):
        raw_obj: dict[str, Any] = dict(data)
    elif isinstance(data, (bytes, bytearray)):
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CorruptAudioError(f"Failed to parse .vital JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise CorruptAudioError(".vital preset root must be a JSON object.")
        raw_obj = parsed
    elif isinstance(data, str):
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as exc:
            raise CorruptAudioError(f"Failed to parse .vital JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise CorruptAudioError(".vital preset root must be a JSON object.")
        raw_obj = parsed
    else:
        raise ParameterValidationError(
            f"parse_vital_preset expects str, bytes, or Mapping, got {type(data).__name__}"
        )

    settings_raw = raw_obj.get("settings")
    settings = dict(settings_raw) if isinstance(settings_raw, Mapping) else {}
    raw_wts = raw_obj.get("wavetables")
    if raw_wts is None:
        raw_wts = settings.get("wavetables")
    wavetables = _extract_vital_wavetables_from_raw(raw_wts, frame_size=frame_size)

    raw_mods = raw_obj.get("modulations")
    if raw_mods is None:
        raw_mods = settings.get("modulations")
    modulations: tuple[dict[str, Any], ...] = (
        tuple(dict(m) for m in raw_mods if isinstance(m, Mapping))
        if isinstance(raw_mods, list)
        else ()
    )

    preset_name = str(
        name or raw_obj.get("preset_name") or raw_obj.get("name") or "Vital Preset"
    ).strip()
    return VitalPreset(
        name=preset_name,
        author=str(raw_obj.get("author") or "").strip(),
        comments=str(raw_obj.get("comments") or "").strip(),
        preset_style=str(raw_obj.get("preset_style") or "").strip(),
        settings=settings,
        wavetables=wavetables,
        modulations=modulations,
    )


def load_vital_preset(
    path: str | Path,
    *,
    frame_size: int = 2048,
) -> VitalPreset:
    """Load a Vital ``.vital`` preset file from disk."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"Vital .vital file not found: {p}", path=str(p))
    return parse_vital_preset(p.read_bytes(), name=p.stem, frame_size=frame_size)


def extract_vital_wavetables(
    preset: VitalPreset,
    *,
    frame_size: int = 2048,
) -> list[WavetableBank]:
    """Convert embedded wavetables in a :class:`VitalPreset` into ``WavetableBank`` instances."""
    banks: list[WavetableBank] = []
    for wt in preset.wavetables:
        if wt.frames.ndim != 2 or wt.frames.shape[0] < 1:
            continue
        mipmaps = []
        for idx in range(wt.frames.shape[0]):
            frame = wt.frames[idx]
            if frame.size != frame_size:
                x_old = np.linspace(0.0, 1.0, frame.size, endpoint=False)
                x_new = np.linspace(0.0, 1.0, frame_size, endpoint=False)
                frame = np.interp(x_new, x_old, frame, period=1.0).astype(np.float32)
            mipmaps.append(build_bandlimited_mipmaps(frame))
        banks.append(WavetableBank(mipmaps, name=wt.name))
    return banks


def vital_preset_to_synth_config(preset: VitalPreset) -> dict[str, Any]:
    """Build a playable ``vibewhl`` synth/wavetable configuration dictionary from a :class:`VitalPreset`."""
    s = preset.settings

    def _f(key: str, default: float) -> float:
        val = s.get(key, default)
        try:
            fval = float(val)
            return fval if math.isfinite(fval) else default
        except (TypeError, ValueError):
            return default

    # Vital env times are stored as 4th-root seconds (value**4) in many presets; clamp safely.
    raw_attack = _f("env_1_attack", 0.015)
    raw_decay = _f("env_1_decay", 0.35)
    raw_sustain = _f("env_1_sustain", 0.72)
    raw_release = _f("env_1_release", 0.35)
    # Vital cutoff is MIDI semitones (e.g. 60..128) or Hz if > 200
    raw_cutoff = _f("filter_1_cutoff", 96.0)
    cutoff_hz = (
        raw_cutoff
        if raw_cutoff > 200.0
        else float(440.0 * (2.0 ** ((raw_cutoff - 69.0) / 12.0)))
    )
    cutoff_hz = float(np.clip(cutoff_hz, 80.0, 18000.0))
    resonance = float(np.clip(_f("filter_1_resonance", 0.25), 0.0, 0.92))
    chorus_mix = float(
        np.clip(
            _f("chorus_dry_wet", 0.25) if _f("chorus_on", 0.0) >= 0.5 else 0.15,
            0.0,
            1.0,
        )
    )
    banks = extract_vital_wavetables(preset)
    return {
        "name": preset.name,
        "attack_s": float(np.clip(raw_attack, 0.002, 4.0)),
        "decay_s": float(np.clip(raw_decay, 0.01, 6.0)),
        "sustain": float(np.clip(raw_sustain, 0.0, 1.0)),
        "release_s": float(np.clip(raw_release, 0.01, 6.0)),
        "cutoff_hz": cutoff_hz,
        "resonance": resonance,
        "chorus_mix": chorus_mix,
        "wavetable_banks": banks,
    }


# ------------------------------------------------------------------ LinPlug Alpha 3 .fxp parser


@dataclass(frozen=True)
class AlphaPreset:
    """Parsed VST2 ``.fxp`` preset (e.g. LinPlug Alpha 3) with ``AlphaBetaSynth`` parameter mapping."""

    name: str
    fx_id: str
    fx_version: int
    format_magic: str  # "FxCk" or "FPCh"
    params: tuple[float, ...] = ()
    chunk: bytes = b""
    mapped_params: dict[str, float] = field(default_factory=dict)


def _map_alpha_params(params: tuple[float, ...], chunk: bytes) -> dict[str, float]:
    """Map normalized VST2 ``.fxp`` float parameters (or chunk bytes) to ``AlphaBetaSynth`` params."""
    vals: list[float] = [
        float(np.clip(v, 0.0, 1.0)) for v in params if math.isfinite(v)
    ]
    if not vals and chunk:
        # Extract deterministic normalized floats from opaque FPCh chunk bytes
        sample_step = max(1, len(chunk) // 16)
        vals = [
            chunk[i] / 255.0
            for i in range(0, min(len(chunk), sample_step * 16), sample_step)
        ]

    def _p(idx: int, default: float) -> float:
        return vals[idx] if idx < len(vals) else default

    cutoff_norm = _p(0, 0.62)
    cutoff_hz = float(120.0 * ((14000.0 / 120.0) ** cutoff_norm))
    resonance = float(0.1 + 0.78 * _p(1, 0.3))
    detune_cents = float(_p(2, 0.25) * 35.0)
    osc_mix = float(_p(3, 0.5))
    attack_s = float(0.002 + (_p(4, 0.08) ** 2) * 1.5)
    decay_s = float(0.02 + (_p(5, 0.35) ** 2) * 2.5)
    sustain = float(_p(6, 0.7))
    release_s = float(0.02 + (_p(7, 0.3) ** 2) * 2.5)
    chorus_mix = float(_p(8, 0.3))
    return {
        "cutoff_hz": cutoff_hz,
        "resonance": resonance,
        "detune_cents": detune_cents,
        "osc_mix": osc_mix,
        "attack_s": attack_s,
        "decay_s": decay_s,
        "sustain": sustain,
        "release_s": release_s,
        "chorus_mix": chorus_mix,
    }


def parse_fxp_preset(data: bytes) -> AlphaPreset:
    """Parse a standard VST2 ``.fxp`` binary buffer (``CcnK`` + ``FxCk``/``FPCh``)."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ParameterValidationError(
            f"parse_fxp_preset expects bytes, got {type(data).__name__}"
        )
    raw = bytes(data)
    if len(raw) < 56:
        raise CorruptAudioError(
            f"VST2 .fxp buffer too short ({len(raw)} bytes; minimum header is 56 bytes)."
        )
    chunk_magic, _byte_size, fx_magic, _version, fx_id_raw, fx_version, num_params = (
        struct.unpack(">4sI4sI4sII", raw[:28])
    )
    if chunk_magic != b"CcnK":
        raise CorruptAudioError(
            f"Invalid .fxp chunkMagic {chunk_magic!r}; expected b'CcnK'."
        )
    fmt = fx_magic.decode("ascii", errors="replace")
    if fmt not in ("FxCk", "FPCh"):
        raise CorruptAudioError(
            f"Unsupported .fxp fxMagic {fmt!r}; expected 'FxCk' or 'FPCh'."
        )
    fx_id = fx_id_raw.decode("ascii", errors="replace")
    prg_name_raw = raw[28:56].split(b"\x00", 1)[0]
    prg_name = (
        prg_name_raw.decode("latin-1", errors="replace").strip() or "Alpha Preset"
    )

    params: tuple[float, ...] = ()
    chunk = b""
    body = raw[56:]
    if fmt == "FxCk":
        count = min(int(num_params), len(body) // 4)
        if count > 0:
            params = tuple(
                float(v) for v in struct.unpack(f">{count}f", body[: count * 4])
            )
    else:
        if len(body) >= 4:
            (chunk_size,) = struct.unpack(">I", body[:4])
            chunk = body[4 : 4 + chunk_size]
        else:
            chunk = body

    mapped = _map_alpha_params(params, chunk)
    return AlphaPreset(
        name=prg_name,
        fx_id=fx_id,
        fx_version=int(fx_version),
        format_magic=fmt,
        params=params,
        chunk=chunk,
        mapped_params=mapped,
    )


def load_alpha_fxp(path: str | Path) -> AlphaPreset:
    """Load a LinPlug Alpha 3 (or standard VST2) ``.fxp`` file from disk."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"FXP preset file not found: {p}", path=str(p))
    return parse_fxp_preset(p.read_bytes())


# ------------------------------------------------------------------ MIDI Pattern Loader


@dataclass(frozen=True)
class AquanodeMidiPattern:
    """Loaded Aquanode ``.mid`` pattern containing ``NoteEvent``s and a ``Timeline``."""

    name: str
    bpm: float
    timeline: Timeline
    notes: list[NoteEvent]
    tracks: dict[str, list[NoteEvent]]


def load_aquanode_midi_pattern(
    path: str | Path,
    *,
    track: str | None = None,
    merge_tracks: bool = True,
) -> AquanodeMidiPattern:
    """Load an Aquanode ``.mid``/``.MID`` file into ``vibewhl`` ``NoteEvent`` and ``Timeline`` objects."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"MIDI pattern file not found: {p}", path=str(p))

    midi_data = import_midi(p, strict_meter=False)
    timeline = Timeline(
        bpm=midi_data.bpm,
        beats_per_bar=midi_data.beats_per_bar,
        tempo_points=midi_data.tempo_points,
        meter_map=midi_data.meter_map,
    )

    if track is not None:
        if track not in midi_data.tracks:
            avail = ", ".join(sorted(midi_data.tracks)) or "(none)"
            raise ParameterValidationError(
                f"MIDI track '{track}' not found in '{p.name}'. Available: {avail}"
            )
        selected_notes = list(midi_data.tracks[track])
    elif merge_tracks:
        selected_notes = []
        for tr_notes in midi_data.tracks.values():
            selected_notes.extend(tr_notes)
        selected_notes.sort(key=lambda n: (n.start_beat, n.pitch, n.channel))
    else:
        first_key = next(iter(midi_data.tracks), None)
        selected_notes = list(midi_data.tracks[first_key]) if first_key else []

    return AquanodeMidiPattern(
        name=p.stem,
        bpm=float(midi_data.bpm),
        timeline=timeline,
        notes=selected_notes,
        tracks={k: list(v) for k, v in midi_data.tracks.items()},
    )


__all__ = [
    "AlphaPreset",
    "AquanodeMidiPattern",
    "DX7Operator",
    "DX7Patch",
    "VitalPreset",
    "VitalWavetable",
    "extract_vital_wavetables",
    "load_alpha_fxp",
    "load_aquanode_midi_pattern",
    "load_dx7_bank",
    "load_vital_preset",
    "parse_dx7_sysex",
    "parse_fxp_preset",
    "parse_vital_preset",
    "vital_preset_to_synth_config",
]
