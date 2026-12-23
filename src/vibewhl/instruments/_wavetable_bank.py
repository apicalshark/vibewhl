"""Multi-frame bandlimited ``WavetableBank``, phase/wave warp DSP, LFOs, and multi-mode filter helpers."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.dsp import rbj_section_coeffs as _rbj_section_coeffs
from vibewhl.core.dsp import timevarying_biquad_run as _timevarying_biquad_run

VALID_WARP_MODES: tuple[str, ...] = ("none", "bend", "pwm", "sync", "fold", "fm")
VALID_WT_FILTER_MODES: tuple[str, ...] = ("lp12", "lp24", "hp12", "bp12", "notch")
VALID_SUB_WAVEFORMS: tuple[str, ...] = ("sine", "tri", "square", "saw")
VALID_WT_LFO_WAVEFORMS: tuple[str, ...] = ("sine", "tri", "saw", "square")


def parse_wt_bytes(raw: bytes, default_frame_size: int = 2048) -> np.ndarray:
    """Parse Surge/Serum ``.wt`` binary format or raw float32 frames into ``(n_frames, frame_len)``."""
    if len(raw) >= 12 and raw[:4] == b"vawt":
        frame_size, n_frames, flags = struct.unpack("<IHH", raw[4:12])
        payload = raw[12:]
        is_int16 = bool(flags & 0x04)
        if is_int16:
            samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
        else:
            samples = np.frombuffer(payload, dtype="<f4").astype(np.float32)
        expected = int(frame_size) * int(n_frames)
        if frame_size >= 2 and n_frames >= 1 and samples.size >= expected:
            return samples[:expected].reshape(int(n_frames), int(frame_size))

    # Fallback: raw float32 frames
    if len(raw) >= 8 and len(raw) % 4 == 0:
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        if (
            samples.size >= default_frame_size
            and samples.size % default_frame_size == 0
        ):
            return samples.reshape(-1, default_frame_size)
        return samples.reshape(1, -1)
    raise ValueError("Invalid .wt wavetable binary data.")


def apply_phase_warp(
    phase: np.ndarray,
    warp_mode: str,
    warp_amount: float | np.ndarray,
) -> np.ndarray:
    """Apply phase-domain wavetable warp (``bend``, ``pwm``, ``sync``, ``fm``) to normalized phase."""
    if warp_mode == "none" or warp_mode == "fold":
        return phase
    amt = (
        np.clip(warp_amount, 0.0, 1.0).astype(np.float64)
        if isinstance(warp_amount, np.ndarray)
        else float(np.clip(warp_amount, 0.0, 1.0))
    )
    if not isinstance(amt, np.ndarray) and amt <= 1e-6:
        return phase

    frac = np.remainder(phase, 1.0)
    if warp_mode == "bend":
        # Asymmetric phase bend (power curve)
        exp = 1.0 + amt * 2.5
        return np.power(np.clip(frac, 0.0, 1.0), exp)
    if warp_mode == "pwm":
        # Compress active cycle into [0, 1 - 0.85 * amt]
        width = np.maximum(0.12, 1.0 - 0.85 * amt)
        return np.minimum(0.999999, frac / width)
    if warp_mode == "sync":
        # Hard-sync phase multiplier (1x .. 4x per cycle)
        mult = 1.0 + 3.0 * amt
        return np.remainder(frac * mult, 1.0)
    if warp_mode == "fm":
        # Self-phase modulation by fundamental sine
        return frac + (0.35 * amt) * np.sin(2.0 * np.pi * frac)
    return phase


def apply_post_wave_warp(
    sig: np.ndarray,
    warp_mode: str,
    warp_amount: float | np.ndarray,
) -> np.ndarray:
    """Apply amplitude-domain wavefolder warp when ``warp_mode == 'fold'``."""
    if warp_mode != "fold":
        return sig
    amt = (
        np.clip(warp_amount, 0.0, 1.0).astype(np.float32)
        if isinstance(warp_amount, np.ndarray)
        else float(np.clip(warp_amount, 0.0, 1.0))
    )
    if not isinstance(amt, np.ndarray) and amt <= 1e-6:
        return sig
    drive = 1.0 + 4.0 * amt
    return np.sin(sig * drive * np.float32(np.pi * 0.5)).astype(np.float32)


def eval_lfo_curve(waveform: str, rate_hz: float, n_samples: int) -> np.ndarray:
    """Evaluate a bipolar ``[-1, 1]`` LFO curve of length ``n_samples``."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n_samples, dtype=np.float64) / float(SAMPLE_RATE)
    ph = np.remainder(t * max(0.01, float(rate_hz)), 1.0)
    if waveform == "sine":
        return np.sin(2.0 * np.pi * ph).astype(np.float32)
    if waveform == "tri":
        return (1.0 - 4.0 * np.abs(ph - 0.5)).astype(np.float32)
    if waveform == "saw":
        return (2.0 * ph - 1.0).astype(np.float32)
    if waveform == "square":
        return np.where(ph < 0.5, 1.0, -1.0).astype(np.float32)
    return np.sin(2.0 * np.pi * ph).astype(np.float32)


def render_sub_osc(phase: np.ndarray, waveform: str, octave: int) -> np.ndarray:
    """Render a sub-oscillator at ``2**octave`` times the base phase."""
    mult = 2.0 ** int(np.clip(octave, -2, 0))
    ph = np.remainder(phase * mult, 1.0)
    if waveform == "sine":
        return np.sin(2.0 * np.pi * ph).astype(np.float32)
    if waveform == "tri":
        return (1.0 - 4.0 * np.abs(ph - 0.5)).astype(np.float32)
    if waveform == "square":
        return np.where(ph < 0.5, 1.0, -1.0).astype(np.float32)
    if waveform == "saw":
        return (2.0 * ph - 1.0).astype(np.float32)
    return np.sin(2.0 * np.pi * ph).astype(np.float32)


def apply_multimode_filter(
    stereo: np.ndarray,
    fc_arr: np.ndarray,
    resonance: float,
    mode: str = "lp12",
    drive: float = 0.0,
) -> np.ndarray:
    """Apply time-varying multi-mode resonant filter (lp12/lp24/hp12/bp12/notch) + soft drive."""
    n = stereo.shape[1]
    if n == 0:
        return stereo
    out = stereo.astype(np.float32, copy=True)
    if drive > 1e-4:
        g = float(1.0 + 3.5 * np.clip(drive, 0.0, 1.0))
        out = (np.tanh(out * g) / np.tanh(g)).astype(np.float32)

    q_val = float(np.clip(resonance, 0.5, 14.0))
    fc_safe = np.clip(fc_arr.astype(np.float64), 30.0, SAMPLE_RATE * 0.45)

    rbj_kind = {
        "lp12": 0,
        "lp24": 0,
        "hp12": 1,
        "bp12": 2,
        "notch": 5,
    }.get(mode, 0)

    passes = 2 if mode == "lp24" else 1
    eff_q = max(0.5, math.sqrt(q_val)) if passes == 2 else q_val

    b0, b1, b2, a1, a2 = _rbj_section_coeffs(fc_safe, rbj_kind, eff_q)
    if passes == 2:
        coeffs = (
            np.stack([b0, b0], axis=0),
            np.stack([b1, b1], axis=0),
            np.stack([b2, b2], axis=0),
            np.stack([a1, a1], axis=0),
            np.stack([a2, a2], axis=0),
        )
    else:
        coeffs = (b0[None, :], b1[None, :], b2[None, :], a1[None, :], a2[None, :])
    return _timevarying_biquad_run(out, coeffs).astype(np.float32)


class WavetableBank:
    """Multi-frame bandlimited wavetable bank storing a 2048-sample mipmap pyramid per frame."""

    def __init__(
        self,
        frames: list[tuple[np.ndarray, ...]],
        *,
        name: str = "custom",
        source_ref: str | None = None,
    ) -> None:
        if not frames:
            raise ValueError("WavetableBank must contain at least one frame.")
        self.frames: tuple[tuple[np.ndarray, ...], ...] = tuple(frames)
        self.name = name
        self.source_ref = source_ref
        self._padded: tuple[dict[int, np.ndarray], ...] = tuple(
            {id(tbl): _pad_cyclic(tbl) for tbl in mipmaps} for mipmaps in self.frames
        )

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    def sample_at(
        self,
        phase: np.ndarray,
        max_freq_hz: float,
        position: float | np.ndarray,
        select_mipmap_fn: Any,
        sample_table_fn: Any,
    ) -> np.ndarray:
        """Sample this bank at ``phase`` with continuous frame scanning via ``position in [0, 1]``."""
        n_f = len(self.frames)
        if n_f == 1:
            tbl = select_mipmap_fn(self.frames[0], max_freq_hz)
            padded = self._padded[0].get(id(tbl))
            if padded is None:
                padded = _pad_cyclic(tbl)
            return sample_table_fn(padded, phase, padded=True)

        if not isinstance(position, np.ndarray):
            pos = float(np.clip(position, 0.0, 1.0)) * (n_f - 1)
            i0 = math.floor(pos)
            i1 = min(n_f - 1, i0 + 1)
            frac = float(pos - i0)
            t0 = select_mipmap_fn(self.frames[i0], max_freq_hz)
            p0 = self._padded[i0].get(id(t0))
            if p0 is None:
                p0 = _pad_cyclic(t0)
            s0 = sample_table_fn(p0, phase, padded=True)
            if i1 == i0 or frac <= 1e-6:
                return s0
            t1 = select_mipmap_fn(self.frames[i1], max_freq_hz)
            p1 = self._padded[i1].get(id(t1))
            if p1 is None:
                p1 = _pad_cyclic(t1)
            s1 = sample_table_fn(p1, phase, padded=True)
            return (s0 * np.float32(1.0 - frac) + s1 * np.float32(frac)).astype(
                np.float32
            )

        # Sample-accurate continuous position scanning across frames
        pos_arr = np.clip(position.astype(np.float64), 0.0, 1.0) * (n_f - 1)
        idx0 = np.floor(pos_arr).astype(np.int32)
        idx0 = np.clip(idx0, 0, n_f - 1)
        idx1 = np.minimum(n_f - 1, idx0 + 1)
        frac_arr = (pos_arr - idx0).astype(np.float32)

        used = sorted(set(idx0.tolist()) | set(idx1.tolist()))
        frame_sigs: dict[int, np.ndarray] = {}
        for fi in used:
            tf = select_mipmap_fn(self.frames[fi], max_freq_hz)
            pf = self._padded[fi].get(id(tf))
            if pf is None:
                pf = _pad_cyclic(tf)
            frame_sigs[fi] = sample_table_fn(pf, phase, padded=True)

        out = np.empty(phase.shape[0], dtype=np.float32)
        for fi in used:
            m0 = idx0 == fi
            if np.any(m0):
                out[m0] = frame_sigs[fi][m0] * (1.0 - frac_arr[m0])
        for fi in used:
            m1 = idx1 == fi
            if np.any(m1):
                out[m1] += frame_sigs[fi][m1] * frac_arr[m1]
        return out


def _pad_cyclic(table: np.ndarray) -> np.ndarray:
    arr = np.asarray(table, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    padded = np.empty(arr.size + 1, dtype=np.float32)
    padded[:-1] = arr
    padded[-1] = arr[0]
    return padded


def load_bank_frames_from_path(
    path: Path,
    *,
    frame_size: int = 2048,
) -> list[np.ndarray]:
    """Read raw 1D frame arrays from a ``.wt`` or audio file (multi-frame if divisible by ``frame_size``)."""
    if path.suffix.lower() == ".wt":
        arr_2d = parse_wt_bytes(path.read_bytes(), default_frame_size=frame_size)
        return [arr_2d[i] for i in range(arr_2d.shape[0])]
    import soundfile as sf

    data, _ = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data[:, 0] if data.shape[1] == 1 else np.mean(data[:, :2], axis=1)
    if mono.size >= 2 * frame_size and mono.size % frame_size == 0:
        n_frames = mono.size // frame_size
        return [mono[i * frame_size : (i + 1) * frame_size] for i in range(n_frames)]
    return [mono]
