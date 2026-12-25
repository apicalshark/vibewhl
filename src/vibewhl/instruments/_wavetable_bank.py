"""Multi-frame bandlimited ``WavetableBank``, phase/wave warp DSP, LFOs, and multi-mode filter helpers."""

from __future__ import annotations

import functools
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.dsp import rbj_section_coeffs as _rbj_section_coeffs
from vibewhl.core.dsp import timevarying_biquad_run as _timevarying_biquad_run

VALID_WARP_MODES: tuple[str, ...] = (
    "none",
    "bend",
    "bend_plus",
    "bend_minus",
    "pwm",
    "sync",
    "fold",
    "fm",
)
VALID_WT_FILTER_MODES: tuple[str, ...] = ("lp12", "lp24", "hp12", "bp12", "notch")
VALID_SUB_WAVEFORMS: tuple[str, ...] = ("sine", "tri", "square", "saw")
VALID_WT_LFO_WAVEFORMS: tuple[str, ...] = ("sine", "tri", "saw", "square", "s_h")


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


def warp_rate_multiplier(warp_mode: str, warp_amount: float) -> float:
    """Return effective phase-rate or harmonic-expansion multiplier for ``warp_mode``."""
    amt = float(np.clip(warp_amount, 0.0, 1.0))
    if warp_mode == "none" or amt <= 1e-6:
        return 1.0
    if warp_mode in ("bend", "bend_plus", "bend_minus"):
        return 1.0 + 2.5 * amt
    if warp_mode == "pwm":
        return 1.0 / max(0.12, 1.0 - 0.85 * amt)
    if warp_mode == "sync":
        return 1.0 + 3.0 * amt
    if warp_mode == "fm":
        return 1.0 + 2.0 * math.pi * 0.35 * amt
    if warp_mode == "fold":
        return 1.0 + 4.0 * amt
    return 1.0


def select_warp_oversample(
    max_freq_hz: float, warp_mode: str, peak_warp_amount: float
) -> int:
    """Select adaptive oversampling factor (1, 2, 4, or 8) for wavetable warp."""
    amt = float(np.clip(peak_warp_amount, 0.0, 1.0))
    if warp_mode == "none" or amt <= 1e-4:
        return 1
    mult = warp_rate_multiplier(warp_mode, amt)
    eff_freq = float(max_freq_hz) * mult
    if eff_freq > 4000.0 or (
        warp_mode in ("pwm", "sync", "fold", "bend_minus")
        and float(max_freq_hz) >= 400.0
        and amt >= 0.4
    ):
        return 8
    if eff_freq > 1800.0:
        return 4
    return 2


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
    if warp_mode in ("bend", "bend_plus"):
        # Asymmetric phase bend+ (power curve > 1)
        exp = 1.0 + amt * 2.5
        return np.power(np.clip(frac, 0.0, 1.0), exp)
    if warp_mode == "bend_minus":
        # Smooth bounded-derivative concave phase bend- (C^inf, f'(0) = 1 + 2.5 * amt)
        k = amt * 2.5
        x = np.clip(frac, 0.0, 1.0)
        return ((1.0 + k) * x) / (1.0 + k * x)
    if warp_mode == "pwm":
        # Compress active cycle into [0, width] with a smooth C2 knee around frac = width
        width = np.maximum(0.12, 1.0 - 0.85 * amt)
        u = frac / width
        r = np.minimum(0.35, np.maximum(0.05, 0.5 * amt))
        u_lo = 1.0 - r
        u_hi = 1.0 + r
        t = np.clip((u - u_lo) / np.maximum(2.0 * r, 1e-6), 0.0, 1.0)
        knee = u_lo + 2.0 * r * (t - t * t * t + 0.5 * t * t * t * t)
        y = np.where(u <= u_lo, u, np.where(u < u_hi, knee, 0.999999))
        return np.minimum(0.999999, y)
    if warp_mode == "sync":
        # Hard-sync phase multiplier (1x .. 4x per cycle); reset windowed in apply_post_wave_warp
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
    phase: np.ndarray | None = None,
) -> np.ndarray:
    """Apply post-lookup warp: wavefolder (``fold``) or raised-cosine reset window (``sync``)."""
    if warp_mode == "sync" and phase is not None:
        amt_s = (
            np.clip(warp_amount, 0.0, 1.0).astype(np.float64)
            if isinstance(warp_amount, np.ndarray)
            else float(np.clip(warp_amount, 0.0, 1.0))
        )
        if isinstance(amt_s, np.ndarray) or amt_s > 1e-6:
            frac = np.remainder(phase, 1.0)
            d = np.minimum(frac, 1.0 - frac)
            eps = 0.08
            win = np.where(d < eps, 0.5 - 0.5 * np.cos(np.pi * d / eps), 1.0)
            blend = (
                np.minimum(1.0, amt_s * 20.0)
                if isinstance(amt_s, np.ndarray)
                else min(1.0, amt_s * 20.0)
            )
            w_eff = 1.0 - blend * (1.0 - win)
            return (sig * w_eff).astype(np.float32)
        return sig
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
    if waveform == "s_h":
        steps = np.floor(t * max(0.01, float(rate_hz))).astype(np.int64)
        n_steps = int(steps[-1]) + 1 if steps.size > 0 else 1
        rng = np.random.default_rng(0x5A11_7F01)
        held = rng.uniform(-1.0, 1.0, size=n_steps).astype(np.float32)
        return held[steps]
    return np.sin(2.0 * np.pi * ph).astype(np.float32)


_SUB_TABLE_SIZE: int = 2048
_SUB_MIPMAP_MAX_HARMONICS: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    6,
    8,
    11,
    16,
    22,
    32,
    45,
    64,
    90,
    128,
    181,
    256,
    362,
    512,
    724,
    1023,
)


@functools.lru_cache(maxsize=8)
def _build_sub_osc_mipmaps(waveform: str) -> tuple[np.ndarray, ...]:
    """Build cached 2048-sample bandlimited mipmap tables for sub-oscillator waveforms."""
    n = _SUB_TABLE_SIZE
    half = n // 2
    tables: list[np.ndarray] = []
    for max_h in _SUB_MIPMAP_MAX_HARMONICS:
        spec = np.zeros(half + 1, dtype=np.complex128)
        if waveform == "saw":
            # 2*ph - 1 = (-2/pi) * sum_{k>=1} (1/k) * sin(2*pi*k*ph)
            k = np.arange(1, max_h + 1, dtype=np.float64)
            spec[1 : max_h + 1] = 1j * (float(n) / np.pi) / k
        elif waveform == "square":
            # +1 on [0, 0.5), -1 on [0.5, 1) = (4/pi) * sum_{odd k} (1/k) * sin(2*pi*k*ph)
            k = np.arange(1, max_h + 1, 2, dtype=np.float64)
            spec[1 : max_h + 1 : 2] = -1j * (2.0 * float(n) / np.pi) / k
        elif waveform == "tri":
            # 1 - 4*|ph - 0.5| = (-8/pi^2) * sum_{odd k} (1/k^2) * cos(2*pi*k*ph)
            k = np.arange(1, max_h + 1, 2, dtype=np.float64)
            spec[1 : max_h + 1 : 2] = -(4.0 * float(n) / (np.pi * np.pi)) / (k * k)
        tbl = np.fft.irfft(spec, n=n).astype(np.float32)
        tbl -= np.float32(np.mean(tbl))
        peak = float(np.max(np.abs(tbl)))
        if peak > 1e-8:
            tbl /= np.float32(peak)
        padded = np.empty(n + 1, dtype=np.float32)
        padded[:-1] = tbl
        padded[-1] = tbl[0]
        tables.append(padded)
    return tuple(tables)


def render_sub_osc(
    phase: np.ndarray,
    waveform: str,
    octave: int,
    *,
    max_freq_hz: float | None = None,
) -> np.ndarray:
    """Render a natively bandlimited sub-oscillator at ``2**octave`` times the base phase."""
    if phase.size == 0:
        return np.zeros(0, dtype=np.float32)
    mult = 2.0 ** int(np.clip(octave, -2, 0))
    ph = np.remainder(phase * mult, 1.0)
    if waveform == "sine" or waveform not in ("tri", "square", "saw"):
        return np.sin(2.0 * np.pi * ph).astype(np.float32)

    if max_freq_hz is None:
        if phase.size > 1:
            dt_max = float(np.max(np.abs(np.diff(phase))))
            sub_freq = max(15.0, dt_max * float(SAMPLE_RATE) * mult)
        else:
            sub_freq = 440.0 * mult
    else:
        sub_freq = max(15.0, float(max_freq_hz) * mult)

    max_allowed = int((SAMPLE_RATE * 0.4167) / sub_freq)
    chosen_idx = 0
    for idx, max_h in enumerate(_SUB_MIPMAP_MAX_HARMONICS):
        if max_h <= max_allowed:
            chosen_idx = idx
        else:
            break

    tbl = _build_sub_osc_mipmaps(waveform)[chosen_idx]
    pos = ph * float(_SUB_TABLE_SIZE)
    floored = np.floor(pos)
    frac = (pos - floored).astype(np.float32)
    idx0 = floored.astype(np.int32)
    idx0[idx0 >= _SUB_TABLE_SIZE] = 0
    s0 = tbl[idx0]
    s1 = tbl[idx0 + 1]
    return (s0 + (s1 - s0) * frac).astype(np.float32)


def apply_multimode_filter(
    stereo: np.ndarray,
    fc_arr: np.ndarray,
    resonance: float,
    mode: str = "lp12",
    drive: float = 0.0,
) -> np.ndarray:
    """Apply time-varying multi-mode resonant filter (lp12/lp24/hp12/bp12/notch) + 2x oversampled soft drive."""
    n = stereo.shape[1]
    if n == 0:
        return stereo
    out = stereo.astype(np.float32, copy=True)
    if drive > 1e-4:
        g = float(1.0 + 3.5 * np.clip(drive, 0.0, 1.0))
        norm = float(math.tanh(g))
        if n >= 8:
            import soxr

            os_sr = SAMPLE_RATE * 2
            up = soxr.resample(out.T, SAMPLE_RATE, os_sr, quality="HQ").T
            driven = np.tanh(up * np.float32(g)) / np.float32(norm)
            down = soxr.resample(
                np.ascontiguousarray(driven.T, dtype=np.float32),
                os_sr,
                SAMPLE_RATE,
                quality="HQ",
            ).T
            if down.shape[1] >= n:
                out = down[:, :n].astype(np.float32, copy=False)
            else:
                out = np.pad(down, ((0, 0), (0, n - down.shape[1]))).astype(np.float32)
        else:
            out = (np.tanh(out * g) / norm).astype(np.float32)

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

        n_frames = len(self.frames)
        n_levels = len(self.frames[0])
        uniform = n_levels > 0 and all(len(m) == n_levels for m in self.frames)
        level_lens: list[int] = []
        if uniform:
            for li in range(n_levels):
                first_len = int(np.asarray(self.frames[0][li]).size)
                if first_len <= 0 or any(
                    int(np.asarray(m[li]).size) != first_len for m in self.frames
                ):
                    uniform = False
                    break
                level_lens.append(first_len)

        self._level_tables: tuple[np.ndarray, ...] | None = None
        self._table_level_idx: dict[int, int] = {}

        if uniform:
            level_tables: list[np.ndarray] = []
            padded_dicts: list[dict[int, np.ndarray]] = [{} for _ in range(n_frames)]
            for li, tbl_len in enumerate(level_lens):
                lvl = np.empty((n_frames, tbl_len + 1), dtype=np.float32)
                for fi, mipmaps in enumerate(self.frames):
                    tbl = mipmaps[li]
                    arr = np.asarray(tbl, dtype=np.float32).reshape(-1)
                    lvl[fi, :-1] = arr
                    lvl[fi, -1] = arr[0]
                    padded_dicts[fi][id(tbl)] = lvl[fi]
                    if fi == 0:
                        self._table_level_idx[id(tbl)] = li
                level_tables.append(lvl)
            self._level_tables = tuple(level_tables)
            self._padded: tuple[dict[int, np.ndarray], ...] = tuple(padded_dicts)
        else:
            self._padded = tuple(
                {id(tbl): _pad_cyclic(tbl) for tbl in mipmaps}
                for mipmaps in self.frames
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
        if phase.size == 0:
            return np.empty(0, dtype=np.float32)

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

        # O(N) 2D bilinear fast path for uniform mipmap banks with standard periodic lookup
        if self._level_tables is not None and getattr(
            sample_table_fn, "_is_standard_periodic_linear", False
        ):
            t0 = select_mipmap_fn(self.frames[0], max_freq_hz)
            li = self._table_level_idx.get(id(t0))
            if li is not None:
                level_tbl = self._level_tables[li]
                n = level_tbl.shape[1] - 1
                p_pos = np.remainder(phase, 1.0)
                p_pos *= n
                p_floor = np.floor(p_pos)
                p_pos -= p_floor
                p_frac = p_pos.astype(np.float32)
                p_idx0 = p_floor.astype(np.int32)
                p_idx0[p_idx0 >= n] = 0
                p_idx1 = p_idx0 + 1

                s00 = level_tbl[idx0, p_idx0]
                s01 = level_tbl[idx0, p_idx1]
                s01 -= s00
                s01 *= p_frac
                s01 += s00

                s10 = level_tbl[idx1, p_idx0]
                s11 = level_tbl[idx1, p_idx1]
                s11 -= s10
                s11 *= p_frac
                s11 += s10

                s11 -= s01
                s11 *= frac_arr
                s11 += s01
                return s11

        # Masked-slice fallback for heterogeneous mipmap tables or custom sample_table_fn
        out = np.zeros(phase.shape[0], dtype=np.float32)
        used = sorted(set(idx0.tolist()) | set(idx1.tolist()))
        for fi in used:
            m0 = idx0 == fi
            m1 = idx1 == fi
            m_any = m0 | m1
            if not np.any(m_any):
                continue
            tf = select_mipmap_fn(self.frames[fi], max_freq_hz)
            pf = self._padded[fi].get(id(tf))
            if pf is None:
                pf = _pad_cyclic(tf)
            sig = sample_table_fn(pf, phase[m_any], padded=True)
            if np.any(m0):
                out[m0] += sig[m0[m_any]] * (np.float32(1.0) - frac_arr[m0])
            if np.any(m1):
                out[m1] += sig[m1[m_any]] * frac_arr[m1]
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
