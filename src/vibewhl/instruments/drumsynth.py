"""Pure-Python/NumPy DrumSynth v2.0 (.ds) procedural drum synthesizer.

Renders all 764 bundled DrumSynth `.ds` patches deterministically to
canonical (2, N) float32 @ 48 kHz AudioBuffers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import rbj_section_coeffs as _rbj_section_coeffs
from vibewhl.core.dsp import timevarying_biquad_run as _timevarying_biquad_run
from vibewhl.core.params import Param

_DS_BASE_SR = 44100.0


def _parse_ds_ini(text: str) -> dict[str, dict[str, str]]:
    """Parse DrumSynth INI text with case-insensitive sections and keys."""
    sections: dict[str, dict[str, str]] = {}
    current = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith((";", "#")):
            continue
        if line.startswith("[") and "]" in line:
            current = line[1 : line.index("]")].strip().lower()
            sections.setdefault(current, {})
        elif "=" in line and current:
            key, val = line.split("=", 1)
            sections[current][key.strip().lower()] = val.strip()
    return sections


def _get_float(sec: dict[str, str], key: str, default: float) -> float:
    val = sec.get(key.lower(), "")
    if not val:
        return default
    try:
        return float(val.split()[0])
    except ValueError:
        return default


def _get_int(sec: dict[str, str], key: str, default: int) -> int:
    return round(_get_float(sec, key, float(default)))


def _parse_envelope(env_str: str, time_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Parse DrumSynth `t0,v0 t1,v1 ...` breakpoint envelope into (times_samples, values_0_1)."""
    times: list[float] = []
    vals: list[float] = []
    for tok in env_str.strip().split():
        if "," not in tok:
            continue
        t_s, v_s = tok.split(",", 1)
        try:
            t_val = max(0.0, float(t_s)) * time_scale
            v_val = float(v_s) / 100.0
        except ValueError:
            continue
        times.append(t_val)
        vals.append(v_val)
    if not times:
        return np.array([0.0, 4410.0 * time_scale], dtype=np.float64), np.array(
            [1.0, 0.0], dtype=np.float64
        )
    if times[0] > 0.0:
        times.insert(0, 0.0)
        vals.insert(0, vals[0])
    # Ensure monotonic times
    for i in range(1, len(times)):
        times[i] = max(times[i], times[i - 1])
    return np.asarray(times, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def _eval_envelope(times: np.ndarray, vals: np.ndarray, length: int) -> np.ndarray:
    """Linearly interpolate a DrumSynth breakpoint envelope over `length` samples."""
    idx = np.arange(length, dtype=np.float64)
    return np.interp(idx, times, vals, left=vals[0], right=0.0)


def _polyblep(t: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """2-point PolyBLEP residual for a step discontinuity at `t = 0`."""
    out = np.zeros_like(t, dtype=np.float64)
    m1 = t < dt
    if np.any(m1):
        u = t[m1] / dt[m1]
        out[m1] = u + u - u * u - 1.0
    m2 = t > (1.0 - dt)
    if np.any(m2):
        u = (t[m2] - 1.0) / dt[m2]
        out[m2] = u * u + u + u + 1.0
    return out


def _polyblamp(t: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """2-point PolyBLAMP residual for a unit slope discontinuity at `t = 0`."""
    out = np.zeros_like(t, dtype=np.float64)
    m1 = t < dt
    if np.any(m1):
        u = t[m1] / dt[m1]
        v = 1.0 - u
        out[m1] = (v * v * v) / 6.0
    m2 = t > (1.0 - dt)
    if np.any(m2):
        u = (t[m2] - 1.0) / dt[m2]
        v = u + 1.0
        out[m2] = (v * v * v) / 6.0
    return out


def _polyblep_f32(t: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """2-point PolyBLEP residual in float32 for a step discontinuity at `t = 0`."""
    out = np.zeros_like(t, dtype=np.float32)
    m1 = t < dt
    if np.any(m1):
        u = t[m1] / dt[m1]
        out[m1] = u + u - u * u - np.float32(1.0)
    m2 = t > (np.float32(1.0) - dt)
    if np.any(m2):
        u = (t[m2] - np.float32(1.0)) / dt[m2]
        out[m2] = u * u + u + u + np.float32(1.0)
    return out


def _polyblamp_f32(t: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """2-point PolyBLAMP residual in float32 for a unit slope discontinuity at `t = 0`."""
    out = np.zeros_like(t, dtype=np.float32)
    m1 = t < dt
    if np.any(m1):
        v = np.float32(1.0) - t[m1] / dt[m1]
        out[m1] = (v * v * v) * np.float32(1.0 / 6.0)
    m2 = t > (np.float32(1.0) - dt)
    if np.any(m2):
        v = (t[m2] - np.float32(1.0)) / dt[m2] + np.float32(1.0)
        out[m2] = (v * v * v) * np.float32(1.0 / 6.0)
    return out


def _osc_wave_raw_f32(
    frac: np.ndarray,
    phase_rad: np.ndarray,
    wave_type: int,
    dt_clamped: np.ndarray,
) -> np.ndarray:
    """Fast band-limited 1x float32 DrumSynth overtone waveform."""
    if wave_type == 1:
        # Band-limited Fourier series for |sin(x)|*sin(x):
        # b_k = -8 / (pi * k * (k^2 - 4)) for odd k = 1, 3, 5, 7, 9
        # Computed with a single sin() + Chebyshev recurrence.
        s1 = np.sin(phase_rad)
        c2 = np.float32(1.0) - np.float32(2.0) * s1 * s1
        out = np.float32(8.0 / (3.0 * np.pi)) * s1
        s_prev = s1
        s_cur = np.float32(2.0) * c2 * s1 + s1  # sin(3x)
        for k, coeff in (
            (3, -8.0 / (15.0 * np.pi)),
            (5, -8.0 / (105.0 * np.pi)),
            (7, -8.0 / (315.0 * np.pi)),
            (9, -8.0 / (693.0 * np.pi)),
        ):
            gate = np.clip(
                (np.float32(0.48) - np.float32(k) * dt_clamped) * np.float32(25.0),
                np.float32(0.0),
                np.float32(1.0),
            )
            out = out + np.float32(coeff) * gate * s_cur
            if k < 9:
                s_next = np.float32(2.0) * c2 * s_cur - s_prev
                s_prev = s_cur
                s_cur = s_next
        return out
    if wave_type == 2:
        tri = np.float32(1.0) - np.float32(4.0) * np.abs(frac - np.float32(0.5))
        frac_half = np.remainder(frac + np.float32(0.5), np.float32(1.0))
        out = tri + np.float32(8.0) * dt_clamped * (
            _polyblamp_f32(frac, dt_clamped) - _polyblamp_f32(frac_half, dt_clamped)
        )
        hi_mask = dt_clamped > np.float32(0.04)
        if np.any(hi_mask):
            ph_hi = phase_rad[hi_mask]
            dt_hi = dt_clamped[hi_mask]
            max_k = min(11, max(1, int(0.48 / float(np.min(dt_hi)))))
            c1 = np.cos(ph_hi)
            c2 = np.float32(2.0) * c1 * c1 - np.float32(1.0)
            acc = np.zeros_like(c1, dtype=np.float32)
            neg_eight_over_pi2 = np.float32(-8.0 / (np.pi * np.pi))
            c_prev = c1
            c_cur = c1
            for k in range(1, max_k + 1, 2):
                gate = np.clip(
                    (np.float32(0.48) - np.float32(k) * dt_hi) * np.float32(25.0),
                    np.float32(0.0),
                    np.float32(1.0),
                )
                acc = acc + (neg_eight_over_pi2 / np.float32(k * k)) * gate * c_cur
                if k + 2 <= max_k:
                    c_next = np.float32(2.0) * c2 * c_cur - c_prev
                    c_prev = c_cur
                    c_cur = c_next
            out[hi_mask] = acc
        return out
    if wave_type == 3:
        # Band-limited sawtooth: exact PolyBLEP at low/mid dt, exact harmonic sum at high dt
        out = (np.float32(2.0) * frac - np.float32(1.0)) - _polyblep_f32(
            frac, dt_clamped
        )
        hi_mask = dt_clamped > np.float32(0.04)
        if np.any(hi_mask):
            ph_hi = phase_rad[hi_mask]
            dt_hi = dt_clamped[hi_mask]
            max_k = min(12, max(1, int(0.48 / float(np.min(dt_hi)))))
            s1 = np.sin(ph_hi)
            c1 = np.cos(ph_hi)
            acc = np.zeros_like(s1, dtype=np.float32)
            sk = s1
            ck = c1
            two_over_pi = np.float32(2.0 / np.pi)
            for k in range(1, max_k + 1):
                gate = np.clip(
                    (np.float32(0.48) - np.float32(k) * dt_hi) * np.float32(25.0),
                    np.float32(0.0),
                    np.float32(1.0),
                )
                # Standard upward sawtooth (2*frac - 1) has Fourier series -(2/pi)*sum(sin(k*x)/k)
                acc = acc - (two_over_pi / np.float32(k)) * gate * sk
                if k < max_k:
                    sk_next = sk * c1 + ck * s1
                    ck = ck * c1 - sk * s1
                    sk = sk_next
            out[hi_mask] = acc
        return out
    # wave_type == 4 (square)
    frac_half = np.remainder(frac + np.float32(0.5), np.float32(1.0))
    out = (
        np.where(frac < np.float32(0.5), np.float32(1.0), np.float32(-1.0))
        + _polyblep_f32(frac, dt_clamped)
        - _polyblep_f32(frac_half, dt_clamped)
    )
    hi_mask = dt_clamped > np.float32(0.04)
    if np.any(hi_mask):
        ph_hi = phase_rad[hi_mask]
        dt_hi = dt_clamped[hi_mask]
        max_k = min(11, max(1, int(0.48 / float(np.min(dt_hi)))))
        s1 = np.sin(ph_hi)
        c2 = np.float32(1.0) - np.float32(2.0) * s1 * s1
        acc = np.zeros_like(s1, dtype=np.float32)
        four_over_pi = np.float32(4.0 / np.pi)
        s_prev = s1
        s_cur = s1
        for k in range(1, max_k + 1, 2):
            gate = np.clip(
                (np.float32(0.48) - np.float32(k) * dt_hi) * np.float32(25.0),
                np.float32(0.0),
                np.float32(1.0),
            )
            acc = acc + (four_over_pi / np.float32(k)) * gate * s_cur
            if k + 2 <= max_k:
                if k == 1:
                    s_next = np.float32(2.0) * c2 * s1 + s1
                else:
                    s_next = np.float32(2.0) * c2 * s_cur - s_prev
                s_prev = s_cur
                s_cur = s_next
        out[hi_mask] = acc
    return out


def _osc_wave(
    phase: np.ndarray,
    wave_type: int,
    dt: np.ndarray | float | None = None,
) -> np.ndarray:
    """Evaluate DrumSynth overtone waveform (0=sine, 1=|sin|*sin, 2=tri, 3=saw, 4=square).

    Uses fast band-limited float32 synthesis (PolyBLEP / PolyBLAMP + Chebyshev
    Nyquist-gated harmonics for high-frequency regimes) to keep aliasing well
    below -45 dBc without 4x oversampling or resampling overhead.
    """
    if wave_type == 0:
        return np.sin(phase)
    phase_f64 = np.asarray(phase, dtype=np.float64)
    if phase_f64.size == 0:
        return np.empty_like(phase_f64, dtype=np.float64)
    # Wrap phase in float64 for exact cycle precision even at long durations, then work in float32
    inv_2pi = 1.0 / (2.0 * np.pi)
    frac = np.remainder(phase_f64 * inv_2pi, 1.0).astype(np.float32)
    phase_rad = frac * np.float32(2.0 * np.pi)
    if dt is None:
        if phase_f64.size >= 2:
            dphi = np.empty_like(phase_f64, dtype=np.float64)
            dphi[1:] = np.diff(phase_f64)
            dphi[0] = dphi[1]
            dt_f32 = np.clip(
                (np.abs(dphi) * inv_2pi).astype(np.float32),
                np.float32(1e-6),
                np.float32(0.49),
            )
        else:
            dt_f32 = np.full(phase_f64.shape, np.float32(1e-6), dtype=np.float32)
    elif np.ndim(dt) == 0:
        dt_val = np.float32(np.clip(abs(float(dt)), 1e-6, 0.49))  # type: ignore[arg-type]
        dt_f32 = np.broadcast_to(dt_val, phase_f64.shape)
    else:
        dt_f32 = np.clip(
            np.abs(np.broadcast_to(np.asarray(dt, dtype=np.float32), phase_f64.shape)),
            np.float32(1e-6),
            np.float32(0.49),
        )
    return _osc_wave_raw_f32(frac, phase_rad, wave_type, dt_f32).astype(
        np.float64, copy=False
    )


def _pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power stereo pan gains normalized to (1.0, 1.0) at center (`pan=0`)."""
    angle = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * (np.pi * 0.25)
    scale = float(np.sqrt(2.0))
    return float(np.cos(angle)) * scale, float(np.sin(angle)) * scale


def _decorrelate_stereo(
    sig_l: np.ndarray,
    sig_r: np.ndarray,
    width: float,
    pan: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend two independent draws with constant-power decorrelation and pan offset."""
    theta = width * (np.pi * 0.5)
    left = sig_l
    right = np.cos(theta) * sig_l + np.sin(theta) * sig_r
    g_l, g_r = _pan_gains(pan * width)
    return left * g_l, right * g_r


def _shape_noise(raw_n: np.ndarray, slope: float) -> np.ndarray:
    """Apply DrumSynth Noise slope filter (low-pass tilt for <0, high-pass FIR for >0)."""
    from scipy import signal

    if slope < 0.0:
        alpha = float(np.clip(-slope / 105.0, 0.0, 0.96))
        filt_n = signal.lfilter([1.0 - alpha], [1.0, -alpha], raw_n)
        return filt_n * (1.0 + 0.0005 * slope * slope)
    if slope > 0.0:
        b_coeff = -slope / 50.0
        c_coeff = abs(slope) / 100.0
        return signal.lfilter([1.0, b_coeff, c_coeff], [1.0], raw_n)
    return raw_n


def _bandpass_noise(
    rng: np.random.Generator,
    length: int,
    freq_hz: float,
    df_param: float,
    env: np.ndarray,
) -> np.ndarray:
    """Synthesize a DrumSynth NoiseBand (filtered white noise shaped by envelope)."""
    from scipy import signal

    noise = rng.uniform(-1.0, 1.0, size=length)
    fc = float(np.clip(freq_hz, 40.0, SAMPLE_RATE * 0.45))
    # Map DrumSynth dF (0..100, higher = narrower) to Q (0.7..18)
    q = float(np.clip(0.7 + (df_param / 100.0) ** 2 * 16.0, 0.7, 18.0))
    bw = fc / q
    low = float(np.clip(fc - bw * 0.5, 25.0, SAMPLE_RATE * 0.44))
    high = float(np.clip(fc + bw * 0.5, low + 20.0, SAMPLE_RATE * 0.48))
    sos = signal.butter(2, [low, high], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    filtered = signal.sosfilt(sos, noise)
    return filtered * env


def render_drumsynth(
    path_or_id: str | Path,
    *,
    tuning_semitones: Annotated[
        float,
        Param(
            unit="semitones",
            description="Additional pitch shift on top of patch tuning",
        ),
    ] = 0.0,
    stretch: Annotated[
        float,
        Param(
            min=0.2,
            max=10.0,
            unit="x",
            description="Time-stretch multiplier on top of patch Stretch",
        ),
    ] = 1.0,
    seed: Annotated[
        int, Param(description="Deterministic RNG seed for noise components")
    ] = 42,
    normalize_peak: Annotated[
        float,
        Param(
            min=0.0,
            max=1.0,
            unit="amplitude",
            description="Target peak amplitude (<= 0 disables normalization)",
        ),
    ] = 0.9,
    stereo_width: Annotated[
        float,
        Param(
            min=0.0,
            max=1.0,
            unit="ratio",
            description="Decorrelated stereo noise width",
        ),
    ] = 0.0,
) -> AudioBuffer:
    """Synthesize a DrumSynth `.ds` patch into a canonical AudioBuffer.

    Args:
        path_or_id: Filesystem path to a `.ds` file, or a library ID
            (e.g. ``"drumsynth/tr808/bd_808"`` or ``"bd_808"``).
        tuning_semitones: Additional pitch shift in semitones on top of patch tuning.
        stretch: Time-stretch multiplier on top of patch `Stretch` (1.0 = original).
        seed: Deterministic RNG seed for noise components.
        normalize_peak: Target peak amplitude (`<= 0` disables peak normalization).
        stereo_width: Stereo spread in `[0.0, 1.0]` for noise and overtone layers
            (`0.0` keeps deterministic dual-mono output; Tone stays centered).
    """
    p = Path(path_or_id)
    if not p.exists():
        from vibewhl.instruments._sample_index import resolve_sample

        entry = resolve_sample(str(path_or_id))
        p = entry.path

    text = p.read_text(encoding="latin-1")
    sections = _parse_ds_ini(text)
    gen: dict[str, Any] = sections.get("general", {})

    patch_stretch = float(
        np.clip(_get_float(gen, "stretch", 100.0) * 0.01 * stretch, 0.2, 10.0)
    )
    time_scale = patch_stretch * (SAMPLE_RATE / _DS_BASE_SR)

    master_tune_semi = _get_float(gen, "tuning", 0.0) + float(tuning_semitones)
    master_tune = float(2.0 ** (master_tune_semi / 12.0))
    level_db = _get_float(gen, "level", 0.0)
    master_gain = float(10.0 ** (level_db / 20.0))

    # Parse all active envelopes to determine total length
    tone_sec = sections.get("tone", {})
    noise_sec = sections.get("noise", {})
    ot_sec = sections.get("overtones", {})
    nb1_sec = sections.get("noiseband", {})
    nb2_sec = sections.get("noiseband2", {})
    dist_sec = sections.get("distortion", {})

    tone_on = _get_int(tone_sec, "on", 0) == 1
    noise_on = _get_int(noise_sec, "on", 0) == 1
    ot_on = _get_int(ot_sec, "on", 0) == 1
    nb1_on = _get_int(nb1_sec, "on", 0) == 1
    nb2_on = _get_int(nb2_sec, "on", 0) == 1
    dist_on = _get_int(dist_sec, "on", 0) == 1

    envelopes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    max_len = int(0.05 * SAMPLE_RATE)

    def _reg_env(name: str, sec: dict[str, str], key: str, active: bool) -> None:
        nonlocal max_len
        t_arr, v_arr = _parse_envelope(sec.get(key, "0,100 4410,0"), time_scale)
        envelopes[name] = (t_arr, v_arr)
        if active and t_arr.size > 0:
            max_len = max(max_len, int(np.ceil(t_arr[-1])))

    _reg_env("tone", tone_sec, "envelope", tone_on)
    _reg_env("noise", noise_sec, "envelope", noise_on)
    _reg_env("ot1", ot_sec, "envelope1", ot_on)
    _reg_env("ot2", ot_sec, "envelope2", ot_on)
    _reg_env("nb1", nb1_sec, "envelope", nb1_on)
    _reg_env("nb2", nb2_sec, "envelope", nb2_on)
    _reg_env("filter", gen, "filterenv", False)

    # Cap pathological patches at 8 seconds
    length = int(np.clip(max_len, 256, int(8.0 * SAMPLE_RATE)))
    width = float(np.clip(stereo_width, 0.0, 1.0))
    rng = np.random.default_rng(seed)
    out = np.zeros((2, length), dtype=np.float64)
    tone_omega = np.full(length, 2.0 * np.pi * 200.0 / SAMPLE_RATE, dtype=np.float64)

    # 1. Tone section (pitch-swept sine with optional exponential droop, always centered)
    if tone_on:
        t_lvl = (_get_float(tone_sec, "level", 128.0) / 128.0) ** 2
        f1 = max(15.0, _get_float(tone_sec, "f1", 200.0) * master_tune)
        f2 = max(15.0, _get_float(tone_sec, "f2", 120.0) * master_tune)
        droop = _get_float(tone_sec, "droop", 0.0)
        phase0 = np.deg2rad(_get_float(tone_sec, "phase", 90.0))
        t_env = _eval_envelope(*envelopes["tone"], length)
        t_max = max(1.0, float(envelopes["tone"][0][-1]))
        n_idx = np.arange(length, dtype=np.float64)

        w1 = 2.0 * np.pi * f1 / SAMPLE_RATE
        w2 = 2.0 * np.pi * f2 / SAMPLE_RATE
        if droop > 0.0:
            rate = (10.0 ** ((droop - 20.0) / 30.0)) * (-4.0 / t_max)
            denom = 1.0 - np.exp(rate * t_max)
            if abs(denom) > 1e-6:
                w2_eff = w1 + (w2 - w1) / denom
                tone_omega = w2_eff + (w1 - w2_eff) * np.exp(n_idx * rate)
            else:
                tone_omega = w1 + (w2 - w1) * np.minimum(1.0, n_idx / t_max)
        else:
            tone_omega = w1 + (w2 - w1) * np.minimum(1.0, n_idx / t_max)

        # Floor at ~15 Hz: droop overshoot could take omega to ~0, turning tracked
        # overtones into a DC ramp (patched patches measured -0.17 mean).
        tone_omega = np.clip(tone_omega, 2.0 * np.pi * 15.0 / SAMPLE_RATE, np.pi * 0.95)
        phase = phase0 + np.cumsum(tone_omega)
        tone_sig = t_lvl * t_env * np.sin(phase)
        out[0] += tone_sig
        out[1] += tone_sig

    # 2. Noise section (slope-shaped white noise)
    if noise_on:
        n_lvl = (_get_float(noise_sec, "level", 128.0) / 128.0) ** 2
        slope = float(np.clip(_get_float(noise_sec, "slope", 0.0), -100.0, 100.0))
        n_env = _eval_envelope(*envelopes["noise"], length)
        filt_n_l = _shape_noise(rng.uniform(-1.0, 1.0, size=length), slope)
        if width > 0.0:
            filt_n_r = _shape_noise(rng.uniform(-1.0, 1.0, size=length), slope)
            n_l, n_r = _decorrelate_stereo(filt_n_l, filt_n_r, width, pan=0.0)
            out[0] += n_lvl * n_env * n_l
            out[1] += n_lvl * n_env * n_r
        else:
            noise_sig = n_lvl * n_env * filt_n_l
            out[0] += noise_sig
            out[1] += noise_sig

    # 3. Overtones section (dual oscillators with add / ring-mod / FM / cymbal modes)
    if ot_on:
        o_lvl = (_get_float(ot_sec, "level", 128.0) / 128.0) ** 2
        of1 = max(15.0, _get_float(ot_sec, "f1", 200.0) * master_tune)
        of2 = max(15.0, _get_float(ot_sec, "f2", 120.0) * master_tune)
        ow1 = _get_int(ot_sec, "wave1", 0)
        ow2 = _get_int(ot_sec, "wave2", 0)
        omode = _get_int(ot_sec, "method", 2)
        param = float(np.clip(_get_float(ot_sec, "param", 50.0), 0.0, 100.0))
        bal2 = param * 0.01
        bal1 = 1.0 - bal2
        track1 = _get_int(ot_sec, "track1", 0) == 1 and tone_on
        track2 = _get_int(ot_sec, "track2", 0) == 1 and tone_on

        e1 = _eval_envelope(*envelopes["ot1"], length)
        e2 = _eval_envelope(*envelopes["ot2"], length)

        w_of1 = 2.0 * np.pi * of1 / SAMPLE_RATE
        w_of2 = 2.0 * np.pi * of2 / SAMPLE_RATE
        base_f1 = max(1e-4, float(tone_omega[0]))
        omega1 = tone_omega * (w_of1 / base_f1) if track1 else np.full(length, w_of1)
        omega2 = tone_omega * (w_of2 / base_f1) if track2 else np.full(length, w_of2)
        _omega_lo = 2.0 * np.pi * 15.0 / SAMPLE_RATE
        omega1_c = np.clip(omega1, _omega_lo, np.pi * 0.95)
        omega2_c = np.clip(omega2, _omega_lo, np.pi * 0.95)
        dt1 = omega1_c / (2.0 * np.pi)
        dt2 = omega2_c / (2.0 * np.pi)
        ph1 = np.cumsum(omega1_c)
        ph2 = np.cumsum(omega2_c)

        if omode == 1:
            # Ring modulation
            ot_sig = _osc_wave(ph1, ow1, dt1) * e1 * _osc_wave(ph2, ow2, dt2) * e2
            out[0] += o_lvl * ot_sig
            out[1] += o_lvl * ot_sig
        elif omode == 2:
            # FM synthesis (omit dt on carrier so _osc_wave tracks FM phase differences)
            drive = (param**3) / 125000.0
            mod = _osc_wave(ph2, ow2, dt2) * e2 * drive * 4.0
            ot_sig = _osc_wave(ph1 + mod, ow1) * e1
            out[0] += o_lvl * ot_sig
            out[1] += o_lvl * ot_sig
        else:
            # Additive mix (0) or metallic blend (3+)
            osc1 = bal1 * _osc_wave(ph1, ow1, dt1) * e1
            osc2 = bal2 * _osc_wave(ph2, ow2, dt2) * e2
            if width > 0.0:
                g1_l, g1_r = _pan_gains(-0.25 * width)
                g2_l, g2_r = _pan_gains(0.25 * width)
                out[0] += o_lvl * (osc1 * g1_l + osc2 * g2_l)
                out[1] += o_lvl * (osc1 * g1_r + osc2 * g2_r)
            else:
                ot_sig = osc1 + osc2
                out[0] += o_lvl * ot_sig
                out[1] += o_lvl * ot_sig

    # 4. NoiseBand & NoiseBand2
    if nb1_on:
        b1_lvl = (_get_float(nb1_sec, "level", 128.0) / 128.0) ** 2
        b1_f = _get_float(nb1_sec, "f", 1000.0) * master_tune
        b1_df = _get_float(nb1_sec, "df", 50.0)
        b1_env = _eval_envelope(*envelopes["nb1"], length)
        nb1_l = _bandpass_noise(rng, length, b1_f, b1_df, b1_env)
        if width > 0.0:
            nb1_r = _bandpass_noise(rng, length, b1_f, b1_df, b1_env)
            s_l, s_r = _decorrelate_stereo(nb1_l, nb1_r, width, pan=-0.35)
            out[0] += b1_lvl * s_l
            out[1] += b1_lvl * s_r
        else:
            out[0] += b1_lvl * nb1_l
            out[1] += b1_lvl * nb1_l

    if nb2_on:
        b2_lvl = (_get_float(nb2_sec, "level", 128.0) / 128.0) ** 2
        b2_f = _get_float(nb2_sec, "f", 1000.0) * master_tune
        b2_df = _get_float(nb2_sec, "df", 50.0)
        b2_env = _eval_envelope(*envelopes["nb2"], length)
        nb2_l = _bandpass_noise(rng, length, b2_f, b2_df, b2_env)
        if width > 0.0:
            nb2_r = _bandpass_noise(rng, length, b2_f, b2_df, b2_env)
            s_l, s_r = _decorrelate_stereo(nb2_l, nb2_r, width, pan=0.35)
            out[0] += b2_lvl * s_l
            out[1] += b2_lvl * s_r
        else:
            out[0] += b2_lvl * nb2_l
            out[1] += b2_lvl * nb2_l

    # 5. Main filter: per-sample time-varying RBJ LP/HP following FilterEnv & Resonance.
    if _get_int(gen, "filter", 0) == 1:
        from scipy import signal

        f_env = _eval_envelope(*envelopes["filter"], length)
        fc_t = np.clip(120.0 + f_env * 14000.0, 80.0, SAMPLE_RATE * 0.45)
        a_sm = float(np.exp(-1.0 / (0.002 * SAMPLE_RATE)))
        zi_sm = signal.lfilter_zi([1.0 - a_sm], [1.0, -a_sm]) * fc_t[0]
        fc_t, _ = signal.lfilter([1.0 - a_sm], [1.0, -a_sm], fc_t, zi=zi_sm)
        q_res = (
            0.7
            + float(np.clip(_get_float(gen, "resonance", 0.0), 0.0, 100.0))
            / 100.0
            * 7.3
        )
        is_hp = _get_int(gen, "highpass", 0) == 1
        coeffs = _rbj_section_coeffs(fc_t, 1 if is_hp else 0, q_res)
        stacked = tuple(c[np.newaxis, :] for c in coeffs)
        out = _timevarying_biquad_run(out, stacked)  # type: ignore[arg-type]

    # 6. Distortion section (4x oversampled tanh clipping + 1x bit/rate reduction)
    if dist_on:
        clip_db = _get_float(dist_sec, "clipping", 0.0)
        bits = _get_int(dist_sec, "bits", 0)
        rate_div = 1 + _get_int(dist_sec, "rate", 0)
        if rate_div == 5:
            rate_div = 8
        elif rate_div == 6:
            rate_div = 10
        elif rate_div >= 7:
            rate_div = 20

        os_factor = 4
        out *= float(10.0 ** (clip_db / 20.0))
        up = soxr.resample(
            np.ascontiguousarray(out.T),
            SAMPLE_RATE,
            SAMPLE_RATE * os_factor,
            quality="HQ",
        )
        shaped = np.tanh(up.astype(np.float64))
        down = soxr.resample(
            np.ascontiguousarray(shaped),
            SAMPLE_RATE * os_factor,
            SAMPLE_RATE,
            quality="HQ",
        )
        out = down.T.astype(np.float64)
        if out.shape[1] < length:
            out = np.pad(out, ((0, 0), (0, length - out.shape[1])))
        out = out[:, :length]

        if bits > 0:
            levels = max(2.0, 2.0 ** max(2, 12 - bits))
            out = np.round(out * levels) / levels
        if rate_div > 1:
            held = out[:, ::rate_div]
            out = np.repeat(held, rate_div, axis=1)[:, :length]
        # Asymmetric clipping creates sustained DC after loud hits (measured to
        # -0.17 mean); block it locally at 20 Hz.
        from scipy import signal

        sos_hp = signal.butter(1, 20.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
        out = signal.sosfilt(sos_hp, out, axis=-1)

    out *= master_gain

    # 2 ms raised-cosine fade-in (envelopes/oscillator phase start at full value,
    # so most patches otherwise begin with a full-scale step) + fade-out tail guard.
    fade_in = min(96, length // 4)
    if fade_in > 1:
        out[:, :fade_in] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_in))
    fade_n = min(96, length // 4)
    if fade_n > 1:
        out[:, -fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    if normalize_peak > 0.0:
        peak = float(np.max(np.abs(out)))
        if peak > 1e-8:
            out = out * (normalize_peak / peak)

    return AudioBuffer(np.clip(out, -1.0, 1.0).astype(np.float32))
