"""Extended studio FX extended studio FX (all operating on canonical AudioBuffers)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
import soxr
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.fx.oversample import oversampled_process, validate_oversample
from vibewhl.fx.validation import validate_bpm, validate_range, validate_time

if TYPE_CHECKING:
    from vibewhl.core.automation import AutomationLane
    from vibewhl.core.timeline import Timeline

# Tempo-synced note lengths in beats (quarter note = 1.0 beat)
_NOTE_BEATS: dict[str, float] = {
    "32n": 0.125,
    "16t": 1.0 / 6.0,
    "16n": 0.25,
    "16n.": 0.375,
    "8t": 1.0 / 3.0,
    "8n": 0.5,
    "8n.": 0.75,
    "4t": 2.0 / 3.0,
    "4n": 1.0,
    "4n.": 1.5,
    "2n": 2.0,
    "1n": 4.0,
}


RESONANT_FILTER_MODES: frozenset[str] = frozenset({"lowpass", "highpass", "bandpass"})
WAVESHAPER_MODES: frozenset[str] = frozenset({"tanh", "fold", "hard", "asym"})


def validate_resonant_filter_params(
    *,
    mode: str = "lowpass",
    cutoff_hz: float = 1200.0,
    q: float = 1.5,
) -> str:
    """Validate ``resonant_filter`` arguments eagerly."""
    if mode not in RESONANT_FILTER_MODES:
        valid = ", ".join(sorted(RESONANT_FILTER_MODES))
        raise ValueError(f"Unknown filter mode '{mode}'. Valid: {valid}")
    if not np.isfinite(float(cutoff_hz)) or float(cutoff_hz) <= 0.0:
        raise ValueError(f"resonant_filter cutoff_hz must be > 0, got {cutoff_hz!r}")
    if not np.isfinite(float(q)) or float(q) <= 0.0:
        raise ValueError(f"resonant_filter q must be > 0, got {q!r}")
    return mode


def validate_waveshaper_params(*, mode: str = "tanh") -> str:
    """Validate ``waveshaper`` arguments eagerly."""
    if mode not in WAVESHAPER_MODES:
        valid = ", ".join(sorted(WAVESHAPER_MODES))
        raise ValueError(f"Unknown waveshaper mode '{mode}'. Valid: {valid}")
    return mode


def validate_automated_filter_params(*, mode: str = "highpass") -> str:
    """Validate ``automated_filter`` arguments eagerly."""
    if mode not in RESONANT_FILTER_MODES:
        valid = ", ".join(sorted(RESONANT_FILTER_MODES))
        raise ValueError(f"Unknown automated_filter mode '{mode}'. Valid: {valid}")
    return mode


def validate_hard_cut_params(
    *,
    cut_sec: float | None = None,
    cut_beat: float | None = None,
    timeline: Timeline | None = None,
    fade_ms: float = 15.0,
) -> None:
    """Validate ``hard_cut`` timing arguments eagerly."""
    if cut_beat is not None and timeline is None:
        raise ValueError("hard_cut() requires timeline= when cut_beat is specified")
    if cut_sec is None and cut_beat is None:
        raise ValueError(
            "hard_cut() requires either cut_sec or cut_beat (with timeline)"
        )
    if cut_sec is not None and float(cut_sec) < 0.0:
        raise ValueError(f"hard_cut() cut_sec must be >= 0, got {cut_sec!r}")
    if cut_beat is not None and float(cut_beat) < 0.0:
        raise ValueError(f"hard_cut() cut_beat must be >= 0, got {cut_beat!r}")
    if float(fade_ms) < 0.0:
        raise ValueError(f"hard_cut() fade_ms must be >= 0, got {fade_ms!r}")


def validate_tape_stop_params(
    *,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    start_beat: float | None = None,
    duration_beats: float | None = None,
    timeline: Timeline | None = None,
    curve: float = 2.0,
    silence_after_beats: float = 0.0,
    silence_after_sec: float = 0.0,
) -> None:
    """Validate ``tape_stop`` timing arguments eagerly."""
    if (
        start_beat is not None
        or duration_beats is not None
        or float(silence_after_beats) > 0.0
    ) and timeline is None:
        raise ValueError(
            "tape_stop() requires timeline= when start_beat, duration_beats, "
            "or silence_after_beats is specified"
        )
    if start_sec is not None and float(start_sec) < 0.0:
        raise ValueError(f"tape_stop() start_sec must be >= 0, got {start_sec!r}")
    if start_beat is not None and float(start_beat) < 0.0:
        raise ValueError(f"tape_stop() start_beat must be >= 0, got {start_beat!r}")
    if duration_sec is not None and float(duration_sec) <= 0.0:
        raise ValueError(f"tape_stop() duration_sec must be > 0, got {duration_sec!r}")
    if duration_beats is not None and float(duration_beats) <= 0.0:
        raise ValueError(
            f"tape_stop() duration_beats must be > 0, got {duration_beats!r}"
        )
    if float(curve) <= 0.0:
        raise ValueError(f"tape_stop() curve must be > 0, got {curve!r}")
    if float(silence_after_beats) < 0.0:
        raise ValueError(
            f"tape_stop() silence_after_beats must be >= 0, got {silence_after_beats!r}"
        )
    if float(silence_after_sec) < 0.0:
        raise ValueError(
            f"tape_stop() silence_after_sec must be >= 0, got {silence_after_sec!r}"
        )


def note_value_to_seconds(note: str, bpm: float) -> float:
    """Convert musical note duration string (e.g. ``'8n.'``, ``'16n'``) to seconds at `bpm`."""
    bpm_val = validate_bpm("bpm", bpm)
    key = note.strip().lower()
    if key not in _NOTE_BEATS:
        valid = ", ".join(sorted(_NOTE_BEATS))
        raise ValueError(f"Unknown note value '{note}'. Valid: {valid}")
    return _NOTE_BEATS[key] * (60.0 / bpm_val)


def _wet_dry(dry: np.ndarray, wet: np.ndarray, mix: float) -> AudioBuffer:
    m = float(np.clip(mix, 0.0, 1.0))
    out = dry * (1.0 - m) + wet * m
    # Soft safety ceiling: linear to +/-4, then tanh asymptote to +/-5 (no hard clip;
    # signals below +/-4, i.e. all normal program material, are bit-identical).
    mag = np.abs(out)
    over = mag > 4.0
    if np.any(over):
        out = out.copy()
        out[over] = np.sign(out[over]) * (4.0 + np.tanh(mag[over] - 4.0))
    return AudioBuffer(out.astype(np.float32))


def bitcrusher(
    buf: AudioBuffer,
    *,
    bits: float = 8.0,
    sample_rate_div: int = 1,
    mix: float = 0.5,
) -> AudioBuffer:
    """Bit-depth and sample-rate reduction (vibewhl `bitcrusher` / bitcrush)."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    x = buf.data.astype(np.float64)
    steps = float(2.0 ** np.clip(bits, 1.0, 16.0))
    wet = np.round(x * (steps * 0.5)) / (steps * 0.5)
    div = max(1, int(sample_rate_div))
    if div > 1:
        held = wet[:, ::div]
        wet = np.repeat(held, div, axis=1)[:, : buf.num_samples]
    return _wet_dry(x, wet, mix)


def tremolo(
    buf: AudioBuffer,
    *,
    rate_hz: float = 4.0,
    depth: float = 0.5,
    stereo_phase_deg: float = 0.0,
) -> AudioBuffer:
    """Amplitude modulation tremolo (vibewhl `tremolo`)."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    t = np.arange(buf.num_samples, dtype=np.float64) / SAMPLE_RATE
    d = float(np.clip(depth, 0.0, 1.0))
    ph_r = np.deg2rad(stereo_phase_deg)
    mod_l = 1.0 - d * 0.5 * (1.0 - np.sin(2.0 * np.pi * rate_hz * t))
    mod_r = 1.0 - d * 0.5 * (1.0 - np.sin(2.0 * np.pi * rate_hz * t + ph_r))
    out = buf.data.astype(np.float64)
    out[0] *= mod_l
    out[1] *= mod_r
    return AudioBuffer(out.astype(np.float32))


_JIT_KERNEL_CACHE: dict[str, object] = {}


def _get_jit_kernel(fn):
    """Lazily compile a module-level kernel once with Numba (cached), or fall back to Python."""
    key = fn.__qualname__
    cached = _JIT_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import numba
    except ImportError:
        _JIT_KERNEL_CACHE[key] = fn
        return fn
    compiled = numba.njit(cache=True)(fn)
    _JIT_KERNEL_CACHE[key] = compiled
    return compiled


def _flanger_feedback_kernel(x_in, dly, fb_val, buf_size):
    n = x_in.shape[1]
    y = np.empty((2, n), dtype=np.float64)
    line = np.zeros((2, buf_size), dtype=np.float64)
    for i in range(n):
        w = i % buf_size
        for ch in range(2):
            rp = float(i) - dly[ch, i]
            if rp < 0.0:
                delayed = 0.0
            else:
                i0 = int(np.floor(rp)) % buf_size
                i1 = (i0 + 1) % buf_size
                frac = rp - np.floor(rp)
                delayed = (1.0 - frac) * line[ch, i0] + frac * line[ch, i1]
            y[ch, i] = delayed
            line[ch, w] = x_in[ch, i] + fb_val * delayed
    return y


def _flanger_feedback_run(x: np.ndarray, delays: np.ndarray, fb: float) -> np.ndarray:
    """True recirculating feedback delay line (linear-interpolated variable read)."""
    buf_size = int(np.ceil(float(delays.max()))) + 4
    kernel = _get_jit_kernel(_flanger_feedback_kernel)
    return kernel(
        np.ascontiguousarray(x, dtype=np.float64),
        np.ascontiguousarray(delays, dtype=np.float64),
        float(fb),
        buf_size,
    )


def flanger(
    buf: AudioBuffer,
    *,
    rate_hz: float = 0.4,
    depth_ms: float = 3.0,
    delay_ms: float = 2.0,
    feedback: float = 0.35,
    mix: float = 0.5,
) -> AudioBuffer:
    """Modulated stereo flanger (stereo flanger)."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    n = buf.num_samples
    x = buf.data.astype(np.float64)
    idx = np.arange(n, dtype=np.float64)
    t = idx / SAMPLE_RATE

    base_s = max(0.2, delay_ms) * 0.001 * SAMPLE_RATE
    amp_s = max(0.1, depth_ms) * 0.001 * SAMPLE_RATE
    fb = float(np.clip(feedback, -0.85, 0.85))

    delays = np.vstack(
        [
            base_s + amp_s * 0.5 * (1.0 + np.sin(2.0 * np.pi * rate_hz * t + ph))
            for ph in (0.0, np.pi * 0.5)
        ]
    )
    wet = _flanger_feedback_run(x, delays, fb)

    return _wet_dry(x, wet, mix)


def lofi(
    buf: AudioBuffer,
    *,
    wow: float = 0.35,
    tone: float = 0.45,
    noise: float = 0.15,
    mix: float = 1.0,
    seed: int = 0x5EED,
) -> AudioBuffer:
    """Vintage tape wow/flutter + band-limit + warmth + envelope-followed pink noise (vibewhl `lofi`)."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    n = buf.num_samples
    x = buf.data.astype(np.float64)
    idx = np.arange(n, dtype=np.float64)
    t = idx / SAMPLE_RATE

    # 1. Tape wow (0.55 Hz) + flutter (7 Hz) via fractional delay interpolation
    w_amt = float(np.clip(wow, 0.0, 1.0))
    delay_s = (
        0.004
        + w_amt * 0.0025 * np.sin(2.0 * np.pi * 0.55 * t)
        + w_amt * 0.00025 * np.sin(2.0 * np.pi * 7.0 * t)
    )
    read_pos = np.clip(idx - delay_s * SAMPLE_RATE, 0.0, n - 1.0)
    wet = np.vstack([np.interp(read_pos, idx, x[0]), np.interp(read_pos, idx, x[1])])

    # 2. Soft tape saturation + vintage band-limiting
    wet = np.tanh(wet * 1.45) / np.tanh(1.45)
    lp_hz = float(
        np.clip(2500.0 + float(np.clip(tone, 0.0, 1.0)) * 9000.0, 400.0, 18000.0)
    )
    sos_hp = signal.butter(2, 110.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    sos_lp = signal.butter(4, lp_hz, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    wet = signal.sosfilt(sos_lp, signal.sosfilt(sos_hp, wet, axis=1), axis=1)

    # 3. Envelope-followed deterministic pink vinyl hiss (silent when input is silent)
    nz_amt = float(np.clip(noise, 0.0, 1.0))
    if nz_amt > 1e-4:
        rng = np.random.default_rng(seed)
        white = rng.uniform(-1.0, 1.0, size=(2, n))
        # Pink-ish filter + 1800 Hz highpass
        sos_nz = signal.butter(
            2, [1800.0, 9500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"
        )
        hiss = signal.sosfilt(sos_nz, white, axis=1)
        # Smooth envelope follower on input amplitude
        env_sos = signal.butter(1, 12.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        env = signal.sosfilt(env_sos, np.abs(x), axis=1)
        wet += hiss * env * (nz_amt * 0.35)

    return _wet_dry(x, wet, mix)


def resonant_filter(
    buf: AudioBuffer,
    *,
    mode: Literal["lowpass", "highpass", "bandpass"] = "lowpass",
    cutoff_hz: float = 1200.0,
    q: float = 1.5,
) -> AudioBuffer:
    """Resonant biquad LP/HP/BP filter (vibewhl `filter` / dual filter)."""
    validate_resonant_filter_params(mode=mode, cutoff_hz=cutoff_hz, q=q)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    fc = float(np.clip(cutoff_hz, 25.0, SAMPLE_RATE * 0.45))
    q_val = float(np.clip(q, 0.1, 18.0))
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q_val)

    if mode == "lowpass":
        b = np.array([(1.0 - cos_w0) * 0.5, 1.0 - cos_w0, (1.0 - cos_w0) * 0.5])
    elif mode == "highpass":
        b = np.array([(1.0 + cos_w0) * 0.5, -(1.0 + cos_w0), (1.0 + cos_w0) * 0.5])
    elif mode == "bandpass":
        b = np.array([alpha, 0.0, -alpha])
    else:
        raise ValueError(f"Unknown filter mode '{mode}'.")
    a = np.array([1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha])
    out = signal.lfilter(b / a[0], a / a[0], buf.data.astype(np.float64), axis=1)
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def bass_booster(
    buf: AudioBuffer,
    *,
    freq_hz: float = 100.0,
    gain_db: float = 6.0,
    ratio: float = 2.0,
) -> AudioBuffer:
    """bass booster: low-band saturated harmonic bass enhancement."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    x = buf.data.astype(np.float64)
    fc = float(np.clip(freq_hz, 30.0, 400.0))
    sos = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    # Zero-phase (filtfilt) low band: hi = x - low is its exact complement, so the
    # crossover cannot cancel/dip. Shaping is normalized to unit small-signal slope
    # (tanh(drv*x)/drv), so low-band gain at DC is exactly 10^(gain_db/20).
    if x.shape[1] > 64:
        low = signal.sosfiltfilt(sos, x, axis=1)
    else:
        low = signal.sosfilt(sos, x, axis=1)
    boost = float(10.0 ** (gain_db / 20.0)) - 1.0
    drv = max(0.5, float(ratio))
    shaped = np.tanh(low * drv) / drv
    out = x + shaped * boost
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def waveshaper(
    buf: AudioBuffer,
    *,
    drive: float = 0.5,
    mode: Literal["tanh", "fold", "hard", "asym"] = "tanh",
    mix: float = 1.0,
    oversample: int = 4,
) -> AudioBuffer:
    """waveshaper non-linear transfer function distortion."""
    factor = validate_oversample(oversample)
    validate_waveshaper_params(mode=mode)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())
    x = buf.data.astype(np.float64)
    g = 1.0 + float(np.clip(drive, 0.0, 2.0)) * 8.0

    def _shape(sig: np.ndarray) -> np.ndarray:
        if mode == "tanh":
            return np.tanh(sig * g) / np.tanh(g)
        if mode == "fold":
            return np.sin(sig * g * np.pi * 0.5)
        if mode == "hard":
            return np.clip(sig * g, -1.0, 1.0)
        return np.where(sig >= 0.0, np.tanh(sig * g), np.tanh(sig * g * 0.5) * 0.85)

    wet = oversampled_process(x, _shape, oversample=factor)
    if mode == "asym":
        blended = x * (1.0 - m) + wet * m
        # Asymmetric branches rectify to a DC offset; remove it post-blend (10 Hz one-pole
        # DC blocker) so dry/wet mixing stays phase-aligned at sub-bass frequencies.
        lp_sos = signal.butter(1, 10.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        blended = blended - signal.sosfilt(lp_sos, blended, axis=1)
        return _wet_dry(blended, blended, 1.0)
    return _wet_dry(x, wet, m)


def _slew_limit_kernel(x_in, lim_val):
    n = x_in.shape[1]
    y = np.empty((2, n), dtype=np.float64)
    for ch in range(2):
        prev = 0.0
        for i in range(n):
            err = x_in[ch, i] - prev
            if err > lim_val:
                err = lim_val
            elif err < -lim_val:
                err = -lim_val
            prev = prev + err
            y[ch, i] = prev
    return y


def _slew_limit_run(x: np.ndarray, lim: float) -> np.ndarray:
    """True slew-rate limiter: y[n] = y[n-1] + clip(x[n]-y[n-1], +/-lim)."""
    kernel = _get_jit_kernel(_slew_limit_kernel)
    return kernel(np.ascontiguousarray(x, dtype=np.float64), float(lim))


def slew_distortion(
    buf: AudioBuffer,
    *,
    max_slew: float = 0.15,
    drive: float = 1.5,
    mix: float = 1.0,
    oversample: int = 4,
) -> AudioBuffer:
    """slew distortion: true slew-rate limiting (output slews toward driven input)."""
    factor = validate_oversample(oversample)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())
    x = buf.data.astype(np.float64)
    drv = float(max(0.1, drive))
    lim_os = float(np.clip(max_slew, 0.002, 2.0)) / float(factor)
    wet = oversampled_process(
        x,
        lambda sig: _slew_limit_run(sig * drv, lim_os),
        oversample=factor,
    )
    return _wet_dry(x, wet, m)


def lomm(
    buf: AudioBuffer,
    *,
    depth: float | None = None,
    mix: float | None = None,
    low_hz: float = 200.0,
    high_hz: float = 2500.0,
    up_ratio: float = 4.0,
    down_ratio: float = 4.0,
) -> AudioBuffer:
    """multiband dynamics (upward/downward 3-band upward/downward multiband dynamics processor)."""
    if mix is not None and depth is not None:
        raise ValueError(
            "lomm: cannot specify both 'mix' and legacy 'depth' parameters"
        )
    eff_depth = (
        float(np.clip(mix, 0.0, 1.0))
        if mix is not None
        else (0.5 if depth is None else float(depth))
    )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    x = buf.data.astype(np.float64)
    f_lo = float(np.clip(low_hz, 50.0, 800.0))
    f_hi = float(np.clip(high_hz, f_lo * 2.0, 12000.0))

    # Linkwitz-Riley-style tree (Butterworth-2 applied twice, zero-phase via filtfilt):
    # lo = LP4(f_lo), hi = x - LP4(f_hi), mid = LP4(f_hi) - lo; bands sum exactly to x.
    def _lr4_lowpass(sig: np.ndarray, fc: float) -> np.ndarray:
        # Butterworth-2 via filtfilt: magnitude |H|^2 (LR4), zero phase.
        sos = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        if sig.shape[1] > 64:
            return signal.sosfiltfilt(sos, sig, axis=1)
        return signal.sosfilt(sos, sig, axis=1)

    lp_hi = _lr4_lowpass(x, f_hi)
    b_lo = _lr4_lowpass(lp_hi, f_lo)
    b_mid = lp_hi - b_lo
    b_hi = x - lp_hi

    env_sos = signal.butter(1, 25.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    up_r = max(1.0, float(up_ratio))
    dn_r = max(1.0, float(down_ratio))

    def _ott_band(
        band: np.ndarray, up_thresh: float = 0.08, dn_thresh: float = 0.35
    ) -> np.ndarray:
        # Stereo-LINKED RMS envelope (mean-square across channels, peak-scaled to
        # preserve the previous abs-envelope threshold semantics for sines).
        ms = np.mean(band.astype(np.float64) ** 2, axis=0)
        env = np.maximum(
            1e-5, np.sqrt(2.0) * np.sqrt(np.maximum(signal.sosfilt(env_sos, ms), 0.0))
        )
        gain = np.ones_like(env)
        # Downward compression above dn_thresh
        above = env > dn_thresh
        gain[above] = (dn_thresh + (env[above] - dn_thresh) / dn_r) / env[above]
        # Upward compression below up_thresh (gated above -54 dB to avoid noise floor blowup)
        below = (env < up_thresh) & (env > 0.002)
        target_up = env[below] + (up_thresh - env[below]) * (1.0 - 1.0 / up_r)
        gain[below] = np.minimum(4.0, target_up / env[below])
        return band * gain[np.newaxis, :]

    wet = _ott_band(b_lo) + _ott_band(b_mid) + _ott_band(b_hi)
    return _wet_dry(x, wet, eff_depth)


def dispersion(
    buf: AudioBuffer,
    *,
    freq_hz: float = 800.0,
    stages: int = 8,
    amount: float | None = None,
    mix: float | None = None,
) -> AudioBuffer:
    """allpass dispersion: cascaded allpass phase disperser for punchy sci-fi/bass transients."""
    if mix is not None and amount is not None:
        raise ValueError(
            "dispersion: cannot specify both 'mix' and legacy 'amount' parameters"
        )
    eff_amount = (
        float(np.clip(mix, 0.0, 1.0))
        if mix is not None
        else (0.7 if amount is None else float(amount))
    )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    amt = float(np.clip(eff_amount, 0.0, 0.99))
    if amt <= 1e-6:
        return AudioBuffer(np.clip(buf.data, -4.0, 4.0).astype(np.float32))
    fc = float(np.clip(freq_hz, 40.0, SAMPLE_RATE * 0.45))
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    # First-order allpass coefficient; amount interpolates the coefficient toward
    # +1 (identity allpass) so amount=0 is a true bypass, not a plain delay.
    a_base = float((np.tan(w0 * 0.5) - 1.0) / (np.tan(w0 * 0.5) + 1.0))
    a_coeff = 1.0 - amt * (1.0 - a_base)
    b = np.array([a_coeff, 1.0], dtype=np.float64)
    a = np.array([1.0, a_coeff], dtype=np.float64)
    out = buf.data.astype(np.float64)
    for _ in range(max(1, min(32, int(stages)))):
        out = signal.lfilter(b, a, out, axis=1)
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def frequency_shifter(
    buf: AudioBuffer,
    *,
    shift_hz: float = 5.0,
    mix: float = 0.5,
) -> AudioBuffer:
    """SSB frequency shifter: single-sideband (Hilbert) linear frequency shifter."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    x = buf.data.astype(np.float64)
    n = buf.num_samples
    if n < 16:
        return _wet_dry(x, x.copy(), mix)
    # Pad-and-trim: FFT Hilbert is only valid away from the edges (scipy docs).
    pad = int(min(8192, max(64, n // 4)))
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    t = np.arange(xp.shape[1], dtype=np.float64) / SAMPLE_RATE
    analytic = signal.hilbert(xp, axis=1)
    shifted = np.real(
        analytic * np.exp(1j * 2.0 * np.pi * float(shift_hz) * t)[np.newaxis, :]
    )
    shifted = shifted[:, pad : pad + n]
    return _wet_dry(x, shifted, mix)


def stereo_matrix(
    buf: AudioBuffer,
    *,
    ll: float = 1.0,
    lr: float = 0.0,
    rl: float = 0.0,
    rr: float = 1.0,
) -> AudioBuffer:
    """stereo matrix: 2x2 stereo channel routing matrix."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    x = buf.data.astype(np.float64)
    l_out = ll * x[0] + lr * x[1]
    r_out = rl * x[0] + rr * x[1]
    return AudioBuffer(np.vstack([l_out, r_out]).astype(np.float32))


def multitap_echo(
    buf: AudioBuffer,
    *,
    taps_ms: Sequence[float] = (120.0, 240.0, 360.0),
    gains: Sequence[float] = (0.5, 0.35, 0.2),
    mix: float = 0.3,
) -> AudioBuffer:
    """multitap echo: multi-tap stereo delay line."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    x = buf.data.astype(np.float64)
    n = buf.num_samples
    wet = np.zeros_like(x)
    for idx_t, (ms, g) in enumerate(zip(taps_ms, gains, strict=False)):
        d_n = round(max(0.0, float(ms)) * 0.001 * SAMPLE_RATE)
        if 0 <= d_n < n:
            # Subtle stereo alternation across taps
            g_l = float(g) * (1.0 if idx_t % 2 == 0 else 0.7)
            g_r = float(g) * (0.7 if idx_t % 2 == 0 else 1.0)
            if d_n == 0:
                wet[0] += x[0] * g_l
                wet[1] += x[1] * g_r
            else:
                wet[0, d_n:] += x[0, :-d_n] * g_l
                wet[1, d_n:] += x[1, :-d_n] * g_r
    return _wet_dry(x, wet, mix)


def auto_pan(
    buf: AudioBuffer,
    *,
    bpm: float | None = None,
    note: str = "2n",
    rate_hz: float | None = None,
    depth: float = 0.85,
    phase_deg: float = 0.0,
) -> AudioBuffer:
    """Tempo-synced constant-power stereo pendulum auto-panner.

    `note` sets the duration of one full L -> R -> L cycle when `rate_hz` is None.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if rate_hz is not None:
        freq = max(0.01, float(rate_hz))
    else:
        cycle_sec = note_value_to_seconds(note, 120.0 if bpm is None else bpm)
        freq = 1.0 / max(1e-4, cycle_sec)

    t = np.arange(buf.num_samples, dtype=np.float64) / SAMPLE_RATE
    d = float(np.clip(depth, 0.0, 1.0))
    pan = d * np.sin(2.0 * np.pi * freq * t + np.deg2rad(phase_deg))
    angles = (pan + 1.0) * (np.pi / 4.0)
    gl = (np.cos(angles) * np.sqrt(2.0)).astype(np.float32)
    gr = (np.sin(angles) * np.sqrt(2.0)).astype(np.float32)
    out = np.vstack([buf.data[0] * gl, buf.data[1] * gr])
    return AudioBuffer(out)


def tape_stop(
    buf: AudioBuffer,
    *,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    start_beat: float | None = None,
    duration_beats: float | None = None,
    timeline: Timeline | None = None,
    curve: float = 2.0,
    mute_after: bool = False,
    silence_after_beats: float = 0.0,
    silence_after_sec: float = 0.0,
) -> AudioBuffer:
    """Realistic vinyl brake / tape power-off pitch-down halt on a window of `buf`."""
    validate_tape_stop_params(
        start_sec=start_sec,
        duration_sec=duration_sec,
        start_beat=start_beat,
        duration_beats=duration_beats,
        timeline=timeline,
        curve=curve,
        silence_after_beats=silence_after_beats,
        silence_after_sec=silence_after_sec,
    )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    n = buf.num_samples

    end_beat_val: float | None = None
    if start_beat is not None and timeline is not None:
        s0 = timeline.beats_to_samples(start_beat)
    else:
        s0 = round(float(start_sec or 0.0) * SAMPLE_RATE)

    if duration_beats is not None and timeline is not None:
        start_b = float(start_beat) if start_beat is not None else 0.0
        end_beat_val = start_b + float(duration_beats)
        dur_n = timeline.beats_to_samples(end_beat_val) - timeline.beats_to_samples(
            start_b
        )
    else:
        dur_n = round(
            float(duration_sec if duration_sec is not None else 0.65) * SAMPLE_RATE
        )

    s0 = max(0, min(n, s0))
    rem = n - s0
    if rem < 16 or dur_n <= 0:
        return AudioBuffer(buf.data.copy())
    dur_n = max(16, min(rem, dur_n))

    out = buf.data.astype(np.float64).copy()
    idx = np.arange(n, dtype=np.float64)

    # Playback speed decelerates smoothly from 1.0 -> 0.0. Exclusive cumsum so the
    # first output sample reads source[s0] (no skipped sample / entry click).
    u = np.linspace(0.0, 1.0, dur_n, dtype=np.float64)
    speed = np.power(1.0 - u, max(0.5, float(curve)))
    read_pos = np.clip(s0 + (np.cumsum(speed) - speed), 0.0, n - 1.0)

    src64 = buf.data.astype(np.float64)
    # Soft analog HF roll-off / anti-aliasing LPF before variable-rate resampling
    aa_sos = signal.butter(
        2,
        min(14000.0, SAMPLE_RATE * 0.35),
        btype="lowpass",
        fs=SAMPLE_RATE,
        output="sos",
    )
    src_aa = signal.sosfiltfilt(aa_sos, src64, axis=1)
    stopped_raw = np.vstack(
        [
            np.interp(read_pos, idx, src_aa[0]),
            np.interp(read_pos, idx, src_aa[1]),
        ]
    )
    # Gradual tape-head darkening as playback speed decelerates to 0
    dark_sos = signal.butter(2, 2400.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    stopped_dark = signal.sosfilt(dark_sos, stopped_raw, axis=1)
    darken = np.clip(1.0 - speed, 0.0, 1.0)[np.newaxis, :]
    stopped = stopped_raw * (1.0 - darken) + stopped_dark * darken
    # Click-free fade-out at the final halt
    fade_n = min(dur_n // 3, max(16, round(0.012 * SAMPLE_RATE)))
    stopped[:, -fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float64)[
        np.newaxis, :
    ]
    # Click-free raised entry crossfade from dry (src_aa differs by its AA lowpass)
    in_fade = min(dur_n // 4, 64)
    if in_fade > 1:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, in_fade)))[np.newaxis, :]
        stopped[:, :in_fade] = (
            src64[:, s0 : s0 + in_fade] * (1.0 - ramp) + stopped[:, :in_fade] * ramp
        )
    out[:, s0 : s0 + dur_n] = stopped

    stop_end = s0 + dur_n
    if mute_after:
        out[:, stop_end:] = 0.0
    else:
        if silence_after_beats > 0.0 and timeline is not None:
            if end_beat_val is not None:
                sil_n = timeline.beats_to_samples(
                    end_beat_val + float(silence_after_beats)
                ) - timeline.beats_to_samples(end_beat_val)
            else:
                sil_n = timeline.beats_to_samples(silence_after_beats)
        else:
            sil_n = round(max(0.0, float(silence_after_sec)) * SAMPLE_RATE)
        resume = min(n, stop_end + sil_n)
        if resume > stop_end:
            out[:, stop_end:resume] = 0.0
        if resume < n:
            fi = min(n - resume, round(0.005 * SAMPLE_RATE))
            if fi > 1:
                out[:, resume : resume + fi] *= np.linspace(
                    0.0, 1.0, fi, dtype=np.float64
                )[np.newaxis, :]

    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def stutter_glitch(
    buf: AudioBuffer,
    *,
    start_beat: float,
    duration_beats: float,
    timeline: Timeline,
    slice_note: str = "16n",
    accelerate: bool = False,
    bits: float = 6.0,
    sample_rate_div: int = 4,
    mix: float = 1.0,
) -> AudioBuffer:
    """Rhythmic glitch / bitcrush stutter effect applied cleanly within a beat window."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    n = buf.num_samples
    s0 = max(0, min(n, timeline.beats_to_samples(start_beat)))
    s1 = max(s0, min(n, timeline.beats_to_samples(start_beat + duration_beats)))
    win_n = s1 - s0
    if win_n < 32:
        return AudioBuffer(buf.data.copy())

    slice_sec = note_value_to_seconds(slice_note, timeline.bpm)
    base_slice_n = max(32, round(slice_sec * SAMPLE_RATE))
    src = buf.data[:, s0:s1].astype(np.float64)
    wet = np.zeros_like(src)

    pos = 0
    step_idx = 0
    while pos < win_n:
        cur_len = base_slice_n
        if accelerate and pos >= win_n // 2:
            cur_len = max(32, base_slice_n // 2)
        take = min(cur_len, win_n - pos)
        # Capture fresh source every 2 beats, repeat stutter in between
        anchor = (pos // max(1, base_slice_n * 4)) * (base_slice_n * 4)
        seg = src[:, anchor : anchor + take].copy()
        if seg.shape[1] < take:
            seg = np.pad(seg, ((0, 0), (0, take - seg.shape[1])))
        # Click-free micro-fade on each stutter slice
        mf = min(take // 4, max(4, round(0.0015 * SAMPLE_RATE)))
        if mf > 1:
            seg[:, :mf] *= np.linspace(0.0, 1.0, mf)[np.newaxis, :]
            seg[:, -mf:] *= np.linspace(1.0, 0.0, mf)[np.newaxis, :]
        # Alternate stereo glitch panning subtly
        if step_idx % 2 == 1:
            seg[0] *= 0.72
        else:
            seg[1] *= 0.72
        wet[:, pos : pos + take] = seg
        pos += take
        step_idx += 1

    # Apply bitcrush & sample-rate decimation to the stuttered window
    crushed = bitcrusher(
        AudioBuffer(wet.astype(np.float32)),
        bits=bits,
        sample_rate_div=sample_rate_div,
        mix=1.0,
    ).data.astype(np.float64)

    m = float(np.clip(mix, 0.0, 1.0))
    out = buf.data.astype(np.float64).copy()
    # Raised-cosine dry<->wet crossfades at both window edges (no entry/exit steps)
    env = np.ones(win_n, dtype=np.float64)
    edge = min(win_n // 4, max(16, round(0.005 * SAMPLE_RATE)))
    if edge > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, edge))
        env[:edge] = ramp
        env[-edge:] = ramp[::-1]
    w = (m * env)[np.newaxis, :]
    out[:, s0:s1] = src * (1.0 - w) + crushed * w
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def trance_gate(
    buf: AudioBuffer,
    *,
    bpm: float,
    note: str = "16n",
    duty: float = 0.55,
    depth: float = 1.0,
    attack_ms: float = 1.5,
    release_ms: float = 3.5,
    pattern: Sequence[float] | None = None,
) -> AudioBuffer:
    """Tempo-synced rhythmic gate/chopper for tight 16th/32nd staccato guitars & synths."""
    bpm = validate_bpm("bpm", bpm)
    duty = validate_range(
        "duty",
        duty,
        min_value=0.0,
        max_value=1.0,
        min_inclusive=False,
        max_inclusive=True,
    )
    depth = validate_range("depth", depth, min_value=0.0, max_value=1.0)
    attack_ms = validate_time("attack_ms", attack_ms, allow_zero=True, unit="ms")
    release_ms = validate_time("release_ms", release_ms, allow_zero=True, unit="ms")
    step_sec = note_value_to_seconds(note, bpm)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    n = buf.num_samples
    step_n = max(16, round(step_sec * SAMPLE_RATE))
    d = float(np.clip(depth, 0.0, 1.0))
    duty_c = float(np.clip(duty, 0.05, 0.98))
    att_n = max(1, round(attack_ms * 0.001 * SAMPLE_RATE))
    rel_n = max(1, round(release_ms * 0.001 * SAMPLE_RATE))

    pat = [float(np.clip(v, 0.0, 1.0)) for v in pattern] if pattern else [1.0]
    gate = np.full(n, 1.0 - d, dtype=np.float32)

    num_steps = (n + step_n - 1) // step_n
    for i in range(num_steps):
        amp = pat[i % len(pat)]
        if amp <= 1e-4:
            continue
        s0 = i * step_n
        on_len = min(n - s0, max(2, round(step_n * duty_c)))
        if on_len <= 0:
            continue
        env = np.full(on_len, amp, dtype=np.float32)
        a = min(on_len // 2, att_n)
        r = min(on_len // 2, rel_n)
        if a > 1:
            env[:a] *= np.linspace(0.0, 1.0, a, dtype=np.float32)
        if r > 1:
            env[-r:] *= np.linspace(1.0, 0.0, r, dtype=np.float32)
        gate[s0 : s0 + on_len] = (1.0 - d) + d * env

    return AudioBuffer(buf.data * gate[np.newaxis, :])


def _rbj_section_coeffs(
    fc_per_sample: np.ndarray, kind: int, q_val: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RBJ coefficient arrays. kind: 0=LP2, 1=HP2, 2=BP2, 3=LP1, 4=HP1, 5=BRF2."""
    fc = np.clip(np.asarray(fc_per_sample, dtype=np.float64), 20.0, SAMPLE_RATE * 0.45)
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    if kind in (3, 4):  # first-order sections via bilinear transform (prewarped)
        k = np.tan(w0 * 0.5)
        denom = 1.0 + k
        a1 = (k - 1.0) / denom
        if kind == 3:
            b0 = k / denom
            b1 = b0.copy()
        else:
            b0 = 1.0 / denom
            b1 = -b0
        b2 = np.zeros_like(fc)
        a2 = np.zeros_like(fc)
        return b0, b1, b2, a1, a2
    alpha = np.sin(w0) / (2.0 * max(0.05, float(q_val)))
    a0 = 1.0 + alpha
    a1 = (-2.0 * cos_w0) / a0
    a2 = (1.0 - alpha) / a0
    if kind == 0:
        b0 = ((1.0 - cos_w0) * 0.5) / a0
        b1 = (1.0 - cos_w0) / a0
        b2 = b0
    elif kind == 1:
        b0 = ((1.0 + cos_w0) * 0.5) / a0
        b1 = (-(1.0 + cos_w0)) / a0
        b2 = b0
    elif kind == 5:
        b0 = 1.0 / a0
        b1 = (-2.0 * cos_w0) / a0
        b2 = b0
    else:
        b0 = alpha / a0
        b1 = np.zeros_like(fc)
        b2 = -alpha / a0
    return b0, b1, b2, a1, a2


def _timevarying_biquad_kernel(x_in, b0s_, b1s_, b2s_, a1s_, a2s_):
    n = x_in.shape[1]
    nsec = b0s_.shape[0]
    y = np.empty((2, n), dtype=np.float64)
    x1 = np.zeros((2, nsec), dtype=np.float64)
    x2 = np.zeros((2, nsec), dtype=np.float64)
    y1 = np.zeros((2, nsec), dtype=np.float64)
    y2 = np.zeros((2, nsec), dtype=np.float64)
    for i in range(n):
        for ch in range(2):
            v = x_in[ch, i]
            for s in range(nsec):
                out = (
                    b0s_[s, i] * v
                    + b1s_[s, i] * x1[ch, s]
                    + b2s_[s, i] * x2[ch, s]
                    - a1s_[s, i] * y1[ch, s]
                    - a2s_[s, i] * y2[ch, s]
                )
                x2[ch, s] = x1[ch, s]
                x1[ch, s] = v
                y2[ch, s] = y1[ch, s]
                y1[ch, s] = out
                v = out
            y[ch, i] = v
    return y


def _timevarying_biquad_run(
    x: np.ndarray,
    coeffs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Cascade of per-sample-coefficient DF-I biquads; state carried, never reset."""
    b0s, b1s, b2s, a1s, a2s = [
        np.ascontiguousarray(c, dtype=np.float64) for c in coeffs
    ]
    kernel = _get_jit_kernel(_timevarying_biquad_kernel)
    return kernel(np.ascontiguousarray(x, dtype=np.float64), b0s, b1s, b2s, a1s, a2s)


def automated_filter(
    buf: AudioBuffer,
    *,
    mode: Literal["lowpass", "highpass", "bandpass"] = "highpass",
    cutoff_lane: AutomationLane,
    timeline: Timeline,
    high_cutoff_lane: AutomationLane | None = None,
    mix_lane: AutomationLane | None = None,
    q: float = 1.6,
    order: int = 2,
    hop: int = 512,
) -> AudioBuffer:
    """Click-free time-varying LP/HP/BP filter sweep driven by AutomationLane(s).

    Per-sample RBJ biquad sections (Butterworth pole layout for `order`) with
    coefficients interpolated from log-domain one-pole-smoothed cutoff curves;
    filter state is carried continuously and wet/dry is crossfaded by the
    smoothed mix curve, so sweeps/bypass transitions cannot click or zipper.

    - For `highpass`, cutoffs <= 22 Hz are transparently bypassed.
    - For `lowpass`, cutoffs >= 19500 Hz are transparently bypassed.
    - For `bandpass`, pass both `cutoff_lane` (low edge) and `high_cutoff_lane` (high edge)
      to sweep e.g. narrow radio (600-2200 Hz) to full bandwidth (20-20000 Hz), or omit
      `high_cutoff_lane` to sweep a resonant center frequency with bandwidth `fc / q`.
    - `hop` is accepted for backward compatibility and ignored.
    """
    validate_automated_filter_params(mode=mode)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    n = buf.num_samples
    x = buf.data.astype(np.float64)
    fc_curve = cutoff_lane.evaluate(
        timeline, n, default=20.0 if mode == "highpass" else 20000.0
    )
    hi_curve = (
        high_cutoff_lane.evaluate(timeline, n, default=20000.0)
        if high_cutoff_lane is not None
        else None
    )
    mix_curve = (
        mix_lane.evaluate(timeline, n, default=1.0) if mix_lane is not None else None
    )

    def _one_pole(sig: np.ndarray, tau_ms: float) -> np.ndarray:
        a = float(np.exp(-1.0 / ((tau_ms / 1000.0) * SAMPLE_RATE)))
        zi = signal.lfilter_zi([1.0 - a], [1.0, -a]) * sig[0]
        out, _ = signal.lfilter([1.0 - a], [1.0, -a], sig, zi=zi)
        return out

    def _smooth_fc(fc_arr: np.ndarray) -> np.ndarray:
        return np.exp(_one_pole(np.log(np.clip(fc_arr, 20.0, SAMPLE_RATE * 0.45)), 5.0))

    ord_clamped = max(1, min(4, int(order)))
    # Butterworth section layout: (kind_offset, Q) per section; kind resolved per mode.
    if ord_clamped == 1:
        layout: list[tuple[int, float]] = [
            (3, 0.0)
        ]  # 1-pole placeholder, kind fixed below
    elif ord_clamped == 2:
        layout = [(0, 0.70710678)]
    elif ord_clamped == 3:
        layout = [(3, 0.0), (0, 1.0)]
    else:
        layout = [(0, 0.54119610), (0, 1.30656297)]

    wet_weight = np.clip(mix_curve, 0.0, 1.0) if mix_curve is not None else np.ones(n)
    sections: list[
        tuple[np.ndarray, int, float]
    ] = []  # (fc array, kind, Q); kind 0=LP 1=HP 2=BP

    if mode == "highpass":
        wet_weight = wet_weight * (fc_curve > 22.0)
        fc_s = _smooth_fc(np.clip(fc_curve, 22.0, SAMPLE_RATE * 0.45))
        for kind_off, qv in layout:
            sections.append((fc_s, 4 if kind_off == 3 else 1, qv))
    elif mode == "lowpass":
        wet_weight = wet_weight * (fc_curve < 19500.0)
        fc_s = _smooth_fc(np.clip(fc_curve, 30.0, SAMPLE_RATE * 0.45))
        for kind_off, qv in layout:
            sections.append((fc_s, 3 if kind_off == 3 else 0, qv))
    elif mode == "bandpass":
        if hi_curve is not None:
            wet_weight = wet_weight * ~((fc_curve <= 25.0) & (hi_curve >= 19500.0))
            lo_s = _smooth_fc(np.clip(fc_curve, 25.0, SAMPLE_RATE * 0.42))
            hi_s = _smooth_fc(np.clip(hi_curve, 26.0, SAMPLE_RATE * 0.46))
            hi_s = np.maximum(hi_s, lo_s + 10.0)
            for kind_off, qv in layout:
                sections.append((lo_s, 4 if kind_off == 3 else 1, qv))
                sections.append((hi_s, 3 if kind_off == 3 else 0, qv))
        else:
            c = np.clip(fc_curve, 40.0, SAMPLE_RATE * 0.43)
            bw = c / max(0.35, float(q))
            lo_s = _smooth_fc(np.clip(c - bw * 0.5, 25.0, SAMPLE_RATE * 0.41))
            hi_s = _smooth_fc(np.clip(c + bw * 0.5, 26.0, SAMPLE_RATE * 0.46))
            hi_s = np.maximum(hi_s, lo_s + 10.0)
            for kind_off, qv in layout:
                sections.append((lo_s, 4 if kind_off == 3 else 1, qv))
                sections.append((hi_s, 3 if kind_off == 3 else 0, qv))
    else:
        raise ValueError(f"Unknown automated_filter mode '{mode}'.")

    wet_weight = np.clip(_one_pole(wet_weight.astype(np.float64), 5.0), 0.0, 1.0)

    coeff_arrays = [
        _rbj_section_coeffs(fc_s_, kind, qv) for fc_s_, kind, qv in sections
    ]
    stacked = tuple(np.vstack([c[i] for c in coeff_arrays]) for i in range(5))
    wet = _timevarying_biquad_run(x, stacked)  # type: ignore[arg-type]
    out = x * (1.0 - wet_weight[np.newaxis, :]) + wet * wet_weight[np.newaxis, :]
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def hard_cut(
    buf: AudioBuffer,
    *,
    cut_sec: float | None = None,
    cut_beat: float | None = None,
    timeline: Timeline | None = None,
    fade_ms: float = 15.0,
) -> AudioBuffer:
    """Abruptly cut audio (including reverb/delay tails) to exact digital silence (0.0)."""
    validate_hard_cut_params(
        cut_sec=cut_sec,
        cut_beat=cut_beat,
        timeline=timeline,
        fade_ms=fade_ms,
    )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    n = buf.num_samples
    if cut_beat is not None and timeline is not None:
        c_idx = timeline.beats_to_samples(cut_beat)
    else:
        c_idx = round(float(cut_sec or 0.0) * SAMPLE_RATE)

    c_idx = max(0, min(n, c_idx))
    out = buf.data.copy()
    if c_idx >= n:
        return AudioBuffer(out)

    fade_n = min(n - c_idx, max(0, round(float(fade_ms) * 0.001 * SAMPLE_RATE)))
    if fade_n > 1:
        ramp = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        out[:, c_idx : c_idx + fade_n] *= ramp[np.newaxis, :]
    out[:, c_idx + fade_n :] = 0.0
    return AudioBuffer(out)


def windowed_fx(
    buf: AudioBuffer,
    *,
    start_beat: Annotated[
        float, Param(min=0.0, unit="beats", description="Window start beat")
    ],
    end_beat: Annotated[
        float, Param(min=0.0, unit="beats", description="Window end beat")
    ],
    timeline: Timeline,
    fn: Callable[[AudioBuffer], AudioBuffer],
    fade_ms: Annotated[
        float,
        Param(min=0.0, unit="ms", description="Crossfade duration at window edges"),
    ] = 10.0,
) -> AudioBuffer:
    """Apply `fn` (e.g. an FXChain or effect callable) only within `[start_beat, end_beat)`."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    n = buf.num_samples
    s0 = max(0, min(n, timeline.beats_to_samples(start_beat)))
    s1 = max(s0, min(n, timeline.beats_to_samples(end_beat)))
    if s1 <= s0:
        return AudioBuffer(buf.data.copy())

    wet = fn(buf).pad_or_trim(n).data
    mask = np.zeros(n, dtype=np.float32)
    mask[s0:s1] = 1.0
    fade_n = min((s1 - s0) // 2, max(0, round(float(fade_ms) * 0.001 * SAMPLE_RATE)))
    if fade_n > 1:
        mask[s0 : s0 + fade_n] = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        mask[s1 - fade_n : s1] = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    out = buf.data * (1.0 - mask[np.newaxis, :]) + wet * mask[np.newaxis, :]
    return AudioBuffer(out.astype(np.float32))


def dynamic_eq(
    buf: AudioBuffer,
    *,
    freq_hz: float = 3200.0,
    q: float = 1.4,
    threshold_db: float = -24.0,
    max_cut_db: float = 5.0,
    ratio: float = 3.0,
    attack_ms: float = 8.0,
    release_ms: float = 90.0,
    trigger: AudioBuffer | None = None,
) -> AudioBuffer:
    """Genuine Dynamic EQ: attenuates a target band only when energy exceeds `threshold_db`.

    When ``trigger`` is supplied, the detector is keyed from that external
    sidechain buffer (band-passed at ``freq_hz``/``q``) instead of the input.
    Thus a trigger with no energy in the target band causes zero attenuation
    even when the input itself is loud in that band. Uses a constant-0 dB-peak
    RBJ bandpass detector + subtractive dynamic bell so quiet/untriggered audio
    passes transparently.
    """
    if buf.num_samples == 0 or max_cut_db <= 0.0 or ratio <= 1.0:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    fc = float(np.clip(freq_hz, 30.0, SAMPLE_RATE * 0.45))
    q_val = float(np.clip(q, 0.25, 16.0))
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q_val)

    # Constant 0 dB peak gain bandpass biquad (unity gain & 0 rad phase at freq_hz)
    a0 = 1.0 + alpha
    b = np.array([alpha / a0, 0.0, -alpha / a0], dtype=np.float64)
    a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0], dtype=np.float64)
    band32 = signal.lfilter(b, a, buf.data.astype(np.float64), axis=1).astype(
        np.float32
    )

    if trigger is not None:
        t_arr = trigger.data[:, :n].astype(np.float64)
        if t_arr.shape[1] < n:
            t_arr = np.pad(t_arr, ((0, 0), (0, n - t_arr.shape[1])))
        elif t_arr.shape[1] > n:
            t_arr = t_arr[:, :n]
        detector_band32 = signal.lfilter(b, a, t_arr, axis=1).astype(np.float32)
    else:
        detector_band32 = band32

    # Stereo-linked 1 ms block envelope detector with asymmetric attack/release ballistics
    hop = 48  # 1.0 ms @ 48 kHz
    n_blocks = (n + hop - 1) // hop
    full_blocks = n // hop
    rem = n - full_blocks * hop
    blk_peak = np.empty(n_blocks, dtype=np.float64)
    if full_blocks > 0:
        head = detector_band32[:, : full_blocks * hop].reshape(2, full_blocks, hop)
        blk_peak[:full_blocks] = np.maximum(head.max(axis=2), -head.min(axis=2)).max(
            axis=0
        )
    if rem > 0:
        tail = detector_band32[:, full_blocks * hop :]
        blk_peak[full_blocks] = float(max(tail.max(), -tail.min()))

    dt = hop / float(SAMPLE_RATE)
    att_c = float(np.exp(-dt / max(1e-4, float(attack_ms) * 0.001)))
    rel_c = float(np.exp(-dt / max(1e-4, float(release_ms) * 0.001)))
    env_blk = np.empty(n_blocks, dtype=np.float64)
    cur = 0.0
    for i in range(n_blocks):
        v = float(blk_peak[i])
        if v > cur:
            cur = att_c * cur + (1.0 - att_c) * v
        else:
            cur = rel_c * cur + (1.0 - rel_c) * v
        env_blk[i] = cur

    env_db = 20.0 * np.log10(np.maximum(env_blk, 1e-12))
    over_db = np.maximum(0.0, env_db - float(threshold_db))
    cut_db = np.minimum(float(max_cut_db), over_db * (1.0 - 1.0 / float(ratio)))
    gain_blk = np.power(10.0, -cut_db / 20.0)

    if np.all(gain_blk >= 1.0 - 1e-12):
        return AudioBuffer(buf.data.copy())

    # Interpolate smooth gain reduction curve back to sample rate
    blk_pos = np.arange(n_blocks, dtype=np.float64) * hop + (hop * 0.5)
    cut_sample = (
        1.0 - np.interp(np.arange(n, dtype=np.float64), blk_pos, gain_blk)
    ).astype(np.float32)

    # Subtractive dynamic bell: 0 dB change when g == 1.0, exact bell cut when g < 1.0
    band32 *= cut_sample[np.newaxis, :]
    out = buf.data - band32
    return AudioBuffer(out.astype(np.float32, copy=False))


def _wobble_lp_kernel(x_left, x_right, cutoff, qv, sr):
    n = x_left.shape[0]
    y_left = np.empty(n, dtype=np.float64)
    y_right = np.empty(n, dtype=np.float64)
    xl1 = xl2 = yl1 = yl2 = 0.0
    xr1 = xr2 = yr1 = yr2 = 0.0
    max_f = 0.45 * sr
    for i in range(n):
        f = cutoff[i]
        if f < 60.0:
            f = 60.0
        elif f > max_f:
            f = max_f
        w0 = 2.0 * np.pi * f / sr
        cw = np.cos(w0)
        alpha = np.sin(w0) / (2.0 * qv)
        a0 = 1.0 + alpha
        b0 = ((1.0 - cw) * 0.5) / a0
        b1 = (1.0 - cw) / a0
        b2 = ((1.0 - cw) * 0.5) / a0
        a1 = (-2.0 * cw) / a0
        a2 = (1.0 - alpha) / a0
        xa = x_left[i]
        ya = b0 * xa + b1 * xl1 + b2 * xl2 - a1 * yl1 - a2 * yl2
        y_left[i] = ya
        xl2 = xl1
        xl1 = xa
        yl2 = yl1
        yl1 = ya
        xb = x_right[i]
        yb = b0 * xb + b1 * xr1 + b2 * xr2 - a1 * yr1 - a2 * yr2
        y_right[i] = yb
        xr2 = xr1
        xr1 = xb
        yr2 = yr1
        yr1 = yb
    return y_left, y_right


def _wobble_lp_run(x: np.ndarray, fc: np.ndarray, q_val: float) -> np.ndarray:
    """Per-sample time-varying RBJ lowpass (Direct Form I); state is never reset."""
    kernel = _get_jit_kernel(_wobble_lp_kernel)
    yl, yr = kernel(
        np.ascontiguousarray(x[0], dtype=np.float64),
        np.ascontiguousarray(x[1], dtype=np.float64),
        np.ascontiguousarray(fc, dtype=np.float64),
        float(q_val),
        float(SAMPLE_RATE),
    )
    return np.vstack([yl, yr])


def future_bass_wobble(
    buf: AudioBuffer,
    *,
    segments: Sequence[tuple[float, float, float, str, float, float, float]],
    timeline: Timeline,
    q: Annotated[
        float, Param(min=0.1, unit="Q", description="Low-pass filter resonance Q")
    ] = 1.1,
    hop: Annotated[
        int, Param(min=1, unit="samples", description="Legacy hop parameter (ignored)")
    ] = 64,
) -> AudioBuffer:
    """Tempo-synced future-bass wobble: timbre-only LFO -> lowpass cutoff modulation.

    Proper implementation, following standard synth/DSP practice:

    - A harmonically rich source is swept by a continuous LFO whose phase is
      retriggered at each segment start (segments sit on the beat grid), so
      sweeps land in time. Rates are musical divisions (``rate_beats``).
    - Cutoff is mapped exponentially (log domain) between ``min_cutoff_hz``
      and ``max_cutoff_hz`` (capped at 16 kHz, well below Nyquist), then
      smoothed with a one-pole follower (tau 7 ms) before coefficients are
      computed -- no zipper noise from stepped parameter updates.
    - Coefficients are evaluated per sample and the filter state is carried
      for the whole buffer (never reset); wet/dry is crossfaded with a
      smoothed mask (tau 10 ms), so segment/drop boundaries cannot click.
    - Amplitude modulation is controlled by ``amp_depth`` in ``[0.0, 1.0]``
      (smoothed with the same 7 ms one-pole follower so sweeps stay click-free).
      Pass ``0.0`` for timbre-only filtering.

    Shapes: ``"sine"`` (smooth swell), ``"tri"`` (linear bounce),
    ``"saw_down"`` / ``"saw_up"`` (exponential decay/swell with smootherstep
    attack/release, click-free at the wrap), ``"open"`` (unmodulated).
    ``hop`` is accepted for backward compatibility and ignored.
    """
    n = buf.num_samples
    if n == 0 or not segments:
        return AudioBuffer(buf.data.copy())

    x = buf.data.astype(np.float64, copy=False)
    logfc = np.full(n, np.log(19000.0), dtype=np.float64)
    amp = np.ones(n, dtype=np.float64)
    mask = np.zeros(n, dtype=np.float64)

    def _smootherstep(u: np.ndarray) -> np.ndarray:
        u = np.clip(u, 0.0, 1.0)
        return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)

    for start_b, end_b, rate_b, shape, min_fc, max_fc, amp_depth in segments:
        s0 = max(0, round(timeline.beats_to_seconds(start_b) * SAMPLE_RATE))
        s1 = min(n, round(timeline.beats_to_seconds(end_b) * SAMPLE_RATE))
        if s1 <= s0:
            continue
        lo = max(80.0, float(min_fc))
        hi = min(16000.0, max(lo + 10.0, float(max_fc)))
        if shape == "open" or rate_b <= 0:
            logfc[s0:s1] = np.log(hi)
            amp[s0:s1] = 1.0
            mask[s0:s1] = 1.0
            continue

        t_sec = np.arange(s0, s1, dtype=np.float64) / SAMPLE_RATE
        seg_dur = max(1e-9, (s1 - s0) / SAMPLE_RATE)
        beats = float(start_b) + (t_sec - (s0 / SAMPLE_RATE)) * (
            (float(end_b) - float(start_b)) / seg_dur
        )
        phase = ((beats - float(start_b)) / float(rate_b)) % 1.0

        if shape == "saw_down":
            attack_frac = 0.12
            attack = _smootherstep(phase / attack_frac)
            decay = np.power(
                np.clip((1.0 - phase) / (1.0 - attack_frac), 0.0, 1.0), 1.35
            )
            lfo = np.where(phase < attack_frac, attack, decay)
        elif shape == "saw_up":
            release_start = 0.88
            rise = _smootherstep(phase / release_start)
            release = 1.0 - _smootherstep(
                (phase - release_start) / (1.0 - release_start)
            )
            lfo = np.where(phase < release_start, rise, release)
        elif shape == "tri":
            lfo = 1.0 - np.abs(2.0 * phase - 1.0)
        else:  # "sine"
            lfo = 0.5 - 0.5 * np.cos(2.0 * np.pi * phase)

        log_lo = np.log(lo)
        logfc[s0:s1] = log_lo + lfo * (np.log(hi) - log_lo)
        depth = max(0.0, min(1.0, float(amp_depth)))
        amp[s0:s1] = (1.0 - depth) + depth * lfo
        mask[s0:s1] = 1.0

    def _one_pole(sig: np.ndarray, tau_ms: float) -> np.ndarray:
        a = float(np.exp(-1.0 / ((tau_ms / 1000.0) * SAMPLE_RATE)))
        zi = signal.lfilter_zi([1.0 - a], [1.0, -a]) * sig[0]
        out, _ = signal.lfilter([1.0 - a], [1.0, -a], sig, zi=zi)
        return out

    fc = np.exp(_one_pole(logfc, 7.0))
    amp_env = np.clip(_one_pole(amp, 7.0), 0.0, 1.0)
    wet_mask = np.clip(_one_pole(mask, 10.0), 0.0, 1.0)
    q_val = max(0.5, min(6.0, float(q)))
    wet = _wobble_lp_run(x, fc, q_val)
    out = (
        x * (1.0 - wet_mask[np.newaxis, :]) + wet * wet_mask[np.newaxis, :]
    ) * amp_env[np.newaxis, :]
    return AudioBuffer(out.astype(np.float32, copy=False))


_VALID_CLIPPER_OVERSAMPLE = (1, 2, 4)


def _validate_soft_clipper_params(
    *,
    ceiling_db: float,
    drive_db: float,
    oversample: int,
    mix: float,
) -> tuple[float, float, int, float]:
    if isinstance(oversample, bool) or not isinstance(oversample, (int, np.integer)):
        raise TypeError(
            f"soft_clipper oversample must be 1, 2, or 4, got {oversample!r}"
        )
    os_factor = int(oversample)
    if os_factor not in _VALID_CLIPPER_OVERSAMPLE:
        raise ValueError(
            f"soft_clipper oversample must be 1, 2, or 4, got {oversample!r}"
        )
    ceil_val = float(ceiling_db)
    drive_val = float(drive_db)
    mix_val = float(mix)
    if not (np.isfinite(ceil_val) and np.isfinite(drive_val) and np.isfinite(mix_val)):
        raise ValueError(
            "soft_clipper parameters ceiling_db, drive_db, and mix must be finite"
        )
    return ceil_val, drive_val, os_factor, mix_val


def soft_clipper(
    buf: AudioBuffer,
    *,
    ceiling_db: float = -1.0,
    drive_db: float = 0.0,
    oversample: int = 2,
    mix: float = 1.0,
) -> AudioBuffer:
    """Oversampled tanh soft clipper with configurable ceiling, drive, and wet/dry mix.

    Supports ``oversample`` factors of ``1`` (un-oversampled), ``2`` (2x ``soxr``),
    or ``4`` (4x ``soxr``) to suppress harmonic aliasing above Nyquist.
    """
    ceil_val, drive_val, os_factor, mix_val = _validate_soft_clipper_params(
        ceiling_db=ceiling_db,
        drive_db=drive_db,
        oversample=oversample,
        mix=mix,
    )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    m = float(np.clip(mix_val, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    lin_gain = float(10.0 ** (drive_val / 20.0))
    driven = (buf.data * lin_gain).astype(np.float32)
    ceil_lin = float(10.0 ** (ceil_val / 20.0))
    inv_ceil = np.float32(1.0 / max(1e-6, ceil_lin))
    ceil_f32 = np.float32(ceil_lin)

    if os_factor > 1:
        os_frames = soxr.resample(
            np.ascontiguousarray(driven.T, dtype=np.float32),
            SAMPLE_RATE,
            SAMPLE_RATE * os_factor,
            quality="MQ",
        )
        os_frames *= inv_ceil
        np.tanh(os_frames, out=os_frames)
        os_frames *= ceil_f32
        down = soxr.resample(
            os_frames, SAMPLE_RATE * os_factor, SAMPLE_RATE, quality="MQ"
        )
        wet_buf = AudioBuffer(
            np.ascontiguousarray(down.T, dtype=np.float32)
        ).pad_or_trim(buf.num_samples)
    else:
        wet_arr = driven.copy()
        wet_arr *= inv_ceil
        np.tanh(wet_arr, out=wet_arr)
        wet_arr *= ceil_f32
        wet_buf = AudioBuffer(wet_arr)

    if m >= 1.0:
        return wet_buf
    blended = buf.data.astype(np.float32) * np.float32(1.0 - m) + wet_buf.data.astype(
        np.float32
    ) * np.float32(m)
    return AudioBuffer(blended.astype(np.float32))


@dataclass(frozen=True)
class MultibandBand:
    """Per-band dynamics configuration for :func:`multiband_compressor`."""

    threshold_db: float = -18.0
    ratio: float = 2.0
    attack_ms: float = 10.0
    release_ms: float = 100.0
    makeup_db: float = 0.0
    bypass: bool = False


_MB_BAND_FIELDS = frozenset(
    {"threshold_db", "ratio", "attack_ms", "release_ms", "makeup_db", "bypass"}
)


def _expand_mbc_param(
    value: Any,
    num_bands: int,
    name: str,
    *,
    is_bool: bool = False,
) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = list(value)
        if len(items) != num_bands:
            raise ValueError(
                f"multiband_compressor '{name}' must have {num_bands} values for {num_bands} bands, "
                f"got {len(items)}"
            )
        return [bool(v) if is_bool else float(v) for v in items]
    scalar = bool(value) if is_bool else float(value)
    return [scalar] * num_bands


def _resolve_mbc_config(
    *,
    crossover_hz: Sequence[float],
    bands: Sequence[MultibandBand | Mapping[str, Any]] | None,
    threshold_db: float | Sequence[float],
    ratio: float | Sequence[float],
    attack_ms: float | Sequence[float],
    release_ms: float | Sequence[float],
    makeup_db: float | Sequence[float],
    bypass: bool | Sequence[bool],
    mix: float,
) -> tuple[list[float], list[MultibandBand], float]:
    if isinstance(crossover_hz, (str, bytes)) or not isinstance(crossover_hz, Sequence):
        raise TypeError(
            "multiband_compressor crossover_hz must be a sequence of 1 to 3 frequencies"
        )
    freqs = [float(f) for f in crossover_hz]
    if len(freqs) not in (1, 2, 3):
        raise ValueError(
            f"multiband_compressor supports 2 to 4 bands (1 to 3 crossover frequencies), "
            f"got {len(freqs)} crossover frequencies"
        )
    nyquist = SAMPLE_RATE * 0.5
    for idx, fc in enumerate(freqs):
        if not np.isfinite(fc) or fc <= 0.0 or fc >= nyquist:
            raise ValueError(
                f"multiband_compressor crossover frequencies must be strictly within "
                f"(0, {nyquist:.1f}) Hz, got {freqs}"
            )
        if idx > 0 and fc <= freqs[idx - 1]:
            raise ValueError(
                f"multiband_compressor crossover frequencies must be strictly increasing, got {freqs}"
            )

    mix_val = float(mix)
    if not np.isfinite(mix_val):
        raise ValueError("multiband_compressor mix must be finite")

    num_bands = len(freqs) + 1
    resolved: list[MultibandBand] = []
    if bands is not None:
        if isinstance(bands, (str, bytes)) or not isinstance(bands, Sequence):
            raise TypeError(
                "multiband_compressor bands must be a sequence of band configurations"
            )
        if len(bands) != num_bands:
            raise ValueError(
                f"multiband_compressor expected {num_bands} bands for {len(freqs)} crossovers, "
                f"got {len(bands)}"
            )
        for idx, spec in enumerate(bands):
            if isinstance(spec, MultibandBand):
                band_cfg = spec
            elif isinstance(spec, Mapping):
                unknown = set(spec) - _MB_BAND_FIELDS
                if unknown:
                    raise ValueError(
                        f"multiband_compressor band {idx} has unknown keys: {sorted(unknown)}"
                    )
                band_cfg = MultibandBand(
                    threshold_db=float(spec.get("threshold_db", -18.0)),
                    ratio=float(spec.get("ratio", 2.0)),
                    attack_ms=float(spec.get("attack_ms", 10.0)),
                    release_ms=float(spec.get("release_ms", 100.0)),
                    makeup_db=float(spec.get("makeup_db", 0.0)),
                    bypass=bool(spec.get("bypass", False)),
                )
            else:
                raise TypeError(
                    f"multiband_compressor band {idx} must be a MultibandBand or mapping, "
                    f"got {type(spec).__name__}"
                )
            resolved.append(band_cfg)
    else:
        thresholds = _expand_mbc_param(threshold_db, num_bands, "threshold_db")
        ratios = _expand_mbc_param(ratio, num_bands, "ratio")
        attacks = _expand_mbc_param(attack_ms, num_bands, "attack_ms")
        releases = _expand_mbc_param(release_ms, num_bands, "release_ms")
        makeups = _expand_mbc_param(makeup_db, num_bands, "makeup_db")
        bypasses = _expand_mbc_param(bypass, num_bands, "bypass", is_bool=True)
        for idx in range(num_bands):
            resolved.append(
                MultibandBand(
                    threshold_db=thresholds[idx],
                    ratio=ratios[idx],
                    attack_ms=attacks[idx],
                    release_ms=releases[idx],
                    makeup_db=makeups[idx],
                    bypass=bypasses[idx],
                )
            )

    for idx, b in enumerate(resolved):
        if not (
            np.isfinite(b.threshold_db)
            and np.isfinite(b.ratio)
            and np.isfinite(b.attack_ms)
            and np.isfinite(b.release_ms)
            and np.isfinite(b.makeup_db)
        ):
            raise ValueError(
                f"multiband_compressor band {idx} has non-finite parameter values"
            )
        if b.ratio < 1.0:
            raise ValueError(
                f"multiband_compressor band {idx} ratio must be >= 1.0, got {b.ratio}"
            )
        if b.attack_ms <= 0.0:
            raise ValueError(
                f"multiband_compressor band {idx} attack_ms must be > 0, got {b.attack_ms}"
            )
        if b.release_ms <= 0.0:
            raise ValueError(
                f"multiband_compressor band {idx} release_ms must be > 0, got {b.release_ms}"
            )

    return freqs, resolved, mix_val


def _lr4_split_bands(x: np.ndarray, crossover_hz: Sequence[float]) -> list[np.ndarray]:
    """Split ``x`` into ``len(crossover_hz) + 1`` bands via a telescoping zero-phase LR4 tree.

    Because each split is ``hi = rem - LP4(rem, fc)`` and ``rem = LP4(rem, fc)``,
    the returned bands sum identically to ``x`` with flat magnitude at every crossover.
    """

    def _lr4_lowpass(sig: np.ndarray, fc: float) -> np.ndarray:
        sos = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        if sig.shape[1] > 64:
            return signal.sosfiltfilt(sos, sig, axis=1)
        return signal.sosfilt(sos, sig, axis=1)

    bands_rev: list[np.ndarray] = []
    rem = x
    for fc in reversed(crossover_hz):
        lp = _lr4_lowpass(rem, fc)
        bands_rev.append(rem - lp)
        rem = lp
    bands_rev.append(rem)
    bands_rev.reverse()
    return bands_rev


def _compress_mbc_band(band: np.ndarray, cfg: MultibandBand) -> np.ndarray:
    """Apply stereo-linked downward compression and makeup gain to a single band."""
    if cfg.bypass:
        return band
    has_comp = cfg.ratio > 1.0
    has_makeup = abs(cfg.makeup_db) > 0.0
    if not has_comp and not has_makeup:
        return band

    n = band.shape[1]
    if not has_comp:
        makeup_lin = float(10.0 ** (cfg.makeup_db / 20.0))
        return band * makeup_lin

    # Stereo-linked 1 ms block envelope follower with asymmetric attack/release ballistics.
    hop = 48  # 1.0 ms @ 48 kHz
    n_blocks = (n + hop - 1) // hop
    full_blocks = n // hop
    rem = n - full_blocks * hop
    blk_level = np.empty(n_blocks, dtype=np.float64)
    if full_blocks > 0:
        head = np.abs(band[:, : full_blocks * hop]).reshape(2, full_blocks, hop)
        blk_level[:full_blocks] = head.mean(axis=0).max(axis=1)
    if rem > 0:
        tail = np.abs(band[:, full_blocks * hop :])
        blk_level[full_blocks] = float(tail.mean(axis=0).max())

    dt = hop / float(SAMPLE_RATE)
    att_c = float(np.exp(-dt / max(1e-5, cfg.attack_ms * 0.001)))
    rel_c = float(np.exp(-dt / max(1e-5, cfg.release_ms * 0.001)))
    env_blk = np.empty(n_blocks, dtype=np.float64)
    cur = 0.0
    for i in range(n_blocks):
        v = float(blk_level[i])
        if v > cur:
            cur = att_c * cur + (1.0 - att_c) * v
        else:
            cur = rel_c * cur + (1.0 - rel_c) * v
        env_blk[i] = cur

    env_db = 20.0 * np.log10(np.maximum(env_blk, 1e-12))
    over_db = np.maximum(0.0, env_db - cfg.threshold_db)
    gr_db_blk = -over_db * (1.0 - 1.0 / cfg.ratio) + cfg.makeup_db

    if n_blocks == 1:
        gain = np.full(n, float(10.0 ** (gr_db_blk[0] / 20.0)), dtype=np.float64)
    else:
        centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop
        gr_db = np.interp(np.arange(n, dtype=np.float64), centers, gr_db_blk)
        gain = np.power(10.0, gr_db / 20.0)
    return band * gain[np.newaxis, :]


def multiband_compressor(
    buf: AudioBuffer,
    *,
    crossover_hz: Sequence[float] = (200.0, 4000.0),
    bands: Sequence[MultibandBand | Mapping[str, Any]] | None = None,
    threshold_db: float | Sequence[float] = -18.0,
    ratio: float | Sequence[float] = 2.0,
    attack_ms: float | Sequence[float] = 10.0,
    release_ms: float | Sequence[float] = 100.0,
    makeup_db: float | Sequence[float] = 0.0,
    bypass: bool | Sequence[bool] = False,
    mix: float = 1.0,
) -> AudioBuffer:
    """Parametric 2-to-4-band Linkwitz-Riley (LR4) multiband compressor.

    Splits the input with a telescoping zero-phase LR4 crossover tree at
    ``crossover_hz`` (1 to 3 strictly increasing frequencies below Nyquist),
    compresses each band independently with stereo-linked attack/release
    ballistics and makeup gain, and sums the bands back together.

    When all bands have ``ratio=1.0`` and ``makeup_db=0.0`` (or ``bypass=True``),
    the processor acts as a transparent identity.
    """
    freqs, band_cfgs, mix_val = _resolve_mbc_config(
        crossover_hz=crossover_hz,
        bands=bands,
        threshold_db=threshold_db,
        ratio=ratio,
        attack_ms=attack_ms,
        release_ms=release_ms,
        makeup_db=makeup_db,
        bypass=bypass,
        mix=mix,
    )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    m = float(np.clip(mix_val, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    x = buf.data.astype(np.float64)
    split = _lr4_split_bands(x, freqs)
    wet = np.zeros_like(x)
    for band, cfg in zip(split, band_cfgs, strict=True):
        wet += _compress_mbc_band(band, cfg)

    if m >= 1.0:
        return AudioBuffer(wet.astype(np.float32))
    out = x * (1.0 - m) + wet * m
    return AudioBuffer(out.astype(np.float32))


def _cubic_hermite_read(x: np.ndarray, read_pos: np.ndarray) -> np.ndarray:
    """Vectorized 4-point cubic Hermite fractional-delay interpolation for `(2, N)` audio."""
    n = x.shape[1]
    pos = np.clip(read_pos, 0.0, float(n - 1))
    i1 = np.floor(pos).astype(np.int64)
    frac = pos - i1
    i0 = np.clip(i1 - 1, 0, n - 1)
    i2 = np.clip(i1 + 1, 0, n - 1)
    i3 = np.clip(i1 + 2, 0, n - 1)

    y = np.empty_like(x)
    for ch in range(2):
        p0 = x[ch, i0]
        p1 = x[ch, i1]
        p2 = x[ch, i2]
        p3 = x[ch, i3]
        c0 = p1
        c1 = 0.5 * (p2 - p0)
        c2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
        c3 = 0.5 * (p3 - p0) + 1.5 * (p1 - p2)
        y[ch] = ((c3 * frac + c2) * frac + c1) * frac + c0
    return y


def _tape_delay_kernel(
    x_in: np.ndarray,
    dly: np.ndarray,
    fb_val: float,
    sat_drive: float,
    sat_norm: float,
    lp_a: float,
    hp_a: float,
    buf_size: int,
) -> np.ndarray:
    n = x_in.shape[1]
    y = np.empty((2, n), dtype=np.float64)
    line = np.zeros((2, buf_size), dtype=np.float64)
    lp_state = np.zeros(2, dtype=np.float64)
    hp_prev_in = np.zeros(2, dtype=np.float64)
    hp_prev_out = np.zeros(2, dtype=np.float64)

    for i in range(n):
        w = i % buf_size
        for ch in range(2):
            rp = float(i) - dly[ch, i]
            if rp < 0.0:
                delayed = 0.0
            else:
                i0 = int(np.floor(rp)) % buf_size
                i1 = (i0 + 1) % buf_size
                frac = rp - np.floor(rp)
                delayed = (1.0 - frac) * line[ch, i0] + frac * line[ch, i1]

            # 1-pole LP damping in feedback path
            lp_val = (1.0 - lp_a) * delayed + lp_a * lp_state[ch]
            lp_state[ch] = lp_val

            # 1-pole HP DC/rumble damping in feedback path
            hp_val = hp_a * (hp_prev_out[ch] + lp_val - hp_prev_in[ch])
            hp_prev_in[ch] = lp_val
            hp_prev_out[ch] = hp_val

            # Soft analog tape saturation in feedback loop (keeps high feedback bounded)
            sat_val = np.tanh(hp_val * sat_drive) * sat_norm
            y[ch, i] = sat_val
            line[ch, w] = x_in[ch, i] + fb_val * sat_val
    return y


def tape_delay(
    buf: AudioBuffer,
    *,
    delay_seconds: float = 0.35,
    feedback: float = 0.45,
    wow: float = 0.25,
    flutter: float = 0.15,
    saturation: float = 0.35,
    lp_hz: float = 4800.0,
    hp_hz: float = 160.0,
    mix: float = 0.35,
) -> AudioBuffer:
    """Analog tape echo with dual-LFO wow/flutter, in-loop tape saturation, and LP/HP damping.

    Args:
        buf: Canonical `(2, N)` float32 48 kHz input buffer.
        delay_seconds: Base echo delay time in seconds.
        feedback: Echo feedback in `0.0..0.98` (bounded safely by in-loop tape saturation).
        wow: Slow tape transport pitch warble (~0.55 Hz) in `0.0..1.0`.
        flutter: Fast tape capstan flutter (~6.8 Hz) in `0.0..1.0`.
        saturation: Analog tape head saturation in `0.0..1.0`.
        lp_hz: High-frequency tape damping cutoff in Hz.
        hp_hz: Low-frequency rumble/DC damping cutoff in Hz.
        mix: Dry/wet blend in `0.0..1.0`.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    n = buf.num_samples
    x = buf.data.astype(np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    base_sec = float(np.clip(delay_seconds, 0.01, 2.5))
    fb = float(np.clip(feedback, 0.0, 0.98))
    w_amt = float(np.clip(wow, 0.0, 1.0))
    f_amt = float(np.clip(flutter, 0.0, 1.0))
    sat = float(np.clip(saturation, 0.0, 1.0))

    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # Dual-LFO wow (~0.55 Hz) + flutter (~6.8 Hz) with subtle stereo tape-head phase offset
    wow_excursion = w_amt * 0.004  # up to +/-4.0 ms
    flutter_excursion = f_amt * 0.00065  # up to +/-0.65 ms

    dly_l = (
        base_sec
        + wow_excursion * np.sin(2.0 * np.pi * 0.55 * t)
        + flutter_excursion * np.sin(2.0 * np.pi * 6.8 * t)
    ) * SAMPLE_RATE
    dly_r = (
        base_sec
        + wow_excursion * np.sin(2.0 * np.pi * 0.55 * t + 0.45)
        + flutter_excursion * np.sin(2.0 * np.pi * 6.8 * t + 0.9)
    ) * SAMPLE_RATE
    delays = np.maximum(1.0, np.vstack([dly_l, dly_r]))

    lp_fc = float(np.clip(lp_hz, 300.0, SAMPLE_RATE * 0.45))
    hp_fc = float(np.clip(hp_hz, 20.0, min(lp_fc * 0.5, 4000.0)))
    lp_a = float(np.exp(-2.0 * np.pi * lp_fc / SAMPLE_RATE))
    hp_a = float(np.exp(-2.0 * np.pi * hp_fc / SAMPLE_RATE))

    sat_drive = 1.0 + sat * 3.5
    # Guarantee unity-or-less small-signal loop gain so high feedback saturates warmly without exploding.
    sat_norm = 1.0 / max(1.0, float(np.tanh(sat_drive)))
    if sat_drive * sat_norm > 1.0:
        sat_norm = 1.0 / sat_drive

    buf_size = int(np.ceil(float(delays.max()))) + 4
    kernel = _get_jit_kernel(_tape_delay_kernel)
    wet = kernel(
        np.ascontiguousarray(x, dtype=np.float64),
        np.ascontiguousarray(delays, dtype=np.float64),
        fb,
        sat_drive,
        sat_norm,
        lp_a,
        hp_a,
        buf_size,
    )
    return _wet_dry(x, wet, m)


def rotary_speaker(
    buf: AudioBuffer,
    *,
    speed: Literal["slow", "fast"] | float = "fast",
    horn_rate_hz: float | None = None,
    drum_rate_hz: float | None = None,
    crossover_hz: float = 800.0,
    doppler_depth: float = 0.5,
    am_depth: float = 0.45,
    stereo_width: float = 0.85,
    mix: float = 1.0,
) -> AudioBuffer:
    """Split-band Leslie-style rotary speaker with horn/drum Doppler pitch shift and AM stereo panning.

    Args:
        buf: Canonical `(2, N)` float32 48 kHz input buffer.
        speed: Preset `"slow"` (Chorale) or `"fast"` (Tremolo), or numeric horn speed in Hz.
        horn_rate_hz: Optional explicit high-frequency horn rotation rate in Hz.
        drum_rate_hz: Optional explicit low-frequency drum rotation rate in Hz.
        crossover_hz: Split frequency between bass drum and treble horn in Hz.
        doppler_depth: Fractional-delay Doppler modulation depth in `0.0..1.0`.
        am_depth: Directional microphone amplitude-modulation depth in `0.0..1.0`.
        stereo_width: Stereo microphone phase separation in `0.0..1.0`.
        mix: Dry/wet blend in `0.0..1.0`.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    if isinstance(speed, str):
        sp = speed.strip().lower()
        if sp == "slow":
            default_horn, default_drum = 0.8, 0.65
        elif sp == "fast":
            default_horn, default_drum = 6.2, 5.4
        else:
            raise ValueError(
                f"Unknown rotary_speaker speed '{speed}'. Valid: 'slow', 'fast', or float Hz"
            )
    else:
        default_horn = float(np.clip(float(speed), 0.05, 20.0))
        default_drum = default_horn * 0.85

    h_rate = float(
        np.clip(horn_rate_hz if horn_rate_hz is not None else default_horn, 0.05, 20.0)
    )
    d_rate = float(
        np.clip(drum_rate_hz if drum_rate_hz is not None else default_drum, 0.05, 20.0)
    )
    fc = float(np.clip(crossover_hz, 150.0, 4000.0))
    dopp = float(np.clip(doppler_depth, 0.0, 1.0))
    am = float(np.clip(am_depth, 0.0, 1.0))
    width = float(np.clip(stereo_width, 0.0, 1.0))

    n = buf.num_samples
    x = buf.data.astype(np.float64)
    idx = np.arange(n, dtype=np.float64)
    t = idx / SAMPLE_RATE

    # Split into low (drum) and high (horn) bands
    sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
    drum_band = signal.sosfilt(sos_lp, x, axis=1)
    horn_band = signal.sosfilt(sos_hp, x, axis=1)

    phase_offset = np.pi * 0.5 * width

    # Horn rotor: wider Doppler delay excursion + directional AM panning
    horn_ph_l = 2.0 * np.pi * h_rate * t
    horn_ph_r = horn_ph_l + phase_offset
    horn_base_s = 0.0025 * SAMPLE_RATE
    horn_amp_s = dopp * 0.0012 * SAMPLE_RATE
    horn_rp_l = idx - (horn_base_s + horn_amp_s * np.sin(horn_ph_l))
    horn_rp_r = idx - (horn_base_s + horn_amp_s * np.sin(horn_ph_r))
    horn_wet = np.vstack(
        [
            np.interp(np.clip(horn_rp_l, 0.0, float(n - 1)), idx, horn_band[0]),
            np.interp(np.clip(horn_rp_r, 0.0, float(n - 1)), idx, horn_band[1]),
        ]
    )
    horn_am_l = 1.0 - am * 0.5 * (1.0 - np.cos(horn_ph_l))
    horn_am_r = 1.0 - am * 0.5 * (1.0 - np.cos(horn_ph_r))
    horn_wet[0] *= horn_am_l
    horn_wet[1] *= horn_am_r

    # Drum rotor: gentler Doppler excursion + counter-rotating stereo AM
    drum_ph_l = 2.0 * np.pi * d_rate * t + 0.7
    drum_ph_r = drum_ph_l - phase_offset
    drum_base_s = 0.0018 * SAMPLE_RATE
    drum_amp_s = dopp * 0.0006 * SAMPLE_RATE
    drum_rp_l = idx - (drum_base_s + drum_amp_s * np.sin(drum_ph_l))
    drum_rp_r = idx - (drum_base_s + drum_amp_s * np.sin(drum_ph_r))
    drum_wet = np.vstack(
        [
            np.interp(np.clip(drum_rp_l, 0.0, float(n - 1)), idx, drum_band[0]),
            np.interp(np.clip(drum_rp_r, 0.0, float(n - 1)), idx, drum_band[1]),
        ]
    )
    drum_am_l = 1.0 - (am * 0.7) * 0.5 * (1.0 - np.cos(drum_ph_l))
    drum_am_r = 1.0 - (am * 0.7) * 0.5 * (1.0 - np.cos(drum_ph_r))
    drum_wet[0] *= drum_am_l
    drum_wet[1] *= drum_am_r

    wet = horn_wet + drum_wet
    return _wet_dry(x, wet, m)


def vibrato(
    buf: AudioBuffer,
    *,
    rate_hz: float = 5.5,
    depth_cents: float = 25.0,
    stereo_phase_deg: float = 0.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """LFO-modulated fractional-delay pitch vibrato.

    Args:
        buf: Canonical `(2, N)` float32 48 kHz input buffer.
        rate_hz: LFO modulation rate in Hz.
        depth_cents: Peak pitch deviation in cents (`0.0..200.0`).
        stereo_phase_deg: Right-channel LFO phase offset in degrees for stereo motion.
        mix: Dry/wet blend in `0.0..1.0`.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    m = float(np.clip(mix, 0.0, 1.0))
    cents = float(np.clip(depth_cents, 0.0, 200.0))
    if m <= 0.0 or cents <= 1e-4:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    x = buf.data.astype(np.float64)
    rate = float(np.clip(rate_hz, 0.05, 25.0))
    idx = np.arange(n, dtype=np.float64)
    t = idx / SAMPLE_RATE

    # Peak fractional pitch deviation delta = 2^(cents/1200) - 1 = 2*pi*rate*A
    delta = (2.0 ** (cents / 1200.0)) - 1.0
    amp_sec = min(0.020, delta / (2.0 * np.pi * rate))
    base_sec = amp_sec + 0.002

    ph_r = np.deg2rad(float(stereo_phase_deg))
    dly_l = (base_sec + amp_sec * np.sin(2.0 * np.pi * rate * t)) * SAMPLE_RATE
    dly_r = (base_sec + amp_sec * np.sin(2.0 * np.pi * rate * t + ph_r)) * SAMPLE_RATE

    wet_l = _cubic_hermite_read(np.vstack([x[0], x[0]]), idx - dly_l)[0]
    wet_r = _cubic_hermite_read(np.vstack([x[1], x[1]]), idx - dly_r)[1]
    wet = np.vstack([wet_l, wet_r])
    return _wet_dry(x, wet, m)
