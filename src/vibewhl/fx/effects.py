"""Extended studio FX extended studio FX (all operating on canonical AudioBuffers)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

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


def note_value_to_seconds(note: str, bpm: float) -> float:
    """Convert musical note duration string (e.g. ``'8n.'``, ``'16n'``) to seconds at `bpm`."""
    key = note.strip().lower()
    if key not in _NOTE_BEATS:
        valid = ", ".join(sorted(_NOTE_BEATS))
        raise ValueError(f"Unknown note value '{note}'. Valid: {valid}")
    return _NOTE_BEATS[key] * (60.0 / float(bpm))


def _wet_dry(dry: np.ndarray, wet: np.ndarray, mix: float) -> AudioBuffer:
    m = float(np.clip(mix, 0.0, 1.0))
    out = dry * (1.0 - m) + wet * m
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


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

    wet = np.zeros_like(x)
    for ch in range(2):
        phase_off = 0.0 if ch == 0 else np.pi * 0.5
        d_samples = base_s + amp_s * 0.5 * (1.0 + np.sin(2.0 * np.pi * rate_hz * t + phase_off))
        read_pos = np.clip(idx - d_samples, 0.0, n - 1.0)
        delayed = np.interp(read_pos, idx, x[ch])
        # Second-order feedback pass (vectorized approximation, exact for moderate fb)
        if abs(fb) > 1e-4:
            delayed2 = np.interp(np.clip(read_pos - d_samples, 0.0, n - 1.0), idx, x[ch])
            delayed = delayed + fb * delayed2
        wet[ch] = delayed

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
    lp_hz = float(np.clip(2500.0 + float(np.clip(tone, 0.0, 1.0)) * 9000.0, 400.0, 18000.0))
    sos_hp = signal.butter(2, 110.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    sos_lp = signal.butter(4, lp_hz, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    wet = signal.sosfilt(sos_lp, signal.sosfilt(sos_hp, wet, axis=1), axis=1)

    # 3. Envelope-followed deterministic pink vinyl hiss (silent when input is silent)
    nz_amt = float(np.clip(noise, 0.0, 1.0))
    if nz_amt > 1e-4:
        rng = np.random.default_rng(seed)
        white = rng.uniform(-1.0, 1.0, size=(2, n))
        # Pink-ish filter + 1800 Hz highpass
        sos_nz = signal.butter(2, [1800.0, 9500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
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
    low = signal.sosfilt(sos, x, axis=1)
    boost = float(10.0 ** (gain_db / 20.0)) - 1.0
    drv = max(0.5, float(ratio))
    shaped = np.tanh(low * drv) / np.tanh(drv)
    out = x + shaped * boost
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def waveshaper(
    buf: AudioBuffer,
    *,
    drive: float = 0.5,
    mode: Literal["tanh", "fold", "hard", "asym"] = "tanh",
    mix: float = 1.0,
) -> AudioBuffer:
    """waveshaper non-linear transfer function distortion."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    x = buf.data.astype(np.float64)
    g = 1.0 + float(np.clip(drive, 0.0, 2.0)) * 8.0
    if mode == "tanh":
        wet = np.tanh(x * g) / np.tanh(g)
    elif mode == "fold":
        wet = np.sin(x * g * np.pi * 0.5)
    elif mode == "hard":
        wet = np.clip(x * g, -1.0, 1.0)
    elif mode == "asym":
        wet = np.where(x >= 0.0, np.tanh(x * g), np.tanh(x * g * 0.5) * 0.85)
    else:
        raise ValueError(f"Unknown waveshaper mode '{mode}'.")
    return _wet_dry(x, wet, mix)


def slew_distortion(
    buf: AudioBuffer,
    *,
    max_slew: float = 0.15,
    drive: float = 1.5,
    mix: float = 1.0,
) -> AudioBuffer:
    """slew distortion: slew-rate limiting distortion."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    x = buf.data.astype(np.float64)
    driven = x * float(max(0.1, drive))
    lim = float(np.clip(max_slew, 0.002, 2.0))
    # Approximate slew limiting via difference clipping + leaky integration
    diffs = np.diff(driven, axis=1, prepend=driven[:, :1])
    clamped_diffs = np.clip(diffs, -lim, lim)
    wet = signal.lfilter([1.0], [1.0, -0.995], clamped_diffs, axis=1)
    peak = float(np.max(np.abs(wet)))
    if peak > 1.0:
        wet /= peak
    return _wet_dry(x, wet, mix)


def lomm(
    buf: AudioBuffer,
    *,
    depth: float = 0.5,
    low_hz: float = 200.0,
    high_hz: float = 2500.0,
    up_ratio: float = 4.0,
    down_ratio: float = 4.0,
) -> AudioBuffer:
    """multiband dynamics (upward/downward 3-band upward/downward multiband dynamics processor)."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    x = buf.data.astype(np.float64)
    f_lo = float(np.clip(low_hz, 50.0, 800.0))
    f_hi = float(np.clip(high_hz, f_lo * 2.0, 12000.0))

    sos_lo = signal.butter(2, f_lo, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_hi = signal.butter(2, f_hi, btype="highpass", fs=SAMPLE_RATE, output="sos")
    b_lo = signal.sosfilt(sos_lo, x, axis=1)
    b_hi = signal.sosfilt(sos_hi, x, axis=1)
    b_mid = x - b_lo - b_hi

    env_sos = signal.butter(1, 25.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    up_r = max(1.0, float(up_ratio))
    dn_r = max(1.0, float(down_ratio))

    def _ott_band(band: np.ndarray, up_thresh: float = 0.08, dn_thresh: float = 0.35) -> np.ndarray:
        env = np.maximum(1e-5, signal.sosfilt(env_sos, np.abs(band), axis=1))
        gain = np.ones_like(env)
        # Downward compression above dn_thresh
        above = env > dn_thresh
        gain[above] = (dn_thresh + (env[above] - dn_thresh) / dn_r) / env[above]
        # Upward compression below up_thresh (gated above -54 dB to avoid noise floor blowup)
        below = (env < up_thresh) & (env > 0.002)
        target_up = env[below] + (up_thresh - env[below]) * (1.0 - 1.0 / up_r)
        gain[below] = np.minimum(4.0, target_up / env[below])
        return band * gain

    wet = _ott_band(b_lo) + _ott_band(b_mid) + _ott_band(b_hi)
    return _wet_dry(x, wet, depth)


def dispersion(
    buf: AudioBuffer,
    *,
    freq_hz: float = 800.0,
    stages: int = 8,
    amount: float = 0.7,
) -> AudioBuffer:
    """allpass dispersion: cascaded allpass phase disperser for punchy sci-fi/bass transients."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    fc = float(np.clip(freq_hz, 40.0, SAMPLE_RATE * 0.45))
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    # First-order allpass coefficient
    a_coeff = float((np.tan(w0 * 0.5) - 1.0) / (np.tan(w0 * 0.5) + 1.0)) * float(
        np.clip(amount, 0.0, 0.99)
    )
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
    t = np.arange(buf.num_samples, dtype=np.float64) / SAMPLE_RATE
    analytic = signal.hilbert(x, axis=1)
    shifted = np.real(analytic * np.exp(1j * 2.0 * np.pi * float(shift_hz) * t)[np.newaxis, :])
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
        if 0 < d_n < n:
            # Subtle stereo alternation across taps
            g_l = float(g) * (1.0 if idx_t % 2 == 0 else 0.7)
            g_r = float(g) * (0.7 if idx_t % 2 == 0 else 1.0)
            wet[0, d_n:] += x[0, :-d_n] * g_l
            wet[1, d_n:] += x[1, :-d_n] * g_r
    return _wet_dry(x, wet, mix)
