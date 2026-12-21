"""Extended studio FX extended studio FX (all operating on canonical AudioBuffers)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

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
        cycle_sec = note_value_to_seconds(note, float(bpm or 120.0))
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
        dur_n = timeline.beats_to_samples(end_beat_val) - timeline.beats_to_samples(start_b)
    else:
        dur_n = round(float(duration_sec if duration_sec is not None else 0.65) * SAMPLE_RATE)

    s0 = max(0, min(n, s0))
    rem = n - s0
    if rem < 16 or dur_n <= 0:
        return AudioBuffer(buf.data.copy())
    dur_n = max(16, min(rem, dur_n))

    out = buf.data.astype(np.float64).copy()
    idx = np.arange(n, dtype=np.float64)

    # Playback speed decelerates smoothly from 1.0 -> 0.0
    u = np.linspace(0.0, 1.0, dur_n, dtype=np.float64)
    speed = np.power(1.0 - u, max(0.5, float(curve)))
    read_pos = np.clip(s0 + np.cumsum(speed), 0.0, n - 1.0)

    src64 = buf.data.astype(np.float64)
    # Soft analog HF roll-off / anti-aliasing LPF before variable-rate resampling
    aa_sos = signal.butter(2, min(14000.0, SAMPLE_RATE * 0.35), btype="lowpass", fs=SAMPLE_RATE, output="sos")
    src_aa = signal.sosfiltfilt(aa_sos, src64, axis=1)
    stopped_raw = np.vstack([
        np.interp(read_pos, idx, src_aa[0]),
        np.interp(read_pos, idx, src_aa[1]),
    ])
    # Gradual tape-head darkening as playback speed decelerates to 0
    dark_sos = signal.butter(2, 2400.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    stopped_dark = signal.sosfilt(dark_sos, stopped_raw, axis=1)
    darken = np.clip(1.0 - speed, 0.0, 1.0)[np.newaxis, :]
    stopped = stopped_raw * (1.0 - darken) + stopped_dark * darken
    # Click-free fade-out at the final halt
    fade_n = min(dur_n // 3, max(16, round(0.012 * SAMPLE_RATE)))
    stopped[:, -fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float64)[np.newaxis, :]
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
                out[:, resume : resume + fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float64)[
                    np.newaxis, :
                ]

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
    out[:, s0:s1] = src * (1.0 - m) + crushed * m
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
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    n = buf.num_samples
    step_sec = note_value_to_seconds(note, bpm)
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

    - For `highpass`, cutoffs <= 22 Hz are transparently bypassed.
    - For `lowpass`, cutoffs >= 19500 Hz are transparently bypassed.
    - For `bandpass`, pass both `cutoff_lane` (low edge) and `high_cutoff_lane` (high edge)
      to sweep e.g. narrow radio (600-2200 Hz) to full bandwidth (20-20000 Hz), or omit
      `high_cutoff_lane` to sweep a resonant center frequency with bandwidth `fc / q`.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    n = buf.num_samples
    fc_curve = cutoff_lane.evaluate(timeline, n, default=20.0 if mode == "highpass" else 20000.0)
    hi_curve = (
        high_cutoff_lane.evaluate(timeline, n, default=20000.0)
        if high_cutoff_lane is not None
        else None
    )
    mix_curve = mix_lane.evaluate(timeline, n, default=1.0) if mix_lane is not None else None

    out = np.clip(buf.data, -4.0, 4.0).astype(np.float32, copy=True)
    ord_clamped = max(1, min(4, int(order)))
    block_size = max(16, int(hop))
    zi: np.ndarray | None = None
    prev_sos: np.ndarray | None = None
    prev_sos_key: tuple[float, ...] | None = None
    prev_bypass = True

    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        seg_len = end - start
        mid = min(n - 1, start + seg_len // 2)
        m = float(np.clip(mix_curve[mid], 0.0, 1.0)) if mix_curve is not None else 1.0
        fc = float(fc_curve[mid])

        bypass = m <= 1e-4
        if not bypass:
            if (mode == "highpass" and fc <= 22.0) or (mode == "lowpass" and fc >= 19500.0):
                bypass = True
            elif mode == "bandpass" and hi_curve is not None:
                f_hi = float(hi_curve[mid])
                if fc <= 25.0 and f_hi >= 19500.0:
                    bypass = True

        if bypass:
            if not prev_bypass and prev_sos is not None and zi is not None and seg_len > 1:
                xf = min(seg_len, max(128, int(0.005 * SAMPLE_RATE)))
                seg_xf = buf.data[:, start : start + xf].astype(np.float64)
                tail, _ = signal.sosfilt(prev_sos, seg_xf, axis=1, zi=zi)
                ramp = np.linspace(0.0, 1.0, xf, dtype=np.float64)[np.newaxis, :]
                blended = tail * (1.0 - ramp) + seg_xf * ramp
                out[:, start : start + xf] = np.clip(blended, -4.0, 4.0).astype(np.float32)
            zi = None
            prev_sos = None
            prev_sos_key = None
            prev_bypass = True
            continue

        seg = buf.data[:, start:end].astype(np.float64)
        if mode == "highpass":
            c = float(np.clip(fc, 22.0, SAMPLE_RATE * 0.45))
            sos_key: tuple[float, ...] = (c,)
            if prev_sos is not None and prev_sos_key == sos_key:
                sos = prev_sos
            else:
                sos = signal.butter(ord_clamped, c, btype="highpass", fs=SAMPLE_RATE, output="sos")
        elif mode == "lowpass":
            c = float(np.clip(fc, 30.0, SAMPLE_RATE * 0.45))
            sos_key = (c,)
            if prev_sos is not None and prev_sos_key == sos_key:
                sos = prev_sos
            else:
                sos = signal.butter(ord_clamped, c, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        elif mode == "bandpass":
            if hi_curve is not None:
                lo = float(np.clip(fc, 25.0, SAMPLE_RATE * 0.42))
                hi = float(np.clip(float(hi_curve[mid]), lo + 40.0, SAMPLE_RATE * 0.46))
            else:
                c = float(np.clip(fc, 40.0, SAMPLE_RATE * 0.43))
                bw = c / max(0.35, float(q))
                lo = float(np.clip(c - bw * 0.5, 25.0, SAMPLE_RATE * 0.41))
                hi = float(np.clip(c + bw * 0.5, lo + 40.0, SAMPLE_RATE * 0.46))
            sos_key = (lo, hi)
            if prev_sos is not None and prev_sos_key == sos_key:
                sos = prev_sos
            else:
                sos = signal.butter(
                    ord_clamped, [lo, hi], btype="bandpass", fs=SAMPLE_RATE, output="sos"
                )
        else:
            raise ValueError(f"Unknown automated_filter mode '{mode}'.")

        if zi is None or zi.shape[0] != sos.shape[0]:
            base_zi = signal.sosfilt_zi(sos)
            zi = np.stack([base_zi * seg[0, 0], base_zi * seg[1, 0]], axis=1)
        wet, zi = signal.sosfilt(sos, seg, axis=1, zi=zi)
        prev_sos = sos
        prev_sos_key = sos_key
        proc = seg * (1.0 - m) + wet * m
        if prev_bypass and seg_len > 1:
            xf = min(seg_len, 32)
            ramp = np.linspace(0.0, 1.0, xf, dtype=np.float64)[np.newaxis, :]
            proc[:, :xf] = seg[:, :xf] * (1.0 - ramp) + proc[:, :xf] * ramp
        prev_bypass = False
        out[:, start:end] = np.clip(proc, -4.0, 4.0).astype(np.float32)

    return AudioBuffer(out)


def hard_cut(
    buf: AudioBuffer,
    *,
    cut_sec: float | None = None,
    cut_beat: float | None = None,
    timeline: Timeline | None = None,
    fade_ms: float = 15.0,
) -> AudioBuffer:
    """Abruptly cut audio (including reverb/delay tails) to exact digital silence (0.0)."""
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
    start_beat: float,
    end_beat: float,
    timeline: Timeline,
    fn: Callable[[AudioBuffer], AudioBuffer],
    fade_ms: float = 10.0,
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
    band32 = signal.lfilter(b, a, buf.data.astype(np.float64), axis=1).astype(np.float32)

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
        blk_peak[:full_blocks] = np.maximum(
            head.max(axis=2), -head.min(axis=2)
        ).max(axis=0)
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
    cut_sample = (1.0 - np.interp(np.arange(n, dtype=np.float64), blk_pos, gain_blk)).astype(
        np.float32
    )

    # Subtractive dynamic bell: 0 dB change when g == 1.0, exact bell cut when g < 1.0
    band32 *= cut_sample[np.newaxis, :]
    out = buf.data - band32
    return AudioBuffer(out.astype(np.float32, copy=False))


def future_bass_wobble(
    buf: AudioBuffer,
    *,
    segments: Sequence[tuple[float, float, float, str, float, float, float]],
    timeline: Timeline,
    q: float = 1.1,
    hop: int = 64,
) -> AudioBuffer:
    """Tempo-synced Future Bass LFO filter + amplitude swell processor.

    Each segment is ``(start_beat, end_beat, rate_beats, shape, min_cutoff_hz, max_cutoff_hz, amp_depth)``:
    - ``shape``: ``"saw_down"`` (punchy pluck/swell), ``"saw_up"`` (reverse swell),
      ``"sine"`` (smooth wub), ``"tri"`` (bouncy), or ``"open"`` (unmodulated).
    - ``amp_depth`` in ``[0.0, 1.0]`` controls volume modulation depth.
    """
    n = buf.num_samples
    if n == 0 or not segments:
        return AudioBuffer(buf.data.copy())

    x = buf.data.astype(np.float64, copy=False)
    cutoff_per_sample = np.full(n, 20000.0, dtype=np.float64)
    amp_per_sample = np.ones(n, dtype=np.float64)
    active_mask = np.zeros(n, dtype=np.float64)

    for start_b, end_b, rate_b, shape, min_fc, max_fc, amp_depth in segments:
        s0 = max(0, round(timeline.beats_to_seconds(start_b) * SAMPLE_RATE))
        s1 = min(n, round(timeline.beats_to_seconds(end_b) * SAMPLE_RATE))
        if s1 <= s0:
            continue
        s1 - s0
        if shape == "open" or rate_b <= 0:
            cutoff_per_sample[s0:s1] = float(max_fc)
            amp_per_sample[s0:s1] = 1.0
            active_mask[s0:s1] = 1.0
            continue

        # Compute beat position across segment
        t_sec = np.arange(s0, s1, dtype=np.float64) / SAMPLE_RATE
        # Linear beat interpolation across segment (exact for constant BPM, smooth for tempo maps)
        b0 = float(start_b)
        b1 = float(end_b)
        seg_dur = max(1e-9, (s1 - s0) / SAMPLE_RATE)
        beats = b0 + (t_sec - (s0 / SAMPLE_RATE)) * ((b1 - b0) / seg_dur)
        phase = ((beats - b0) / float(rate_b)) % 1.0

        if shape == "saw_down":
            # Crisp 6% attack ramp into exponential decay (classic future bass swell)
            lfo = np.where(phase < 0.06, phase / 0.06, np.power(1.0 - (phase - 0.06) / 0.94, 1.35))
        elif shape == "saw_up":
            # Reverse swell with 6% anti-click release
            lfo = np.where(phase < 0.94, np.power(phase / 0.94, 1.35), (1.0 - phase) / 0.06)
        elif shape == "tri":
            lfo = 1.0 - np.abs(2.0 * phase - 1.0)
        else:  # "sine"
            lfo = 0.5 - 0.5 * np.cos(2.0 * np.pi * phase)

        # Log-frequency interpolation for musical cutoff sweep
        lo = max(80.0, float(min_fc))
        hi = min(19500.0, max(lo + 10.0, float(max_fc)))
        fc = lo * np.power(hi / lo, lfo)
        depth = max(0.0, min(1.0, float(amp_depth)))
        amp = (1.0 - depth) + depth * lfo

        cutoff_per_sample[s0:s1] = fc
        amp_per_sample[s0:s1] = amp
        active_mask[s0:s1] = 1.0

    # Smooth amplitude & cutoff envelopes (4 ms) to guarantee zero clicks at segment edges
    win = max(1, round(0.004 * SAMPLE_RATE))
    if win > 1 and n > win:
        kernel = np.ones(win, dtype=np.float64) / win
        amp_per_sample = np.convolve(amp_per_sample, kernel, mode="same")
        active_mask = np.convolve(active_mask, kernel, mode="same")
        cutoff_per_sample = np.convolve(cutoff_per_sample, kernel, mode="same")

    # Hop-based stateful 2nd-order resonant lowpass filter
    hop_sz = max(64, int(hop))
    nyq = 0.5 * SAMPLE_RATE
    out_l = np.empty(n, dtype=np.float64)
    out_r = np.empty(n, dtype=np.float64)
    zi_l: np.ndarray | None = None
    zi_r: np.ndarray | None = None
    q_val = max(0.5, min(6.0, float(q)))

    for pos in range(0, n, hop_sz):
        end = min(n, pos + hop_sz)
        mid = (pos + end) // 2
        fc_blk = float(cutoff_per_sample[mid])
        act = float(active_mask[mid])
        if act < 1e-4 or fc_blk >= 19200.0:
            out_l[pos:end] = x[0, pos:end]
            out_r[pos:end] = x[1, pos:end]
            zi_l = None
            zi_r = None
            continue

        # 2nd-order RBJ resonant lowpass biquad
        w0 = 2.0 * np.pi * min(nyq * 0.92, max(60.0, fc_blk)) / SAMPLE_RATE
        cos_w = np.cos(w0)
        alpha = np.sin(w0) / (2.0 * q_val)
        b0 = (1.0 - cos_w) * 0.5
        b1 = 1.0 - cos_w
        b2 = (1.0 - cos_w) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w
        a2 = 1.0 - alpha
        sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
        if zi_l is None:
            zi_l = signal.sosfilt_zi(sos) * x[0, pos]
            zi_r = signal.sosfilt_zi(sos) * x[1, pos]
        yl, zi_l = signal.sosfilt(sos, x[0, pos:end], zi=zi_l)
        yr, zi_r = signal.sosfilt(sos, x[1, pos:end], zi=zi_r)
        # Blend with dry via active_mask for seamless boundary transitions
        m = active_mask[pos:end]
        out_l[pos:end] = x[0, pos:end] * (1.0 - m) + yl * m
        out_r[pos:end] = x[1, pos:end] * (1.0 - m) + yr * m

    out = np.vstack([out_l, out_r]) * amp_per_sample[np.newaxis, :]
    return AudioBuffer(out.astype(np.float32, copy=False))
