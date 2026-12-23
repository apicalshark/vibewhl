"""Clean-room SSL/Harrison-style console channel/bus strip (Phase 2C).

Pure NumPy/SciPy implementation operating on canonical stereo ``(2, N)``
float32 :class:`AudioBuffer` at 48 kHz: HPF/LPF, four-band musical parametric
EQ, VCA-style compressor, and optional subtle transformer warmth.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.fx.oversample import oversampled_process, validate_oversample
from vibewhl.fx.validation import (
    MAX_THRESHOLD_DB,
    MIN_THRESHOLD_DB,
    validate_db,
    validate_finite,
    validate_hz,
    validate_non_negative,
    validate_positive,
    validate_range,
    validate_ratio,
    validate_time,
)


def _biquad_peak(freq_hz: float, q: float, gain_db: float) -> np.ndarray:
    """RBJ peaking-EQ biquad coefficients ``[b0, b1, b2, a0, a1, a2]``."""
    fc = float(np.clip(freq_hz, 20.0, SAMPLE_RATE * 0.45))
    q_val = max(0.1, float(q))
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    alpha = np.sin(w0) / (2.0 * q_val)
    cos_w0 = np.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array(
        [b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64
    )


def _biquad_shelf(freq_hz: float, gain_db: float, *, high: bool) -> np.ndarray:
    """RBJ low/high shelving biquad with slope 1.0."""
    fc = float(np.clip(freq_hz, 20.0, SAMPLE_RATE * 0.45))
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / 2.0 * np.sqrt((a + 1.0 / a) * (1.0 / 1.0 - 1.0) + 2.0)
    # Standard slope S=1 -> alpha = sin(w0)/2 * sqrt(2). RBJ uses:
    two_sqrt_a_alpha = 2.0 * np.sqrt(a) * alpha
    if not high:
        b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)
        b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)
        a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha
    else:
        b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
        b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
        a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array(
        [b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64
    )


def _apply_biquad(data: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    if (
        abs(coeffs[0] - 1.0) < 1e-12
        and abs(coeffs[1]) < 1e-12
        and abs(coeffs[2]) < 1e-12
    ):
        return data
    if (
        abs(coeffs[0] - coeffs[3]) < 1e-12
        and abs(coeffs[1] - coeffs[4]) < 1e-12
        and abs(coeffs[2] - coeffs[5]) < 1e-12
    ):
        return data
    return signal.lfilter(coeffs[:3], coeffs[3:6], data, axis=1)


def _vca_gain_curve(
    data: np.ndarray,
    *,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    knee_db: float = 6.0,
) -> np.ndarray:
    """Return a sample-rate linear gain curve for a stereo-linked VCA compressor."""
    n = data.shape[1]
    if n == 0 or ratio <= 1.0:
        return np.ones(n, dtype=np.float64)
    hop = 48  # 1 ms
    n_blocks = (n + hop - 1) // hop
    pad_len = n_blocks * hop - n
    abs_sig = np.maximum(np.abs(data[0]), np.abs(data[1])).astype(np.float64)
    if pad_len:
        abs_sig = np.pad(abs_sig, (0, pad_len))
    blk_peak = abs_sig.reshape(n_blocks, hop).max(axis=1)

    dt = hop / float(SAMPLE_RATE)
    att = float(np.exp(-dt / max(1e-6, float(attack_ms) * 0.001)))
    rel = float(np.exp(-dt / max(1e-6, float(release_ms) * 0.001)))
    env = 0.0
    gain_db_blk = np.empty(n_blocks, dtype=np.float64)
    slope = 1.0 - 1.0 / float(ratio)
    knee = max(0.0, float(knee_db))

    for i in range(n_blocks):
        v = float(blk_peak[i])
        if v > env:
            env = att * env + (1.0 - att) * v
        else:
            env = rel * env + (1.0 - rel) * v
        lvl_db = 20.0 * np.log10(max(env, 1e-12))
        over = lvl_db - float(threshold_db)
        if knee > 0.0 and abs(over) < knee * 0.5:
            # Soft knee quadratic interpolation.
            gr_db = -slope * ((over + knee * 0.5) ** 2) / (2.0 * knee)
        elif over > 0.0:
            gr_db = -slope * over
        else:
            gr_db = 0.0
        gain_db_blk[i] = gr_db

    centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop
    gain_db = np.interp(np.arange(n, dtype=np.float64), centers, gain_db_blk)
    return np.power(10.0, gain_db / 20.0)


def console_strip(
    buf: AudioBuffer,
    *,
    hpf_hz: Annotated[
        float,
        Param(min=20.0, max=21600.0, unit="Hz", description="High-pass filter cutoff"),
    ] = 20.0,
    lpf_hz: Annotated[
        float,
        Param(min=20.0, max=21600.0, unit="Hz", description="Low-pass filter cutoff"),
    ] = 20000.0,
    low_db: Annotated[float, Param(unit="dB", description="Low shelf EQ gain")] = 0.0,
    low_mid_db: Annotated[
        float, Param(unit="dB", description="Low-mid peaking EQ gain")
    ] = 0.0,
    high_mid_db: Annotated[
        float, Param(unit="dB", description="High-mid peaking EQ gain")
    ] = 0.0,
    high_db: Annotated[float, Param(unit="dB", description="High shelf EQ gain")] = 0.0,
    low_hz: Annotated[
        float,
        Param(min=20.0, max=21600.0, unit="Hz", description="Low shelf frequency"),
    ] = 80.0,
    low_mid_hz: Annotated[
        float,
        Param(min=20.0, max=21600.0, unit="Hz", description="Low-mid band frequency"),
    ] = 250.0,
    high_mid_hz: Annotated[
        float,
        Param(min=20.0, max=21600.0, unit="Hz", description="High-mid band frequency"),
    ] = 2500.0,
    high_hz: Annotated[
        float,
        Param(min=20.0, max=21600.0, unit="Hz", description="High shelf frequency"),
    ] = 10000.0,
    low_mid_q: Annotated[
        float, Param(min=0.1, unit="Q", description="Low-mid peaking Q")
    ] = 0.9,
    high_mid_q: Annotated[
        float, Param(min=0.1, unit="Q", description="High-mid peaking Q")
    ] = 1.1,
    threshold_db: Annotated[
        float, Param(unit="dB", description="VCA compressor threshold")
    ] = -18.0,
    ratio: Annotated[
        float, Param(min=1.0, unit="ratio", description="VCA compressor ratio")
    ] = 2.0,
    attack_ms: Annotated[
        float, Param(min=0.0, unit="ms", description="VCA compressor attack time")
    ] = 10.0,
    release_ms: Annotated[
        float, Param(min=0.0, unit="ms", description="VCA compressor release time")
    ] = 100.0,
    knee_db: Annotated[
        float, Param(min=0.0, unit="dB", description="Soft-knee width")
    ] = 6.0,
    makeup_db: Annotated[
        float, Param(unit="dB", description="Post-compressor makeup gain")
    ] = 0.0,
    warmth: Annotated[
        float,
        Param(
            min=-1.0,
            max=1.0,
            unit="ratio",
            description="Console harmonic warmth/saturation",
        ),
    ] = 0.0,
    mix: Annotated[
        float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet strip mix")
    ] = 1.0,
    oversample: Annotated[
        int, Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor")
    ] = 4,
) -> AudioBuffer:
    """Clean-room SSL/Harrison-style channel/bus strip.

    Signal path: HPF -> LPF -> four-band EQ -> stereo VCA compressor ->
    makeup gain -> optional transformer warmth. Set ``ratio=1.0`` and all
    EQ/warmth to zero, ``hpf_hz <= 20``, ``lpf_hz >= 20000``, and
    ``makeup_db=0`` for a unity-gain configuration. Use ``mix=0`` for a
    guaranteed dry bypass.
    """
    factor = validate_oversample(oversample)
    hpf_hz = validate_hz("hpf_hz", hpf_hz, allow_zero=True)
    lpf_hz = validate_hz("lpf_hz", lpf_hz, allow_zero=False)
    low_db = validate_db("low_db", low_db)
    low_mid_db = validate_db("low_mid_db", low_mid_db)
    high_mid_db = validate_db("high_mid_db", high_mid_db)
    high_db = validate_db("high_db", high_db)
    low_hz = validate_hz("low_hz", low_hz)
    low_mid_hz = validate_hz("low_mid_hz", low_mid_hz)
    high_mid_hz = validate_hz("high_mid_hz", high_mid_hz)
    high_hz = validate_hz("high_hz", high_hz)
    low_mid_q = validate_positive("low_mid_q", low_mid_q)
    high_mid_q = validate_positive("high_mid_q", high_mid_q)
    threshold_db = validate_db(
        "threshold_db", threshold_db, min_db=MIN_THRESHOLD_DB, max_db=MAX_THRESHOLD_DB
    )
    ratio = validate_ratio("ratio", ratio)
    attack_ms = validate_time("attack_ms", attack_ms, allow_zero=False, unit="ms")
    release_ms = validate_time("release_ms", release_ms, allow_zero=False, unit="ms")
    knee_db = validate_non_negative("knee_db", knee_db, unit="dB")
    makeup_db = validate_db("makeup_db", makeup_db)
    warmth = validate_finite("warmth", warmth)
    mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if mix <= 0.0:
        return AudioBuffer(buf.data.copy())
    dry = buf.data.astype(np.float64)
    x = dry.copy()

    if float(hpf_hz) > 20.0:
        sos_hp = signal.butter(
            2,
            min(float(hpf_hz), SAMPLE_RATE * 0.45),
            btype="high",
            fs=SAMPLE_RATE,
            output="sos",
        )
        x = signal.sosfilt(sos_hp, x, axis=1)
    if float(lpf_hz) < 20000.0:
        sos_lp = signal.butter(
            2,
            max(20.0, min(float(lpf_hz), SAMPLE_RATE * 0.45)),
            btype="low",
            fs=SAMPLE_RATE,
            output="sos",
        )
        x = signal.sosfilt(sos_lp, x, axis=1)

    # Four-band musical EQ: low shelf, two parametric bells, high shelf.
    if abs(float(low_db)) > 1e-9:
        x = _apply_biquad(x, _biquad_shelf(low_hz, low_db, high=False))
    if abs(float(low_mid_db)) > 1e-9:
        x = _apply_biquad(x, _biquad_peak(low_mid_hz, low_mid_q, low_mid_db))
    if abs(float(high_mid_db)) > 1e-9:
        x = _apply_biquad(x, _biquad_peak(high_mid_hz, high_mid_q, high_mid_db))
    if abs(float(high_db)) > 1e-9:
        x = _apply_biquad(x, _biquad_shelf(high_hz, high_db, high=True))

    # VCA compressor.
    if float(ratio) > 1.0 and np.max(np.abs(x)) > 1e-12:
        gain = _vca_gain_curve(
            x,
            threshold_db=threshold_db,
            ratio=ratio,
            attack_ms=attack_ms,
            release_ms=release_ms,
            knee_db=knee_db,
        )
        x = x * gain[np.newaxis, :]

    if abs(float(makeup_db)) > 1e-9:
        x = x * (10.0 ** (float(makeup_db) / 20.0))

    # Subtle transformer warmth: asymmetric soft saturation blended by SIGNED amount
    # (negative warmth extrapolates away from the saturated path, i.e. cooler/cleaner;
    # the old abs() made warmth=-1 identical to +1). Drive follows |amount|.
    has_warmth = abs(float(warmth)) > 1e-9
    if has_warmth:
        amount = float(np.clip(float(warmth), -1.0, 1.0))
        drive = 1.0 + 2.0 * abs(amount)

        def _warmth_curve(sig: np.ndarray) -> np.ndarray:
            driven = sig * drive
            # Keep small-signal slope unchanged while introducing 2nd/3rd harmonics.
            return (
                np.tanh(driven + 0.08 * abs(amount) * np.tanh(driven * driven)) / drive
            )

        wet = oversampled_process(x, _warmth_curve, oversample=factor)
        x = (1.0 - amount) * x + amount * wet

    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    m = float(np.clip(float(mix), 0.0, 1.0))
    if m < 1.0:
        x = (1.0 - m) * dry + m * x
    if has_warmth:
        # Remove DC introduced by asymmetric waveshaping with a LOCAL causal 10 Hz
        # highpass post-blend so dry/wet mixing stays phase-aligned at sub-bass
        # frequencies, plus a capped (<=5e-4) trim of the blocker settling residue.
        sos_hp = signal.butter(1, 10.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
        x = signal.sosfilt(sos_hp, x, axis=1)
        x = x - np.clip(np.mean(x, axis=1, keepdims=True), -5e-4, 5e-4)
    return AudioBuffer(x.astype(np.float32))
