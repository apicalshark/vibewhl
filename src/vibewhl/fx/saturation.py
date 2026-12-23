"""Clean-room 4-band Linkwitz-Riley multiband saturator (Phase 2C)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal

import numpy as np
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.fx.oversample import oversampled_process, validate_oversample
from vibewhl.fx.validation import (
    validate_drive_db,
    validate_finite,
    validate_range,
)

MULTIBAND_SATURATOR_STYLES: frozenset[str] = frozenset(
    {"tube", "tape", "transistor", "fuzz"}
)


def validate_multiband_saturator_params(
    *,
    crossover_hz: Sequence[float] = (120.0, 800.0, 4000.0),
    style: str = "tube",
    oversample: int = 2,
) -> tuple[list[float], str]:
    """Validate ``multiband_saturator`` crossover frequencies, style, and oversample factor."""
    style_key = str(style).strip().lower()
    if style_key not in MULTIBAND_SATURATOR_STYLES:
        raise ValueError(
            f"Unknown multiband_saturator style '{style}'. Valid: tube, tape, transistor, fuzz"
        )
    freqs = [float(f) for f in crossover_hz]
    if len(freqs) != 3:
        raise ValueError(
            f"multiband_saturator requires exactly 3 crossover frequencies, got {len(freqs)}"
        )
    if not (20.0 <= freqs[0] < freqs[1] < freqs[2] < SAMPLE_RATE * 0.45):
        raise ValueError(
            f"crossover_hz must be strictly ascending in 20 Hz..Nyquist, got {freqs}"
        )
    if int(oversample) < 1:
        raise ValueError(
            f"multiband_saturator oversample must be >= 1, got {oversample!r}"
        )
    return freqs, style_key


def _lr_sos(freq_hz: float, *, high: bool) -> np.ndarray:
    """Fourth-order Linkwitz-Riley (two cascaded 2nd-order Butterworth sections)."""
    fc = float(np.clip(freq_hz, 20.0, SAMPLE_RATE * 0.45))
    btype = "highpass" if high else "lowpass"
    sec = signal.butter(2, fc, btype=btype, fs=SAMPLE_RATE, output="sos")
    return np.vstack((sec, sec))


def _lr_allpass_sos(freq_hz: float) -> np.ndarray:
    """Second-order Butterworth allpass SOS matching LR4(lp) + LR4(hp) phase."""
    fc = float(np.clip(freq_hz, 20.0, SAMPLE_RATE * 0.45))
    sec = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")[0]
    a0, a1, a2 = sec[3], sec[4], sec[5]
    return np.array([[a2, a1, a0, 1.0, a1, a2]], dtype=np.float64)


def _split_lr4(data: np.ndarray, crossover_hz: Sequence[float]) -> list[np.ndarray]:
    freqs = [float(f) for f in crossover_hz]
    if len(freqs) != 3:
        raise ValueError(
            f"multiband_saturator requires exactly 3 crossover frequencies, got {len(freqs)}"
        )
    if not (20.0 <= freqs[0] < freqs[1] < freqs[2] < SAMPLE_RATE * 0.45):
        raise ValueError(
            f"crossover_hz must be strictly ascending in 20 Hz..Nyquist, got {freqs}"
        )

    def _lp(x: np.ndarray, fc: float) -> np.ndarray:
        return signal.sosfilt(_lr_sos(fc, high=False), x, axis=1)

    def _hp(x: np.ndarray, fc: float) -> np.ndarray:
        return signal.sosfilt(_lr_sos(fc, high=True), x, axis=1)

    bone = _lp(data, freqs[0])
    rest1 = _hp(data, freqs[0])
    btwo = _lp(rest1, freqs[1])
    rest2 = _hp(rest1, freqs[1])
    bthree = _lp(rest2, freqs[2])
    bfour = _hp(rest2, freqs[2])

    # Direct 2nd-order Butterworth allpass sections match the phase of
    # LR4(lp) + LR4(hp) for branches that skipped higher splits.
    ap1 = _lr_allpass_sos(freqs[1])
    ap2 = _lr_allpass_sos(freqs[2])
    bone = signal.sosfilt(np.vstack((ap1, ap2)), bone, axis=1)
    btwo = signal.sosfilt(ap2, btwo, axis=1)
    return [bone, btwo, bthree, bfour]


def _saturate_curve(x: np.ndarray, style: str) -> np.ndarray:
    """Band waveshaper for tube / tape / transistor / fuzz styles."""
    if style == "tube":
        # Asymmetric triode-like soft saturation with subtle even harmonics.
        driven = x + 0.16 * (x * x)
        return np.tanh(driven) + 0.04 * np.tanh(x * 0.5)
    if style == "tape":
        # Symmetric soft magnetic compression with gentle head saturation.
        return np.tanh(x * 0.95) * (1.0 / 0.95)
    if style == "transistor":
        # Harder asymmetric clipping diode-like knee, normalized to unit slope at 0
        # (raw slope was 1.25*1.4 = 1.75, boosting near-zero-crossing hiss relative to peaks).
        y = 1.25 * x
        y = np.where(y >= 0.0, np.tanh(y * 1.4), np.tanh(y * 0.9) * 0.92)
        return y / 1.75
    if style == "fuzz":
        heavy = np.tanh(x * 4.0)
        # |h|^0.65 has infinite slope at h=0 (27x gain at x=0.001); blend to a finite
        # linear knee below |h|=eps with value+derivative matched at eps.
        p_exp = 0.65
        eps = 0.05
        knee_slope = eps ** (p_exp - 1.0)
        shaped = np.sign(heavy) * np.abs(heavy) ** p_exp
        return np.where(np.abs(heavy) < eps, knee_slope * heavy, shaped)
    raise ValueError(
        f"Unknown multiband_saturator style '{style}'. Valid: tube, tape, transistor, fuzz"
    )


def _oversampled_saturate(
    band: np.ndarray,
    *,
    style: str,
    drive_db: float,
    oversample: int,
    auto_gain: bool,
) -> np.ndarray:
    drive_db = validate_drive_db("drive_db", drive_db)
    os_factor = validate_oversample(oversample)
    n = band.shape[1]
    if n == 0:
        return band.astype(np.float32, copy=False)
    in_rms = float(np.sqrt(np.mean(np.square(band, dtype=np.float64))))
    if in_rms <= 1e-12:
        return band.astype(np.float32, copy=True)
    drive = 10.0 ** (float(drive_db) / 20.0)
    # Limiter-esque input trim so high drive stays stable before waveshaping.
    pre = band.astype(np.float64) * drive
    wet = oversampled_process(
        pre,
        lambda sig: _saturate_curve(sig, style),
        oversample=os_factor,
    )

    if auto_gain:
        out_rms = float(np.sqrt(np.mean(np.square(wet, dtype=np.float64))))
        if out_rms > 1e-12:
            wet = wet * np.float32(in_rms / out_rms)
    return wet.astype(np.float32, copy=False)


def multiband_saturator(
    buf: AudioBuffer,
    *,
    crossover_hz: Sequence[float] = (120.0, 800.0, 4000.0),
    style: Literal["tube", "tape", "transistor", "fuzz"] = "tube",
    drive_db: Annotated[
        float, Param(unit="dB", description="Per-band saturation drive")
    ] = 6.0,
    mix: Annotated[
        float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")
    ] = 1.0,
    oversample: Annotated[
        int,
        Param(
            min=1,
            max=4,
            choices=(1, 2, 4),
            unit="x",
            description="Oversampling factor (1, 2, or 4)",
        ),
    ] = 2,
    auto_gain: bool = True,
) -> AudioBuffer:
    """Four-band Linkwitz-Riley crossover saturator with soxr oversampling.

    Bands are split at ``crossover_hz`` (three frequencies -> four bands),
    each band is independently driven through the selected tube/tape/
    transistor/fuzz waveshaper at 2x-4x oversampling to suppress aliasing,
    then recombined and blended with ``mix``.
    """
    drive_db = validate_drive_db("drive_db", drive_db)
    factor = validate_oversample(oversample)
    mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
    freqs, style_key = validate_multiband_saturator_params(
        crossover_hz=crossover_hz, style=style, oversample=factor
    )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    freqs = [
        validate_finite(f"crossover_hz[{i}]", f, unit="Hz") for i, f in enumerate(freqs)
    ]
    if len(freqs) != 3:
        raise ValueError(
            f"multiband_saturator requires exactly 3 crossover frequencies, got {len(freqs)}"
        )
    if not (0.0 < freqs[0] < freqs[1] < freqs[2] < SAMPLE_RATE * 0.45):
        raise ValueError(
            f"crossover_hz must be strictly ascending below Nyquist, got {freqs}"
        )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    # Explicit boundary: mix <= 0.0 is an unfiltered dry bypass.
    if mix <= 0.0:
        return AudioBuffer(buf.data.copy())
    x = buf.data.astype(np.float64)
    bands = _split_lr4(x, crossover_hz)
    # Blend against the allpass-ALIGNED dry band sum: with closely spaced crossovers
    # the wet sum carries LR allpass phase, and blending against true (zero-phase)
    # dry cancels catastrophically at partial mix (measured -41 dB at mix=0.5,
    # 1 kHz tone, crossovers 900/1000/1100 Hz). Aligned dry keeps magnitude flat.
    dry_aligned = np.zeros_like(x)
    wet = np.zeros_like(x)
    for band in bands:
        dry_aligned += band
        wet += _oversampled_saturate(
            band,
            style=style_key,
            drive_db=drive_db,
            oversample=factor,
            auto_gain=bool(auto_gain),
        )
    # Remove DC from asymmetric waveshapers with a LOCAL causal 10 Hz highpass:
    # subtracting the whole-buffer mean left constant DC (-0.009..-0.022) on silent
    # regions after bursts. The blocker settling residue is then trimmed by a
    # capped (<=5e-4, inaudible) constant, so silent tails decay to ~0 instead of
    # carrying the burst's DC forever. (filtfilt was tried and rejected: its short
    # default padding rings badly on a 10 Hz highpass at buffer edges.)
    sos_hp = signal.butter(1, 10.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    wet = signal.sosfilt(sos_hp, wet, axis=1)
    wet = wet - np.clip(np.mean(wet, axis=1, keepdims=True), -5e-4, 5e-4)
    m = float(np.clip(mix, 0.0, 1.0))
    out = (1.0 - m) * dry_aligned + m * wet
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    return AudioBuffer(out.astype(np.float32))
