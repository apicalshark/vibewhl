"""Linear-phase parametric EQ and reference Match EQ processors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import oaconvolve

from vibewhl.core._biquad import (
    rbj_high_shelf_coeffs,
    rbj_low_shelf_coeffs,
    rbj_peaking_coeffs,
)
from vibewhl.core.analysis import (
    ISO_THIRD_OCTAVE_CENTERS_HZ,
    AudioAnalysisReport,
    ReferenceComparison,
    _normalize_third_octave_curve,
    analyze_audio,
    compare_to_reference,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.validation import validate_finite, validate_range

_VALID_MODES = ("stereo", "mid", "side")
_VALID_BAND_TYPES = ("highpass", "lowpass", "peak", "low_shelf", "high_shelf")
_VALID_PHASE_MODES = ("linear", "minimum")
_MIN_GAIN_DB = -48.0
_MAX_GAIN_DB = 48.0


def _validate_choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    return value


def _biquad_mag_response(
    b0: float,
    b1: float,
    b2: float,
    a1: float,
    a2: float,
    freqs_hz: np.ndarray,
) -> np.ndarray:
    """Evaluate exact digital biquad magnitude ``|H(e^{jw})|`` at ``freqs_hz``."""
    w = 2.0 * np.pi * freqs_hz / float(SAMPLE_RATE)
    ejw = np.exp(-1j * w)
    ej2w = ejw * ejw
    num = b0 + b1 * ejw + b2 * ej2w
    den = 1.0 + a1 * ejw + a2 * ej2w
    return np.abs(num / den)


def _normalize_taps(taps: int, transition_oct: float | None) -> int:
    """Resolve an odd FIR tap count >= 33 from ``taps`` and optional ``transition_oct``."""
    if transition_oct is not None:
        t_oct = validate_range(
            "transition_oct", transition_oct, min_value=0.05, max_value=4.0
        )
        # Narrower transition bandwidth requires more taps; clamp to [513, 16385]
        est = round(1024.0 / t_oct)
        taps = max(513, min(16385, est))
    if isinstance(taps, bool) or not isinstance(taps, (int, np.integer)):
        raise TypeError(f"taps must be an integer, got {taps!r}")
    t = int(taps)
    if t < 33 or t > 32769:
        raise ValueError(f"taps must be in [33, 32769], got {t}")
    if t % 2 == 0:
        t += 1
    return t


def _validate_and_eval_bands(
    bands: Sequence[dict[str, Any]],
    freqs_hz: np.ndarray,
    transition_oct: float | None,
) -> np.ndarray:
    """Compute combined magnitude response ``H(f)`` for parametric EQ band specs."""
    mag = np.ones_like(freqs_hz, dtype=np.float64)
    nyquist = 0.5 * float(SAMPLE_RATE)
    safe_f = np.maximum(freqs_hz, 1e-6)

    for idx, spec in enumerate(bands):
        if not isinstance(spec, dict):
            raise TypeError(f"bands[{idx}] must be a dict, got {type(spec).__name__}")
        raw_type = spec.get("type", spec.get("kind"))
        btype = _validate_choice(f"bands[{idx}].type", raw_type, _VALID_BAND_TYPES)
        raw_freq = spec.get("freq_hz", spec.get("cutoff_hz"))
        if raw_freq is None:
            raise ValueError(f"bands[{idx}] requires 'freq_hz' (or 'cutoff_hz')")
        freq_hz = validate_range(
            f"bands[{idx}].freq_hz",
            raw_freq,
            min_value=1.0,
            max_value=nyquist - 1.0,
        )
        gain_db = float(
            np.clip(
                validate_finite(f"bands[{idx}].gain_db", spec.get("gain_db", 0.0)),
                _MIN_GAIN_DB,
                _MAX_GAIN_DB,
            )
        )

        if btype == "peak":
            q = validate_range(
                f"bands[{idx}].q", spec.get("q", 1.0), min_value=0.05, max_value=50.0
            )
            if abs(gain_db) > 1e-9:
                f_arr = np.array([freq_hz], dtype=np.float64)
                g_arr = np.array([gain_db], dtype=np.float64)
                q_arr = np.array([q], dtype=np.float64)
                b0, b1, b2, a1, a2 = rbj_peaking_coeffs(f_arr, g_arr, q_arr)
                mag *= _biquad_mag_response(
                    float(b0[0]),
                    float(b1[0]),
                    float(b2[0]),
                    float(a1[0]),
                    float(a2[0]),
                    freqs_hz,
                )
        elif btype == "low_shelf":
            q = validate_range(
                f"bands[{idx}].q", spec.get("q", 0.707), min_value=0.05, max_value=20.0
            )
            if abs(gain_db) > 1e-9:
                f_arr = np.array([freq_hz], dtype=np.float64)
                g_arr = np.array([gain_db], dtype=np.float64)
                q_arr = np.array([q], dtype=np.float64)
                b0, b1, b2, a1, a2 = rbj_low_shelf_coeffs(f_arr, g_arr, q_arr)
                mag *= _biquad_mag_response(
                    float(b0[0]),
                    float(b1[0]),
                    float(b2[0]),
                    float(a1[0]),
                    float(a2[0]),
                    freqs_hz,
                )
        elif btype == "high_shelf":
            q = validate_range(
                f"bands[{idx}].q", spec.get("q", 0.707), min_value=0.05, max_value=20.0
            )
            if abs(gain_db) > 1e-9:
                f_arr = np.array([freq_hz], dtype=np.float64)
                g_arr = np.array([gain_db], dtype=np.float64)
                q_arr = np.array([q], dtype=np.float64)
                b0, b1, b2, a1, a2 = rbj_high_shelf_coeffs(f_arr, g_arr, q_arr)
                mag *= _biquad_mag_response(
                    float(b0[0]),
                    float(b1[0]),
                    float(b2[0]),
                    float(a1[0]),
                    float(a2[0]),
                    freqs_hz,
                )
        elif btype == "highpass":
            order = int(
                validate_range(
                    f"bands[{idx}].order",
                    spec.get("order", 2),
                    min_value=1,
                    max_value=8,
                )
            )
            if transition_oct is not None:
                half_w = 0.5 * float(transition_oct)
                log_ratio = np.log2(safe_f / freq_hz)
                t = np.clip((log_ratio + half_w) / (2.0 * half_w), 0.0, 1.0)
                hp_mag = 0.5 * (1.0 - np.cos(np.pi * t))
            else:
                hp_mag = 1.0 / np.sqrt(1.0 + np.power(freq_hz / safe_f, 2.0 * order))
            hp_mag[0] = 0.0
            mag *= hp_mag
        elif btype == "lowpass":
            order = int(
                validate_range(
                    f"bands[{idx}].order",
                    spec.get("order", 2),
                    min_value=1,
                    max_value=8,
                )
            )
            if transition_oct is not None:
                half_w = 0.5 * float(transition_oct)
                log_ratio = np.log2(safe_f / freq_hz)
                t = np.clip((log_ratio + half_w) / (2.0 * half_w), 0.0, 1.0)
                lp_mag = 0.5 * (1.0 + np.cos(np.pi * t))
            else:
                lp_mag = 1.0 / np.sqrt(1.0 + np.power(safe_f / freq_hz, 2.0 * order))
            mag *= lp_mag

    return mag


def _eval_curve_response(
    curve: tuple[Sequence[float], Sequence[float]],
    freqs_hz: np.ndarray,
) -> np.ndarray:
    """Interpolate a ``(freqs_hz, gains_db)`` curve in log-frequency space."""
    if not isinstance(curve, (tuple, list)) or len(curve) != 2:
        raise ValueError("curve must be a (freqs_hz, gains_db) 2-tuple")
    c_freqs = np.asarray(curve[0], dtype=np.float64)
    c_gains = np.asarray(curve[1], dtype=np.float64)
    if c_freqs.ndim != 1 or c_gains.ndim != 1 or c_freqs.size != c_gains.size:
        raise ValueError(
            "curve freqs_hz and gains_db must be 1D sequences of equal length"
        )
    if c_freqs.size == 0:
        return np.ones_like(freqs_hz, dtype=np.float64)
    if not np.all(np.isfinite(c_freqs)) or not np.all(np.isfinite(c_gains)):
        raise ValueError("curve values must be finite")
    if np.any(c_freqs <= 0.0):
        raise ValueError("curve frequencies must be strictly positive")

    order = np.argsort(c_freqs)
    log_cf = np.log2(c_freqs[order])
    cg = np.clip(c_gains[order], _MIN_GAIN_DB, _MAX_GAIN_DB)

    log_f = np.log2(np.maximum(freqs_hz, c_freqs[order][0]))
    interp_db = np.interp(log_f, log_cf, cg, left=float(cg[0]), right=float(cg[-1]))
    return np.power(10.0, interp_db / 20.0)


def _adaptive_taps_for_bands(
    base_taps: int,
    bands: Sequence[dict[str, Any]] | None,
    transition_oct: float | None,
) -> int:
    """Increase odd FIR tap count when narrow low-end bands require finer resolution."""
    needed = int(base_taps)
    if not bands:
        return needed
    fs = float(SAMPLE_RATE)
    for spec in bands:
        if not isinstance(spec, dict):
            continue
        raw_freq = spec.get("freq_hz", spec.get("cutoff_hz"))
        if raw_freq is None:
            continue
        try:
            freq_hz = float(raw_freq)
        except (TypeError, ValueError):
            continue
        if freq_hz <= 0.0:
            continue
        btype = spec.get("type", spec.get("kind"))
        if btype == "peak":
            q = max(0.05, float(spec.get("q", 1.0)))
            bw_hz = freq_hz / q
            est = int(np.ceil(4.0 * fs / max(bw_hz, 4.0)))
            needed = max(needed, est)
        elif btype in ("highpass", "lowpass"):
            if transition_oct is not None:
                bw_hz = freq_hz * max(0.05, (2.0 ** float(transition_oct)) - 1.0)
            else:
                order = max(1.0, float(spec.get("order", 2)))
                bw_hz = freq_hz / (0.5 * order)
            est = int(np.ceil(3.0 * fs / max(bw_hz, 4.0)))
            needed = max(needed, est)
        elif btype == "low_shelf":
            q = max(0.05, float(spec.get("q", 0.707)))
            bw_hz = freq_hz / q
            est = int(np.ceil(3.0 * fs / max(bw_hz, 4.0)))
            needed = max(needed, est)
    needed = min(32769, max(33, needed))
    if needed % 2 == 0:
        needed += 1
    return needed


def _design_linear_phase_fir(mag_response: np.ndarray, taps: int) -> np.ndarray:
    """Build a symmetric zero-phase FIR kernel of odd length ``taps`` from ``mag_response``."""
    nfft = (mag_response.size - 1) * 2
    ir_full = irfft(mag_response, n=nfft)
    half = taps // 2
    # Circularly shift so sample 0 is at the center of the symmetric kernel
    ir_centered = np.concatenate([ir_full[-half:], ir_full[: half + 1]])
    window = np.kaiser(taps, beta=8.6)
    return (ir_centered * window).astype(np.float64)


def _design_minimum_phase_fir(mag_response: np.ndarray, taps: int) -> np.ndarray:
    """Build a causal minimum-phase FIR kernel of length ``taps`` via real cepstrum."""
    nfft = (mag_response.size - 1) * 2
    log_mag = np.log(np.maximum(mag_response, 1e-6))
    cepstrum = irfft(log_mag, n=nfft)
    # Causal cepstral window: 1 at 0 and Nyquist, 2 for positive quefrencies, 0 for negative
    win = np.zeros(nfft, dtype=np.float64)
    win[0] = 1.0
    win[1 : nfft // 2] = 2.0
    win[nfft // 2] = 1.0
    min_phase_spec = np.exp(rfft(cepstrum * win, n=nfft))
    ir_full = irfft(min_phase_spec, n=nfft)
    # Taper tail smoothly with half-Kaiser window so truncation causes minimal spectral ripple
    kernel = ir_full[:taps].copy()
    taper_len = max(16, taps // 8)
    taper = np.kaiser(2 * taper_len, beta=8.6)[taper_len:]
    kernel[-taper_len:] *= taper
    return kernel.astype(np.float64)


def _apply_fir_channel(
    x: np.ndarray, kernel: np.ndarray, *, zero_phase: bool
) -> np.ndarray:
    """Convolve a 1D signal with ``kernel`` using reflect padding to prevent edge clicks."""
    n = x.size
    if n == 0:
        return x.copy()
    klen = kernel.size
    if zero_phase:
        half = klen // 2
        pad_len = min(half, max(0, n - 1))
        if pad_len > 0:
            x_pad = (
                np.pad(x, (pad_len, pad_len), mode="reflect")
                if n > 1
                else np.pad(x, (pad_len, pad_len), mode="edge")
            )
        else:
            x_pad = x
        if pad_len < half:
            extra = half - pad_len
            x_pad = np.pad(x_pad, (extra, extra), mode="constant")
        conv = oaconvolve(x_pad, kernel, mode="same")
        return conv[half : half + n]
    # Causal minimum-phase convolution
    pad_len = min(klen - 1, max(0, n - 1))
    if pad_len > 0:
        x_pad = np.pad(x, (pad_len, 0), mode="reflect")
    else:
        x_pad = x
    conv = oaconvolve(x_pad, kernel, mode="full")
    return conv[pad_len : pad_len + n]


def _apply_eq_kernel(
    buf: AudioBuffer,
    kernel: np.ndarray,
    *,
    mode: str,
    zero_phase: bool,
) -> AudioBuffer:
    """Apply a 1D FIR kernel in stereo, mid-only, or side-only mode."""
    data = buf.data.astype(np.float64)
    if mode == "stereo":
        out_l = _apply_fir_channel(data[0], kernel, zero_phase=zero_phase)
        out_r = _apply_fir_channel(data[1], kernel, zero_phase=zero_phase)
    else:
        mid = 0.5 * (data[0] + data[1])
        side = 0.5 * (data[0] - data[1])
        if mode == "mid":
            mid = _apply_fir_channel(mid, kernel, zero_phase=zero_phase)
        else:
            side = _apply_fir_channel(side, kernel, zero_phase=zero_phase)
        out_l = mid + side
        out_r = mid - side
    out = np.stack([out_l, out_r]).astype(np.float32)
    return AudioBuffer(out)


def linear_phase_eq(
    buf: AudioBuffer,
    *,
    bands: Sequence[dict[str, Any]] | None = None,
    curve: tuple[Sequence[float], Sequence[float]] | None = None,
    mode: Literal["stereo", "mid", "side"] = "stereo",
    taps: int = 4097,
    transition_oct: float | None = None,
) -> AudioBuffer:
    """Apply a single-pass zero-phase linear-phase parametric or curve EQ.

    Parameters
    ----------
    buf:
        Input stereo AudioBuffer.
    bands:
        Optional sequence of band dicts, each with ``type`` (``"highpass"``,
        ``"lowpass"``, ``"peak"``, ``"low_shelf"``, ``"high_shelf"``),
        ``freq_hz`` (or ``cutoff_hz``), optional ``gain_db``, ``q``, and ``order``.
    curve:
        Optional ``(freqs_hz, gains_db)`` log-frequency magnitude curve.
    mode:
        Channel target: ``"stereo"`` (linked), ``"mid"``, or ``"side"``.
    taps:
        Odd FIR tap length (default ``4097``). Higher values improve low-frequency
        resolution at the cost of longer pre-ringing.
    transition_oct:
        Optional octave transition width for highpass/lowpass bands; when set,
        also derives an appropriate FIR tap length automatically.
    """
    mode_val = _validate_choice("mode", mode, _VALID_MODES)
    eff_taps = _normalize_taps(taps, transition_oct)
    if bands:
        eff_taps = _adaptive_taps_for_bands(eff_taps, bands, transition_oct)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    nfft = int(next_fast_len(max(eff_taps * 4, 16384)))
    if nfft % 2 != 0:
        nfft += 1
    freqs = rfftfreq(nfft, d=1.0 / float(SAMPLE_RATE))

    mag = np.ones_like(freqs, dtype=np.float64)
    if bands:
        mag *= _validate_and_eval_bands(bands, freqs, transition_oct)
    if curve is not None:
        mag *= _eval_curve_response(curve, freqs)

    if np.allclose(mag, 1.0, atol=1e-12):
        return AudioBuffer(buf.data.copy())

    kernel = _design_linear_phase_fir(mag, eff_taps)
    return _apply_eq_kernel(buf, kernel, mode=mode_val, zero_phase=True)


def _smooth_octave_curve(
    centers_hz: np.ndarray,
    values_db: np.ndarray,
    smoothing_oct: float,
) -> np.ndarray:
    """Gaussian-smooth a 1D dB curve in log2-frequency space."""
    if smoothing_oct <= 1e-6 or centers_hz.size <= 1:
        return values_db.copy()
    log_f = np.log2(np.maximum(centers_hz, 1.0))
    sigma = float(smoothing_oct) / 2.3548200450309493
    diff = log_f[:, np.newaxis] - log_f[np.newaxis, :]
    weights = np.exp(-0.5 * (diff / sigma) ** 2)
    weights /= np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-12)
    return weights @ values_db


def _apply_band_taper(
    centers_hz: np.ndarray,
    corr_db: np.ndarray,
    low_hz: float,
    high_hz: float,
) -> np.ndarray:
    """Taper correction curve smoothly to 0 dB outside ``[low_hz, high_hz]``."""
    log_f = np.log2(np.maximum(centers_hz, 1.0))
    taper_oct = 0.5
    low_t = np.clip((log_f - (np.log2(low_hz) - taper_oct)) / taper_oct, 0.0, 1.0)
    high_t = np.clip(((np.log2(high_hz) + taper_oct) - log_f) / taper_oct, 0.0, 1.0)
    mask = (0.5 * (1.0 - np.cos(np.pi * low_t))) * (
        0.5 * (1.0 - np.cos(np.pi * high_t))
    )
    return corr_db * mask


def extract_match_eq_profile(reference: AudioBuffer) -> dict[str, Any]:
    """Extract a JSON-serializable 31-band ISO 1/3-octave spectral profile from ``reference``."""
    rep = analyze_audio(reference)
    return {
        "kind": "spectral_profile_31",
        "third_octave_centers_hz": list(ISO_THIRD_OCTAVE_CENTERS_HZ),
        "third_octave_mean_db": [round(float(v), 4) for v in rep.third_octave_mean_db],
    }


def _is_spectral_profile_dict(obj: Any) -> bool:
    return (
        isinstance(obj, Mapping)
        and obj.get("kind") == "spectral_profile_31"
        and "third_octave_centers_hz" in obj
        and "third_octave_mean_db" in obj
    )


def match_eq(
    buf: AudioBuffer,
    *,
    reference: AudioAnalysisReport
    | AudioBuffer
    | Mapping[str, Any]
    | str
    | Path
    | None = None,
    genre: str | None = None,
    comparison: ReferenceComparison | None = None,
    amount: float = 0.65,
    smoothing_oct: float = 0.33,
    max_boost_db: float = 6.0,
    max_cut_db: float = -6.0,
    low_hz: float = 30.0,
    high_hz: float = 18000.0,
    phase_mode: Literal["linear", "minimum"] = "linear",
    taps: int = 4097,
) -> AudioBuffer:
    """Match the tonal balance of ``buf`` to a reference WAV, AudioBuffer, report, or genre.

    Computes 31-band ISO 1/3-octave spectral deltas via ``compare_to_reference()``
    (or consumes a precomputed ``ReferenceComparison`` directly), applies octave
    smoothing, frequency-range tapering, and boost/cut clamping, then filters in a
    single linear-phase or minimum-phase FIR pass.
    """
    n_sources = sum(x is not None for x in (reference, genre, comparison))
    if n_sources != 1:
        raise ValueError(
            "Provide exactly one of 'reference', 'genre', or 'comparison'."
        )
    amt = validate_range("amount", amount, min_value=0.0, max_value=1.0)
    smooth = validate_range(
        "smoothing_oct", smoothing_oct, min_value=0.0, max_value=4.0
    )
    boost_cap = validate_range(
        "max_boost_db", max_boost_db, min_value=0.0, max_value=24.0
    )
    cut_cap = validate_range("max_cut_db", max_cut_db, min_value=-24.0, max_value=0.0)
    lo = validate_range("low_hz", low_hz, min_value=20.0, max_value=20000.0)
    hi = validate_range("high_hz", high_hz, min_value=lo + 1.0, max_value=23999.0)
    p_mode = _validate_choice("phase_mode", phase_mode, _VALID_PHASE_MODES)
    eff_taps = _normalize_taps(taps, None)
    # Adaptive low-end tap scaling: resolve 1/3-octave (or smoothing_oct) bands down to low_hz
    eff_bw_oct = max(1.0 / 3.0, smooth)
    low_bw_hz = lo * (2.0 ** (0.5 * eff_bw_oct) - 2.0 ** (-0.5 * eff_bw_oct))
    adaptive_match_taps = int(np.ceil(2.5 * float(SAMPLE_RATE) / max(low_bw_hz, 5.0)))
    adaptive_match_taps = min(16385, max(eff_taps, adaptive_match_taps))
    if adaptive_match_taps % 2 == 0:
        adaptive_match_taps += 1
    eff_taps = adaptive_match_taps

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if amt <= 0.0 or float(np.max(np.abs(buf.data))) < 1e-10:
        return AudioBuffer(buf.data.copy())

    if comparison is not None:
        if not isinstance(comparison, ReferenceComparison):
            raise TypeError(
                f"comparison must be a ReferenceComparison, got {type(comparison).__name__}"
            )
        centers = np.asarray(comparison.third_octave_centers_hz, dtype=np.float64)
        deltas = np.asarray(comparison.third_octave_deltas_db, dtype=np.float64)
    elif _is_spectral_profile_dict(reference):
        assert isinstance(reference, Mapping)
        ref_centers = np.asarray(reference["third_octave_centers_hz"], dtype=np.float64)
        ref_db = [float(v) for v in reference["third_octave_mean_db"]]
        if ref_centers.size != len(ref_db) or ref_centers.size == 0:
            return AudioBuffer(buf.data.copy())
        mix_rep = analyze_audio(buf)
        mix_rel = _normalize_third_octave_curve(mix_rep.third_octave_mean_db)
        ref_rel = _normalize_third_octave_curve(ref_db)
        centers = ref_centers
        deltas = mix_rel - ref_rel
    else:
        comp = compare_to_reference(buf, reference=reference, genre=genre)  # type: ignore[arg-type]
        centers = np.asarray(comp.third_octave_centers_hz, dtype=np.float64)
        deltas = np.asarray(comp.third_octave_deltas_db, dtype=np.float64)
    if centers.size == 0 or deltas.size != centers.size:
        return AudioBuffer(buf.data.copy())

    # deltas = mix - ref, so correction = -(mix - ref) = ref - mix
    raw_corr = np.where(np.isfinite(deltas), -deltas, 0.0)
    smoothed = _smooth_octave_curve(centers, raw_corr, smooth)
    scaled = smoothed * amt
    tapered = _apply_band_taper(centers, scaled, lo, hi)
    clamped = np.clip(tapered, cut_cap, boost_cap)

    if np.allclose(clamped, 0.0, atol=1e-9):
        return AudioBuffer(buf.data.copy())

    if p_mode == "linear":
        return linear_phase_eq(
            buf,
            curve=(centers.tolist(), clamped.tolist()),
            mode="stereo",
            taps=eff_taps,
        )

    nfft = int(next_fast_len(max(eff_taps * 4, 16384)))
    if nfft % 2 != 0:
        nfft += 1
    freqs = rfftfreq(nfft, d=1.0 / float(SAMPLE_RATE))
    mag = _eval_curve_response((centers.tolist(), clamped.tolist()), freqs)
    kernel = _design_minimum_phase_fir(mag, eff_taps)
    return _apply_eq_kernel(buf, kernel, mode="stereo", zero_phase=False)


__all__ = [
    "extract_match_eq_profile",
    "linear_phase_eq",
    "match_eq",
]
