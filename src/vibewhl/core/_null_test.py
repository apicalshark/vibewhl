"""Pure-core audio null-test (difference) analysis and GCC-PHAT phase/time alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import ParameterValidationError

__all__ = [
    "NullTestReport",
    "gcc_phat_align",
    "null_test",
]

_VALID_GAIN_MATCH_MODES = ("none", "rms", "lufs")
_SILENCE_FLOOR_DB = -240.0


def _amp_to_db(val: float) -> float:
    if val <= 1e-12:
        return _SILENCE_FLOOR_DB
    return float(20.0 * np.log10(val))


def gcc_phat_align(
    buf: AudioBuffer,
    reference: AudioBuffer,
    *,
    max_shift_ms: float = 20.0,
    polarity_check: bool = True,
    sub_sample: bool = True,
    mix: float = 1.0,
) -> tuple[AudioBuffer, float, bool]:
    """Time- and polarity-align ``buf`` to ``reference`` via GCC-PHAT cross-correlation.

    Returns ``(aligned_buffer, lag_samples, polarity_inverted)``.
    """
    from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

    validate_audio_buffer(buf, parameter="buf")
    validate_audio_buffer(reference, parameter="reference")

    if buf.num_samples == 0:
        return AudioBuffer.silence(0), 0.0, False
    m = float(np.clip(float(mix), 0.0, 1.0))
    if reference.num_samples == 0 or m <= 0.0:
        return AudioBuffer(buf.data.copy()), 0.0, False

    max_ms = float(np.clip(float(max_shift_ms), 0.1, 100.0))
    max_lag = min(buf.num_samples - 1, max(1, round(max_ms * 1e-3 * SAMPLE_RATE)))

    n = buf.num_samples
    dry = buf.data.astype(np.float64)
    ref_n = min(n, reference.num_samples)
    sig_m = 0.5 * (dry[0, :ref_n] + dry[1, :ref_n])
    ref_m = 0.5 * (
        reference.data[0, :ref_n].astype(np.float64)
        + reference.data[1, :ref_n].astype(np.float64)
    )
    if (
        float(np.sqrt(np.mean(sig_m**2))) <= 1e-12
        or float(np.sqrt(np.mean(ref_m**2))) <= 1e-12
    ):
        return AudioBuffer(buf.data.copy()), 0.0, False

    nfft = int(next_fast_len(ref_n * 2))
    s_fft = rfft(sig_m, n=nfft)
    r_fft = rfft(ref_m, n=nfft)
    cross = r_fft * np.conj(s_fft)
    denom = np.maximum(np.abs(cross), 1e-9 * np.max(np.abs(cross)) + 1e-15)
    cc = irfft(cross / np.sqrt(denom), n=nfft)

    pos = cc[: max_lag + 1]
    neg = cc[nfft - max_lag :]
    window = np.concatenate([neg, pos])

    if polarity_check:
        idx = int(np.argmax(np.abs(window)))
        invert = bool(window[idx] < 0.0)
    else:
        idx = int(np.argmax(window))
        invert = False

    lag = float(idx - max_lag)
    if sub_sample and 0 < idx < window.size - 1:
        y_m1 = abs(float(window[idx - 1]))
        y_0 = abs(float(window[idx]))
        y_p1 = abs(float(window[idx + 1]))
        denom_p = y_m1 - 2.0 * y_0 + y_p1
        if abs(denom_p) > 1e-12:
            delta = float(np.clip(0.5 * (y_m1 - y_p1) / denom_p, -0.5, 0.5))
            lag += delta

    nfft_shift = int(next_fast_len(n + max_lag + 64))
    freqs = rfftfreq(nfft_shift, d=1.0)
    phase_ramp = np.exp(-2j * np.pi * freqs * lag)
    wet = np.empty_like(dry)
    for ch in range(2):
        shifted = irfft(rfft(dry[ch], n=nfft_shift) * phase_ramp, n=nfft_shift)[:n]
        wet[ch] = -shifted if invert else shifted

    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(out.astype(np.float32)), lag, invert


@dataclass(frozen=True)
class NullTestReport:
    """Result of a null test (difference analysis) between two audio buffers."""

    rms_db: float
    peak_db: float
    cancellation_db: float
    correlation: float
    max_abs_error: float
    delay_samples: float
    delay_ms: float
    polarity_inverted: bool
    gain_offset_db: float
    gain_match_mode: str
    aligned: bool
    num_samples: int
    length_mismatch_samples: int
    bit_exact: bool
    residual: AudioBuffer = field(repr=False)
    residual_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rms_db": round(self.rms_db, 4),
            "peak_db": round(self.peak_db, 4),
            "cancellation_db": round(self.cancellation_db, 4),
            "correlation": round(self.correlation, 6),
            "max_abs_error": float(self.max_abs_error),
            "delay_samples": round(self.delay_samples, 4),
            "delay_ms": round(self.delay_ms, 4),
            "polarity_inverted": self.polarity_inverted,
            "gain_offset_db": round(self.gain_offset_db, 4),
            "gain_match_mode": self.gain_match_mode,
            "aligned": self.aligned,
            "num_samples": self.num_samples,
            "length_mismatch_samples": self.length_mismatch_samples,
            "bit_exact": self.bit_exact,
            "residual_path": self.residual_path,
        }


def _coerce_buffer(audio: AudioBuffer | str | Path, *, parameter: str) -> AudioBuffer:
    if isinstance(audio, AudioBuffer):
        return audio
    if isinstance(audio, (str, Path)):
        return AudioBuffer.load_wav(audio)
    validate_audio_buffer(audio, parameter=parameter)
    return audio  # pragma: no cover


def null_test(
    a: AudioBuffer | str | Path,
    b: AudioBuffer | str | Path,
    *,
    align: bool = False,
    max_shift_ms: float = 20.0,
    polarity_check: bool = True,
    sub_sample: bool = True,
    gain_match: Literal["none", "rms", "lufs"] = "none",
    residual_out: str | Path | None = None,
) -> NullTestReport:
    """Compute a null test (``a - b``) with optional GCC-PHAT alignment and gain matching."""
    if gain_match not in _VALID_GAIN_MATCH_MODES:
        raise ParameterValidationError(
            f"Unsupported gain_match mode {gain_match!r}; expected one of {_VALID_GAIN_MATCH_MODES}.",
            parameter="gain_match",
            value=gain_match,
        )
    buf_a = _coerce_buffer(a, parameter="a")
    buf_b = _coerce_buffer(b, parameter="b")

    length_mismatch = abs(buf_a.num_samples - buf_b.num_samples)
    delay_samples = 0.0
    polarity_inverted = False

    work_b = buf_b
    if align and buf_a.num_samples > 0 and buf_b.num_samples > 0:
        work_b, delay_samples, polarity_inverted = gcc_phat_align(
            buf_b,
            buf_a,
            max_shift_ms=max_shift_ms,
            polarity_check=polarity_check,
            sub_sample=sub_sample,
            mix=1.0,
        )

    n = max(buf_a.num_samples, work_b.num_samples)
    if n == 0:
        empty = AudioBuffer.silence(0)
        res_path: str | None = None
        if residual_out is not None:
            empty.save_wav(residual_out)
            res_path = str(Path(residual_out))
        return NullTestReport(
            rms_db=_SILENCE_FLOOR_DB,
            peak_db=_SILENCE_FLOOR_DB,
            cancellation_db=0.0,
            correlation=1.0,
            max_abs_error=0.0,
            delay_samples=0.0,
            delay_ms=0.0,
            polarity_inverted=False,
            gain_offset_db=0.0,
            gain_match_mode=gain_match,
            aligned=bool(align),
            num_samples=0,
            length_mismatch_samples=0,
            bit_exact=True,
            residual=empty,
            residual_path=res_path,
        )

    arr_a = np.zeros((2, n), dtype=np.float64)
    arr_b = np.zeros((2, n), dtype=np.float64)
    if buf_a.num_samples > 0:
        arr_a[:, : buf_a.num_samples] = buf_a.data.astype(np.float64)
    if work_b.num_samples > 0:
        arr_b[:, : work_b.num_samples] = work_b.data.astype(np.float64)

    gain_offset_db = 0.0
    if gain_match == "rms":
        rms_a = float(np.sqrt(np.mean(arr_a**2)))
        rms_b = float(np.sqrt(np.mean(arr_b**2)))
        if rms_a > 1e-12 and rms_b > 1e-12:
            gain_offset_db = float(np.clip(20.0 * np.log10(rms_a / rms_b), -36.0, 36.0))
            arr_b = arr_b * float(10.0 ** (gain_offset_db / 20.0))
    elif gain_match == "lufs":
        from vibewhl.core._loudness import measure_integrated_lufs_array

        lufs_a = float(
            measure_integrated_lufs_array(arr_a.astype(np.float32), SAMPLE_RATE)
        )
        lufs_b = float(
            measure_integrated_lufs_array(arr_b.astype(np.float32), SAMPLE_RATE)
        )
        if (
            np.isfinite(lufs_a)
            and np.isfinite(lufs_b)
            and lufs_a > -70.0
            and lufs_b > -70.0
        ):
            gain_offset_db = float(np.clip(lufs_a - lufs_b, -36.0, 36.0))
            arr_b = arr_b * float(10.0 ** (gain_offset_db / 20.0))

    diff = arr_a - arr_b
    residual = AudioBuffer(diff.astype(np.float32))

    max_abs_err = float(np.max(np.abs(diff)))
    diff_rms = float(np.sqrt(np.mean(diff**2)))
    ref_rms = float(np.sqrt(np.mean(arr_a**2)))
    rms_db = _amp_to_db(diff_rms)
    peak_db = _amp_to_db(max_abs_err)
    ref_rms_db = _amp_to_db(ref_rms)
    cancellation_db = float(ref_rms_db - rms_db) if ref_rms > 1e-12 else 0.0

    norm_a = float(np.linalg.norm(arr_a))
    norm_b = float(np.linalg.norm(arr_b))
    if norm_a > 1e-12 and norm_b > 1e-12:
        corr = float(np.clip(np.sum(arr_a * arr_b) / (norm_a * norm_b), -1.0, 1.0))
    elif norm_a <= 1e-12 and norm_b <= 1e-12:
        corr = 1.0
    else:
        corr = 0.0

    res_path_str: str | None = None
    if residual_out is not None:
        out_p = Path(residual_out)
        residual.save_wav(out_p)
        res_path_str = str(out_p)

    return NullTestReport(
        rms_db=rms_db,
        peak_db=peak_db,
        cancellation_db=cancellation_db,
        correlation=corr,
        max_abs_error=max_abs_err,
        delay_samples=delay_samples,
        delay_ms=delay_samples / SAMPLE_RATE * 1000.0,
        polarity_inverted=polarity_inverted,
        gain_offset_db=gain_offset_db,
        gain_match_mode=gain_match,
        aligned=bool(align),
        num_samples=n,
        length_mismatch_samples=length_mismatch,
        bit_exact=(max_abs_err == 0.0 and length_mismatch == 0),
        residual=residual,
        residual_path=res_path_str,
    )
