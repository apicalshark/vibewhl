"""Clean-room Aquanode 12-Plugin Spectral Suite and EcoSee bioacoustic analyzer.

All spectral processors use deterministic overlap-add STFT processing on
canonical ``(2, N)`` float32 ``AudioBuffer`` objects at 48 kHz with zero eager
``scipy`` imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.dsp import (
    condition_stft_mask,
    istft_stereo_f32,
    process_stft_chunks_f32,
    smooth_stft_gain,
    smooth_stft_gain_inplace,
    stft_peak_mag_f32,
    stft_stereo_f32,
)
from vibewhl.core.errors import ParameterValidationError
from vibewhl.fx._ecosystem_base import (
    _blend,
    _CallableFX,
    _validate_finite,
)

__all__ = [
    "CepstralMorph",
    "EcoSee",
    "EcoSeeResult",
    "SpecDiff",
    "SpectralCompare",
    "SpectralCompress",
    "SpectralEdit",
    "SpectralEnhance",
    "SpectralFilter",
    "SpectralGate",
    "SpectralLatency",
    "SpectralLock",
    "SpectralMorph",
    "SpectralResolve",
    "SpectralSmoothe",
    "SpectralStereoize",
]


def _align_second_buffer(buf: AudioBuffer, other: AudioBuffer | None) -> np.ndarray:
    n = buf.num_samples
    if other is None:
        return buf.data.astype(np.float32, copy=False)
    arr = other.data.astype(np.float32, copy=False)
    if arr.shape[1] == n:
        return arr
    if arr.shape[1] > n:
        return arr[:, :n]
    return np.pad(arr, ((0, 0), (0, n - arr.shape[1])))


@dataclass
class SpectralCompare:
    """A/B spectral difference or spectral profile matching processor."""

    mode: str = "match"
    amount: float = 0.6
    reference: AudioBuffer | None = None
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.mode = self.mode.strip().lower()
        if self.mode not in {"match", "diff"}:
            raise ParameterValidationError(
                f"SpectralCompare mode must be 'match' or 'diff', got {self.mode!r}",
                code="invalid_fx_parameter",
            )
        self.amount = _validate_finite("amount", self.amount, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(
        self, buf: AudioBuffer, reference: AudioBuffer | None = None
    ) -> AudioBuffer:
        """Match or subtract spectral profile against ``reference``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        ref = _align_second_buffer(
            buf, reference if reference is not None else self.reference
        )
        spec_a, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length)
        spec_b, _ = stft_stereo_f32(ref, fft, self.hop_length)
        mag_a = np.abs(spec_a)
        mag_b = np.abs(spec_b)
        if self.mode == "diff":
            out_mag = np.maximum(0.0, mag_a - self.amount * mag_b)
            scale = (out_mag / np.maximum(mag_a, np.float32(1e-8))).astype(np.float32)
        else:
            prof_a = np.mean(mag_a, axis=1, keepdims=True) + np.float32(1e-6)
            prof_b = np.mean(mag_b, axis=1, keepdims=True) + np.float32(1e-6)
            ratio = np.clip(prof_b / prof_a, 0.15, 6.0)
            scale = ((1.0 - self.amount) + self.amount * ratio).astype(np.float32)
        wet = istft_stereo_f32(spec_a * scale, buf.num_samples, fft, self.hop_length)
        return _blend(dry, wet, self.mix)

    def __call__(
        self, buf: AudioBuffer, reference: AudioBuffer | None = None
    ) -> AudioBuffer:
        return self.process(buf, reference=reference)


@dataclass
class SpectralCompress(_CallableFX):
    """Per-bin upward/downward spectral dynamics compressor."""

    threshold_db: float = -24.0
    ratio: float = 4.0
    upward_amount: float = 0.25
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0
    sidechain: AudioBuffer | None = None

    def __post_init__(self) -> None:
        self.threshold_db = _validate_finite(
            "threshold_db", self.threshold_db, -80.0, 0.0
        )
        self.ratio = _validate_finite("ratio", self.ratio, 1.0, 20.0)
        self.upward_amount = _validate_finite(
            "upward_amount", self.upward_amount, 0.0, 1.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(
        self, buf: AudioBuffer, *, sidechain: AudioBuffer | None = None
    ) -> AudioBuffer:
        """Apply per-bin upward/downward spectral compression (self-keyed or external sidechain)."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sc = sidechain if sidechain is not None else self.sidechain
        has_sc = sc is not None and sc.num_samples > 0
        sc_aligned: np.ndarray | None = None
        if has_sc and sc is not None:
            sc_aligned = sc.pad_or_trim(buf.num_samples).data.astype(
                np.float32, copy=False
            )
            ref = (
                stft_peak_mag_f32(
                    sc_aligned,
                    self.n_fft,
                    self.hop_length,
                    chunk_frames=256,
                    zero_pad=2,
                )
                + 1e-8
            )
        else:
            ref = (
                stft_peak_mag_f32(
                    dry, self.n_fft, self.hop_length, chunk_frames=256, zero_pad=2
                )
                + 1e-8
            )

        sc_frames_view: np.ndarray | None = None
        sc_win: np.ndarray | None = None
        sc_win_buf: np.ndarray | None = None
        if sc_aligned is not None:
            fft_sc = min(
                int(self.n_fft),
                max(64, 1 << int(math.log2(max(64, buf.num_samples)))),
            )
            h_sc = min(int(self.hop_length), max(16, fft_sc // 4))
            pad_sc = fft_sc // 2
            sc_padded = np.pad(sc_aligned, ((0, 0), (pad_sc, pad_sc)))
            n_frames_sc = max(1, 1 + (sc_padded.shape[1] - fft_sc) // h_sc)
            need_sc = (n_frames_sc - 1) * h_sc + fft_sc
            if sc_padded.shape[1] < need_sc:
                sc_padded = np.pad(
                    sc_padded, ((0, 0), (0, need_sc - sc_padded.shape[1]))
                )
            sc_frames_view = np.lib.stride_tricks.sliding_window_view(
                sc_padded, fft_sc, axis=1
            )[:, ::h_sc, :]
            sc_win = np.hanning(fft_sc).astype(np.float32)
            sc_win_buf = np.empty((2, min(256, n_frames_sc), fft_sc), dtype=np.float32)

        inv_ref = np.float32(1.0 / ref)
        thresh_db = np.float32(self.threshold_db)
        half_knee = np.float32(3.0)
        inv_2k = np.float32(1.0 / 12.0)
        down_slope = np.float32(-(1.0 - 1.0 / self.ratio))
        up_slope = np.float32(self.upward_amount * 0.4)
        smooth_state: np.ndarray | None = None
        sr = buf.sample_rate

        def _compress_chunk(
            spec_chunk: np.ndarray,
            start_frame: int,
            _n_frames: int,
            fft: int,
            h: int,
        ) -> np.ndarray:
            nonlocal smooth_state
            if (
                sc_frames_view is not None
                and sc_win is not None
                and sc_win_buf is not None
            ):
                from scipy import fft as sp_fft

                m_chunk = spec_chunk.shape[1]
                buf_slice = sc_win_buf[:, :m_chunk, :]
                np.multiply(
                    sc_frames_view[:, start_frame : start_frame + m_chunk, :],
                    sc_win,
                    out=buf_slice,
                )
                sc_spec = sp_fft.rfft(buf_slice, n=fft * 2, axis=-1, overwrite_x=True)
                mag = np.abs(sc_spec).astype(np.float32, copy=False)
                del sc_spec
            else:
                mag = np.abs(spec_chunk)

            # In-place float32 dB & soft-knee (6 dB) compression curve
            mag *= inv_ref
            np.maximum(mag, np.float32(1e-6), out=mag)
            np.log10(mag, out=mag)
            mag *= np.float32(20.0)
            mag -= thresh_db  # mag now holds diff

            over = np.where(
                mag <= -half_knee,
                np.float32(0.0),
                np.where(
                    mag >= half_knee,
                    mag,
                    (mag + half_knee) * (mag + half_knee) * inv_2k,
                ),
            )
            np.negative(mag, out=mag)  # mag now holds -diff
            under = np.where(
                mag <= -half_knee,
                np.float32(0.0),
                np.where(
                    mag >= half_knee,
                    mag,
                    (mag + half_knee) * (mag + half_knee) * inv_2k,
                ),
            )
            del mag
            np.minimum(under, np.float32(18.0), out=under)
            over *= down_slope
            under *= up_slope
            over += under
            del under
            over *= np.float32(0.05)
            np.power(np.float32(10.0), over, out=over)

            gain, smooth_state = smooth_stft_gain_inplace(
                over,
                smooth_state,
                attack_ms=8.0,
                release_ms=60.0,
                hop=h,
                sample_rate=sr,
            )
            gain = condition_stft_mask(gain, max_ir_half_len=fft // 2)
            spec_chunk *= gain
            return spec_chunk

        wet = process_stft_chunks_f32(
            dry,
            _compress_chunk,
            n_fft=self.n_fft,
            hop=self.hop_length,
            chunk_frames=256,
            zero_pad=2,
        )
        return _blend(dry, wet, self.mix)


@dataclass
class SpectralEdit(_CallableFX):
    """Spectral bin mask, tilt, shift, and zeroing editor."""

    tilt_db: float = 0.0
    bin_shift: int = 0
    low_cut_hz: float = 0.0
    high_cut_hz: float = 24000.0
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.tilt_db = _validate_finite("tilt_db", self.tilt_db, -24.0, 24.0)
        self.bin_shift = int(
            _validate_finite("bin_shift", float(self.bin_shift), -256.0, 256.0)
        )
        self.low_cut_hz = _validate_finite("low_cut_hz", self.low_cut_hz, 0.0, 22000.0)
        self.high_cut_hz = _validate_finite(
            "high_cut_hz", self.high_cut_hz, 40.0, 24000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply spectral bin mask, spectral tilt, and bin shift."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length)
        freqs = np.fft.rfftfreq(fft, d=1.0 / float(buf.sample_rate))
        n_bins = freqs.size
        mask = ((freqs >= self.low_cut_hz) & (freqs <= self.high_cut_hz)).astype(
            np.float64
        )
        tilt = 10.0 ** (
            (self.tilt_db * np.linspace(-0.5, 0.5, n_bins, dtype=np.float64)) / 20.0
        )
        edited = spec * (mask * tilt)[np.newaxis, np.newaxis, :]
        if self.bin_shift != 0:
            shifted = np.zeros_like(edited)
            h = min(self.hop_length, max(16, fft // 4))
            n_frames = edited.shape[1]
            # Coherent phase advance correction for shifted bins across frames
            frame_idx = np.arange(n_frames, dtype=np.float64)
            phase_corr = np.exp(
                1j
                * (2.0 * math.pi * float(self.bin_shift) * float(h) / float(fft))
                * frame_idx
            ).astype(np.complex64)[np.newaxis, :, np.newaxis]
            if self.bin_shift > 0 and self.bin_shift < n_bins:
                shifted[:, :, self.bin_shift :] = (
                    edited[:, :, : n_bins - self.bin_shift] * phase_corr
                )
            elif self.bin_shift < 0 and (-self.bin_shift) < n_bins:
                s = -self.bin_shift
                shifted[:, :, : n_bins - s] = edited[:, :, s:] * phase_corr
            shifted[:, :, 0] = 0.0
            edited = shifted
        wet = istft_stereo_f32(edited, buf.num_samples, fft, self.hop_length)
        return _blend(dry, wet, self.mix)


@dataclass
class SpectralEnhance(_CallableFX):
    """Harmonic clarity and spectral peak exciter."""

    amount: float = 0.5
    focus_hz: float = 3500.0
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 0.8

    def __post_init__(self) -> None:
        self.amount = _validate_finite("amount", self.amount, 0.0, 2.0)
        self.focus_hz = _validate_finite("focus_hz", self.focus_hz, 300.0, 18000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Enhance upper-mid/air harmonics and spectral peak contrast."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length)
        freqs = np.fft.rfftfreq(fft, d=1.0 / float(buf.sample_rate))
        weight = np.clip(freqs / max(self.focus_hz, 100.0), 0.0, 1.5)
        mag = np.abs(spec)
        mean_mag = np.mean(mag, axis=-1, keepdims=True) + np.float32(1e-8)
        prominence = np.clip(mag / mean_mag, 0.0, 4.0)
        boost = (
            1.0 + self.amount * 0.45 * prominence * weight[np.newaxis, np.newaxis, :]
        ).astype(np.float32)
        wet = istft_stereo_f32(spec * boost, buf.num_samples, fft, self.hop_length)
        return _blend(dry, wet, self.mix)


@dataclass
class SpectralFilter(_CallableFX):
    """Arbitrary-slope FFT brickwall, comb, or notch spectral filter."""

    mode: str = "brickwall_lp"
    cutoff_hz: float = 4000.0
    bandwidth_hz: float = 400.0
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.mode = self.mode.strip().lower()
        if self.mode not in {"brickwall_lp", "brickwall_hp", "comb", "notch"}:
            raise ParameterValidationError(
                f"Unsupported SpectralFilter mode {self.mode!r}",
                code="invalid_fx_parameter",
            )
        self.cutoff_hz = _validate_finite("cutoff_hz", self.cutoff_hz, 20.0, 22000.0)
        self.bandwidth_hz = _validate_finite(
            "bandwidth_hz", self.bandwidth_hz, 20.0, 10000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply FFT brickwall/comb/notch spectral filter."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length)
        freqs = np.fft.rfftfreq(fft, d=1.0 / float(buf.sample_rate))
        if self.mode == "brickwall_lp":
            gain = (freqs <= self.cutoff_hz).astype(np.float64)
        elif self.mode == "brickwall_hp":
            gain = (freqs >= self.cutoff_hz).astype(np.float64)
        elif self.mode == "notch":
            gain = (np.abs(freqs - self.cutoff_hz) > 0.5 * self.bandwidth_hz).astype(
                np.float64
            )
        else:  # comb
            gain = 0.5 + 0.5 * np.cos(2.0 * math.pi * freqs / max(self.cutoff_hz, 20.0))
        wet = istft_stereo_f32(
            spec * gain[np.newaxis, np.newaxis, :],
            buf.num_samples,
            fft,
            self.hop_length,
        )
        return _blend(dry, wet, self.mix)


@dataclass
class SpectralGate(_CallableFX):
    """Per-bin noise/signal spectral gate."""

    threshold_db: float = -30.0
    floor_db: float = -48.0
    invert: bool = False
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.threshold_db = _validate_finite(
            "threshold_db", self.threshold_db, -90.0, 0.0
        )
        self.floor_db = _validate_finite("floor_db", self.floor_db, -96.0, 0.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Gate STFT bins below (or above if ``invert=True``) ``threshold_db``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length, zero_pad=2)
        h = min(self.hop_length, max(16, fft // 4))
        mag = np.abs(spec)
        ref = float(np.max(mag)) + 1e-8
        db = 20.0 * np.log10(np.maximum(mag / ref, 1e-6))
        floor_lin = 10.0 ** (self.floor_db / 20.0)
        # Smooth soft-knee gate transition (6 dB knee) instead of hard per-bin step
        knee = 6.0
        signed = (self.threshold_db - db) if self.invert else (db - self.threshold_db)
        t = np.clip((signed + 0.5 * knee) / knee, 0.0, 1.0)
        open_prob = 0.5 * (1.0 - np.cos(math.pi * t))
        gain = (floor_lin + (1.0 - floor_lin) * open_prob).astype(np.float32)
        gain = smooth_stft_gain(
            gain,
            attack_ms=6.0,
            release_ms=50.0,
            hop=h,
            sample_rate=buf.sample_rate,
        )
        gain = condition_stft_mask(gain, max_ir_half_len=fft // 2)
        wet = istft_stereo_f32(spec * gain, buf.num_samples, fft, self.hop_length)
        return _blend(dry, wet, self.mix)


@dataclass
class SpectralLatency(_CallableFX):
    """Frequency-dependent bin delay / spectral dispersion."""

    max_delay_frames: int = 16
    curve: float = 1.5
    invert: bool = False
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 0.85

    def __post_init__(self) -> None:
        self.max_delay_frames = int(
            _validate_finite(
                "max_delay_frames", float(self.max_delay_frames), 0.0, 128.0
            )
        )
        self.curve = _validate_finite("curve", self.curve, 0.25, 4.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Delay each frequency bin by a frequency-dependent number of STFT frames."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length)
        _, n_frames, n_bins = spec.shape
        norm_b = np.linspace(0.0, 1.0, n_bins, dtype=np.float64)
        if self.invert:
            norm_b = 1.0 - norm_b
        delays = np.round((norm_b**self.curve) * self.max_delay_frames).astype(np.int64)
        out_spec = np.zeros_like(spec)
        for b in range(n_bins):
            d = int(delays[b])
            if d == 0:
                out_spec[:, :, b] = spec[:, :, b]
            elif d < n_frames:
                out_spec[:, d:, b] = spec[:, : n_frames - d, b]
        wet = istft_stereo_f32(out_spec, buf.num_samples, fft, self.hop_length)
        return _blend(dry, wet, self.mix)


@dataclass
class SpectralLock(_CallableFX):
    """Infinite spectral freeze / harmonic lock."""

    position: float = 0.25
    phase_drift: float = 0.25
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0
    seed: int = 707

    def __post_init__(self) -> None:
        self.position = _validate_finite("position", self.position, 0.0, 1.0)
        self.phase_drift = _validate_finite("phase_drift", self.phase_drift, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Freeze a single STFT slice across the entire buffer duration."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length, zero_pad=2)
        _, n_frames, n_bins = spec.shape
        nfft = (n_bins - 1) * 2
        idx = min(n_frames - 1, max(0, round(self.position * (n_frames - 1))))
        mag = np.abs(spec[:, idx : idx + 1, :]).astype(np.float64)
        # Zero DC bin to prevent frozen DC offset
        mag[:, :, 0] = 0.0
        base_phase = np.angle(spec[:, idx : idx + 1, :]).astype(np.float64)
        h = min(self.hop_length, max(16, fft // 4))
        omega = 2.0 * math.pi * np.arange(n_bins, dtype=np.float64) * h / float(nfft)

        # Estimate true per-bin phase advance from adjacent frame (if available)
        if idx > 0:
            prev_phase = np.angle(spec[:, idx - 1 : idx, :]).astype(np.float64)
            dphi = base_phase - prev_phase - omega[np.newaxis, np.newaxis, :]
            dphi = (dphi + math.pi) % (2.0 * math.pi) - math.pi
            inst_adv = omega[np.newaxis, np.newaxis, :] + dphi
        else:
            inst_adv = np.broadcast_to(
                omega[np.newaxis, np.newaxis, :], (2, 1, n_bins)
            ).copy()

        # Peak-locking: assign each bin's phase advance to its nearest local spectral peak
        locked_adv = inst_adv.copy()
        for ch in range(2):
            m_row = mag[ch, 0]
            peaks = [
                k
                for k in range(1, n_bins - 1)
                if m_row[k] >= m_row[k - 1]
                and m_row[k] >= m_row[k + 1]
                and m_row[k] > 1e-8
            ]
            if peaks:
                peak_arr = np.asarray(peaks, dtype=np.int64)
                bins_arr = np.arange(n_bins, dtype=np.int64)
                nearest_idx = np.argmin(
                    np.abs(bins_arr[:, np.newaxis] - peak_arr[np.newaxis, :]), axis=1
                )
                nearest_peaks = peak_arr[nearest_idx]
                locked_adv[ch, 0, :] = inst_adv[ch, 0, nearest_peaks]

        steps = np.arange(n_frames, dtype=np.float64)[np.newaxis, :, np.newaxis]
        phase = base_phase + steps * locked_adv
        # Coherent slow phase drift (cumulative smoothed drift per bin, not frame-to-frame noise)
        rng = np.random.default_rng(int(self.seed))
        if self.phase_drift > 0.0:
            drift_rate = (
                rng.uniform(-0.04, 0.04, size=(2, 1, n_bins)) * self.phase_drift
            )
            phase = phase + steps * drift_rate
        wet = istft_stereo_f32(
            (mag * np.exp(1j * phase)).astype(np.complex64),
            buf.num_samples,
            fft,
            self.hop_length,
        )
        return _blend(dry, wet, self.mix)


@dataclass
class SpectralMorph:
    """Spectral cross-synthesis morpher between two buffers."""

    morph: float = 0.5
    phase_source: str = "a"
    target: AudioBuffer | None = None
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.morph = _validate_finite("morph", self.morph, 0.0, 1.0)
        self.phase_source = self.phase_source.strip().lower()
        if self.phase_source not in {"a", "b", "blend"}:
            raise ParameterValidationError(
                f"phase_source must be 'a', 'b', or 'blend', got {self.phase_source!r}",
                code="invalid_fx_parameter",
            )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(
        self, buf: AudioBuffer, target: AudioBuffer | None = None
    ) -> AudioBuffer:
        """Morph magnitude spectra between ``buf`` and ``target``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        other = _align_second_buffer(buf, target if target is not None else self.target)
        spec_a, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length)
        spec_b, _ = stft_stereo_f32(other, fft, self.hop_length)
        mag_a = np.abs(spec_a)
        mag_b = np.abs(spec_b)
        mag = (mag_a ** (1.0 - self.morph)) * (mag_b**self.morph)
        if self.phase_source == "a":
            out_spec = spec_a * (mag / np.maximum(mag_a, np.float32(1e-8))).astype(
                np.float32
            )
        elif self.phase_source == "b":
            out_spec = spec_b * (mag / np.maximum(mag_b, np.float32(1e-8))).astype(
                np.float32
            )
        else:
            blended = (np.float32(1.0 - self.morph) * spec_a) + (
                np.float32(self.morph) * spec_b
            )
            out_spec = blended * (
                mag / np.maximum(np.abs(blended), np.float32(1e-8))
            ).astype(np.float32)
        wet = istft_stereo_f32(out_spec, buf.num_samples, fft, self.hop_length)
        return _blend(dry, wet, self.mix)

    def __call__(
        self, buf: AudioBuffer, target: AudioBuffer | None = None
    ) -> AudioBuffer:
        return self.process(buf, target=target)


@dataclass
class CepstralMorph:
    """Cepstral spectral-envelope cross-synthesis morpher between two buffers."""

    morph: float = 0.6
    lifter_order: int = 28
    target: AudioBuffer | None = None
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.morph = _validate_finite("morph", self.morph, 0.0, 1.0)
        self.lifter_order = int(
            _validate_finite("lifter_order", float(self.lifter_order), 4.0, 128.0)
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @staticmethod
    def _cepstral_envelope(mag: np.ndarray, lifter: int) -> np.ndarray:
        from vibewhl.core.dsp import cepstral_lifter_f32

        log_m = np.log(np.maximum(np.asarray(mag, dtype=np.float32), np.float32(1e-6)))
        n_c = (log_m.shape[-1] - 1) * 2
        k = min(lifter, n_c // 2)
        mask = np.zeros(n_c, dtype=np.float32)
        mask[:k] = np.float32(1.0)
        if k > 1:
            mask[-k + 1 :] = np.float32(1.0)
        smooth_log = cepstral_lifter_f32(log_m, mask, n=n_c)
        np.clip(smooth_log, np.float32(-20.0), np.float32(20.0), out=smooth_log)
        return np.exp(smooth_log)

    def process(
        self, buf: AudioBuffer, target: AudioBuffer | None = None
    ) -> AudioBuffer:
        """Transfer cepstral formant envelope from ``target`` onto ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        tgt = target if target is not None else self.target
        spec_a, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length)
        if tgt is None:
            out_spec = spec_a
        else:
            other = _align_second_buffer(buf, tgt)
            spec_b, _ = stft_stereo_f32(other, fft, self.hop_length)
            mag_a = np.abs(spec_a)
            mag_b = np.abs(spec_b)
            env_a = self._cepstral_envelope(mag_a, self.lifter_order)
            env_b = self._cepstral_envelope(mag_b, self.lifter_order)
            scale = (
                ((env_a ** (1.0 - self.morph)) * (env_b**self.morph))
                / np.maximum(env_a, 1e-6)
            ).astype(np.float32)
            out_spec = spec_a * scale
        wet = istft_stereo_f32(
            out_spec,
            buf.num_samples,
            fft,
            self.hop_length,
        )
        return _blend(dry, wet, self.mix)

    def __call__(
        self, buf: AudioBuffer, target: AudioBuffer | None = None
    ) -> AudioBuffer:
        return self.process(buf, target=target)


@dataclass
class SpectralSmoothe(_CallableFX):
    """Temporal and frequency-axis spectral magnitude smoother."""

    time_smooth: float = 0.65
    freq_smooth_bins: int = 5
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.time_smooth = _validate_finite("time_smooth", self.time_smooth, 0.0, 0.98)
        self.freq_smooth_bins = int(
            _validate_finite(
                "freq_smooth_bins", float(self.freq_smooth_bins), 1.0, 31.0
            )
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Smooth STFT magnitudes across time and frequency axes."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length, zero_pad=2)
        h = min(self.hop_length, max(16, fft // 4))
        orig_mag = np.abs(spec)
        mag = orig_mag.copy()
        # Temporal IIR smoothing
        if self.time_smooth > 0.0:
            a = np.float32(self.time_smooth)
            one_minus_a = np.float32(1.0 - self.time_smooth)
            for i in range(1, mag.shape[1]):
                mag[:, i, :] = a * mag[:, i - 1, :] + one_minus_a * mag[:, i, :]
        # Frequency-axis normalized Hann smoothing (scaled for 2x zero-padded bin density)
        if self.freq_smooth_bins > 1:
            k_len = self.freq_smooth_bins * 2 - 1
            k = np.hanning(k_len + 2)[1:-1].astype(np.float32)
            k /= np.float32(np.sum(k) + 1e-12)
            for ch in range(2):
                for i in range(mag.shape[1]):
                    mag[ch, i] = np.convolve(mag[ch, i], k, mode="same")
        # Per-frame energy compensation to preserve nominal loudness
        orig_e = np.sqrt(np.sum(orig_mag * orig_mag, axis=-1, keepdims=True))
        new_e = np.sqrt(np.sum(mag * mag, axis=-1, keepdims=True))
        e_comp = np.where(
            new_e > np.float32(1e-7),
            np.clip(orig_e / np.maximum(new_e, np.float32(1e-7)), 0.25, 4.0),
            np.float32(1.0),
        ).astype(np.float32)
        mag = mag * e_comp
        scale = np.clip(mag / np.maximum(orig_mag, np.float32(1e-6)), 0.0, 4.0).astype(
            np.float32
        )
        scale = smooth_stft_gain(
            scale,
            attack_ms=8.0,
            release_ms=40.0,
            hop=h,
            sample_rate=buf.sample_rate,
        )
        scale = condition_stft_mask(scale, max_ir_half_len=fft // 2)
        wet = istft_stereo_f32(spec * scale, buf.num_samples, fft, self.hop_length)
        return _blend(dry, wet, self.mix)


@dataclass
class SpectralResolve(_CallableFX):
    """Spectral peak sharpener and transient/tonal de-smearing resolver."""

    sharpness: float = 0.6
    tonal_balance: float = 0.5
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.sharpness = _validate_finite("sharpness", self.sharpness, 0.0, 1.0)
        self.tonal_balance = _validate_finite(
            "tonal_balance", self.tonal_balance, 0.0, 1.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Sharpen spectral peaks and separate tonal vs transient energy."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sharp_w = np.float32(self.sharpness)
        sharp_base = np.float32(1.0 - self.sharpness)
        tonal_coeff = np.float32((self.tonal_balance - 0.5) * 0.6)
        prev_mag: np.ndarray | None = None
        smooth_state: np.ndarray | None = None
        sr = buf.sample_rate

        def _resolve_chunk(
            spec_chunk: np.ndarray,
            _start_frame: int,
            _n_frames: int,
            fft: int,
            h: int,
        ) -> np.ndarray:
            nonlocal prev_mag, smooth_state
            mag = np.abs(spec_chunk)
            # Local peak prominence along frequency axis (step=2 for 2x zero-padded bins)
            local_avg = np.zeros_like(mag)
            local_avg[:, :, 2:] += mag[:, :, :-2]
            local_avg[:, :, :-2] += mag[:, :, 2:]
            local_avg *= np.float32(0.5)
            local_avg += np.float32(1e-8)
            np.divide(mag, local_avg, out=local_avg)
            np.clip(local_avg, np.float32(0.5), np.float32(2.5), out=local_avg)
            np.power(local_avg, np.float32(0.65), out=local_avg)
            local_avg *= sharp_w
            local_avg += sharp_base  # local_avg now holds sharp_gain

            # Subtle tonal/transient weighting via frame flux with state carry
            prev = np.empty_like(mag)
            if prev_mag is None:
                prev[:, 0, :] = np.float32(0.0)
            else:
                prev[:, 0, :] = prev_mag
            if mag.shape[1] > 1:
                prev[:, 1:, :] = mag[:, :-1, :]
            prev_mag = mag[:, -1, :].copy()

            denom = mag + prev
            denom += np.float32(1e-8)
            np.subtract(mag, prev, out=prev)
            np.abs(prev, out=prev)
            prev /= denom
            del denom, mag
            prev *= np.float32(-2.0)
            prev += np.float32(1.0)
            prev *= tonal_coeff
            prev += np.float32(1.0)
            np.clip(prev, np.float32(0.3), np.float32(1.8), out=prev)
            local_avg *= prev
            del prev

            scale, smooth_state = smooth_stft_gain_inplace(
                local_avg,
                smooth_state,
                attack_ms=8.0,
                release_ms=45.0,
                hop=h,
                sample_rate=sr,
            )
            scale = condition_stft_mask(scale, max_ir_half_len=fft // 2)
            spec_chunk *= scale
            return spec_chunk

        wet = process_stft_chunks_f32(
            dry,
            _resolve_chunk,
            n_fft=self.n_fft,
            hop=self.hop_length,
            chunk_frames=256,
            zero_pad=2,
        )
        return _blend(dry, wet, self.mix)


@dataclass
class SpectralStereoize(_CallableFX):
    """Decorrelated per-bin phase and pan spectral stereoizer."""

    width: float = 0.75
    min_hz: float = 180.0
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0
    seed: int = 808

    def __post_init__(self) -> None:
        self.width = _validate_finite("width", self.width, 0.0, 1.0)
        self.min_hz = _validate_finite("min_hz", self.min_hz, 20.0, 8000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Decorrelate L/R per-bin phases and alternate subtle pan weights above ``min_hz``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length, zero_pad=2)
        n_bins = spec.shape[-1]
        nfft = (n_bins - 1) * 2
        freqs = np.fft.rfftfreq(nfft, d=1.0 / float(buf.sample_rate))
        # Raised-cosine transition around min_hz to avoid sharp spectral step
        trans = max(20.0, 0.2 * self.min_hz)
        edge = np.clip((freqs - (self.min_hz - trans)) / (2.0 * trans), 0.0, 1.0)
        active = 0.5 * (1.0 - np.cos(math.pi * edge))
        rng = np.random.default_rng(int(self.seed))
        # Mono-safe phase decorrelation bounded to [-pi/2, +pi/2] (cos(phi/2) >= 0.707)
        phi_offset = (
            rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=n_bins)
            * self.width
            * active
        )
        alt = (
            np.where(((np.arange(n_bins) // 2) % 2) == 0, 1.0, -1.0)
            * 0.25
            * self.width
            * active
        )
        h_l = ((1.0 + alt) * np.exp(0.5j * phi_offset)).astype(np.complex128)
        h_r = ((1.0 - alt) * np.exp(-0.5j * phi_offset)).astype(np.complex128)
        # Keep DC and Nyquist strictly real for Hermitian symmetry
        h_l[0] = h_l[0].real
        h_l[-1] = h_l[-1].real
        h_r[0] = h_r[0].real
        h_r[-1] = h_r[-1].real
        # Time-limit L/R complex filter masks to eliminate circular-convolution chatter
        h_l_cond = condition_stft_mask(h_l, max_ir_half_len=fft // 2, n_fft=nfft)
        h_r_cond = condition_stft_mask(h_r, max_ir_half_len=fft // 2, n_fft=nfft)
        spec_out = spec.copy()
        spec_out[0] *= h_l_cond[np.newaxis, :]
        spec_out[1] *= h_r_cond[np.newaxis, :]
        wet = istft_stereo_f32(spec_out, buf.num_samples, fft, self.hop_length)
        return _blend(dry, wet, self.mix)


@dataclass
class SpecDiff(_CallableFX):
    """Spectral flux / inter-frame difference extractor."""

    sensitivity: float = 1.0
    n_fft: int = 1024
    hop_length: int = 256
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.sensitivity = _validate_finite("sensitivity", self.sensitivity, 0.1, 5.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Extract positive spectral flux (inter-frame spectral novelty)."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sens = np.float32(self.sensitivity)
        prev_mag: np.ndarray | None = None
        smooth_state: np.ndarray | None = None
        sr = buf.sample_rate

        def _specdiff_chunk(
            spec_chunk: np.ndarray,
            _start_frame: int,
            _n_frames: int,
            fft: int,
            h: int,
        ) -> np.ndarray:
            nonlocal prev_mag, smooth_state
            mag = np.abs(spec_chunk)
            prev = np.empty_like(mag)
            if prev_mag is None:
                prev[:, 0, :] = np.float32(0.0)
            else:
                prev[:, 0, :] = prev_mag
            if mag.shape[1] > 1:
                prev[:, 1:, :] = mag[:, :-1, :]
            prev_mag = mag[:, -1, :].copy()

            np.subtract(mag, prev, out=prev)
            np.maximum(prev, np.float32(0.0), out=prev)
            prev *= sens
            np.maximum(mag, np.float32(1e-6), out=mag)
            prev /= mag
            del mag
            np.clip(prev, np.float32(0.0), sens, out=prev)

            scale, smooth_state = smooth_stft_gain_inplace(
                prev,
                smooth_state,
                attack_ms=4.0,
                release_ms=35.0,
                hop=h,
                sample_rate=sr,
            )
            scale = condition_stft_mask(scale, max_ir_half_len=fft // 2)
            spec_chunk *= scale
            return spec_chunk

        wet = process_stft_chunks_f32(
            dry,
            _specdiff_chunk,
            n_fft=self.n_fft,
            hop=self.hop_length,
            chunk_frames=256,
            zero_pad=2,
        )
        return _blend(dry, wet, self.mix)


@dataclass(frozen=True)
class EcoSeeResult:
    """Bioacoustic and ecoacoustic metrics computed by :class:`EcoSee`."""

    aci: float
    ndsi: float
    adi: float
    spectral_entropy: float
    biophony_energy: float
    anthrophony_energy: float
    biophony_ratio: float
    anthrophony_ratio: float

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-serializable dictionary of ecoacoustic metrics."""
        return {
            "aci": self.aci,
            "ndsi": self.ndsi,
            "adi": self.adi,
            "spectral_entropy": self.spectral_entropy,
            "biophony_energy": self.biophony_energy,
            "anthrophony_energy": self.anthrophony_energy,
            "biophony_ratio": self.biophony_ratio,
            "anthrophony_ratio": self.anthrophony_ratio,
        }


@dataclass
class EcoSee:
    """Bioacoustic / ecoacoustic soundscape analyzer (ACI, NDSI, ADI, spectral entropy)."""

    n_fft: int = 1024
    hop_length: int = 512
    anthrophony_band_hz: tuple[float, float] = (1000.0, 2000.0)
    biophony_band_hz: tuple[float, float] = (2000.0, 8000.0)
    adi_max_hz: float = 10000.0
    adi_num_bands: int = 10

    def analyze(self, buf: AudioBuffer) -> EcoSeeResult:
        """Compute ACI, NDSI, ADI, spectral entropy, and biophony/anthrophony ratios."""
        if buf.num_samples == 0:
            return EcoSeeResult(
                aci=0.0,
                ndsi=0.0,
                adi=0.0,
                spectral_entropy=0.0,
                biophony_energy=0.0,
                anthrophony_energy=0.0,
                biophony_ratio=0.0,
                anthrophony_ratio=0.0,
            )
        mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
        stereo_mono = np.vstack([mono, mono]).astype(np.float32)
        spec, fft = stft_stereo_f32(stereo_mono, self.n_fft, self.hop_length)
        mag = np.abs(spec[0])  # (n_frames, n_bins)
        power = mag**2
        freqs = np.fft.rfftfreq(fft, d=1.0 / float(buf.sample_rate))

        # 1. ACI: Acoustic Complexity Index = sum_f (sum_t |I_{t+1,f} - I_{t,f}| / sum_t I_{t,f})
        if mag.shape[0] >= 2:
            num = np.sum(np.abs(np.diff(mag, axis=0)), axis=0)
            den = np.sum(mag, axis=0)
            valid = den > 1e-12
            aci = float(np.sum(num[valid] / den[valid]))
        else:
            aci = 0.0

        # 2. NDSI: Normalized Difference Soundscape Index = (B - A) / (B + A)
        a_lo, a_hi = self.anthrophony_band_hz
        b_lo, b_hi = self.biophony_band_hz
        anthro_mask = (freqs >= a_lo) & (freqs < a_hi)
        bio_mask = (freqs >= b_lo) & (freqs <= b_hi)
        anthro_energy = float(np.sum(power[:, anthro_mask]))
        bio_energy = float(np.sum(power[:, bio_mask]))
        total_ab = bio_energy + anthro_energy
        ndsi = (
            float((bio_energy - anthro_energy) / total_ab) if total_ab > 1e-18 else 0.0
        )
        total_energy = float(np.sum(power)) + 1e-18
        bio_ratio = float(bio_energy / total_energy)
        anthro_ratio = float(anthro_energy / total_energy)

        # 3. ADI: Acoustic Diversity Index (Shannon entropy across frequency bands)
        band_edges = np.linspace(
            0.0, min(self.adi_max_hz, 0.5 * buf.sample_rate), self.adi_num_bands + 1
        )
        band_props = np.zeros(self.adi_num_bands, dtype=np.float64)
        thresh = float(np.mean(mag)) * 0.25 + 1e-12
        for i in range(self.adi_num_bands):
            bmask = (freqs >= band_edges[i]) & (freqs < band_edges[i + 1])
            if np.any(bmask):
                band_props[i] = float(np.mean(mag[:, bmask] > thresh))
        prop_sum = float(np.sum(band_props))
        if prop_sum > 1e-12:
            p = band_props / prop_sum
            p = p[p > 0.0]
            adi = float(-np.sum(p * np.log(p)))
        else:
            adi = 0.0

        # 4. Normalized Spectral Entropy (0..1)
        mean_psd = np.mean(power, axis=0)
        psd_sum = float(np.sum(mean_psd))
        if psd_sum > 1e-18 and mean_psd.size > 1:
            p_spec = mean_psd / psd_sum
            p_spec = p_spec[p_spec > 0.0]
            spectral_entropy = float(
                -np.sum(p_spec * np.log(p_spec)) / math.log(mean_psd.size)
            )
        else:
            spectral_entropy = 0.0

        return EcoSeeResult(
            aci=aci,
            ndsi=float(np.clip(ndsi, -1.0, 1.0)),
            adi=max(0.0, adi),
            spectral_entropy=float(np.clip(spectral_entropy, 0.0, 1.0)),
            biophony_energy=bio_energy,
            anthrophony_energy=anthro_energy,
            biophony_ratio=float(np.clip(bio_ratio, 0.0, 1.0)),
            anthrophony_ratio=float(np.clip(anthro_ratio, 0.0, 1.0)),
        )

    def __call__(self, buf: AudioBuffer) -> EcoSeeResult:
        return self.analyze(buf)

    def summary(self, buf: AudioBuffer) -> dict[str, Any]:
        """Return a JSON-serializable ecoacoustic analysis summary."""
        return self.analyze(buf).to_dict()
