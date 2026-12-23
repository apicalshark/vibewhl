"""Deterministic AudioAnalyzer for loudness, dynamics, stereo, spectral, and artifact metering."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import fft as sp_fft
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.master import measure_true_peak_dbtp

# Exact ITU-R BS.1770-4 K-weighting SOS coefficients for 48 kHz.
_K_WEIGHT_SOS_48K = np.array(
    [
        [
            1.53512485958697,
            -2.69169618940638,
            1.19839281085285,
            1.0,
            -1.69065929318241,
            0.73248077421585,
        ],
        [
            1.0,
            -2.0,
            1.0,
            1.0,
            -1.99004745483398,
            0.99007225036621,
        ],
    ],
    dtype=np.float64,
)

# 6-band spectral partitioning (Hz): (low_inclusive, high_exclusive)
_SPECTRAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub", 20.0, 60.0),
    ("bass", 60.0, 250.0),
    ("low_mid", 250.0, 500.0),
    ("mid", 500.0, 2000.0),
    ("upper_mid", 2000.0, 6000.0),
    ("air", 6000.0, 20000.1),
)

_SUB_LP_SOS_48K = signal.butter(4, 120.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
_SUB_DECIM_FACTOR = 16
_SUB_LP_SOS_3K = signal.butter(
    4, 120.0, btype="lowpass", fs=SAMPLE_RATE // _SUB_DECIM_FACTOR, output="sos"
)
_HANN_WIN_4096 = signal.windows.hann(4096, sym=False).astype(np.float32)
_HANN_SCALE_4096 = 1.0 / float(np.sum(_HANN_WIN_4096) ** 2)
_RFFT_FREQS_4096 = np.fft.rfftfreq(4096, d=1.0 / SAMPLE_RATE)
_FLOOR_DB = -120.0
_SHORT_TERM_HOP_SEC = 0.1

CurveMode = Literal["full", "downsampled", "none"]
_VALID_CURVE_MODES: tuple[str, ...] = ("full", "downsampled", "none")
_BAND_NAMES: tuple[str, ...] = tuple(name for name, _, _ in _SPECTRAL_BANDS)


def _validate_curve_options(curve_mode: str, curve_max_points: int = 60) -> None:
    if curve_mode not in _VALID_CURVE_MODES:
        raise ValueError(
            f"Unknown curve_mode {curve_mode!r}; expected one of {_VALID_CURVE_MODES}"
        )
    if (
        isinstance(curve_max_points, bool)
        or not isinstance(curve_max_points, int)
        or curve_max_points < 1
    ):
        raise ValueError(
            f"curve_max_points must be an integer >= 1, got {curve_max_points!r}"
        )


def _downsample_curve(curve: list[float], max_points: int) -> tuple[list[float], float]:
    n = len(curve)
    if n == 0:
        return [], _SHORT_TERM_HOP_SEC
    if n <= max_points:
        return [round(float(v), 2) for v in curve], _SHORT_TERM_HOP_SEC
    arr = np.asarray(curve, dtype=np.float64)
    buckets = np.array_split(arr, max_points)
    downsampled = [round(float(np.mean(bucket)), 2) for bucket in buckets]
    hop_sec = round(_SHORT_TERM_HOP_SEC * (n / float(len(downsampled))), 4)
    return downsampled, hop_sec


def _lin_to_db(val: float, floor_db: float = _FLOOR_DB) -> float:
    if not np.isfinite(val) or val <= 0.0:
        return floor_db
    return float(max(floor_db, 20.0 * np.log10(val)))


def _pow_to_db(val: float, floor_db: float = _FLOOR_DB) -> float:
    if not np.isfinite(val) or val <= 0.0:
        return floor_db
    return float(max(floor_db, 10.0 * np.log10(val)))


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        if np.isnan(obj):
            return None
        if np.isposinf(obj):
            return 1e9
        if np.isneginf(obj):
            return _FLOOR_DB
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    return obj


@dataclass(frozen=True)
class AudioAnalysisReport:
    """Deterministic metering & diagnostic report for a stereo AudioBuffer."""

    # Metadata
    sample_rate: int
    num_samples: int
    duration_seconds: float

    # Loudness (ITU-R BS.1770-4 / EBU R128)
    integrated_lufs: float
    short_term_lufs_max: float
    short_term_lufs_min: float
    short_term_lufs_curve: list[float]
    momentary_lufs_max: float
    lra_lu: float

    # Level & Dynamics
    sample_peak_dbfs: float
    true_peak_dbtp: float
    rms_dbfs: float
    crest_factor_db: float

    # Stereo Metrics
    phase_correlation: float
    side_to_mid_ratio_db: float
    sub_bass_stereo_width: float
    sub_bass_correlation: float

    # Spectral Metrics
    band_energy_db: dict[str, float]
    band_energy_ratio: dict[str, float]
    spectral_centroid_hz: float
    spectral_tilt_db_per_oct: float
    harshness_index_db: float

    # Artifact Detectors
    dc_offset_l: float
    dc_offset_r: float
    dc_offset_max: float
    has_nan_or_inf: bool
    max_sample_jump: float
    click_count: int
    leading_silence_sec: float
    trailing_silence_sec: float
    tail_length_sec: float
    is_silent: bool

    # Export Metadata (optional; populated when exporting M4A via Session.render)
    m4a_trim_db: float | None = None

    def to_dict(
        self,
        *,
        curve_mode: CurveMode = "full",
        curve_max_points: int = 60,
    ) -> dict[str, Any]:
        _validate_curve_options(curve_mode, curve_max_points)
        data: dict[str, Any] = _sanitize_json_value(asdict(self))
        if curve_mode == "none":
            data.pop("short_term_lufs_curve", None)
        elif curve_mode == "downsampled":
            curve_ds, hop_sec = _downsample_curve(
                self.short_term_lufs_curve, curve_max_points
            )
            data["short_term_lufs_curve"] = _sanitize_json_value(curve_ds)
            data["short_term_lufs_curve_hop_sec"] = hop_sec
        return data

    def to_json(
        self,
        *,
        indent: int = 2,
        curve_mode: CurveMode = "full",
        curve_max_points: int = 60,
    ) -> str:
        return json.dumps(
            self.to_dict(curve_mode=curve_mode, curve_max_points=curve_max_points),
            indent=indent,
            allow_nan=False,
        )

    def summary_text(self) -> str:
        """Compact, human-readable text summary of the analysis report."""
        bands = " | ".join(f"{k}:{v:+.1f}dB" for k, v in self.band_energy_db.items())
        lines = [
            f"Audio Analysis ({self.duration_seconds:.2f}s @ {self.sample_rate} Hz)",
            (
                f"  Loudness:  Integrated={self.integrated_lufs:.2f} LUFS | "
                f"ST max/min={self.short_term_lufs_max:.2f}/{self.short_term_lufs_min:.2f} LUFS | "
                f"Momentary max={self.momentary_lufs_max:.2f} LUFS | LRA={self.lra_lu:.2f} LU"
            ),
            (
                f"  Dynamics:  Peak={self.sample_peak_dbfs:.2f} dBFS | "
                f"TruePeak={self.true_peak_dbtp:.2f} dBTP | "
                f"RMS={self.rms_dbfs:.2f} dBFS | Crest={self.crest_factor_db:.2f} dB"
            ),
            (
                f"  Stereo:    Corr={self.phase_correlation:+.3f} | "
                f"S/M={self.side_to_mid_ratio_db:+.1f} dB | "
                f"Sub(<120Hz) width={self.sub_bass_stereo_width:.3f} "
                f"(corr={self.sub_bass_correlation:+.3f})"
            ),
            (
                f"  Spectral:  Centroid={self.spectral_centroid_hz:.0f} Hz | "
                f"Tilt={self.spectral_tilt_db_per_oct:+.2f} dB/oct | "
                f"Harsh(2.5-4k)={self.harshness_index_db:+.1f} dB"
            ),
            f"  Bands:     {bands}",
            (
                f"  Artifacts: DC={self.dc_offset_max:.5f} | NaN/Inf={self.has_nan_or_inf} | "
                f"MaxJump={self.max_sample_jump:.4f} | Clicks={self.click_count} | "
                f"Silence(lead/trail)={self.leading_silence_sec:.2f}s/{self.trailing_silence_sec:.2f}s"
            ),
        ]
        if self.m4a_trim_db is not None:
            lines.append(f"  M4A Export: Trim={self.m4a_trim_db:+.2f} dB")
        return "\n".join(lines)


class AudioAnalyzer:
    """Deterministic metering engine for AudioBuffers and WAV files."""

    def __init__(
        self,
        *,
        silence_threshold_dbfs: float = -60.0,
        click_jump_threshold: float = 0.25,
    ) -> None:
        self.silence_threshold_dbfs = float(silence_threshold_dbfs)
        self.click_jump_threshold = float(click_jump_threshold)

    def analyze(
        self,
        source: AudioBuffer | str | Path,
        *,
        true_peak_dbtp: float | None = None,
    ) -> AudioAnalysisReport:
        buf = (
            AudioBuffer.load_wav(source) if isinstance(source, (str, Path)) else source
        )
        if not isinstance(buf, AudioBuffer):
            raise TypeError(
                f"AudioAnalyzer.analyze expected AudioBuffer or path, got {type(buf).__name__}"
            )

        n = buf.num_samples
        dur = float(n) / float(SAMPLE_RATE)
        raw = buf.data
        has_nan_or_inf = bool(not np.all(np.isfinite(raw)))
        if n == 0:
            return self._empty_report(has_nan_or_inf=has_nan_or_inf)

        if has_nan_or_inf:
            clean_f32 = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32, copy=False
            )
            clean_buf = AudioBuffer(clean_f32)
        else:
            clean_f32 = raw
            clean_buf = buf

        # 1. Level & Dynamics
        abs_data = np.abs(clean_f32)
        sample_peak = float(np.max(abs_data))
        sample_peak_dbfs = _lin_to_db(sample_peak)
        e_l = float(np.dot(clean_f32[0], clean_f32[0]))
        e_r = float(np.dot(clean_f32[1], clean_f32[1]))
        rms = float(np.sqrt(max(0.0, e_l + e_r) / float(2 * n)))
        rms_dbfs = _lin_to_db(rms)
        crest_factor_db = (
            float(max(0.0, sample_peak_dbfs - rms_dbfs)) if sample_peak > 0.0 else 0.0
        )
        if true_peak_dbtp is not None and not has_nan_or_inf:
            measured_true_peak = float(true_peak_dbtp)
        else:
            measured_true_peak = float(
                measure_true_peak_dbtp(clean_buf, oversample=8, quality="VHQ")
            )
        if not np.isfinite(measured_true_peak):
            measured_true_peak = _FLOOR_DB
        true_peak_dbtp = measured_true_peak

        # 2. Loudness (ITU-R BS.1770-4 / EBU R128)
        (
            integrated_lufs,
            st_max,
            st_min,
            st_curve,
            mom_max,
            lra_lu,
        ) = self._compute_loudness(clean_f32)

        # 3. Stereo Metrics
        phase_corr, sm_ratio_db, sub_width, sub_corr = self._compute_stereo(
            clean_f32, e_l=e_l, e_r=e_r
        )

        # 4. Spectral Metrics
        band_db, band_ratio, centroid_hz, tilt_db_oct, harsh_db = (
            self._compute_spectral(clean_f32)
        )

        # 5. Artifact Detectors
        dc_l = float(np.mean(clean_f32[0], dtype=np.float64))
        dc_r = float(np.mean(clean_f32[1], dtype=np.float64))
        dc_max = float(max(abs(dc_l), abs(dc_r)))
        max_jump, click_count = self._detect_clicks(clean_f32)
        lead_sil, trail_sil, tail_len, is_silent = self._detect_silence(abs_data)

        return AudioAnalysisReport(
            sample_rate=SAMPLE_RATE,
            num_samples=n,
            duration_seconds=dur,
            integrated_lufs=integrated_lufs,
            short_term_lufs_max=st_max,
            short_term_lufs_min=st_min,
            short_term_lufs_curve=st_curve,
            momentary_lufs_max=mom_max,
            lra_lu=lra_lu,
            sample_peak_dbfs=sample_peak_dbfs,
            true_peak_dbtp=true_peak_dbtp,
            rms_dbfs=rms_dbfs,
            crest_factor_db=crest_factor_db,
            phase_correlation=phase_corr,
            side_to_mid_ratio_db=sm_ratio_db,
            sub_bass_stereo_width=sub_width,
            sub_bass_correlation=sub_corr,
            band_energy_db=band_db,
            band_energy_ratio=band_ratio,
            spectral_centroid_hz=centroid_hz,
            spectral_tilt_db_per_oct=tilt_db_oct,
            harshness_index_db=harsh_db,
            dc_offset_l=dc_l,
            dc_offset_r=dc_r,
            dc_offset_max=dc_max,
            has_nan_or_inf=has_nan_or_inf,
            max_sample_jump=max_jump,
            click_count=click_count,
            leading_silence_sec=lead_sil,
            trailing_silence_sec=trail_sil,
            tail_length_sec=tail_len,
            is_silent=is_silent,
        )

    def _empty_report(self, *, has_nan_or_inf: bool) -> AudioAnalysisReport:
        zero_bands = {name: _FLOOR_DB for name, _, _ in _SPECTRAL_BANDS}
        zero_ratios = {name: 0.0 for name, _, _ in _SPECTRAL_BANDS}
        return AudioAnalysisReport(
            sample_rate=SAMPLE_RATE,
            num_samples=0,
            duration_seconds=0.0,
            integrated_lufs=_FLOOR_DB,
            short_term_lufs_max=_FLOOR_DB,
            short_term_lufs_min=_FLOOR_DB,
            short_term_lufs_curve=[],
            momentary_lufs_max=_FLOOR_DB,
            lra_lu=0.0,
            sample_peak_dbfs=_FLOOR_DB,
            true_peak_dbtp=_FLOOR_DB,
            rms_dbfs=_FLOOR_DB,
            crest_factor_db=0.0,
            phase_correlation=0.0,
            side_to_mid_ratio_db=_FLOOR_DB,
            sub_bass_stereo_width=0.0,
            sub_bass_correlation=0.0,
            band_energy_db=zero_bands,
            band_energy_ratio=zero_ratios,
            spectral_centroid_hz=0.0,
            spectral_tilt_db_per_oct=0.0,
            harshness_index_db=_FLOOR_DB,
            dc_offset_l=0.0,
            dc_offset_r=0.0,
            dc_offset_max=0.0,
            has_nan_or_inf=has_nan_or_inf,
            max_sample_jump=0.0,
            click_count=0,
            leading_silence_sec=0.0,
            trailing_silence_sec=0.0,
            tail_length_sec=0.0,
            is_silent=True,
        )

    @staticmethod
    def _window_lufs_hops(
        cs_hop: np.ndarray,
        total_energy: float,
        n: int,
        win_hops: int,
        win_samples: int,
    ) -> np.ndarray:
        if n == 0:
            return np.array([], dtype=np.float64)
        if n < win_samples:
            # Single window zero-padded to the full window length (silence counts
            # toward the window energy), not a whole-file average that fabricates
            # up to +6 dB on short programmes.
            mean_sq = total_energy / float(win_samples)
            val = -0.691 + 10.0 * np.log10(mean_sq) if mean_sq > 1e-18 else _FLOOR_DB
            return np.array([max(_FLOOR_DB, val)], dtype=np.float64)
        n_windows = cs_hop.size - win_hops
        mean_sq = (
            cs_hop[win_hops : win_hops + n_windows] - cs_hop[:n_windows]
        ) / float(win_samples)
        with np.errstate(divide="ignore"):
            lufs = np.where(
                mean_sq > 1e-18,
                -0.691 + 10.0 * np.log10(np.maximum(mean_sq, 1e-18)),
                _FLOOR_DB,
            )
        return np.maximum(lufs, _FLOOR_DB)

    def _compute_loudness(
        self, data: np.ndarray
    ) -> tuple[float, float, float, list[float], float, float]:
        n = data.shape[1]
        kw = signal.sosfilt(_K_WEIGHT_SOS_48K, data, axis=1)

        hop_100ms = round(0.1 * SAMPLE_RATE)
        win_400ms = round(0.4 * SAMPLE_RATE)
        win_3s = round(3.0 * SAMPLE_RATE)
        win_400ms_hops = win_400ms // hop_100ms
        win_3s_hops = win_3s // hop_100ms

        n_full_hops = n // hop_100ms
        cs_hop = np.empty(n_full_hops + 1, dtype=np.float64)
        cs_hop[0] = 0.0
        if n_full_hops > 0:
            kw_blk = kw[:, : n_full_hops * hop_100ms].reshape(2, n_full_hops, hop_100ms)
            hop_e = np.einsum("ijk,ijk->j", kw_blk, kw_blk)
            np.cumsum(hop_e, out=cs_hop[1:])
        rem = n - n_full_hops * hop_100ms
        rem_e = float(np.sum(kw[:, n_full_hops * hop_100ms :] ** 2)) if rem > 0 else 0.0
        total_e = float(cs_hop[-1]) + rem_e

        # Momentary (400 ms, 100 ms hop = 75% overlap per BS.1770-4)
        mom_blocks = self._window_lufs_hops(
            cs_hop, total_e, n, win_400ms_hops, win_400ms
        )
        mom_max = float(np.max(mom_blocks)) if mom_blocks.size else _FLOOR_DB

        # Integrated LUFS (BS.1770-4 dual-gate on 400 ms / 75% overlap blocks;
        # BS.1770 defines the gate sets with strict > thresholds)
        abs_gated = mom_blocks[mom_blocks > -70.0]
        if abs_gated.size == 0:
            integrated_lufs = _FLOOR_DB
        else:
            abs_pow = np.power(10.0, (abs_gated + 0.691) / 10.0)
            ungated_lufs = -0.691 + 10.0 * float(np.log10(np.mean(abs_pow)))
            rel_gated = abs_gated[abs_gated > ungated_lufs - 10.0]
            if rel_gated.size == 0:
                integrated_lufs = float(max(_FLOOR_DB, ungated_lufs))
            else:
                rel_pow = np.power(10.0, (rel_gated + 0.691) / 10.0)
                integrated_lufs = float(
                    max(_FLOOR_DB, -0.691 + 10.0 * float(np.log10(np.mean(rel_pow))))
                )

        # Short-term (3.0 s, 100 ms hop) & EBU Tech 3342 LRA.
        # LRA appends 1.5 s of silence before the short-term windows (Tech 3342 /
        # pyloudnorm), so programme endings decay through the window instead of
        # truncating; the reported ST curve/max/min use the unpadded blocks.
        st_blocks = self._window_lufs_hops(cs_hop, total_e, n, win_3s_hops, win_3s)
        if st_blocks.size == 0:
            st_max, st_min, lra_lu = _FLOOR_DB, _FLOOR_DB, 0.0
        else:
            st_max = float(np.max(st_blocks))
            st_gated = st_blocks[st_blocks > -70.0]
            st_min = float(np.min(st_gated)) if st_gated.size else _FLOOR_DB
            pad_silence = round(1.5 * SAMPLE_RATE)
            n_ext = n + pad_silence
            n_ext_hops = n_ext // hop_100ms
            cs_hop_ext = np.concatenate(
                [cs_hop, np.full(n_ext_hops - n_full_hops, total_e, dtype=np.float64)]
            )
            st_lra_blocks = self._window_lufs_hops(
                cs_hop_ext, total_e, n_ext, win_3s_hops, win_3s
            )
            st_abs = st_lra_blocks[st_lra_blocks > -70.0]
            if st_abs.size < 2:
                lra_lu = 0.0
            else:
                st_pow = np.power(10.0, (st_abs + 0.691) / 10.0)
                st_mean = -0.691 + 10.0 * float(np.log10(np.mean(st_pow)))
                st_rel = st_abs[st_abs > st_mean - 20.0]
                if st_rel.size < 2:
                    lra_lu = 0.0
                else:
                    lra_lu = float(
                        np.percentile(st_rel, 95) - np.percentile(st_rel, 10)
                    )

        st_curve = [round(float(v), 2) for v in st_blocks.tolist()]
        return integrated_lufs, st_max, st_min, st_curve, mom_max, lra_lu

    @staticmethod
    def _compute_stereo(
        data: np.ndarray, *, e_l: float | None = None, e_r: float | None = None
    ) -> tuple[float, float, float, float]:
        left, right = data[0], data[1]
        n_int = left.size
        n = float(n_int)
        if e_l is None:
            e_l = float(np.dot(left, left))
        if e_r is None:
            e_r = float(np.dot(right, right))
        dot_lr = float(np.dot(left, right))
        denom = float(np.sqrt(e_l * e_r))
        phase_corr = float(np.clip(dot_lr / denom, -1.0, 1.0)) if denom > 1e-18 else 0.0

        mid_rms = float(np.sqrt(max(0.0, 0.25 * (e_l + e_r + 2.0 * dot_lr)) / n))
        side_rms = float(np.sqrt(max(0.0, 0.25 * (e_l + e_r - 2.0 * dot_lr)) / n))
        if mid_rms <= 1e-12 and side_rms <= 1e-12:
            sm_ratio_db = _FLOOR_DB
        elif mid_rms <= 1e-12:
            sm_ratio_db = 60.0
        elif side_rms <= 1e-12:
            sm_ratio_db = _FLOOR_DB
        else:
            sm_ratio_db = float(
                np.clip(20.0 * np.log10(side_rms / mid_rms), _FLOOR_DB, 60.0)
            )

        # Sub-bass (<120 Hz) stereo width & phase correlation.
        # Decimate 16x (48 kHz -> 3 kHz, Nyquist 1.5 kHz >> 120 Hz) before 4th-order
        # Butterworth lowpass for 16x fewer IIR samples with < 0.02 dB passband droop.
        if n_int >= _SUB_DECIM_FACTOR * 4:
            m = (n_int // _SUB_DECIM_FACTOR) * _SUB_DECIM_FACTOR
            dec = (
                data[:, :m]
                .reshape(2, -1, _SUB_DECIM_FACTOR)
                .mean(axis=2, dtype=np.float64)
            )
            sub = signal.sosfilt(_SUB_LP_SOS_3K, dec, axis=1)
        else:
            sub = signal.sosfilt(
                _SUB_LP_SOS_48K, data.astype(np.float64, copy=False), axis=1
            )
        sub_l, sub_r = sub[0], sub[1]
        sub_el = float(np.dot(sub_l, sub_l))
        sub_er = float(np.dot(sub_r, sub_r))
        sub_dot = float(np.dot(sub_l, sub_r))
        sub_denom = float(np.sqrt(sub_el * sub_er))
        sub_corr = (
            float(np.clip(sub_dot / sub_denom, -1.0, 1.0)) if sub_denom > 1e-18 else 0.0
        )
        e_m = max(0.0, 0.25 * (sub_el + sub_er + 2.0 * sub_dot))
        e_s = max(0.0, 0.25 * (sub_el + sub_er - 2.0 * sub_dot))
        sub_width = (
            float(np.clip(e_s / (e_m + e_s), 0.0, 1.0)) if (e_m + e_s) > 1e-18 else 0.0
        )

        return phase_corr, sm_ratio_db, sub_width, sub_corr

    @staticmethod
    def _compute_spectral(
        data: np.ndarray,
    ) -> tuple[dict[str, float], dict[str, float], float, float, float]:
        mono = 0.5 * (data[0] + data[1])
        n = mono.size
        nperseg = min(4096, n)
        if nperseg < 16:
            return (
                {name: _FLOOR_DB for name, _, _ in _SPECTRAL_BANDS},
                {name: 0.0 for name, _, _ in _SPECTRAL_BANDS},
                0.0,
                0.0,
                _FLOOR_DB,
            )

        hop = max(1, nperseg // 2)
        n_frames = 1 + (n - nperseg) // hop
        mono_c = np.ascontiguousarray(mono, dtype=np.float32)
        frames = np.lib.stride_tricks.as_strided(
            mono_c,
            shape=(n_frames, nperseg),
            strides=(mono_c.strides[0] * hop, mono_c.strides[0]),
        )
        if nperseg == 4096:
            win = _HANN_WIN_4096
            scale = _HANN_SCALE_4096
            freqs = _RFFT_FREQS_4096
        else:
            win = signal.windows.hann(nperseg, sym=False).astype(np.float32)
            scale = 1.0 / float(np.sum(win) ** 2)
            freqs = np.fft.rfftfreq(nperseg, d=1.0 / SAMPLE_RATE)
        spec = sp_fft.rfft(frames * win, axis=1, overwrite_x=True)
        pxx = (
            np.mean(
                spec.real * spec.real + spec.imag * spec.imag, axis=0, dtype=np.float64
            )
            * scale
        )
        if nperseg % 2 == 0:
            pxx[1:-1] *= 2.0
        else:
            pxx[1:] *= 2.0
        pxx = np.maximum(pxx, 0.0)
        broad_mask = (freqs >= 20.0) & (freqs <= 20000.0)
        total_energy = float(np.sum(pxx[broad_mask]))

        band_db: dict[str, float] = {}
        band_ratio: dict[str, float] = {}
        for name, lo, hi in _SPECTRAL_BANDS:
            mask = (freqs >= lo) & (freqs < hi)
            e = float(np.sum(pxx[mask]))
            band_db[name] = _pow_to_db(e)
            band_ratio[name] = float(e / total_energy) if total_energy > 1e-20 else 0.0

        if total_energy > 1e-20:
            centroid_hz = float(
                np.sum(freqs[broad_mask] * pxx[broad_mask]) / total_energy
            )
        else:
            centroid_hz = 0.0

        # Spectral tilt (dB/octave across 100 Hz .. 16 kHz)
        tilt_mask = (freqs >= 100.0) & (freqs <= 16000.0)
        if np.count_nonzero(tilt_mask) >= 2 and total_energy > 1e-20:
            x_oct = np.log2(freqs[tilt_mask])
            y_db = 10.0 * np.log10(np.maximum(pxx[tilt_mask], 1e-20))
            x_centered = x_oct - np.mean(x_oct)
            denom = float(np.sum(x_centered * x_centered))
            tilt_db_oct = (
                float(np.sum(x_centered * (y_db - np.mean(y_db))) / denom)
                if denom > 1e-12
                else 0.0
            )
        else:
            tilt_db_oct = 0.0

        # Ear-fatigue 2.5 - 4.0 kHz harshness index (dB relative to total broadband energy)
        harsh_mask = (freqs >= 2500.0) & (freqs <= 4000.0)
        harsh_e = float(np.sum(pxx[harsh_mask]))
        if total_energy > 1e-20 and harsh_e > 1e-24:
            harsh_db = float(max(_FLOOR_DB, 10.0 * np.log10(harsh_e / total_energy)))
        else:
            harsh_db = _FLOOR_DB

        return band_db, band_ratio, centroid_hz, tilt_db_oct, harsh_db

    def _detect_clicks(self, data: np.ndarray) -> tuple[float, int]:
        n = data.shape[1]
        if n < 3:
            if n == 2:
                return float(np.max(np.abs(data[:, 1] - data[:, 0]))), 0
            return 0.0, 0

        d1_signed = np.diff(data, axis=1)
        d1 = np.abs(d1_signed)
        max_jump = float(np.max(d1))
        # Second-order difference isolates sharp impulses/step clicks from smooth waveforms.
        d2 = np.abs(np.diff(d1_signed, axis=1))
        click_count = 0
        stride = max(1, d2.shape[1] // 32768)
        for ch in range(2):
            med_d2 = float(np.median(d2[ch, ::stride]))
            # Threshold requires both an absolute jump floor and strong outlier status vs local signal
            thresh = max(self.click_jump_threshold * 1.5, 12.0 * med_d2)
            hits = np.flatnonzero(
                (d2[ch] > thresh) & (d1[ch, :-1] > self.click_jump_threshold)
            )
            if hits.size > 0:
                # Coalesce contiguous/nearby samples (within 32 samples = 0.67 ms) into one click event
                click_count += 1 + int(np.sum(np.diff(hits) > 32))
        return max_jump, click_count

    def _detect_silence(self, abs_data: np.ndarray) -> tuple[float, float, float, bool]:
        n = abs_data.shape[1]
        thresh = float(10.0 ** (self.silence_threshold_dbfs / 20.0))
        peak_env = np.maximum(abs_data[0], abs_data[1])
        active = peak_env >= thresh
        if not np.any(active):
            dur = float(n) / float(SAMPLE_RATE)
            return dur, dur, 0.0, True
        first_idx = int(np.argmax(active))
        last_idx = n - 1 - int(np.argmax(active[::-1]))
        lead_sec = float(first_idx) / float(SAMPLE_RATE)
        trail_sec = float(n - 1 - last_idx) / float(SAMPLE_RATE)
        tail_len_sec = float(last_idx + 1 - first_idx) / float(SAMPLE_RATE)
        return lead_sec, trail_sec, tail_len_sec, False


@dataclass(frozen=True)
class ReportDiff:
    """Metric-by-metric delta between a baseline and candidate AudioAnalysisReport.

    All numeric deltas are computed as ``candidate - baseline``.
    """

    # Metadata
    duration_seconds_delta: float

    # Loudness (ITU-R BS.1770-4 / EBU R128)
    integrated_lufs_delta: float
    short_term_lufs_max_delta: float
    short_term_lufs_min_delta: float
    momentary_lufs_max_delta: float
    lra_lu_delta: float

    # Level & Dynamics
    sample_peak_dbfs_delta: float
    true_peak_dbtp_delta: float
    rms_dbfs_delta: float
    crest_factor_db_delta: float

    # Stereo Metrics
    phase_correlation_delta: float
    side_to_mid_ratio_db_delta: float
    sub_bass_stereo_width_delta: float
    sub_bass_correlation_delta: float

    # Spectral Metrics (6-band + broadband)
    band_energy_db_delta: dict[str, float]
    band_energy_ratio_delta: dict[str, float]
    spectral_centroid_hz_delta: float
    spectral_tilt_db_per_oct_delta: float
    harshness_index_db_delta: float

    # Artifact Counts & Indicators
    dc_offset_max_delta: float
    max_sample_jump_delta: float
    click_count_delta: int
    baseline_click_count: int
    candidate_click_count: int
    has_nan_or_inf_baseline: bool
    has_nan_or_inf_candidate: bool
    leading_silence_sec_delta: float
    trailing_silence_sec_delta: float
    is_silent_baseline: bool
    is_silent_candidate: bool

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_value(asdict(self))

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def summary_text(self) -> str:
        """Compact, human-readable text summary of metric changes (candidate - baseline)."""
        bands = " | ".join(
            f"{k}:{v:+.1f}dB" for k, v in self.band_energy_db_delta.items()
        )
        lines = [
            f"Audio Analysis Diff (candidate vs baseline, dur {self.duration_seconds_delta:+.2f}s)",
            (
                f"  Loudness:  Integrated={self.integrated_lufs_delta:+.2f} LUFS | "
                f"ST max/min={self.short_term_lufs_max_delta:+.2f}/{self.short_term_lufs_min_delta:+.2f} LUFS | "
                f"Momentary max={self.momentary_lufs_max_delta:+.2f} LUFS | LRA={self.lra_lu_delta:+.2f} LU"
            ),
            (
                f"  Dynamics:  Peak={self.sample_peak_dbfs_delta:+.2f} dBFS | "
                f"TruePeak={self.true_peak_dbtp_delta:+.2f} dBTP | "
                f"RMS={self.rms_dbfs_delta:+.2f} dBFS | Crest={self.crest_factor_db_delta:+.2f} dB"
            ),
            (
                f"  Stereo:    Corr={self.phase_correlation_delta:+.3f} | "
                f"S/M={self.side_to_mid_ratio_db_delta:+.1f} dB | "
                f"Sub(<120Hz) width={self.sub_bass_stereo_width_delta:+.3f} "
                f"(corr={self.sub_bass_correlation_delta:+.3f})"
            ),
            (
                f"  Spectral:  Centroid={self.spectral_centroid_hz_delta:+.0f} Hz | "
                f"Tilt={self.spectral_tilt_db_per_oct_delta:+.2f} dB/oct | "
                f"Harsh(2.5-4k)={self.harshness_index_db_delta:+.1f} dB"
            ),
            f"  Bands:     {bands}",
            (
                f"  Artifacts: Clicks={self.click_count_delta:+d} "
                f"({self.baseline_click_count}->{self.candidate_click_count}) | "
                f"DC={self.dc_offset_max_delta:+.5f} | "
                f"MaxJump={self.max_sample_jump_delta:+.4f} | "
                f"NaN/Inf={self.has_nan_or_inf_baseline}->{self.has_nan_or_inf_candidate} | "
                f"Silent={self.is_silent_baseline}->{self.is_silent_candidate}"
            ),
        ]
        return "\n".join(lines)


def _as_float(mapping: Mapping[str, Any], key: str) -> float:
    if key not in mapping:
        raise KeyError(f"Missing required report field: {key!r}")
    val = mapping[key]
    if val is None:
        return float("nan")
    if isinstance(val, bool) or not isinstance(
        val, (int, float, np.floating, np.integer)
    ):
        raise TypeError(
            f"Expected numeric value for report field {key!r}, got {type(val).__name__}"
        )
    return float(val)


def _as_int(mapping: Mapping[str, Any], key: str) -> int:
    if key not in mapping:
        raise KeyError(f"Missing required report field: {key!r}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(
            f"Expected int value for report field {key!r}, got {type(val).__name__}"
        )
    return int(val)


def _as_bool(mapping: Mapping[str, Any], key: str) -> bool:
    if key not in mapping:
        raise KeyError(f"Missing required report field: {key!r}")
    val = mapping[key]
    if not isinstance(val, bool):
        raise TypeError(
            f"Expected bool value for report field {key!r}, got {type(val).__name__}"
        )
    return val


def _as_bands(mapping: Mapping[str, Any], key: str) -> dict[str, float]:
    if key not in mapping:
        raise KeyError(f"Missing required report field: {key!r}")
    val = mapping[key]
    if not isinstance(val, Mapping):
        raise TypeError(
            f"Expected mapping for report field {key!r}, got {type(val).__name__}"
        )
    out: dict[str, float] = {}
    for band in _BAND_NAMES:
        if band not in val:
            raise KeyError(f"Missing band {band!r} in report field {key!r}")
        bval = val[band]
        if isinstance(bval, bool) or not isinstance(
            bval, (int, float, np.floating, np.integer)
        ):
            raise TypeError(
                f"Expected numeric value for {key}[{band!r}], got {type(bval).__name__}"
            )
        out[band] = float(bval)
    return out


def _normalize_report_mapping(
    report: AudioAnalysisReport | Mapping[str, Any],
) -> Mapping[str, Any]:
    if isinstance(report, AudioAnalysisReport):
        return report.to_dict(curve_mode="none")
    if isinstance(report, Mapping):
        return report
    raise TypeError(
        f"compare_reports expected AudioAnalysisReport or Mapping, got {type(report).__name__}"
    )


def compare_reports(
    baseline: AudioAnalysisReport | Mapping[str, Any],
    candidate: AudioAnalysisReport | Mapping[str, Any],
) -> ReportDiff:
    """Compute a deterministic metric diff (``candidate - baseline``) between two reports.

    Accepts ``AudioAnalysisReport`` instances or parsed JSON report dictionaries
    (regardless of whether ``short_term_lufs_curve`` was included, downsampled, or omitted).
    """
    b = _normalize_report_mapping(baseline)
    c = _normalize_report_mapping(candidate)

    b_band_db = _as_bands(b, "band_energy_db")
    c_band_db = _as_bands(c, "band_energy_db")
    b_band_ratio = _as_bands(b, "band_energy_ratio")
    c_band_ratio = _as_bands(c, "band_energy_ratio")

    b_clicks = _as_int(b, "click_count")
    c_clicks = _as_int(c, "click_count")

    return ReportDiff(
        duration_seconds_delta=_as_float(c, "duration_seconds")
        - _as_float(b, "duration_seconds"),
        integrated_lufs_delta=_as_float(c, "integrated_lufs")
        - _as_float(b, "integrated_lufs"),
        short_term_lufs_max_delta=_as_float(c, "short_term_lufs_max")
        - _as_float(b, "short_term_lufs_max"),
        short_term_lufs_min_delta=_as_float(c, "short_term_lufs_min")
        - _as_float(b, "short_term_lufs_min"),
        momentary_lufs_max_delta=_as_float(c, "momentary_lufs_max")
        - _as_float(b, "momentary_lufs_max"),
        lra_lu_delta=_as_float(c, "lra_lu") - _as_float(b, "lra_lu"),
        sample_peak_dbfs_delta=_as_float(c, "sample_peak_dbfs")
        - _as_float(b, "sample_peak_dbfs"),
        true_peak_dbtp_delta=_as_float(c, "true_peak_dbtp")
        - _as_float(b, "true_peak_dbtp"),
        rms_dbfs_delta=_as_float(c, "rms_dbfs") - _as_float(b, "rms_dbfs"),
        crest_factor_db_delta=_as_float(c, "crest_factor_db")
        - _as_float(b, "crest_factor_db"),
        phase_correlation_delta=_as_float(c, "phase_correlation")
        - _as_float(b, "phase_correlation"),
        side_to_mid_ratio_db_delta=_as_float(c, "side_to_mid_ratio_db")
        - _as_float(b, "side_to_mid_ratio_db"),
        sub_bass_stereo_width_delta=_as_float(c, "sub_bass_stereo_width")
        - _as_float(b, "sub_bass_stereo_width"),
        sub_bass_correlation_delta=_as_float(c, "sub_bass_correlation")
        - _as_float(b, "sub_bass_correlation"),
        band_energy_db_delta={
            band: c_band_db[band] - b_band_db[band] for band in _BAND_NAMES
        },
        band_energy_ratio_delta={
            band: c_band_ratio[band] - b_band_ratio[band] for band in _BAND_NAMES
        },
        spectral_centroid_hz_delta=_as_float(c, "spectral_centroid_hz")
        - _as_float(b, "spectral_centroid_hz"),
        spectral_tilt_db_per_oct_delta=(
            _as_float(c, "spectral_tilt_db_per_oct")
            - _as_float(b, "spectral_tilt_db_per_oct")
        ),
        harshness_index_db_delta=_as_float(c, "harshness_index_db")
        - _as_float(b, "harshness_index_db"),
        dc_offset_max_delta=_as_float(c, "dc_offset_max")
        - _as_float(b, "dc_offset_max"),
        max_sample_jump_delta=_as_float(c, "max_sample_jump")
        - _as_float(b, "max_sample_jump"),
        click_count_delta=c_clicks - b_clicks,
        baseline_click_count=b_clicks,
        candidate_click_count=c_clicks,
        has_nan_or_inf_baseline=_as_bool(b, "has_nan_or_inf"),
        has_nan_or_inf_candidate=_as_bool(c, "has_nan_or_inf"),
        leading_silence_sec_delta=_as_float(c, "leading_silence_sec")
        - _as_float(b, "leading_silence_sec"),
        trailing_silence_sec_delta=_as_float(c, "trailing_silence_sec")
        - _as_float(b, "trailing_silence_sec"),
        is_silent_baseline=_as_bool(b, "is_silent"),
        is_silent_candidate=_as_bool(c, "is_silent"),
    )


def analyze_audio(
    source: AudioBuffer | str | Path,
    *,
    silence_threshold_dbfs: float = -60.0,
    click_jump_threshold: float = 0.25,
    true_peak_dbtp: float | None = None,
) -> AudioAnalysisReport:
    """Run deterministic AudioAnalyzer metering on an AudioBuffer or WAV file."""
    return AudioAnalyzer(
        silence_threshold_dbfs=silence_threshold_dbfs,
        click_jump_threshold=click_jump_threshold,
    ).analyze(source, true_peak_dbtp=true_peak_dbtp)
