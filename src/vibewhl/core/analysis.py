"""Deterministic AudioAnalyzer for loudness, dynamics, stereo, spectral, and artifact metering."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import fft as sp_fft
from scipy import signal

from vibewhl.core._loudness import measure_true_peak_dbtp_array
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import measure_true_peak_dbtp, safe_sosfilt
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
)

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

# Standard ISO 266 31-band 1/3-octave center frequencies (20 Hz .. 20 kHz)
ISO_THIRD_OCTAVE_CENTERS_HZ: tuple[float, ...] = (
    20.0,
    25.0,
    31.5,
    40.0,
    50.0,
    63.0,
    80.0,
    100.0,
    125.0,
    160.0,
    200.0,
    250.0,
    315.0,
    400.0,
    500.0,
    630.0,
    800.0,
    1000.0,
    1250.0,
    1600.0,
    2000.0,
    2500.0,
    3150.0,
    4000.0,
    5000.0,
    6300.0,
    8000.0,
    10000.0,
    12500.0,
    16000.0,
    20000.0,
)
_THIRD_OCTAVE_HALF_STEP = 2.0 ** (1.0 / 6.0)
_NOTE_NAMES_SHARP: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)
# Krumhansl-Schmuckler tonal hierarchy profiles (C major / C minor)
_KS_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)


def _build_third_octave_slices(freqs: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Compute contiguous [start, stop) FFT bin index slices for each ISO 1/3-octave band."""
    slices: list[tuple[int, int]] = []
    n_bins = int(freqs.size)
    for fc in ISO_THIRD_OCTAVE_CENTERS_HZ:
        lo = fc / _THIRD_OCTAVE_HALF_STEP
        hi = fc * _THIRD_OCTAVE_HALF_STEP
        i0 = int(np.searchsorted(freqs, lo, side="left"))
        i1 = int(np.searchsorted(freqs, hi, side="left"))
        if i1 <= i0:
            nearest = int(np.argmin(np.abs(freqs - fc)))
            i0 = min(nearest, max(0, n_bins - 1))
            i1 = min(i0 + 1, n_bins)
        slices.append((i0, i1))
    return tuple(slices)


_THIRD_OCTAVE_SLICES_4096: tuple[tuple[int, int], ...] = _build_third_octave_slices(
    _RFFT_FREQS_4096
)


def _midi_to_note_name(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{_NOTE_NAMES_SHARP[midi % 12]}{octave}"


def _mono_sum_loss_db(e_l: float, e_r: float, dot_lr: float) -> float:
    """Compute stereo-to-mono RMS level loss in dB (>= 0.0) from L/R energies and dot product."""
    p_stereo = 0.5 * (e_l + e_r)
    if p_stereo <= 1e-18:
        return 0.0
    p_mono = max(0.0, 0.25 * (e_l + e_r + 2.0 * dot_lr))
    if p_mono <= 1e-18:
        return 60.0
    return round(float(np.clip(10.0 * math.log10(p_stereo / p_mono), 0.0, 60.0)), 3)


def measure_mono_sum_loss(buf: AudioBuffer) -> tuple[float, dict[str, float]]:
    """Measure broadband and 6-band stereo-to-mono RMS level loss in dB."""
    if not isinstance(buf, AudioBuffer):
        raise TypeValidationError(
            f"measure_mono_sum_loss expects AudioBuffer, got {type(buf).__name__}"
        )
    if buf.num_samples == 0:
        return 0.0, {name: 0.0 for name, _, _ in _SPECTRAL_BANDS}
    data = np.nan_to_num(
        buf.data.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0
    )
    stft_summary = AudioAnalyzer._stream_lr_stft_summary(data)
    _, _, _, _, _, _, mono_loss_db, band_mono_loss = AudioAnalyzer._compute_stereo(
        data, _stft_summary=stft_summary
    )
    return mono_loss_db, band_mono_loss


@dataclass(frozen=True)
class PhaseHotspot:
    """Contiguous time interval where 100 ms windowed stereo phase correlation drops negative."""

    start_sec: float
    end_sec: float
    min_correlation: float
    mean_correlation: float


@dataclass(frozen=True)
class StemDiagnostics:
    """Headroom, dynamics, clipping, and 1/3-octave spectral profile for a track or bus stem."""

    name: str
    kind: Literal["track", "bus"]
    sample_peak_dbfs: float
    true_peak_dbtp: float
    rms_dbfs: float
    crest_factor_db: float
    is_clipping: bool
    third_octave_mean_db: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_value(asdict(self))


@dataclass(frozen=True)
class StemMaskingEntry:
    """Pairwise 1/3-octave spectral masking overlap between two stems."""

    stem_a: str
    stem_b: str
    overlap_score: float
    clashing_bands_hz: list[float] = field(default_factory=list)
    max_clash_band_hz: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_value(asdict(self))


def _validate_curve_options(curve_mode: str, curve_max_points: int = 60) -> None:
    if curve_mode not in _VALID_CURVE_MODES:
        raise ParameterValidationError(
            f"Unknown curve_mode {curve_mode!r}; expected one of {_VALID_CURVE_MODES}"
        )
    if (
        isinstance(curve_max_points, bool)
        or not isinstance(curve_max_points, int)
        or curve_max_points < 1
    ):
        raise ParameterValidationError(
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


def _cap_phase_hotspots(data: dict[str, Any], max_phase_hotspots: int) -> None:
    if (
        isinstance(max_phase_hotspots, bool)
        or not isinstance(max_phase_hotspots, int)
        or max_phase_hotspots < 1
    ):
        raise ParameterValidationError(
            f"max_phase_hotspots must be a positive integer, got {max_phase_hotspots!r}."
        )
    hotspots = data.get("phase_hotspots")
    if not hotspots:
        data.pop("phase_hotspots", None)
        return
    ordered = sorted(hotspots, key=lambda h: float(h.get("min_correlation", 0.0)))
    total = len(ordered)
    truncated = total > max_phase_hotspots
    data["phase_hotspots"] = ordered[:max_phase_hotspots]
    data["phase_hotspots_total"] = total
    data["phase_hotspots_truncated"] = truncated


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

    # Extended Spectral & Stereo Diagnostics (31-band ISO 1/3-octave & windowed phase)
    third_octave_mean_db: list[float] = field(default_factory=list)
    third_octave_peak_db: list[float] = field(default_factory=list)
    band_phase_correlation: dict[str, float] = field(default_factory=dict)
    band_mono_sum_loss_db: dict[str, float] = field(default_factory=dict)
    mono_sum_loss_db: float = 0.0
    phase_hotspots: list[PhaseHotspot] = field(default_factory=list)

    # Opt-in Pitch, Tuner, Key, and Tempo Diagnostics (populated when include_pitch=True)
    f0_hz: float | None = None
    nearest_midi_note: str | None = None
    cents_deviation: float | None = None
    pitch_confidence: float | None = None
    musical_key: str | None = None
    estimated_bpm: float | None = None

    # Dialogue-gated LKFS & Noise-Floor QC (Wave 7)
    dialogue_gated_lkfs: float | None = None
    noise_floor_dbfs: float | None = None

    def to_loudness_csv(
        self,
        path: str | Path | None = None,
        *,
        hop_seconds: float = 1.0,
    ) -> str:
        """Export time-indexed loudness curve and summary metrics as CSV."""
        import csv
        import io

        buf_io = io.StringIO()
        writer = csv.writer(buf_io)
        writer.writerow(
            [
                "time_s",
                "short_term_lufs",
                "integrated_lufs",
                "dialogue_gated_lkfs",
                "true_peak_dbtp",
                "lra_lu",
                "noise_floor_dbfs",
            ]
        )
        dlg_str = (
            f"{self.dialogue_gated_lkfs:.3f}"
            if self.dialogue_gated_lkfs is not None
            and math.isfinite(self.dialogue_gated_lkfs)
            else ""
        )
        nf_str = (
            f"{self.noise_floor_dbfs:.3f}"
            if self.noise_floor_dbfs is not None
            and math.isfinite(self.noise_floor_dbfs)
            else ""
        )
        curve = self.short_term_lufs_curve or [self.integrated_lufs]
        step = max(0.01, float(hop_seconds))
        for idx, st_val in enumerate(curve):
            writer.writerow(
                [
                    f"{idx * step:.3f}",
                    f"{float(st_val):.3f}",
                    f"{float(self.integrated_lufs):.3f}",
                    dlg_str,
                    f"{float(self.true_peak_dbtp):.3f}",
                    f"{float(self.lra_lu):.3f}",
                    nf_str,
                ]
            )
        csv_text = buf_io.getvalue()
        if path is not None:
            dest = Path(path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(csv_text, encoding="utf-8")
        return csv_text

    def to_dict(
        self,
        *,
        curve_mode: CurveMode = "full",
        curve_max_points: int = 60,
        max_phase_hotspots: int = 10,
    ) -> dict[str, Any]:
        _validate_curve_options(curve_mode, curve_max_points)
        data: dict[str, Any] = _sanitize_json_value(asdict(self))
        if curve_mode == "none":
            data.pop("short_term_lufs_curve", None)
            # Keep compact payload sizes well under context-window budgets
            data.pop("third_octave_mean_db", None)
            data.pop("third_octave_peak_db", None)
            data.pop("band_phase_correlation", None)
            data.pop("band_mono_sum_loss_db", None)
            _cap_phase_hotspots(data, max_phase_hotspots)
            for k in (
                "f0_hz",
                "nearest_midi_note",
                "cents_deviation",
                "pitch_confidence",
                "musical_key",
                "estimated_bpm",
            ):
                if data.get(k) is None:
                    data.pop(k, None)
        elif curve_mode == "downsampled":
            curve_ds, hop_sec = _downsample_curve(
                self.short_term_lufs_curve, curve_max_points
            )
            data["short_term_lufs_curve"] = _sanitize_json_value(curve_ds)
            data["short_term_lufs_curve_hop_sec"] = hop_sec
            data.pop("third_octave_mean_db", None)
            data.pop("third_octave_peak_db", None)
            data.pop("band_phase_correlation", None)
            data.pop("band_mono_sum_loss_db", None)
            _cap_phase_hotspots(data, max_phase_hotspots)
            for k in (
                "f0_hz",
                "nearest_midi_note",
                "cents_deviation",
                "pitch_confidence",
                "musical_key",
                "estimated_bpm",
            ):
                if data.get(k) is None:
                    data.pop(k, None)
        return data

    def to_json(
        self,
        *,
        indent: int | None = 2,
        curve_mode: CurveMode = "full",
        curve_max_points: int = 60,
        max_phase_hotspots: int = 10,
        compact: bool = False,
    ) -> str:
        payload = self.to_dict(
            curve_mode=curve_mode,
            curve_max_points=curve_max_points,
            max_phase_hotspots=max_phase_hotspots,
        )
        if compact or indent is None:
            return json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return json.dumps(payload, indent=indent, allow_nan=False)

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
        if self.phase_hotspots:
            hs_str = ", ".join(
                f"{h.start_sec:.2f}-{h.end_sec:.2f}s (min={h.min_correlation:+.2f})"
                for h in self.phase_hotspots[:5]
            )
            more = (
                f" +{len(self.phase_hotspots) - 5} more"
                if len(self.phase_hotspots) > 5
                else ""
            )
            lines.append(f"  PhaseHotspots: {hs_str}{more}")
        if (
            self.f0_hz is not None
            or self.musical_key is not None
            or self.estimated_bpm is not None
        ):
            parts: list[str] = []
            if self.f0_hz is not None:
                note_part = self.nearest_midi_note or "?"
                cents_part = (
                    f" ({self.cents_deviation:+.1f} cents)"
                    if self.cents_deviation is not None
                    else ""
                )
                conf_part = (
                    f" conf={self.pitch_confidence:.2f}"
                    if self.pitch_confidence is not None
                    else ""
                )
                parts.append(
                    f"f0={self.f0_hz:.2f} Hz [{note_part}{cents_part}]{conf_part}"
                )
            if self.musical_key is not None:
                parts.append(f"Key={self.musical_key}")
            if self.estimated_bpm is not None:
                parts.append(f"BPM={self.estimated_bpm:.1f}")
            lines.append("  Pitch/Key: " + " | ".join(parts))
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
        include_pitch: bool = False,
        include_dialogue_lkfs: bool = True,
    ) -> AudioAnalysisReport:
        buf = (
            AudioBuffer.load_wav(source) if isinstance(source, (str, Path)) else source
        )
        if not isinstance(buf, AudioBuffer):
            raise TypeValidationError(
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

        # 1. Level & Dynamics (chunked peak scan avoids full-track abs_data copy)
        sample_peak = self._chunked_peak(clean_f32)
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

        # Stream STFT summary in bounded 256-frame chunks unless include_pitch needs full STFT
        stft_cache: tuple[np.ndarray, np.ndarray, np.ndarray, int, float] | None = None
        stft_power_cache: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None
        stft_summary: (
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                int,
            ]
            | None
        ) = None
        if include_pitch:
            stft_cache = self._compute_lr_stft(clean_f32)
            stft_power_cache = (
                self._reduce_lr_stft_power(stft_cache)
                if stft_cache is not None
                else None
            )
        else:
            stft_summary = self._stream_lr_stft_summary(clean_f32)

        # 3. Stereo Metrics (whole-file, sub-bass, 100 ms phase hotspots, 6-band correlation & mono loss)
        (
            phase_corr,
            sm_ratio_db,
            sub_width,
            sub_corr,
            phase_hotspots,
            band_phase_corr,
            mono_sum_loss_db,
            band_mono_sum_loss_db,
        ) = self._compute_stereo(
            clean_f32,
            e_l=e_l,
            e_r=e_r,
            _stft_cache=stft_cache,
            _stft_power=stft_power_cache,
            _stft_summary=stft_summary,
        )

        # 4. Spectral Metrics (6-band + 31-band ISO 1/3-octave mean & peak-hold)
        (
            band_db,
            band_ratio,
            centroid_hz,
            tilt_db_oct,
            harsh_db,
            third_oct_mean,
            third_oct_peak,
        ) = self._compute_spectral(
            clean_f32,
            _stft_cache=stft_cache,
            _stft_power=stft_power_cache,
            _stft_summary=stft_summary,
        )
        stft_power_cache = None
        stft_summary = None

        # 5. Artifact Detectors
        dc_l = float(np.mean(clean_f32[0], dtype=np.float64))
        dc_r = float(np.mean(clean_f32[1], dtype=np.float64))
        dc_max = float(max(abs(dc_l), abs(dc_r)))
        max_jump, click_count = self._detect_clicks(clean_f32)
        lead_sil, trail_sil, tail_len, is_silent = self._detect_silence(clean_f32)

        # 6. Opt-in Pitch, Tuner, Key, and Tempo Diagnostics
        f0_hz: float | None = None
        nearest_midi_note: str | None = None
        cents_deviation: float | None = None
        pitch_confidence: float | None = None
        musical_key: str | None = None
        estimated_bpm: float | None = None
        if include_pitch:
            stft_for_key = stft_cache
            stft_cache = None
            pkt = estimate_pitch_key_tempo(
                clean_f32, sample_rate=SAMPLE_RATE, _stft_cache=stft_for_key
            )
            del stft_for_key
            f0_hz = pkt["f0_hz"]
            nearest_midi_note = pkt["nearest_midi_note"]
            cents_deviation = pkt["cents_deviation"]
            pitch_confidence = pkt["pitch_confidence"]
            musical_key = pkt["musical_key"]
            estimated_bpm = pkt["estimated_bpm"]
        else:
            stft_cache = None

        from vibewhl.core._loudness import (
            measure_dialogue_gated_lkfs_array,
            measure_noise_floor_dbfs_array,
        )

        dialogue_gated_lkfs: float | None = None
        if include_dialogue_lkfs:
            raw_dlg = measure_dialogue_gated_lkfs_array(clean_f32, SAMPLE_RATE)
            dialogue_gated_lkfs = (
                round(float(raw_dlg), 3) if math.isfinite(raw_dlg) else _FLOOR_DB
            )
        noise_floor_dbfs = round(
            float(measure_noise_floor_dbfs_array(clean_f32, SAMPLE_RATE)), 3
        )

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
            third_octave_mean_db=third_oct_mean,
            third_octave_peak_db=third_oct_peak,
            band_phase_correlation=band_phase_corr,
            band_mono_sum_loss_db=band_mono_sum_loss_db,
            mono_sum_loss_db=mono_sum_loss_db,
            phase_hotspots=phase_hotspots,
            f0_hz=f0_hz,
            nearest_midi_note=nearest_midi_note,
            cents_deviation=cents_deviation,
            pitch_confidence=pitch_confidence,
            musical_key=musical_key,
            estimated_bpm=estimated_bpm,
            dialogue_gated_lkfs=dialogue_gated_lkfs,
            noise_floor_dbfs=noise_floor_dbfs,
        )

    def _empty_report(self, *, has_nan_or_inf: bool) -> AudioAnalysisReport:
        zero_bands = {name: _FLOOR_DB for name, _, _ in _SPECTRAL_BANDS}
        zero_ratios = {name: 0.0 for name, _, _ in _SPECTRAL_BANDS}
        zero_band_corr = {name: 0.0 for name, _, _ in _SPECTRAL_BANDS}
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
            third_octave_mean_db=[_FLOOR_DB] * len(ISO_THIRD_OCTAVE_CENTERS_HZ),
            third_octave_peak_db=[_FLOOR_DB] * len(ISO_THIRD_OCTAVE_CENTERS_HZ),
            band_phase_correlation=zero_band_corr,
            band_mono_sum_loss_db=dict(zero_band_corr),
            mono_sum_loss_db=0.0,
            phase_hotspots=[],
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
        kw = safe_sosfilt(_K_WEIGHT_SOS_48K, data, axis=1)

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
    def _compute_lr_stft(
        data: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float] | None:
        """Compute windowed L/R RFFT frames once for shared spectral & band-stereo analysis."""
        n = data.shape[1]
        nperseg = min(4096, n)
        if nperseg < 16:
            return None
        hop = max(1, nperseg // 2)
        n_frames = 1 + (n - nperseg) // hop
        if nperseg == 4096:
            win = _HANN_WIN_4096
            scale = _HANN_SCALE_4096
            freqs = _RFFT_FREQS_4096
        else:
            win = signal.windows.hann(nperseg, sym=False).astype(np.float32)
            scale = 1.0 / float(np.sum(win) ** 2)
            freqs = np.fft.rfftfreq(nperseg, d=1.0 / SAMPLE_RATE)

        l_c = np.ascontiguousarray(data[0], dtype=np.float32)
        r_c = np.ascontiguousarray(data[1], dtype=np.float32)
        l_frames = np.lib.stride_tricks.as_strided(
            l_c,
            shape=(n_frames, nperseg),
            strides=(l_c.strides[0] * hop, l_c.strides[0]),
        )
        r_frames = np.lib.stride_tricks.as_strided(
            r_c,
            shape=(n_frames, nperseg),
            strides=(r_c.strides[0] * hop, r_c.strides[0]),
        )
        spec_l = sp_fft.rfft(l_frames * win, axis=1, overwrite_x=True)
        spec_r = sp_fft.rfft(r_frames * win, axis=1, overwrite_x=True)
        return spec_l, spec_r, freqs, nperseg, scale

    @staticmethod
    def _reduce_lr_stft_power(
        stft_res: tuple[np.ndarray, np.ndarray, np.ndarray, int, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute shared L/R auto/cross-power and mono-sum frame power once."""
        spec_l, spec_r, _, nperseg, scale = stft_res
        p_ll = spec_l.real * spec_l.real + spec_l.imag * spec_l.imag
        p_rr = spec_r.real * spec_r.real + spec_r.imag * spec_r.imag
        p_lr = spec_l.real * spec_r.real + spec_l.imag * spec_r.imag

        s_ll = np.mean(p_ll, axis=0, dtype=np.float64)
        s_rr = np.mean(p_rr, axis=0, dtype=np.float64)
        s_lr_re = np.mean(p_lr, axis=0, dtype=np.float64)

        # |(L + R) / 2|^2 = 0.25 * (|L|^2 + |R|^2 + 2 Re(L R*))
        frame_power = p_ll
        frame_power += p_rr
        frame_power += np.float32(2.0) * p_lr
        frame_power *= np.float32(0.25 * scale)
        if nperseg % 2 == 0:
            frame_power[:, 1:-1] *= np.float32(2.0)
        else:
            frame_power[:, 1:] *= np.float32(2.0)
        pxx = np.maximum(
            0.25 * scale * (s_ll + s_rr + 2.0 * s_lr_re),
            0.0,
        )
        if nperseg % 2 == 0:
            pxx[1:-1] *= 2.0
        else:
            pxx[1:] *= 2.0
        return s_ll, s_rr, s_lr_re, frame_power, pxx

    @staticmethod
    def _chunked_peak(data: np.ndarray, chunk_size: int = 65536) -> float:
        """Compute global peak amplitude without allocating a full-track abs() copy."""
        n = data.shape[1]
        peak = 0.0
        for s0 in range(0, n, chunk_size):
            c = data[:, s0 : min(n, s0 + chunk_size)]
            hi = float(np.max(c))
            lo = float(np.min(c))
            cp = max(hi, -lo)
            peak = max(peak, cp)
        return peak

    @staticmethod
    def _stream_lr_stft_summary(
        data: np.ndarray,
        chunk_frames: int = 256,
    ) -> (
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            int,
        ]
        | None
    ):
        """Stream L/R STFT in bounded chunks, returning (s_ll, s_rr, s_lr_re, pxx, third_mean, third_peak, freqs, nperseg)."""
        n = data.shape[1]
        nperseg = min(4096, n)
        if nperseg < 16:
            return None
        hop = max(1, nperseg // 2)
        n_frames = 1 + (n - nperseg) // hop
        if nperseg == 4096:
            win = _HANN_WIN_4096
            scale = _HANN_SCALE_4096
            freqs = _RFFT_FREQS_4096
            slices = _THIRD_OCTAVE_SLICES_4096
        else:
            win = signal.windows.hann(nperseg, sym=False).astype(np.float32)
            scale = 1.0 / float(np.sum(win) ** 2)
            freqs = np.fft.rfftfreq(nperseg, d=1.0 / SAMPLE_RATE)
            slices = _build_third_octave_slices(freqs)

        n_bins = nperseg // 2 + 1
        s_ll_sum = np.zeros(n_bins, dtype=np.float64)
        s_rr_sum = np.zeros(n_bins, dtype=np.float64)
        s_lr_sum = np.zeros(n_bins, dtype=np.float64)
        n_bands = len(slices)
        third_sum = np.zeros(n_bands, dtype=np.float64)
        third_peak = np.zeros(n_bands, dtype=np.float64)

        l_c = np.ascontiguousarray(data[0], dtype=np.float32)
        r_c = np.ascontiguousarray(data[1], dtype=np.float32)
        l_frames = np.lib.stride_tricks.as_strided(
            l_c,
            shape=(n_frames, nperseg),
            strides=(l_c.strides[0] * hop, l_c.strides[0]),
        )
        r_frames = np.lib.stride_tricks.as_strided(
            r_c,
            shape=(n_frames, nperseg),
            strides=(r_c.strides[0] * hop, r_c.strides[0]),
        )
        two_f32 = np.float32(2.0)
        qscale_f32 = np.float32(0.25 * scale)
        even_n = (nperseg % 2) == 0

        for f0 in range(0, n_frames, chunk_frames):
            f1 = min(n_frames, f0 + chunk_frames)
            sl = sp_fft.rfft(l_frames[f0:f1] * win, axis=1, overwrite_x=True)
            sr = sp_fft.rfft(r_frames[f0:f1] * win, axis=1, overwrite_x=True)
            p_ll = sl.real * sl.real + sl.imag * sl.imag
            p_rr = sr.real * sr.real + sr.imag * sr.imag
            p_lr = sl.real * sr.real + sl.imag * sr.imag

            s_ll_sum += np.sum(p_ll, axis=0, dtype=np.float64)
            s_rr_sum += np.sum(p_rr, axis=0, dtype=np.float64)
            s_lr_sum += np.sum(p_lr, axis=0, dtype=np.float64)

            fp = p_ll
            fp += p_rr
            fp += two_f32 * p_lr
            fp *= qscale_f32
            if even_n:
                fp[:, 1:-1] *= two_f32
            else:
                fp[:, 1:] *= two_f32

            for b_i, (i0, i1) in enumerate(slices):
                bf = np.sum(fp[:, i0:i1], axis=1, dtype=np.float64)
                third_sum[b_i] += float(np.sum(bf))
                b_max = float(np.max(bf))
                third_peak[b_i] = max(third_peak[b_i], b_max)

        inv_f = 1.0 / float(n_frames)
        s_ll = s_ll_sum * inv_f
        s_rr = s_rr_sum * inv_f
        s_lr_re = s_lr_sum * inv_f
        pxx = np.maximum(0.25 * scale * (s_ll + s_rr + 2.0 * s_lr_re), 0.0)
        if even_n:
            pxx[1:-1] *= 2.0
        else:
            pxx[1:] *= 2.0
        third_mean = third_sum * inv_f
        return s_ll, s_rr, s_lr_re, pxx, third_mean, third_peak, freqs, nperseg

    @staticmethod
    def _compute_windowed_phase_hotspots(
        left: np.ndarray,
        right: np.ndarray,
        *,
        window_sec: float = 0.1,
    ) -> list[PhaseHotspot]:
        """Compute 100 ms windowed phase correlation and merge negative-correlation intervals."""
        n_int = left.size
        if n_int == 0:
            return []
        win_n = max(1, round(window_sec * SAMPLE_RATE))
        n_full = n_int // win_n
        rem = n_int - n_full * win_n

        corrs: list[float] = []
        starts: list[float] = []
        ends: list[float] = []
        active: list[bool] = []

        if n_full > 0:
            l_blk = left[: n_full * win_n].reshape(n_full, win_n)
            r_blk = right[: n_full * win_n].reshape(n_full, win_n)
            el_w = np.einsum("ij,ij->i", l_blk, l_blk, optimize=True).astype(np.float64)
            er_w = np.einsum("ij,ij->i", r_blk, r_blk, optimize=True).astype(np.float64)
            dot_w = np.einsum("ij,ij->i", l_blk, r_blk, optimize=True).astype(
                np.float64
            )
            denom_w = np.sqrt(np.maximum(el_w * er_w, 0.0))
            energy_gate = 1e-10 * float(win_n)
            is_act = (denom_w > 1e-12) & ((el_w + er_w) > energy_gate)
            corr_w = np.where(
                is_act, np.clip(dot_w / np.maximum(denom_w, 1e-18), -1.0, 1.0), 0.0
            )
            for idx in range(n_full):
                starts.append(round((idx * win_n) / float(SAMPLE_RATE), 4))
                ends.append(round(((idx + 1) * win_n) / float(SAMPLE_RATE), 4))
                corrs.append(float(corr_w[idx]))
                active.append(bool(is_act[idx]))

        if rem >= max(16, win_n // 4) or n_full == 0:
            l_rem = left[n_full * win_n :]
            r_rem = right[n_full * win_n :]
            el_r = float(np.dot(l_rem, l_rem))
            er_r = float(np.dot(r_rem, r_rem))
            dot_r = float(np.dot(l_rem, r_rem))
            denom_r = float(np.sqrt(max(el_r * er_r, 0.0)))
            is_act_r = denom_r > 1e-12 and (el_r + er_r) > 1e-10 * float(l_rem.size)
            corr_r = float(np.clip(dot_r / denom_r, -1.0, 1.0)) if is_act_r else 0.0
            starts.append(round((n_full * win_n) / float(SAMPLE_RATE), 4))
            ends.append(round(n_int / float(SAMPLE_RATE), 4))
            corrs.append(corr_r)
            active.append(is_act_r)

        hotspots: list[PhaseHotspot] = []
        run_start: float | None = None
        run_end: float = 0.0
        run_vals: list[float] = []

        for s, e, c, act in zip(starts, ends, corrs, active, strict=True):
            if act and c < 0.0:
                if run_start is None:
                    run_start = s
                run_end = e
                run_vals.append(c)
            else:
                if run_start is not None:
                    hotspots.append(
                        PhaseHotspot(
                            start_sec=run_start,
                            end_sec=run_end,
                            min_correlation=round(float(min(run_vals)), 4),
                            mean_correlation=round(
                                float(sum(run_vals) / len(run_vals)), 4
                            ),
                        )
                    )
                    run_start = None
                    run_vals = []
        if run_start is not None:
            hotspots.append(
                PhaseHotspot(
                    start_sec=run_start,
                    end_sec=run_end,
                    min_correlation=round(float(min(run_vals)), 4),
                    mean_correlation=round(float(sum(run_vals) / len(run_vals)), 4),
                )
            )
        return hotspots

    @staticmethod
    def _compute_stereo(
        data: np.ndarray,
        *,
        e_l: float | None = None,
        e_r: float | None = None,
        _stft_cache: tuple[np.ndarray, np.ndarray, np.ndarray, int, float]
        | None = None,
        _stft_power: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        | None = None,
        _stft_summary: tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            int,
        ]
        | None = None,
    ) -> tuple[
        float,
        float,
        float,
        float,
        list[PhaseHotspot],
        dict[str, float],
        float,
        dict[str, float],
    ]:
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
        mono_loss_db = _mono_sum_loss_db(e_l, e_r, dot_lr)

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
            sub = safe_sosfilt(_SUB_LP_SOS_3K, dec, axis=1)
        else:
            sub = safe_sosfilt(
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

        # 100 ms windowed phase correlation hotspots
        phase_hotspots = AudioAnalyzer._compute_windowed_phase_hotspots(left, right)

        # Per-band stereo correlation & mono-sum level loss across the 6 spectral bands
        band_phase_corr: dict[str, float] = {
            name: 0.0 for name, _, _ in _SPECTRAL_BANDS
        }
        band_mono_loss: dict[str, float] = {name: 0.0 for name, _, _ in _SPECTRAL_BANDS}
        if _stft_summary is not None:
            s_ll, s_rr, s_lr_re, _, _, _, freqs, _ = _stft_summary
            for name, lo, hi in _SPECTRAL_BANDS:
                mask = (freqs >= lo) & (freqs < hi)
                el_b = float(np.sum(s_ll[mask]))
                er_b = float(np.sum(s_rr[mask]))
                dot_b = float(np.sum(s_lr_re[mask]))
                denom_b = float(np.sqrt(max(el_b * er_b, 0.0)))
                band_phase_corr[name] = (
                    round(float(np.clip(dot_b / denom_b, -1.0, 1.0)), 4)
                    if denom_b > 1e-18
                    else 0.0
                )
                band_mono_loss[name] = _mono_sum_loss_db(el_b, er_b, dot_b)
        else:
            stft_res = (
                _stft_cache
                if _stft_cache is not None
                else AudioAnalyzer._compute_lr_stft(data)
            )
            if stft_res is not None:
                spec_l, spec_r, freqs, _, _ = stft_res
                if _stft_power is not None:
                    s_ll, s_rr, s_lr_re = (
                        _stft_power[0],
                        _stft_power[1],
                        _stft_power[2],
                    )
                else:
                    s_ll = np.mean(
                        spec_l.real * spec_l.real + spec_l.imag * spec_l.imag,
                        axis=0,
                        dtype=np.float64,
                    )
                    s_rr = np.mean(
                        spec_r.real * spec_r.real + spec_r.imag * spec_r.imag,
                        axis=0,
                        dtype=np.float64,
                    )
                    s_lr_re = np.mean(
                        spec_l.real * spec_r.real + spec_l.imag * spec_r.imag,
                        axis=0,
                        dtype=np.float64,
                    )
                for name, lo, hi in _SPECTRAL_BANDS:
                    mask = (freqs >= lo) & (freqs < hi)
                    el_b = float(np.sum(s_ll[mask]))
                    er_b = float(np.sum(s_rr[mask]))
                    dot_b = float(np.sum(s_lr_re[mask]))
                    denom_b = float(np.sqrt(max(el_b * er_b, 0.0)))
                    band_phase_corr[name] = (
                        round(float(np.clip(dot_b / denom_b, -1.0, 1.0)), 4)
                        if denom_b > 1e-18
                        else 0.0
                    )
                    band_mono_loss[name] = _mono_sum_loss_db(el_b, er_b, dot_b)

        return (
            phase_corr,
            sm_ratio_db,
            sub_width,
            sub_corr,
            phase_hotspots,
            band_phase_corr,
            mono_loss_db,
            band_mono_loss,
        )

    @staticmethod
    def _compute_spectral(
        data: np.ndarray,
        *,
        _stft_cache: tuple[np.ndarray, np.ndarray, np.ndarray, int, float]
        | None = None,
        _stft_power: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        | None = None,
        _stft_summary: tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            int,
        ]
        | None = None,
    ) -> tuple[
        dict[str, float],
        dict[str, float],
        float,
        float,
        float,
        list[float],
        list[float],
    ]:
        third_oct_mean: list[float] = []
        third_oct_peak: list[float] = []
        if _stft_summary is not None:
            _, _, _, pxx, third_mean_arr, third_peak_arr, freqs, _ = _stft_summary
            third_oct_mean = [round(_pow_to_db(float(v)), 2) for v in third_mean_arr]
            third_oct_peak = [round(_pow_to_db(float(v)), 2) for v in third_peak_arr]
        else:
            stft_res = (
                _stft_cache
                if _stft_cache is not None
                else AudioAnalyzer._compute_lr_stft(data)
            )
            if stft_res is None:
                return (
                    {name: _FLOOR_DB for name, _, _ in _SPECTRAL_BANDS},
                    {name: 0.0 for name, _, _ in _SPECTRAL_BANDS},
                    0.0,
                    0.0,
                    _FLOOR_DB,
                    [_FLOOR_DB] * len(ISO_THIRD_OCTAVE_CENTERS_HZ),
                    [_FLOOR_DB] * len(ISO_THIRD_OCTAVE_CENTERS_HZ),
                )

            spec_l, spec_r, freqs, nperseg, scale = stft_res
            if _stft_power is not None:
                frame_power = _stft_power[3]
                pxx = _stft_power[4]
            else:
                spec = 0.5 * (spec_l + spec_r)
                frame_power = (
                    spec.real * spec.real + spec.imag * spec.imag
                ) * np.float32(scale)
                if nperseg % 2 == 0:
                    frame_power[:, 1:-1] *= np.float32(2.0)
                else:
                    frame_power[:, 1:] *= np.float32(2.0)

                pxx = np.mean(frame_power, axis=0, dtype=np.float64)
                pxx = np.maximum(pxx, 0.0)
            slices = (
                _THIRD_OCTAVE_SLICES_4096
                if nperseg == 4096
                else _build_third_octave_slices(freqs)
            )
            for i0, i1 in slices:
                band_frames = np.sum(frame_power[:, i0:i1], axis=1, dtype=np.float64)
                mean_e = float(np.mean(band_frames))
                peak_e = float(np.max(band_frames))
                third_oct_mean.append(round(_pow_to_db(mean_e), 2))
                third_oct_peak.append(round(_pow_to_db(peak_e), 2))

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

        return (
            band_db,
            band_ratio,
            centroid_hz,
            tilt_db_oct,
            harsh_db,
            third_oct_mean,
            third_oct_peak,
        )

    def _detect_clicks(self, data: np.ndarray) -> tuple[float, int]:
        n = data.shape[1]
        if n < 3:
            if n == 2:
                return float(np.max(np.abs(data[:, 1] - data[:, 0]))), 0
            return 0.0, 0

        chunk = 65536
        max_ch = [0.0, 0.0]
        # Pass 1: chunked first-difference peak scan (bounded float32 scratch)
        for s0 in range(0, n - 1, chunk):
            s1 = min(n, s0 + chunk + 1)
            d1_c = np.diff(data[:, s0:s1], axis=1)
            for ch in range(2):
                hi = float(np.max(d1_c[ch]))
                lo = float(np.min(d1_c[ch]))
                cp = max(hi, -lo)
                max_ch[ch] = max(max_ch[ch], cp)
        max_jump = max(max_ch[0], max_ch[1])
        # Fast gate: clean audio with no sample jump above threshold cannot contain any clicks.
        if max_jump <= self.click_jump_threshold:
            return max_jump, 0

        click_count = 0
        stride = max(1, (n - 2) // 32768)
        for ch in range(2):
            if max_ch[ch] <= self.click_jump_threshold:
                continue
            row = data[ch]
            # Sample strided 2nd-order differences without allocating full-track d2
            idx = np.arange(0, n - 2, stride, dtype=np.int64)
            d2_sub = np.abs(row[idx + 2] - np.float32(2.0) * row[idx + 1] + row[idx])
            med_d2 = float(np.median(d2_sub))
            thresh = max(self.click_jump_threshold * 1.5, 12.0 * med_d2)
            last_hit = -100
            for s0 in range(0, n - 2, chunk):
                s1 = min(n, s0 + chunk + 2)
                d1_s = np.diff(row[s0:s1])
                d2_c = np.abs(np.diff(d1_s))
                local_hits = np.flatnonzero(
                    (d2_c > thresh) & (np.abs(d1_s[:-1]) > self.click_jump_threshold)
                )
                for lh in local_hits:
                    g_pos = s0 + int(lh)
                    if g_pos - last_hit > 32:
                        click_count += 1
                    last_hit = g_pos
        return max_jump, click_count

    def _detect_silence(self, data: np.ndarray) -> tuple[float, float, float, bool]:
        n = data.shape[1]
        thresh = np.float32(10.0 ** (self.silence_threshold_dbfs / 20.0))
        chunk = 65536
        first_idx = -1
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            act = (np.abs(data[0, s0:s1]) >= thresh) | (
                np.abs(data[1, s0:s1]) >= thresh
            )
            if np.any(act):
                first_idx = s0 + int(np.argmax(act))
                break
        if first_idx < 0:
            dur = float(n) / float(SAMPLE_RATE)
            return dur, dur, 0.0, True
        last_idx = first_idx
        for s1 in range(n, first_idx, -chunk):
            s0 = max(first_idx, s1 - chunk)
            act = (np.abs(data[0, s0:s1]) >= thresh) | (
                np.abs(data[1, s0:s1]) >= thresh
            )
            if np.any(act):
                last_idx = s1 - 1 - int(np.argmax(act[::-1]))
                break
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
        raise LookupValidationError(f"Missing required report field: {key!r}")
    val = mapping[key]
    if val is None:
        return float("nan")
    if isinstance(val, bool) or not isinstance(
        val, (int, float, np.floating, np.integer)
    ):
        raise TypeValidationError(
            f"Expected numeric value for report field {key!r}, got {type(val).__name__}"
        )
    return float(val)


def _as_int(mapping: Mapping[str, Any], key: str) -> int:
    if key not in mapping:
        raise LookupValidationError(f"Missing required report field: {key!r}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeValidationError(
            f"Expected int value for report field {key!r}, got {type(val).__name__}"
        )
    return int(val)


def _as_bool(mapping: Mapping[str, Any], key: str) -> bool:
    if key not in mapping:
        raise LookupValidationError(f"Missing required report field: {key!r}")
    val = mapping[key]
    if not isinstance(val, bool):
        raise TypeValidationError(
            f"Expected bool value for report field {key!r}, got {type(val).__name__}"
        )
    return val


def _as_bands(mapping: Mapping[str, Any], key: str) -> dict[str, float]:
    if key not in mapping:
        raise LookupValidationError(f"Missing required report field: {key!r}")
    val = mapping[key]
    if not isinstance(val, Mapping):
        raise TypeValidationError(
            f"Expected mapping for report field {key!r}, got {type(val).__name__}"
        )
    out: dict[str, float] = {}
    for band in _BAND_NAMES:
        if band not in val:
            raise LookupValidationError(
                f"Missing band {band!r} in report field {key!r}"
            )
        bval = val[band]
        if isinstance(bval, bool) or not isinstance(
            bval, (int, float, np.floating, np.integer)
        ):
            raise TypeValidationError(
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
    raise TypeValidationError(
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


_YIN_BATCH_SIZE: int = 64
_KEY_STFT_CHUNK: int = 256
_TEMPO_STFT_CHUNK: int = 512


def _estimate_yin_pitch(
    mono: np.ndarray,
    *,
    sample_rate: int,
    fmin_hz: float,
    fmax_hz: float,
) -> tuple[float | None, str | None, float | None, float]:
    """Stage 1: Batched FFT-accelerated YIN pitch & tuner estimation."""
    n = mono.size
    win_len = min(4096, n)
    tau_min = max(2, int(sample_rate / max(fmax_hz, 1.0)))
    tau_max = min(win_len // 2, int(sample_rate / max(fmin_hz, 1.0)))
    if tau_max <= tau_min + 2:
        return None, None, None, 0.0

    m_len = win_len - tau_max
    hop_yin = max(256, win_len // 2)
    n_frames = 1 + (n - win_len) // hop_yin
    if n_frames > 400:
        starts = np.linspace(0, n - win_len, 400, dtype=np.int64)
    else:
        starts = np.arange(n_frames, dtype=np.int64) * hop_yin

    n_fft = 1 << int(np.ceil(np.log2(win_len + m_len)))
    taus = np.arange(tau_max + 1, dtype=np.int64)
    tau_scale = np.arange(1, tau_max + 1, dtype=np.float64)
    yin_thresh = 0.15

    f0_vals: list[float] = []
    confs: list[float] = []

    for b0 in range(0, starts.size, _YIN_BATCH_SIZE):
        b_starts = starts[b0 : b0 + _YIN_BATCH_SIZE]
        batch = np.empty((b_starts.size, win_len), dtype=np.float32)
        for idx_b, s in enumerate(b_starts):
            s_i = int(s)
            batch[idx_b] = mono[s_i : s_i + win_len]

        rms_frames = np.sqrt(np.mean(batch * batch, axis=1, dtype=np.float64))
        voiced_mask = rms_frames >= 1e-4
        if not np.any(voiced_mask):
            continue

        v_frames = np.ascontiguousarray(batch[voiced_mask], dtype=np.float32)
        v_count = v_frames.shape[0]

        # Float64 cumulative energy accumulation before overwriting v_frames in rfft
        cs = np.zeros((v_count, win_len + 1), dtype=np.float64)
        np.cumsum(
            np.square(v_frames.astype(np.float64)),
            axis=1,
            out=cs[:, 1:],
        )
        e0 = cs[:, m_len : m_len + 1]
        e_tau = cs[:, taus + m_len] - cs[:, taus]

        prefix = np.ascontiguousarray(v_frames[:, :m_len], dtype=np.float32)
        fft_full = sp_fft.rfft(v_frames, n=n_fft, axis=1, overwrite_x=True)
        fft_pref = sp_fft.rfft(prefix, n=n_fft, axis=1, overwrite_x=True)
        fft_full *= np.conj(fft_pref)
        del fft_pref, prefix
        xcorr = sp_fft.irfft(fft_full, n=n_fft, axis=1, overwrite_x=True)[
            :, : tau_max + 1
        ]
        del fft_full

        diff = np.maximum(e0 + e_tau - 2.0 * xcorr.astype(np.float64), 0.0)
        cmndf = np.ones_like(diff)
        cum_diff = np.cumsum(diff[:, 1:], axis=1)
        denom = np.where(cum_diff > 1e-18, cum_diff, 1.0)
        cmndf[:, 1:] = diff[:, 1:] * tau_scale / denom

        for row in cmndf:
            sub = row[tau_min : tau_max + 1]
            below = np.flatnonzero(sub < yin_thresh)
            if below.size > 0:
                idx = int(below[0]) + tau_min
                while idx + 1 <= tau_max and row[idx + 1] < row[idx]:
                    idx += 1
            else:
                idx = int(np.argmin(sub)) + tau_min

            d_val = float(row[idx])
            conf = float(np.clip(1.0 - d_val, 0.0, 1.0))
            if tau_min < idx < tau_max:
                y0, y1, y2 = (
                    float(row[idx - 1]),
                    float(row[idx]),
                    float(row[idx + 1]),
                )
                denom_p = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom_p if abs(denom_p) > 1e-12 else 0.0
                tau_hat = float(idx) + float(np.clip(delta, -0.5, 0.5))
            else:
                tau_hat = float(idx)
            if tau_hat > 0.0:
                f0_vals.append(float(sample_rate) / tau_hat)
                confs.append(conf)

    if not f0_vals:
        return None, None, None, 0.0

    f0_arr = np.asarray(f0_vals, dtype=np.float64)
    conf_arr = np.asarray(confs, dtype=np.float64)
    strong = conf_arr >= 0.5
    if np.any(strong):
        sel_f0 = f0_arr[strong]
        sel_conf = conf_arr[strong]
    else:
        sel_f0 = f0_arr
        sel_conf = conf_arr
    f0_est = float(np.median(sel_f0))
    conf_est = float(np.median(sel_conf))
    f0_hz = round(f0_est, 2)
    pitch_confidence = round(conf_est, 4)
    midi_f = 69.0 + 12.0 * float(np.log2(f0_est / 440.0))
    nearest_midi = round(midi_f)
    cents_deviation = round(float((midi_f - nearest_midi) * 100.0), 2)
    nearest_midi_note = _midi_to_note_name(nearest_midi)
    return f0_hz, nearest_midi_note, cents_deviation, pitch_confidence


def _estimate_musical_key(
    mono: np.ndarray,
    *,
    sample_rate: int,
    _stft_cache: tuple[np.ndarray, np.ndarray, np.ndarray, int, float] | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Stage 2: Chunked chromagram + Krumhansl-Schmuckler key estimation."""
    n = mono.size
    nperseg_k = min(4096, n)
    if nperseg_k < 256:
        return None, None, None

    mean_pow: np.ndarray
    freqs_k: np.ndarray
    if (
        _stft_cache is not None
        and sample_rate == SAMPLE_RATE
        and _stft_cache[3] == nperseg_k
    ):
        spec_l, spec_r, freqs_k, _nperseg_c, _scale_c = _stft_cache
        n_frames_c = spec_l.shape[0]
        sum_pow = np.zeros(spec_l.shape[1], dtype=np.float64)
        for s0 in range(0, n_frames_c, _KEY_STFT_CHUNK):
            s1 = min(n_frames_c, s0 + _KEY_STFT_CHUNK)
            spec_m = np.float32(0.5) * (spec_l[s0:s1] + spec_r[s0:s1])
            sum_pow += np.sum(
                spec_m.real * spec_m.real + spec_m.imag * spec_m.imag,
                axis=0,
                dtype=np.float64,
            )
        mean_pow = sum_pow / float(max(1, n_frames_c))
    else:
        hop_k = max(1, nperseg_k // 2)
        n_frames_k = 1 + (n - nperseg_k) // hop_k
        win_k = (
            _HANN_WIN_4096
            if nperseg_k == 4096
            else signal.windows.hann(nperseg_k, sym=False).astype(np.float32)
        )
        frames_k = np.lib.stride_tricks.as_strided(
            mono,
            shape=(n_frames_k, nperseg_k),
            strides=(mono.strides[0] * hop_k, mono.strides[0]),
        )
        sum_pow = np.zeros(nperseg_k // 2 + 1, dtype=np.float64)
        for s0 in range(0, n_frames_k, _KEY_STFT_CHUNK):
            s1 = min(n_frames_k, s0 + _KEY_STFT_CHUNK)
            chunk_w = np.multiply(frames_k[s0:s1], win_k, dtype=np.float32)
            spec_k = sp_fft.rfft(chunk_w, axis=1, overwrite_x=True)
            sum_pow += np.sum(
                spec_k.real * spec_k.real + spec_k.imag * spec_k.imag,
                axis=0,
                dtype=np.float64,
            )
        mean_pow = sum_pow / float(n_frames_k)
        freqs_k = (
            _RFFT_FREQS_4096
            if (nperseg_k == 4096 and sample_rate == SAMPLE_RATE)
            else np.fft.rfftfreq(nperseg_k, d=1.0 / sample_rate)
        )

    chroma_mask = (freqs_k >= 65.0) & (freqs_k <= 4200.0)
    if not np.any(chroma_mask):
        return None, None, None

    c_freqs = freqs_k[chroma_mask]
    c_pow = mean_pow[chroma_mask]
    pcs = np.rint(69.0 + 12.0 * np.log2(c_freqs / 440.0)).astype(np.int64) % 12
    chroma = np.bincount(pcs, weights=c_pow, minlength=12).astype(np.float64)
    chroma_std = float(np.std(chroma))
    if float(np.sum(chroma)) <= 1e-18 or chroma_std <= 1e-18:
        return None, None, None

    chroma_z = (chroma - float(np.mean(chroma))) / chroma_std
    best_corr = -2.0
    best_pc = 0
    best_mode = "major"
    for mode_name, prof in (
        ("major", _KS_MAJOR_PROFILE),
        ("minor", _KS_MINOR_PROFILE),
    ):
        prof_z = (prof - float(np.mean(prof))) / float(np.std(prof))
        for shift in range(12):
            rot = np.roll(prof_z, shift)
            corr = float(np.dot(chroma_z, rot) / 12.0)
            if corr > best_corr:
                best_corr = corr
                best_pc = shift
                best_mode = mode_name
    key_center_pc = _NOTE_NAMES_SHARP[best_pc]
    musical_key = f"{key_center_pc} {best_mode}"
    return musical_key, key_center_pc, best_mode


def _estimate_tempo_bpm(
    mono: np.ndarray,
    *,
    sample_rate: int,
) -> float | None:
    """Stage 3: Chunked spectral flux autocorrelation BPM estimation."""
    n = mono.size
    nperseg_t = min(2048, n)
    if nperseg_t < 256:
        return None
    hop_t = max(1, nperseg_t // 4)
    n_frames_t = 1 + (n - nperseg_t) // hop_t
    if n_frames_t < 16:
        return None

    win_t = signal.windows.hann(nperseg_t, sym=False).astype(np.float32)
    frames_t = np.lib.stride_tricks.as_strided(
        mono,
        shape=(n_frames_t, nperseg_t),
        strides=(mono.strides[0] * hop_t, mono.strides[0]),
    )
    flux = np.empty(n_frames_t - 1, dtype=np.float64)
    prev_log_mag: np.ndarray | None = None
    ten_f32 = np.float32(10.0)
    zero_f32 = np.float32(0.0)

    for s0 in range(0, n_frames_t, _TEMPO_STFT_CHUNK):
        s1 = min(n_frames_t, s0 + _TEMPO_STFT_CHUNK)
        chunk_w = np.multiply(frames_t[s0:s1], win_t, dtype=np.float32)
        spec_t = sp_fft.rfft(chunk_w, axis=1, overwrite_x=True)
        mag_t = np.abs(spec_t)
        del spec_t
        log_mag = np.log1p(ten_f32 * mag_t)
        del mag_t
        if prev_log_mag is not None:
            flux[s0 - 1] = float(
                np.sum(
                    np.maximum(zero_f32, log_mag[0] - prev_log_mag), dtype=np.float64
                )
            )
        if s1 - s0 > 1:
            flux[s0 : s1 - 1] = np.sum(
                np.maximum(zero_f32, np.diff(log_mag, axis=0)),
                axis=1,
                dtype=np.float64,
            )
        prev_log_mag = log_mag[-1].copy()
        del log_mag

    flux = flux - float(np.mean(flux))
    if float(np.std(flux)) <= 1e-9:
        return None

    frame_rate = float(sample_rate) / float(hop_t)
    n_ac = 1 << int(np.ceil(np.log2(2 * flux.size)))
    f_fft = sp_fft.rfft(flux, n=n_ac)
    ac = sp_fft.irfft(f_fft * np.conj(f_fft), n=n_ac)[: flux.size]
    lag_min = max(1, int(np.floor(frame_rate * 60.0 / 210.0)))
    lag_max = min(flux.size - 1, int(np.ceil(frame_rate * 60.0 / 55.0)))
    if lag_max <= lag_min:
        return None

    lags = np.arange(lag_min, lag_max + 1, dtype=np.float64)
    bpms = 60.0 * frame_rate / lags
    prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 0.85) ** 2)
    scores = ac[lag_min : lag_max + 1] * prior
    best_i = int(np.argmax(scores))
    best_lag = float(lag_min + best_i)
    if 0 < best_i < scores.size - 1:
        y0, y1, y2 = (
            float(scores[best_i - 1]),
            float(scores[best_i]),
            float(scores[best_i + 1]),
        )
        denom_t = y0 - 2.0 * y1 + y2
        if abs(denom_t) > 1e-12:
            best_lag += float(np.clip(0.5 * (y0 - y2) / denom_t, -0.5, 0.5))
    return round(float(60.0 * frame_rate / best_lag), 2)


def estimate_pitch_key_tempo(
    source: AudioBuffer | np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    fmin_hz: float = 40.0,
    fmax_hz: float = 2000.0,
    _stft_cache: tuple[np.ndarray, np.ndarray, np.ndarray, int, float] | None = None,
) -> dict[str, Any]:
    """Estimate pitch/tuner (YIN), musical key (Krumhansl-Schmuckler), and BPM using pure NumPy/SciPy.

    Analyzes the full audio clip with no duration truncation and never imports ``librosa``.
    """
    arr = (
        source.data
        if isinstance(source, AudioBuffer)
        else np.asarray(source, dtype=np.float32)
    )
    if arr.ndim == 2:
        mono = np.ascontiguousarray(
            np.float32(0.5)
            * (
                arr[0].astype(np.float32, copy=False)
                + arr[1].astype(np.float32, copy=False)
            ),
            dtype=np.float32,
        )
    else:
        mono = np.ascontiguousarray(arr, dtype=np.float32)

    n = mono.size
    if n < 256 or float(np.max(np.abs(mono))) < 1e-6:
        return {
            "f0_hz": None,
            "nearest_midi_note": None,
            "cents_deviation": None,
            "pitch_confidence": 0.0,
            "musical_key": None,
            "key_center_pc": None,
            "key_mode": None,
            "estimated_bpm": None,
        }

    # Run Stage 2 key first when _stft_cache is provided so it can be released immediately
    musical_key, key_center_pc, key_mode = _estimate_musical_key(
        mono, sample_rate=sample_rate, _stft_cache=_stft_cache
    )
    _stft_cache = None

    # Stage 1: Pitch & Tuner via batched FFT-accelerated YIN
    f0_hz, nearest_midi_note, cents_deviation, pitch_confidence = _estimate_yin_pitch(
        mono, sample_rate=sample_rate, fmin_hz=fmin_hz, fmax_hz=fmax_hz
    )

    # Stage 3: Tempo (BPM) via chunked spectral flux autocorrelation
    estimated_bpm = _estimate_tempo_bpm(mono, sample_rate=sample_rate)

    return {
        "f0_hz": f0_hz,
        "nearest_midi_note": nearest_midi_note,
        "cents_deviation": cents_deviation,
        "pitch_confidence": pitch_confidence,
        "musical_key": musical_key,
        "key_center_pc": key_center_pc,
        "key_mode": key_mode,
        "estimated_bpm": estimated_bpm,
    }


_STEM_TP_PAD_SAMPLES: int = 512
_STEM_TP_CANDIDATE_RATIO: float = 0.45


def _compute_mono_third_octave_mean_db(data: np.ndarray) -> list[float]:
    """Compute 31-band ISO 1/3-octave mean dB directly from a single mono RFFT."""
    n = int(data.shape[1])
    nperseg = min(4096, n)
    if nperseg < 16:
        return [_FLOOR_DB] * len(ISO_THIRD_OCTAVE_CENTERS_HZ)
    hop = max(1, nperseg // 2)
    n_frames = 1 + (n - nperseg) // hop
    if nperseg == 4096:
        win = _HANN_WIN_4096
        scale = _HANN_SCALE_4096
        slices = _THIRD_OCTAVE_SLICES_4096
    else:
        win = signal.windows.hann(nperseg, sym=False).astype(np.float32)
        scale = 1.0 / float(np.sum(win) ** 2)
        freqs = np.fft.rfftfreq(nperseg, d=1.0 / SAMPLE_RATE)
        slices = _build_third_octave_slices(freqs)

    mono = np.float32(0.5) * (
        np.ascontiguousarray(data[0], dtype=np.float32)
        + np.ascontiguousarray(data[1], dtype=np.float32)
    )
    frames = np.lib.stride_tricks.as_strided(
        mono,
        shape=(n_frames, nperseg),
        strides=(mono.strides[0] * hop, mono.strides[0]),
    )
    spec = sp_fft.rfft(frames * win, axis=1, overwrite_x=True)
    pxx = (
        np.mean(
            spec.real * spec.real + spec.imag * spec.imag,
            axis=0,
            dtype=np.float64,
        )
        * scale
    )
    if nperseg % 2 == 0:
        pxx[1:-1] *= 2.0
    else:
        pxx[1:] *= 2.0
    pxx = np.maximum(pxx, 0.0)
    return [round(_pow_to_db(float(np.sum(pxx[i0:i1]))), 2) for i0, i1 in slices]


def _measure_stem_true_peak_dbtp(
    clean: np.ndarray,
    sample_peak: float,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> float:
    """Measure 4x HQ stem true peak using localized peak-neighborhood oversampling."""
    if sample_peak <= 1e-12:
        return _FLOOR_DB
    n = int(clean.shape[1])
    pad = _STEM_TP_PAD_SAMPLES
    if n <= pad * 8:
        return float(
            measure_true_peak_dbtp_array(
                clean, sample_rate=sample_rate, oversample=4, quality="HQ"
            )
        )

    abs_max = np.maximum(np.abs(clean[0]), np.abs(clean[1]))
    thresh = np.float32(sample_peak * _STEM_TP_CANDIDATE_RATIO)
    cand = np.flatnonzero(abs_max >= thresh)
    if cand.size == 0:
        return float(
            measure_true_peak_dbtp_array(
                clean, sample_rate=sample_rate, oversample=4, quality="HQ"
            )
        )

    merge_gap = 2 * pad
    splits = np.flatnonzero(np.diff(cand) > merge_gap)
    win_starts = np.maximum(0, cand[np.concatenate(([0], splits + 1))] - pad)
    win_ends = np.minimum(n, cand[np.concatenate((splits, [cand.size - 1]))] + pad + 1)
    covered = int(np.sum(win_ends - win_starts))
    if covered > n // 2:
        return float(
            measure_true_peak_dbtp_array(
                clean, sample_rate=sample_rate, oversample=4, quality="HQ"
            )
        )

    best_tp = _FLOOR_DB
    for s0, s1 in zip(win_starts.tolist(), win_ends.tolist(), strict=True):
        tp_win = float(
            measure_true_peak_dbtp_array(
                clean[:, s0:s1], sample_rate=sample_rate, oversample=4, quality="HQ"
            )
        )
        if np.isfinite(tp_win) and tp_win > best_tp:
            best_tp = tp_win
    return best_tp


def _compute_single_stem_diagnostics(
    name: str,
    buf: AudioBuffer,
    *,
    kind: Literal["track", "bus"],
) -> StemDiagnostics:
    raw = buf.data
    n = buf.num_samples
    if n == 0:
        return StemDiagnostics(
            name=name,
            kind=kind,
            sample_peak_dbfs=_FLOOR_DB,
            true_peak_dbtp=_FLOOR_DB,
            rms_dbfs=_FLOOR_DB,
            crest_factor_db=0.0,
            is_clipping=False,
            third_octave_mean_db=[_FLOOR_DB] * len(ISO_THIRD_OCTAVE_CENTERS_HZ),
        )
    if np.isfinite(raw).all():
        clean = raw.astype(np.float32, copy=False)
    else:
        clean = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
    sample_peak = float(np.max(np.abs(clean)))
    sample_peak_dbfs = round(_lin_to_db(sample_peak), 2)
    e_l = float(np.dot(clean[0], clean[0]))
    e_r = float(np.dot(clean[1], clean[1]))
    rms = float(np.sqrt(max(0.0, e_l + e_r) / float(2 * n)))
    rms_dbfs = round(_lin_to_db(rms), 2)
    crest_factor_db = round(
        float(max(0.0, sample_peak_dbfs - rms_dbfs)) if sample_peak > 0.0 else 0.0, 2
    )
    tp = _measure_stem_true_peak_dbtp(clean, sample_peak, sample_rate=buf.sample_rate)
    if not np.isfinite(tp):
        tp = _FLOOR_DB
    true_peak_dbtp = round(tp, 2)
    is_clipping = bool(sample_peak >= 1.0 or true_peak_dbtp > 0.0)
    third_oct_mean = _compute_mono_third_octave_mean_db(clean)
    return StemDiagnostics(
        name=name,
        kind=kind,
        sample_peak_dbfs=sample_peak_dbfs,
        true_peak_dbtp=true_peak_dbtp,
        rms_dbfs=rms_dbfs,
        crest_factor_db=crest_factor_db,
        is_clipping=is_clipping,
        third_octave_mean_db=third_oct_mean,
    )


def _compute_stem_masking_matrix(
    track_names: list[str],
    reports: Mapping[str, StemDiagnostics],
) -> list[StemMaskingEntry]:
    """Compute pairwise 1/3-octave spectral masking between track stems."""
    masking: list[StemMaskingEntry] = []
    pow_vecs: dict[str, np.ndarray] = {}
    db_vecs: dict[str, np.ndarray] = {}
    for name in track_names:
        db = np.asarray(reports[name].third_octave_mean_db, dtype=np.float64)
        db_vecs[name] = db
        p = np.where(db > -70.0, np.power(10.0, db / 10.0), 0.0)
        pow_vecs[name] = p

    for i in range(len(track_names)):
        for j in range(i + 1, len(track_names)):
            a_name = track_names[i]
            b_name = track_names[j]
            pa = pow_vecs[a_name]
            pb = pow_vecs[b_name]
            sum_a = float(np.sum(pa))
            sum_b = float(np.sum(pb))
            if sum_a <= 1e-20 or sum_b <= 1e-20:
                overlap = 0.0
                clashing: list[float] = []
                max_clash: float | None = None
            else:
                # Bhattacharyya coefficient in [0, 1] over normalized 1/3-octave power spectra
                overlap = float(
                    np.clip(np.sum(np.sqrt(pa * pb)) / np.sqrt(sum_a * sum_b), 0.0, 1.0)
                )
                da = db_vecs[a_name]
                db_ = db_vecs[b_name]
                peak_a = float(np.max(da))
                peak_b = float(np.max(db_))
                clash_mask = (
                    (da > -55.0)
                    & (db_ > -55.0)
                    & (da >= peak_a - 15.0)
                    & (db_ >= peak_b - 15.0)
                    & (np.abs(da - db_) <= 9.0)
                )
                clash_indices = np.flatnonzero(clash_mask)
                clashing = [
                    ISO_THIRD_OCTAVE_CENTERS_HZ[int(idx)] for idx in clash_indices
                ]
                if clash_indices.size > 0:
                    combined = np.sqrt(pa[clash_indices] * pb[clash_indices])
                    best_idx = int(clash_indices[int(np.argmax(combined))])
                    max_clash = ISO_THIRD_OCTAVE_CENTERS_HZ[best_idx]
                else:
                    max_clash = None
            masking.append(
                StemMaskingEntry(
                    stem_a=a_name,
                    stem_b=b_name,
                    overlap_score=round(overlap, 4),
                    clashing_bands_hz=clashing,
                    max_clash_band_hz=max_clash,
                )
            )
    return masking


def analyze_stems(
    stems: Mapping[str, AudioBuffer],
    *,
    bus_stems: Mapping[str, AudioBuffer] | None = None,
    max_workers: int | None = None,
) -> tuple[dict[str, StemDiagnostics], list[StemMaskingEntry]]:
    """Compute per-track/per-bus headroom diagnostics and pairwise 1/3-octave masking matrix."""
    import os
    from concurrent.futures import Future, ThreadPoolExecutor

    track_names = list(stems.keys())
    work_items: list[tuple[str, str, AudioBuffer, Literal["track", "bus"]]] = [
        (name, name, buf, "track") for name, buf in stems.items()
    ]
    if bus_stems:
        seen_track_keys = set(stems.keys())
        for b_name, b_buf in bus_stems.items():
            key = f"bus:{b_name}" if b_name in seen_track_keys else b_name
            work_items.append((key, b_name, b_buf, "bus"))

    workers = (
        min(len(work_items), min(8, os.cpu_count() or 4))
        if max_workers is None
        else max(1, int(max_workers))
    )

    reports: dict[str, StemDiagnostics] = {}
    if len(work_items) <= 1 or workers <= 1:
        for key, stem_name, buf, kind in work_items:
            reports[key] = _compute_single_stem_diagnostics(stem_name, buf, kind=kind)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            submitted: list[tuple[str, Future[StemDiagnostics]]] = [
                (
                    key,
                    pool.submit(
                        _compute_single_stem_diagnostics, stem_name, buf, kind=kind
                    ),
                )
                for key, stem_name, buf, kind in work_items
            ]
            try:
                for key, fut in submitted:
                    reports[key] = fut.result()
            except BaseException:
                for _, fut in submitted:
                    fut.cancel()
                raise

    masking = _compute_stem_masking_matrix(track_names, reports)
    return reports, masking


@dataclass(frozen=True)
class ReferenceComparison:
    """Structured comparison between a mix and a reference WAV or GenrePalette target."""

    target_label: str
    target_kind: Literal["wav", "genre"]
    integrated_lufs_delta: float
    lra_lu_delta: float
    spectral_tilt_delta: float
    side_to_mid_ratio_db_delta: float
    band_deltas_db: dict[str, float]
    third_octave_centers_hz: list[float]
    third_octave_deltas_db: list[float]
    checks: dict[str, Literal["pass", "warn"]]
    warnings: list[str]
    phase_hotspots: list[PhaseHotspot] = field(default_factory=list)

    def to_dict(
        self,
        *,
        curve_mode: CurveMode = "full",
        max_phase_hotspots: int = 10,
    ) -> dict[str, Any]:
        _validate_curve_options(curve_mode)
        data: dict[str, Any] = _sanitize_json_value(asdict(self))
        if curve_mode in ("none", "downsampled"):
            _cap_phase_hotspots(data, max_phase_hotspots)
        return data

    def to_json(
        self,
        *,
        indent: int | None = 2,
        curve_mode: CurveMode = "full",
        max_phase_hotspots: int = 10,
        compact: bool = False,
    ) -> str:
        payload = self.to_dict(
            curve_mode=curve_mode,
            max_phase_hotspots=max_phase_hotspots,
        )
        if compact or indent is None:
            return json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return json.dumps(payload, indent=indent, allow_nan=False)

    def summary_text(self) -> str:
        bands = " | ".join(f"{k}:{v:+.1f}dB" for k, v in self.band_deltas_db.items())
        checks_str = " | ".join(f"{k}={v.upper()}" for k, v in self.checks.items())
        lines = [
            f"Reference Comparison (vs {self.target_label} [{self.target_kind}])",
            (
                f"  Loudness:  Integrated={self.integrated_lufs_delta:+.2f} LUFS | "
                f"LRA={self.lra_lu_delta:+.2f} LU"
            ),
            (
                f"  Stereo:    S/M={self.side_to_mid_ratio_db_delta:+.1f} dB | "
                f"PhaseHotspots={len(self.phase_hotspots)}"
            ),
            f"  Spectral:  Tilt={self.spectral_tilt_delta:+.2f} dB/oct",
            f"  Bands(rel): {bands}",
            f"  Checks:    {checks_str}",
        ]
        for w in self.warnings:
            lines.append(f"  WARN: {w}")
        return "\n".join(lines)


def _normalize_third_octave_curve(curve_db: list[float]) -> np.ndarray:
    arr = np.asarray(curve_db, dtype=np.float64)
    if arr.size != len(ISO_THIRD_OCTAVE_CENTERS_HZ):
        return np.zeros(len(ISO_THIRD_OCTAVE_CENTERS_HZ), dtype=np.float64)
    active = arr > (_FLOOR_DB + 1.0)
    mean_val = float(np.mean(arr[active])) if np.any(active) else float(np.mean(arr))
    return arr - mean_val


def _third_octave_to_six_band_deltas(deltas_31: np.ndarray) -> dict[str, float]:
    centers = np.asarray(ISO_THIRD_OCTAVE_CENTERS_HZ, dtype=np.float64)
    out: dict[str, float] = {}
    for name, lo, hi in _SPECTRAL_BANDS:
        mask = (centers >= lo) & (centers < hi)
        out[name] = round(float(np.mean(deltas_31[mask])), 2) if np.any(mask) else 0.0
    return out


_REF_AB_CACHE: dict[tuple[Any, ...], AudioAnalysisReport] = {}
_REF_AB_CACHE_MAX = 32


def _ab_cache_key(
    source: AudioBuffer | str | Path,
    include_phase_hotspots: bool,
) -> tuple[Any, ...] | None:
    import hashlib

    if isinstance(source, (str, Path)):
        try:
            abs_p = Path(source).resolve()
            st = abs_p.stat()
            return (
                "path",
                str(abs_p),
                st.st_mtime_ns,
                st.st_size,
                include_phase_hotspots,
            )
        except OSError:
            return None
    if isinstance(source, AudioBuffer):
        h = hashlib.blake2b(source.data.tobytes(), digest_size=16).digest()
        return (
            "buf",
            source.num_samples,
            source.sample_rate,
            h,
            include_phase_hotspots,
        )
    return None


def _analyze_ab_metrics(
    source: AudioAnalysisReport | AudioBuffer | str | Path,
    *,
    include_phase_hotspots: bool = True,
    use_cache: bool = False,
) -> AudioAnalysisReport:
    """Compute only the 6 metrics read by Reference A/B comparison, skipping 8x true-peak/clicks/dialogue/noise-floor."""
    if isinstance(source, AudioAnalysisReport):
        return source
    cache_key = _ab_cache_key(source, include_phase_hotspots) if use_cache else None
    if cache_key is not None:
        cached = _REF_AB_CACHE.get(cache_key)
        if cached is not None:
            return cached

    buf = AudioBuffer.load_wav(source) if isinstance(source, (str, Path)) else source
    if not isinstance(buf, AudioBuffer):
        raise TypeValidationError(
            f"compare_to_reference expected AudioAnalysisReport, AudioBuffer, or path, got {type(buf).__name__}"
        )
    analyzer = AudioAnalyzer()
    n = buf.num_samples
    if n == 0:
        rep = analyzer._empty_report(has_nan_or_inf=False)
    else:
        raw = buf.data
        has_nan = bool(not np.all(np.isfinite(raw)))
        clean = (
            np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32, copy=False
            )
            if has_nan
            else raw
        )
        left, right = clean[0], clean[1]
        e_l = float(np.dot(left, left))
        e_r = float(np.dot(right, right))
        dot_lr = float(np.dot(left, right))
        rms = float(np.sqrt(max(0.0, e_l + e_r) / float(2 * n)))
        rms_dbfs = _lin_to_db(rms)
        mid_rms = float(np.sqrt(max(0.0, 0.25 * (e_l + e_r + 2.0 * dot_lr)) / float(n)))
        side_rms = float(
            np.sqrt(max(0.0, 0.25 * (e_l + e_r - 2.0 * dot_lr)) / float(n))
        )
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
        integrated_lufs, st_max, st_min, st_curve, mom_max, lra_lu = (
            analyzer._compute_loudness(clean)
        )
        stft_summary = analyzer._stream_lr_stft_summary(clean)
        (
            band_db,
            band_ratio,
            centroid_hz,
            tilt_db_oct,
            harsh_db,
            third_oct_mean,
            third_oct_peak,
        ) = analyzer._compute_spectral(clean, _stft_summary=stft_summary)
        hotspots = (
            analyzer._compute_windowed_phase_hotspots(left, right)
            if include_phase_hotspots
            else []
        )
        rep = AudioAnalysisReport(
            sample_rate=SAMPLE_RATE,
            num_samples=n,
            duration_seconds=float(n) / float(SAMPLE_RATE),
            integrated_lufs=integrated_lufs,
            short_term_lufs_max=st_max,
            short_term_lufs_min=st_min,
            short_term_lufs_curve=st_curve,
            momentary_lufs_max=mom_max,
            lra_lu=lra_lu,
            sample_peak_dbfs=_FLOOR_DB,
            true_peak_dbtp=0.0,
            rms_dbfs=rms_dbfs,
            crest_factor_db=0.0,
            phase_correlation=0.0,
            side_to_mid_ratio_db=sm_ratio_db,
            sub_bass_stereo_width=0.0,
            sub_bass_correlation=0.0,
            band_energy_db=band_db,
            band_energy_ratio=band_ratio,
            spectral_centroid_hz=centroid_hz,
            spectral_tilt_db_per_oct=tilt_db_oct,
            harshness_index_db=harsh_db,
            dc_offset_l=0.0,
            dc_offset_r=0.0,
            dc_offset_max=0.0,
            has_nan_or_inf=has_nan,
            max_sample_jump=0.0,
            click_count=0,
            leading_silence_sec=0.0,
            trailing_silence_sec=0.0,
            tail_length_sec=0.0,
            is_silent=False,
            third_octave_mean_db=third_oct_mean,
            third_octave_peak_db=third_oct_peak,
            band_phase_correlation={},
            phase_hotspots=hotspots,
        )
    if cache_key is not None:
        if len(_REF_AB_CACHE) >= _REF_AB_CACHE_MAX:
            _REF_AB_CACHE.pop(next(iter(_REF_AB_CACHE)))
        _REF_AB_CACHE[cache_key] = rep
    return rep


def compare_to_reference(
    source: AudioAnalysisReport | AudioBuffer | str | Path,
    *,
    reference: AudioAnalysisReport | AudioBuffer | str | Path | None = None,
    genre: str | None = None,
) -> ReferenceComparison:
    """Compare a mix report/buffer/WAV against a reference WAV/report or named GenrePalette."""
    if (reference is None) == (genre is None):
        raise ParameterValidationError("Provide exactly one of 'reference' or 'genre'.")

    mix_rep = (
        source
        if isinstance(source, AudioAnalysisReport)
        else _analyze_ab_metrics(source, include_phase_hotspots=True, use_cache=False)
    )
    mix_31_rel = _normalize_third_octave_curve(mix_rep.third_octave_mean_db)

    checks: dict[str, Literal["pass", "warn"]] = {}
    warn_msgs: list[str] = []

    if reference is not None:
        if isinstance(reference, AudioAnalysisReport):
            ref_rep = reference
            target_label = "reference_report"
        else:
            ref_rep = _analyze_ab_metrics(
                reference, include_phase_hotspots=False, use_cache=True
            )
            target_label = (
                str(reference)
                if isinstance(reference, (str, Path))
                else "reference_buffer"
            )
        ref_31_rel = _normalize_third_octave_curve(ref_rep.third_octave_mean_db)
        deltas_31 = mix_31_rel - ref_31_rel
        lufs_delta = mix_rep.integrated_lufs - ref_rep.integrated_lufs
        lra_delta = mix_rep.lra_lu - ref_rep.lra_lu
        tilt_delta = mix_rep.spectral_tilt_db_per_oct - ref_rep.spectral_tilt_db_per_oct
        sm_delta = mix_rep.side_to_mid_ratio_db - ref_rep.side_to_mid_ratio_db

        checks["loudness"] = "pass" if abs(lufs_delta) <= 2.0 else "warn"
        if checks["loudness"] == "warn":
            warn_msgs.append(
                f"Integrated loudness differs by {lufs_delta:+.2f} LUFS from reference."
            )
        checks["lra"] = "pass" if abs(lra_delta) <= 3.0 else "warn"
        if checks["lra"] == "warn":
            warn_msgs.append(
                f"Loudness range (LRA) differs by {lra_delta:+.2f} LU from reference."
            )
        checks["stereo_width"] = "pass" if abs(sm_delta) <= 4.0 else "warn"
        if checks["stereo_width"] == "warn":
            warn_msgs.append(
                f"Side/Mid ratio differs by {sm_delta:+.1f} dB from reference."
            )
        target_kind: Literal["wav", "genre"] = "wav"
    else:
        assert genre is not None
        from vibewhl.core._hooks import get_genre_palette_resolver

        get_genre_palette = get_genre_palette_resolver()
        pal = get_genre_palette(genre)
        target_label = f"genre:{pal.name}"
        target_kind = "genre"
        if len(pal.target_third_octave_db) == len(ISO_THIRD_OCTAVE_CENTERS_HZ):
            ref_31_rel = np.asarray(pal.target_third_octave_db, dtype=np.float64)
        else:
            ref_31_rel = np.zeros(len(ISO_THIRD_OCTAVE_CENTERS_HZ), dtype=np.float64)
        deltas_31 = mix_31_rel - ref_31_rel
        lufs_delta = mix_rep.integrated_lufs - pal.target_lufs

        lra_lo, lra_hi = pal.target_lra_range
        if mix_rep.lra_lu < lra_lo:
            lra_delta = mix_rep.lra_lu - lra_lo
        elif mix_rep.lra_lu > lra_hi:
            lra_delta = mix_rep.lra_lu - lra_hi
        else:
            lra_delta = 0.0

        tilt_delta = (
            mix_rep.spectral_tilt_db_per_oct - pal.target_spectral_tilt_db_per_oct
        )

        sm_lo, sm_hi = pal.target_stereo_width_range
        if mix_rep.side_to_mid_ratio_db < sm_lo:
            sm_delta = mix_rep.side_to_mid_ratio_db - sm_lo
        elif mix_rep.side_to_mid_ratio_db > sm_hi:
            sm_delta = mix_rep.side_to_mid_ratio_db - sm_hi
        else:
            sm_delta = 0.0

        checks["loudness"] = "pass" if abs(lufs_delta) <= 2.0 else "warn"
        if checks["loudness"] == "warn":
            warn_msgs.append(
                f"Integrated loudness is {lufs_delta:+.2f} LUFS from {pal.name} target ({pal.target_lufs:.1f} LUFS)."
            )
        checks["lra"] = "pass" if lra_delta == 0.0 else "warn"
        if checks["lra"] == "warn":
            warn_msgs.append(
                f"LRA ({mix_rep.lra_lu:.2f} LU) is outside {pal.name} target range {pal.target_lra_range}."
            )
        checks["stereo_width"] = "pass" if sm_delta == 0.0 else "warn"
        if checks["stereo_width"] == "warn":
            warn_msgs.append(
                f"Side/Mid ratio ({mix_rep.side_to_mid_ratio_db:+.1f} dB) is outside {pal.name} target range {pal.target_stereo_width_range}."
            )

    checks["spectral_tilt"] = "pass" if abs(tilt_delta) <= 2.0 else "warn"
    if checks["spectral_tilt"] == "warn":
        warn_msgs.append(
            f"Spectral tilt differs by {tilt_delta:+.2f} dB/oct from target."
        )

    band_deltas = _third_octave_to_six_band_deltas(deltas_31)
    max_band_err = max((abs(v) for v in band_deltas.values()), default=0.0)
    checks["tonal_balance"] = "pass" if max_band_err <= 6.0 else "warn"
    if checks["tonal_balance"] == "warn":
        warn_msgs.append(
            f"Tonal balance deviates by up to {max_band_err:.1f} dB across spectral bands."
        )

    checks["phase_safety"] = "pass" if not mix_rep.phase_hotspots else "warn"
    if checks["phase_safety"] == "warn":
        warn_msgs.append(
            f"Detected {len(mix_rep.phase_hotspots)} negative phase-correlation hotspot(s)."
        )

    return ReferenceComparison(
        target_label=target_label,
        target_kind=target_kind,
        integrated_lufs_delta=round(float(lufs_delta), 2),
        lra_lu_delta=round(float(lra_delta), 2),
        spectral_tilt_delta=round(float(tilt_delta), 2),
        side_to_mid_ratio_db_delta=round(float(sm_delta), 2),
        band_deltas_db=band_deltas,
        third_octave_centers_hz=list(ISO_THIRD_OCTAVE_CENTERS_HZ),
        third_octave_deltas_db=[round(float(v), 2) for v in deltas_31.tolist()],
        checks=checks,
        warnings=warn_msgs,
        phase_hotspots=list(mix_rep.phase_hotspots),
    )


def analyze_audio(
    source: AudioBuffer | str | Path,
    *,
    silence_threshold_dbfs: float = -60.0,
    click_jump_threshold: float = 0.25,
    true_peak_dbtp: float | None = None,
    include_pitch: bool = False,
    include_dialogue_lkfs: bool = True,
) -> AudioAnalysisReport:
    """Run deterministic AudioAnalyzer metering on an AudioBuffer or WAV file."""
    return AudioAnalyzer(
        silence_threshold_dbfs=silence_threshold_dbfs,
        click_jump_threshold=click_jump_threshold,
    ).analyze(
        source,
        true_peak_dbtp=true_peak_dbtp,
        include_pitch=include_pitch,
        include_dialogue_lkfs=include_dialogue_lkfs,
    )
