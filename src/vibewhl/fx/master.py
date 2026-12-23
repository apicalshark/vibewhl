"""Iterative LUFS + 8x oversampled ITU-R BS.1770 true-peak mastering."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Annotated

import numpy as np
import pyloudnorm as pyln
import soxr
from pedalboard import (
    BrickwallLimiter,
    Compressor,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
)
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx.oversample import oversampled_process, validate_oversample

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MasterLook:
    """LYNX-inspired 5-stage studio mastering preset (7-band EQ + 3-band MBC + tone/width)."""

    name: str
    low_110_db: Annotated[float, Param(unit="dB", description="110 Hz low-shelf gain")] = 0.0
    mud_300_db: Annotated[float, Param(unit="dB", description="300 Hz mud-carve peaking gain")] = 0.0
    mid_1200_db: Annotated[float, Param(unit="dB", description="1.2 kHz midrange peaking gain")] = 0.0
    deharsh_2800_db: Annotated[float, Param(unit="dB", description="2.8 kHz ear-fatigue cut gain")] = -1.5
    pres_4000_db: Annotated[float, Param(unit="dB", description="4 kHz presence peaking gain")] = 0.0
    air_10000_db: Annotated[float, Param(unit="dB", description="10 kHz high-shelf air gain")] = 0.0
    mb_ratio_lo: Annotated[float, Param(min=1.0, unit="ratio", description="Low-band multiband compression ratio")] = 2.0
    mb_ratio_mid: Annotated[float, Param(min=1.0, unit="ratio", description="Mid-band multiband compression ratio")] = 2.2
    mb_ratio_hi: Annotated[float, Param(min=1.0, unit="ratio", description="High-band multiband compression ratio")] = 2.5
    tape_warmth: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Warm tape saturation amount")] = 0.0
    stereo_width: Annotated[float, Param(min=0.0, unit="ratio", description="Mid/Side stereo width multiplier")] = 1.0


MASTER_LOOKS: dict[str, MasterLook] = {
    "balanced": MasterLook(
        "balanced",
        low_110_db=1.0,
        mud_300_db=-1.0,
        deharsh_2800_db=-1.5,
        pres_4000_db=-0.5,
        air_10000_db=0.0,
    ),
    "warm_tape": MasterLook(
        "warm_tape",
        low_110_db=2.4,
        mud_300_db=-1.4,
        mid_1200_db=-0.6,
        deharsh_2800_db=-2.2,
        pres_4000_db=-1.6,
        air_10000_db=-1.8,
        mb_ratio_lo=2.2,
        mb_ratio_mid=2.4,
        mb_ratio_hi=3.0,
        tape_warmth=0.45,
        stereo_width=1.04,
    ),
    "punchy": MasterLook(
        "punchy",
        low_110_db=2.8,
        mud_300_db=-1.8,
        mid_1200_db=-0.8,
        deharsh_2800_db=-2.0,
        pres_4000_db=-1.0,
        air_10000_db=-0.6,
        mb_ratio_lo=2.0,
        mb_ratio_mid=2.5,
        mb_ratio_hi=2.8,
        tape_warmth=0.20,
        stereo_width=1.06,
    ),
    "gentle": MasterLook(
        "gentle",
        low_110_db=0.6,
        mud_300_db=-0.6,
        deharsh_2800_db=-1.0,
        mb_ratio_lo=1.5,
        mb_ratio_mid=1.6,
        mb_ratio_hi=1.8,
    ),
    "loud": MasterLook(
        "loud",
        low_110_db=2.2,
        mud_300_db=-1.6,
        mid_1200_db=-0.8,
        deharsh_2800_db=-2.4,
        pres_4000_db=-1.2,
        air_10000_db=-1.0,
        mb_ratio_lo=2.6,
        mb_ratio_mid=3.0,
        mb_ratio_hi=3.2,
        tape_warmth=0.30,
        stereo_width=1.05,
    ),
    "clarity": MasterLook(
        "clarity",
        low_110_db=1.2,
        mud_300_db=-2.0,
        deharsh_2800_db=-1.8,
        pres_4000_db=0.5,
        air_10000_db=1.2,
    ),
    "wide": MasterLook(
        "wide",
        low_110_db=1.5,
        mud_300_db=-1.2,
        deharsh_2800_db=-1.8,
        air_10000_db=0.5,
        stereo_width=1.18,
    ),
    "cinematic": MasterLook(
        "cinematic",
        low_110_db=2.0,
        mud_300_db=-1.2,
        deharsh_2800_db=-1.5,
        pres_4000_db=-0.5,
        air_10000_db=0.6,
        mb_ratio_lo=1.8,
        mb_ratio_mid=2.0,
        mb_ratio_hi=2.2,
        stereo_width=1.12,
    ),
    "jpop_commercial": MasterLook(
        "jpop_commercial",
        low_110_db=1.8,
        mud_300_db=-2.0,
        mid_1200_db=-0.5,
        deharsh_2800_db=-2.2,
        pres_4000_db=0.8,
        air_10000_db=1.4,
        mb_ratio_lo=2.6,
        mb_ratio_mid=3.0,
        mb_ratio_hi=3.4,
        tape_warmth=0.18,
        stereo_width=1.08,
    ),
    "jpop_streaming": MasterLook(
        "jpop_streaming",
        low_110_db=1.4,
        mud_300_db=-1.6,
        mid_1200_db=-0.3,
        deharsh_2800_db=-1.8,
        pres_4000_db=0.6,
        air_10000_db=1.0,
        mb_ratio_lo=2.1,
        mb_ratio_mid=2.4,
        mb_ratio_hi=2.6,
        tape_warmth=0.12,
        stereo_width=1.06,
    ),
}


def _lr4_lp(x: np.ndarray, fc: float) -> np.ndarray:
    """Causal 4th-order Linkwitz-Riley low-pass (two cascaded 2nd-order Butterworth)."""
    sos = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    return signal.sosfilt(sos, signal.sosfilt(sos, x, axis=1), axis=1)


def _lr4_hp(x: np.ndarray, fc: float) -> np.ndarray:
    """Causal 4th-order Linkwitz-Riley high-pass (two cascaded 2nd-order Butterworth)."""
    sos = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
    return signal.sosfilt(sos, signal.sosfilt(sos, x, axis=1), axis=1)


def _lr4_allpass(x: np.ndarray, fc: float) -> np.ndarray:
    """Causal LR4 all-pass phase compensator matching a split at ``fc``."""
    return _lr4_lp(x, fc) + _lr4_hp(x, fc)


def _causal_ar_envelope(
    linked: np.ndarray, *, attack_ms: float, release_ms: float
) -> np.ndarray:
    """Strictly causal attack/release envelope follower using 1-pole IIR filters."""
    a_att = float(np.exp(-1.0 / max(1.0, (attack_ms / 1000.0) * SAMPLE_RATE)))
    a_rel = float(np.exp(-1.0 / max(1.0, (release_ms / 1000.0) * SAMPLE_RATE)))
    env_att = signal.lfilter([1.0 - a_att], [1.0, -a_att], linked)
    env_rel = signal.lfilter([1.0 - a_rel], [1.0, -a_rel], env_att)
    return np.maximum(env_att, env_rel)


def _apply_3band_mbc(
    data: np.ndarray,
    *,
    ratio_lo: float,
    ratio_mid: float,
    ratio_hi: float,
) -> np.ndarray:
    """3-band multiband compression with causal allpass-compensated LR4 crossovers (200/4000 Hz).

    Splits stereo audio causally using 4th-order Linkwitz-Riley crossovers with
    all-pass phase compensation on the low band so the summed bands have exact
    unity magnitude. Envelopes are stereo-linked and strictly causal
    (zero pre-ringing or pre-ducking), and per-band thresholds are computed
    relative to each band's measured RMS level so quiet and hot mixes receive
    consistent multiband compression.
    """
    if data.shape[1] == 0 or (
        ratio_lo <= 1.01 and ratio_mid <= 1.01 and ratio_hi <= 1.01
    ):
        return data.astype(np.float32, copy=True)

    x = data.astype(np.float64)

    b_lo_raw = _lr4_lp(x, 200.0)
    rest = _lr4_hp(x, 200.0)
    b_mid = _lr4_lp(rest, 4000.0)
    b_hi = _lr4_hp(rest, 4000.0)
    b_lo = _lr4_allpass(b_lo_raw, 4000.0)

    def _comp_band(
        band: np.ndarray,
        ratio: float,
        rel_thresh_db: float,
        attack_ms: float,
        release_ms: float,
    ) -> np.ndarray:
        if ratio <= 1.01:
            return band
        band_rms = float(np.sqrt(np.mean(band**2)))
        if band_rms <= 1e-6:
            return band
        thresh = max(band_rms * float(10.0 ** (rel_thresh_db / 20.0)), 1e-4)
        linked = np.mean(np.abs(band), axis=0)
        env = _causal_ar_envelope(linked, attack_ms=attack_ms, release_ms=release_ms)
        safe_env = np.maximum(env, 1e-12)
        gain = np.where(
            env > thresh,
            (safe_env / thresh) ** (1.0 / float(ratio) - 1.0),
            1.0,
        )
        return band * gain[np.newaxis, :]

    out = _comp_band(b_lo, ratio_lo, rel_thresh_db=-4.0, attack_ms=15.0, release_ms=120.0)
    out += _comp_band(b_mid, ratio_mid, rel_thresh_db=-5.0, attack_ms=10.0, release_ms=90.0)
    out += _comp_band(b_hi, ratio_hi, rel_thresh_db=-6.0, attack_ms=5.0, release_ms=60.0)
    return out.astype(np.float32)


def _apply_master_look(
    buf: AudioBuffer,
    look: MasterLook,
    *,
    oversample: int = 4,
) -> AudioBuffer:
    """Apply 7-band EQ + 3-band Multiband Comp + optional warm tape & width."""
    factor = validate_oversample(oversample)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    eq_data = run_pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=25.0),
            LowShelfFilter(cutoff_frequency_hz=110.0, gain_db=look.low_110_db),
            PeakFilter(cutoff_frequency_hz=300.0, gain_db=look.mud_300_db, q=1.2),
            PeakFilter(cutoff_frequency_hz=1200.0, gain_db=look.mid_1200_db, q=1.0),
            PeakFilter(cutoff_frequency_hz=2800.0, gain_db=look.deharsh_2800_db, q=1.8),
            PeakFilter(cutoff_frequency_hz=4000.0, gain_db=look.pres_4000_db, q=1.4),
            HighShelfFilter(cutoff_frequency_hz=10000.0, gain_db=look.air_10000_db),
        ],
        buf.data,
        SAMPLE_RATE,
    )
    mb_data = _apply_3band_mbc(
        eq_data,
        ratio_lo=look.mb_ratio_lo,
        ratio_mid=look.mb_ratio_mid,
        ratio_hi=look.mb_ratio_hi,
    )
    res = AudioBuffer(mb_data).pad_or_trim(buf.num_samples)
    if look.tape_warmth > 1e-4:
        # Gentle warm tape tilt + subtle even-harmonic warmth (15 kHz roll-off).
        # Blend dry and saturated signals before low-passing so the Butterworth
        # phase shift cannot comb-filter against an unfiltered dry path.
        w = float(np.clip(look.tape_warmth, 0.0, 1.0))
        drive = 1.0 + 0.85 * w
        norm = float(np.tanh(drive))

        def _tape_sat(sig: np.ndarray) -> np.ndarray:
            d = sig * drive
            return np.tanh(d + 0.06 * (d**2)) / norm

        dry_tape = res.data.astype(np.float64)
        sat = oversampled_process(dry_tape, _tape_sat, oversample=factor)
        blended = (1.0 - 0.45 * w) * dry_tape + (0.45 * w) * sat
        sos_lp = signal.butter(
            2, 15500.0 - 2000.0 * w, btype="lowpass", fs=SAMPLE_RATE, output="sos"
        )
        blended = signal.sosfilt(sos_lp, blended, axis=1)
        # The asymmetric warmth term (d + 0.06d^2) creates power-proportional DC;
        # block it locally with a 5 Hz one-pole highpass (steady-state initialized).
        a_dc = float(np.exp(-2.0 * np.pi * 5.0 / SAMPLE_RATE))
        zi_dc = signal.lfilter_zi([1.0 - a_dc], [1.0, -a_dc])
        lp_dc, _ = signal.lfilter(
            [1.0 - a_dc], [1.0, -a_dc], blended, axis=1, zi=zi_dc[:, np.newaxis] * blended[:, :1]
        )
        blended = blended - lp_dc
        res = AudioBuffer(blended.astype(np.float32))
    if abs(look.stereo_width - 1.0) > 1e-4:
        res = res.apply_width(look.stereo_width, mono_below_hz=120.0)
    return res


def _oversampled_soft_clip(
    data: np.ndarray,
    ceil_db: float,
    *,
    oversample: int = 4,
    quality: str = "VHQ",
) -> np.ndarray:
    """Oversampled tanh soft clipper with reflection edge padding to suppress aliasing."""
    frames_ch = np.ascontiguousarray(data.T, dtype=np.float32)
    n = frames_ch.shape[0]
    if n == 0:
        return data.astype(np.float32, copy=True)
    os_factor = int(max(1, oversample))
    pad = int(min(4096, max(0, n - 1))) if os_factor > 1 and n > 1 else 0
    if pad:
        frames_ch = np.pad(frames_ch, ((pad, pad), (0, 0)), mode="reflect")
    if os_factor > 1:
        os_frames = soxr.resample(
            frames_ch,
            SAMPLE_RATE,
            SAMPLE_RATE * os_factor,
            quality=quality,
        )
    else:
        os_frames = frames_ch.copy()
    ceil_lin = float(10.0 ** ((ceil_db + 0.25) / 20.0))
    os_frames *= np.float32(1.0 / max(1e-6, ceil_lin))
    np.tanh(os_frames, out=os_frames)
    os_frames *= np.float32(ceil_lin)
    if os_factor > 1:
        down = soxr.resample(
            os_frames,
            SAMPLE_RATE * os_factor,
            SAMPLE_RATE,
            quality=quality,
        )
        if pad:
            down = down[pad : pad + n]
    else:
        down = os_frames
    if down.shape[0] < n:
        down = np.pad(down, ((0, n - down.shape[0]), (0, 0)))
    return np.ascontiguousarray(down[:n].T, dtype=np.float32)


def _measure_integrated_lufs(
    candidate: AudioBuffer, meter: pyln.Meter | None = None
) -> float:
    """Integrated LUFS tolerant of short (<400 ms) and sub-gate (<-70 LUFS) audio."""
    if meter is None:
        meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")
    frames = candidate.to_frames_channels()
    if frames.shape[0] < 19200:  # pyloudnorm block size; pad with silence
        frames = np.pad(frames, ((0, 19200 - frames.shape[0]), (0, 0)))
    val = float(meter.integrated_loudness(frames))
    if np.isfinite(val):
        return val
    peak = float(np.max(np.abs(candidate.data))) if candidate.num_samples else 0.0
    if peak <= 1e-12:
        return val  # true silence: -inf
    # Sub-gate but non-silent: measure a gained-up copy and subtract the gain.
    scale = 0.5 / peak
    scaled = (candidate.data.astype(np.float64) * scale).astype(np.float32)
    s_frames = AudioBuffer(scaled).to_frames_channels()
    if s_frames.shape[0] < 19200:
        s_frames = np.pad(s_frames, ((0, 19200 - s_frames.shape[0]), (0, 0)))
    val2 = float(meter.integrated_loudness(s_frames))
    if not np.isfinite(val2):
        return val2
    return val2 - 20.0 * float(np.log10(scale))


def measure_true_peak_dbtp(
    buf: AudioBuffer, oversample: int = 8, quality: str = "VHQ"
) -> float:
    """Compute oversampled true peak in dBTP using high-quality soxr interpolation.

    The signal is reflection-padded before resampling (and the pad trimmed after)
    so soxr's zero-boundary step cannot manufacture spurious edge peaks
    (e.g. constant DC 0.9 previously read +0.18 dBTP instead of -0.92).
    """
    if buf.num_samples == 0:
        return -np.inf
    raw = buf.data
    n = raw.shape[1]
    pad = int(min(512, max(0, n - 1))) if oversample > 1 and n > 1 else 0
    if oversample > 1:
        if pad:
            frames_ch = np.empty((n + 2 * pad, 2), dtype=np.float32)
            frames_ch[pad : pad + n, 0] = raw[0]
            frames_ch[pad : pad + n, 1] = raw[1]
            frames_ch[:pad, 0] = raw[0, pad:0:-1]
            frames_ch[:pad, 1] = raw[1, pad:0:-1]
            frames_ch[pad + n :, 0] = raw[0, n - 2 : n - 2 - pad : -1] if n - 2 - pad >= 0 else raw[0, n - 2 :: -1]
            frames_ch[pad + n :, 1] = raw[1, n - 2 : n - 2 - pad : -1] if n - 2 - pad >= 0 else raw[1, n - 2 :: -1]
        else:
            frames_ch = buf.to_frames_channels()
        os_audio = soxr.resample(
            frames_ch,
            SAMPLE_RATE,
            SAMPLE_RATE * oversample,
            quality=quality,
        )
        if pad:
            os_audio = os_audio[pad * oversample : len(os_audio) - pad * oversample]
    else:
        os_audio = raw
    peak = max(float(os_audio.max()), float(-os_audio.min()))
    if peak <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(peak))


def resolve_master_look(look: str | MasterLook | None) -> MasterLook | None:
    """Validate and resolve a mastering look name or MasterLook instance."""
    if look is None:
        return None
    if isinstance(look, str):
        key = look.strip().lower().replace(" ", "_")
        if key not in MASTER_LOOKS:
            valid = ", ".join(sorted(MASTER_LOOKS))
            raise ValueError(f"Unknown master look '{look}'. Available: {valid}")
        return MASTER_LOOKS[key]
    return look


def _master_bus_with_true_peak(
    buf: AudioBuffer,
    *,
    target_lufs: Annotated[float, Param(unit="LUFS", description="Target integrated loudness")] = -10.5,
    ceiling_dbtp: Annotated[float, Param(max=0.0, unit="dBTP", description="Maximum true-peak limiter ceiling")] = -1.0,
    tolerance_lufs: Annotated[float, Param(min=0.01, unit="LU", description="Acceptable LUFS solver tolerance")] = 0.15,
    max_iters: Annotated[int, Param(min=1, unit="iters", description="Maximum loudness solver iterations")] = 16,
    look: str | MasterLook | None = None,
) -> tuple[AudioBuffer, float | None]:
    """Master `buf` and also return the final verified true peak in dBTP (or None for silence)."""
    look_obj = resolve_master_look(look)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0), None

    work_buf = _apply_master_look(buf, look_obj) if look_obj is not None else buf

    # DeMan filter class = exact BS.1770 K-weighting (the "K-weighting" default is an
    # RBJ approximation with a ~-0.04 LU systematic offset).
    meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")

    def _lufs_of(candidate: AudioBuffer) -> float:
        return _measure_integrated_lufs(candidate, meter=meter)

    initial_lufs = _lufs_of(work_buf)
    if not np.isfinite(initial_lufs):
        return AudioBuffer._from_trusted(work_buf.data.copy()), None

    min_gain_db = -36.0
    max_gain_db = 54.0
    tp_verify_band_lu = tolerance_lufs
    min_bracket_width_db = 0.05
    tp8_guard_margin_db = 0.25

    limiter_ceiling = ceiling_dbtp - 0.15
    # For hyper-loud wall-of-sound targets (> -8 LUFS), glue + ultrasonic clean before
    # makeup gain, then 4x VHQ oversampled soft-clipping before BrickwallLimiter(true_peak=True)
    # so dense HF climaxes (cymbal walls, risers) never trigger +3-4 dB ISP ducking.
    is_hyper_loud = target_lufs > -8.0
    pre_hyper_data: np.ndarray | None = None
    gain_plugin: Gain | None = None
    normal_board: Pedalboard | None = None
    hyper_lim_board: Pedalboard | None = None

    if is_hyper_loud:
        ultrasonic_sos = signal.butter(4, 18500.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        pre_cleaned = signal.sosfilt(
            ultrasonic_sos, work_buf.data.astype(np.float64), axis=1
        ).astype(np.float32)
        pre_hyper_data = run_pedalboard(
            [Compressor(threshold_db=-14.0, ratio=2.5, attack_ms=8.0, release_ms=55.0)],
            pre_cleaned,
            SAMPLE_RATE,
        )
        hyper_lim_board = Pedalboard([
            BrickwallLimiter(
                ceiling_db=float(limiter_ceiling),
                release_ms=35.0,
                lookahead_ms=4.0,
                true_peak=True,
            ),
        ])
    else:
        gain_plugin = Gain(gain_db=0.0)
        normal_board = Pedalboard([
            gain_plugin,
            Compressor(threshold_db=-10.0, ratio=2.5, attack_ms=10.0, release_ms=80.0),
            BrickwallLimiter(
                ceiling_db=float(limiter_ceiling),
                release_ms=80.0,
                lookahead_ms=5.0,
                true_peak=True,
            ),
        ])

    def _apply(
        gain_db: float,
        *,
        verify_tp: bool = False,
        best_verified_err: float | None = None,
    ) -> tuple[AudioBuffer, float, float | None, bool]:
        if is_hyper_loud:
            assert pre_hyper_data is not None
            assert hyper_lim_board is not None
            lin_gain = float(10.0 ** (gain_db / 20.0))
            driven = (pre_hyper_data * lin_gain).astype(np.float32)
            # 4x VHQ oversampled soft clipper suppresses tanh aliasing & tames true-peak spikes
            cleaned = _oversampled_soft_clip(driven, limiter_ceiling, oversample=4, quality="VHQ")
            hyper_lim_board.reset()
            out = run_pedalboard(hyper_lim_board, cleaned, SAMPLE_RATE, reset=True)
        else:
            assert normal_board is not None
            assert gain_plugin is not None
            normal_board.reset()
            gain_plugin.gain_db = float(gain_db)
            out = run_pedalboard(normal_board, work_buf.data, SAMPLE_RATE, reset=True)

        cand = AudioBuffer(out).pad_or_trim(buf.num_samples)
        lufs = _lufs_of(cand)
        if not np.isfinite(lufs):
            return cand, lufs, None, False

        # Stage 4x VHQ true-peak verification: only run inside the convergence band
        # (or when explicitly requested / beating an already-verified best candidate).
        should_verify_tp = (
            verify_tp
            or abs(target_lufs - lufs) <= tp_verify_band_lu
            or (best_verified_err is not None and abs(target_lufs - lufs) < best_verified_err)
        )
        if not should_verify_tp:
            return cand, lufs, None, False

        tp4 = measure_true_peak_dbtp(cand, oversample=4, quality="VHQ")
        trimmed = False
        if tp4 > ceiling_dbtp:
            trim_db = (ceiling_dbtp - 0.05) - tp4
            cand = cand.apply_gain_db(trim_db)
            tp4 = ceiling_dbtp - 0.05
            lufs = _lufs_of(cand)
            trimmed = True
        return cand, lufs, tp4, trimmed

    def _apply_tp8_guard(
        cand: AudioBuffer, tp4: float, current_lufs: float
    ) -> tuple[AudioBuffer, float, float, bool]:
        """Run 8x VHQ true-peak guard only when 4x peak is within 0.25 dB of ceiling."""
        if tp4 < ceiling_dbtp - tp8_guard_margin_db:
            return cand, current_lufs, tp4, False
        tp8 = measure_true_peak_dbtp(cand, oversample=8, quality="VHQ")
        if tp8 > ceiling_dbtp:
            trim_db = (ceiling_dbtp - 0.05) - tp8
            cand = cand.apply_gain_db(trim_db)
            return cand, _lufs_of(cand), float(ceiling_dbtp - 0.05), True
        return cand, current_lufs, float(tp8), False

    # Start at the linear gain estimate and solve with bracketed damped secant updates
    g = float(np.clip(target_lufs - initial_lufs, min_gain_db, max_gain_db))
    lo_g: float | None = None
    lo_lufs: float | None = None
    hi_g: float | None = None
    hi_lufs: float | None = None
    prev_g: float | None = None
    prev_lufs: float | None = None
    last_slope: float | None = None

    best_buf: AudioBuffer | None = None
    best_err = float("inf")
    best_lufs = float("-inf")
    best_tp4: float | None = None
    best_g = g
    best_trimmed = False

    for _ in range(max_iters):
        cand, measured, tp4, trimmed = _apply(
            g,
            best_verified_err=best_err if best_tp4 is not None else None,
        )
        if not np.isfinite(measured):
            break

        err = target_lufs - measured
        if abs(err) < best_err and (tp4 is not None or best_tp4 is None):
            best_err = abs(err)
            best_buf = cand
            best_lufs = measured
            best_tp4 = tp4
            best_g = g
            best_trimmed = trimmed
        if abs(err) <= tolerance_lufs:
            break

        if prev_g is not None and prev_lufs is not None and abs(g - prev_g) > 1e-6:
            slope = (measured - prev_lufs) / (g - prev_g)
            if slope > 1e-4:
                last_slope = slope

        if err > 0:
            lo_g = g
            lo_lufs = measured
        else:
            hi_g = g
            hi_lufs = measured

        if lo_g is not None and hi_g is not None:
            width = hi_g - lo_g
            if width < min_bracket_width_db:
                break
            margin = 0.1 * width
            next_g: float | None = None

            # Try secant step from the last two evaluations first
            if prev_g is not None and prev_lufs is not None and abs(g - prev_g) > 1e-6:
                sec_slope = (measured - prev_lufs) / (g - prev_g)
                if sec_slope > 1e-4:
                    sec_g = g + err / sec_slope
                    if lo_g + margin <= sec_g <= hi_g - margin:
                        next_g = sec_g

            # Fall back to bracket regula falsi if within interior margin
            if next_g is None and lo_lufs is not None and hi_lufs is not None:
                bracket_slope = (hi_lufs - lo_lufs) / width
                if bracket_slope > 1e-4:
                    rf_g = lo_g + (target_lufs - lo_lufs) / bracket_slope
                    if lo_g + margin <= rf_g <= hi_g - margin:
                        next_g = rf_g

            # Guaranteed bracket shrinkage via midpoint bisection fallback
            if next_g is None:
                next_g = 0.5 * (lo_g + hi_g)
        else:
            # Unbracketed expansion: damped secant when local slope is available
            next_g = None
            if prev_g is not None and prev_lufs is not None and abs(g - prev_g) > 1e-6:
                sec_slope = (measured - prev_lufs) / (g - prev_g)
                if sec_slope > 1e-3:
                    damped_step = float(np.clip(0.9 * (err / sec_slope), -18.0, 18.0))
                    if (err > 0 and damped_step > 0) or (err < 0 and damped_step < 0):
                        next_g = float(np.clip(g + damped_step, min_gain_db, max_gain_db))

            if next_g is None:
                pos_mult = 1.8 if is_hyper_loud else 1.25
                neg_mult = 1.3 if is_hyper_loud else 1.15
                if err > 0:
                    next_g = min(max_gain_db, g + max(err * pos_mult, 0.15))
                else:
                    next_g = max(min_gain_db, g + min(err * neg_mult, -0.15))

        # Clamp-stall guard: stop immediately if gain cannot advance further
        if abs(next_g - g) < 1e-6:
            break

        prev_g = g
        prev_lufs = measured
        g = next_g

    if best_buf is None:
        raise RuntimeError(
            "master_bus failed to produce a finite loudness measurement for non-silent audio"
        )

    # Ensure best_buf has a verified 4x VHQ true-peak reading (reusing it if already verified).
    trimmed_post = best_trimmed
    if best_tp4 is None:
        best_tp4 = measure_true_peak_dbtp(best_buf, oversample=4, quality="VHQ")
        if best_tp4 > ceiling_dbtp:
            trim_db = (ceiling_dbtp - 0.05) - best_tp4
            best_buf = best_buf.apply_gain_db(trim_db)
            best_tp4 = ceiling_dbtp - 0.05
            best_lufs = _lufs_of(best_buf)
            best_err = abs(target_lufs - best_lufs)
            trimmed_post = True

    # Conditional 8x VHQ safety guard only when 4x peak is within 0.25 dB of ceiling.
    best_buf, best_lufs, final_tp, trimmed_tp8 = _apply_tp8_guard(best_buf, best_tp4, best_lufs)
    if trimmed_tp8:
        best_err = abs(target_lufs - best_lufs)
        trimmed_post = True

    # Allow one refinement pass if a true-peak trim moved LUFS outside tolerance.
    if trimmed_post and best_err > tolerance_lufs:
        rem_err = target_lufs - best_lufs
        eff_slope = last_slope if (last_slope is not None and last_slope > 0.1) else 0.7
        refine_step = float(np.clip(rem_err / eff_slope, -6.0, 6.0))
        refine_g = float(np.clip(best_g + refine_step, min_gain_db, max_gain_db))
        if abs(refine_g - best_g) >= min_bracket_width_db:
            r_cand, r_lufs, r_tp4, _ = _apply(refine_g, verify_tp=True)
            if np.isfinite(r_lufs) and r_tp4 is not None:
                r_cand, r_lufs, r_final_tp, _ = _apply_tp8_guard(r_cand, r_tp4, r_lufs)
                r_err = abs(target_lufs - r_lufs)
                if r_err < best_err:
                    best_buf = r_cand
                    best_err = r_err
                    final_tp = r_final_tp

    if best_err > tolerance_lufs:
        warnings.warn(
            f"master_bus could not reach target {target_lufs} LUFS within {tolerance_lufs} LU "
            f"(best err {best_err:.2f} LU) under ceiling {ceiling_dbtp} dBTP; "
            "returning closest achievable result",
            UserWarning,
            stacklevel=2,
        )
    return best_buf, float(final_tp)


def master_bus(
    buf: AudioBuffer,
    *,
    target_lufs: Annotated[float, Param(min=-40.0, max=0.0, unit="LUFS", description="Target integrated loudness")] = -10.5,
    ceiling_dbtp: Annotated[float, Param(min=-12.0, max=0.0, unit="dBTP", description="Maximum true-peak ceiling")] = -1.0,
    tolerance_lufs: Annotated[float, Param(min=0.01, unit="LU", description="Acceptable LUFS solver tolerance")] = 0.15,
    max_iters: Annotated[int, Param(min=1, unit="iters", description="Maximum loudness solver iterations")] = 16,
    look: str | MasterLook | None = None,
) -> AudioBuffer:
    """Master `buf` to `target_lufs` (±tolerance) while strictly enforcing `<= ceiling_dbtp`.

    Uses optional LYNX-inspired MasterLook (7-band EQ + 3-band MBC + warmth/width),
    pedalboard.BrickwallLimiter(true_peak=True) inside a bracketed monotone solver
    (ADR 0003), and verifies final output with 8x soxr oversampled true-peak measurement.
    """
    mastered, _ = _master_bus_with_true_peak(
        buf,
        target_lufs=target_lufs,
        ceiling_dbtp=ceiling_dbtp,
        tolerance_lufs=tolerance_lufs,
        max_iters=max_iters,
        look=look,
    )
    return mastered
